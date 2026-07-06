"""Background recognition loop.

Continuously pulls the newest webcam frame, detects + identifies faces, and
publishes the results for the MJPEG stream to draw. Also owns the two side
effects: the sighting log (with per-person cooldown) and unknown-face
snapshots (with a global cooldown), plus live webcam enrollment sessions.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .config import KNOWN_FACES_DIR, PROJECT_ROOT, SNAPSHOT_DIR
from .imutils import bbox_area, crop_with_margin, imwrite_unicode

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {
    f"LPT{i}" for i in range(1, 10)
}
_INVALID_CHARS = set('<>:"/\\|?*')


def valid_name(name: str) -> bool:
    """Person names double as folder names, so they must be Windows-safe."""
    name = name.strip()
    if not name or len(name) > 60:
        return False
    if any(c in _INVALID_CHARS or ord(c) < 32 for c in name):
        return False
    if name.startswith((".", "_")) or name.endswith("."):
        return False
    if name.upper() in _WINDOWS_RESERVED:
        return False
    return True


@dataclass
class EnrollmentSession:
    name: str
    target: int
    embeddings: list = field(default_factory=list)
    saved_files: list = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    last_sample: float = 0.0
    status: str = "collecting"  # collecting | done | failed
    message: str = ""

    def progress(self) -> dict:
        return {
            "name": self.name,
            "collected": len(self.embeddings),
            "target": self.target,
            "status": self.status,
            "message": self.message,
        }


class RecognitionWorker(threading.Thread):
    def __init__(self, cfg, camera, engine, facedb, events) -> None:
        super().__init__(name="recognition", daemon=True)
        self._cfg = cfg
        self._camera = camera
        self._engine = engine
        self._facedb = facedb
        self._events = events
        self._stop = threading.Event()
        self._last_seq = -1
        self._last_event: dict[str, float] = {}
        self._last_unknown_snapshot = 0.0
        self._recent_unknowns: list[tuple[np.ndarray, float]] = []  # (embedding, saved-at)
        self._enroll_lock = threading.Lock()
        self.enrollment: EnrollmentSession | None = None
        self.results: list[dict] = []
        self.results_ts: float = 0.0
        self.fps: float = 0.0
        self.last_error: str | None = None

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ loop

    def run(self) -> None:
        while not self._stop.is_set():
            frame, seq = self._camera.read()
            if frame is None or seq == self._last_seq:
                time.sleep(0.01)
                continue
            self._last_seq = seq

            t0 = time.perf_counter()
            try:
                faces = self._engine.analyze(frame)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.results = []
                time.sleep(0.5)
                continue
            self.last_error = None

            results = []
            for face in faces:
                name, sim = self._facedb.match(face.normed_embedding)
                known = name is not None and sim >= self._cfg.similarity_threshold
                results.append(
                    {
                        "bbox": [float(v) for v in face.bbox],
                        "name": name if known else "Unknown",
                        "similarity": round(sim, 3),
                        "known": known,
                        "det_score": round(float(face.det_score), 3),
                    }
                )

            self._handle_enrollment(frame, faces)
            self._log_sightings(frame, results, faces)

            dt = time.perf_counter() - t0
            inst = 1.0 / dt if dt > 0 else 0.0
            self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
            self.results = results
            self.results_ts = time.monotonic()

    # ------------------------------------------------------- webcam enrollment

    def start_enrollment(self, name: str) -> tuple[bool, str]:
        name = name.strip()
        if not valid_name(name):
            return False, "Invalid name (used as a folder name, so no <>:\"/\\|?* and no leading . or _)"
        with self._enroll_lock:
            if self.enrollment is not None and self.enrollment.status == "collecting":
                return False, f"Already enrolling '{self.enrollment.name}' - wait for it to finish"
            self.enrollment = EnrollmentSession(name=name, target=self._cfg.enroll_samples)
        return True, f"Capturing {self._cfg.enroll_samples} samples - look at the camera"

    def _handle_enrollment(self, frame: np.ndarray, faces: list) -> None:
        session = self.enrollment
        if session is None or session.status != "collecting":
            return
        now = time.monotonic()
        if now - session.started > self._cfg.enroll_timeout_seconds:
            if session.embeddings:
                self._commit_enrollment(session, timed_out=True)
            else:
                session.status = "failed"
                session.message = "Timed out without capturing a usable face"
            return
        # sample at most twice a second so we get varied poses, and only
        # the largest face (the person standing in front of the camera)
        if not faces or now - session.last_sample < 0.5:
            return
        face = max(faces, key=lambda f: bbox_area(f.bbox))
        crop = crop_with_margin(frame, face.bbox, margin=0.45)
        person_dir = KNOWN_FACES_DIR / session.name
        person_dir.mkdir(parents=True, exist_ok=True)
        fname = f"webcam_{datetime.now():%Y%m%d_%H%M%S}_{len(session.embeddings) + 1}.jpg"
        path = person_dir / fname
        if not imwrite_unicode(path, crop):
            return
        session.saved_files.append(path.relative_to(PROJECT_ROOT).as_posix())
        session.embeddings.append(np.asarray(face.normed_embedding, dtype=np.float32))
        session.last_sample = now
        if len(session.embeddings) >= session.target:
            self._commit_enrollment(session)

    def _commit_enrollment(self, session: EnrollmentSession, timed_out: bool = False) -> None:
        for emb, src in zip(session.embeddings, session.saved_files):
            self._facedb.add(session.name, emb, src)
        self._facedb.save()
        session.status = "done"
        n = len(session.embeddings)
        session.message = f"Enrolled {session.name} with {n} sample{'s' if n != 1 else ''}"
        if timed_out:
            session.message += " (timed out early)"

    # ---------------------------------------------------- events + snapshots

    # An unknown face whose embedding matches a recently saved one at least
    # this well is treated as the same stranger and not saved again.
    _DEDUPE_SIM = 0.5

    def _log_sightings(self, frame: np.ndarray, results: list[dict], faces: list) -> None:
        now = time.monotonic()
        for r in results:
            if r["known"] and now - self._last_event.get(r["name"], -1e9) >= self._cfg.event_cooldown_seconds:
                self._last_event[r["name"]] = now
                self._events.log(r["name"], similarity=r["similarity"])

        # Unknown snapshots - skipped while enrolling, since the not-yet-known
        # person in front of the camera would flood the unknown gallery.
        session = self.enrollment
        if session is not None and session.status == "collecting":
            return
        unknowns = [(i, r) for i, r in enumerate(results) if not r["known"]]
        if not unknowns or now - self._last_unknown_snapshot < self._cfg.unknown_snapshot_cooldown_seconds:
            return
        idx, biggest = max(unknowns, key=lambda ir: bbox_area(ir[1]["bbox"]))

        window = self._cfg.unknown_dedupe_minutes * 60.0
        self._recent_unknowns = [(e, t) for e, t in self._recent_unknowns if now - t < window]
        emb = np.asarray(faces[idx].normed_embedding, dtype=np.float32)
        if any(float(e @ emb) >= self._DEDUPE_SIM for e, _ in self._recent_unknowns):
            return  # same stranger as a recent snapshot

        crop = crop_with_margin(frame, biggest["bbox"], margin=0.35)
        fname = f"unknown_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        if imwrite_unicode(SNAPSHOT_DIR / fname, crop):
            self._last_unknown_snapshot = now
            self._recent_unknowns.append((emb, now))
            self._events.log("Unknown", similarity=biggest["similarity"], snapshot=fname)
