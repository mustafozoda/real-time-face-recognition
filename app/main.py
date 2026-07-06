"""FastAPI app: MJPEG video stream + JSON API + dashboard.

Startup is staged so the browser gets feedback immediately: the camera and
event log start right away, while the InsightFace model (a ~300 MB download
on the very first run) loads in a background thread. /api/status reports
the current stage; the video stream shows a banner until everything is ready.
"""
from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import annotate
from .camera import Camera
from .config import (
    AppConfig,
    EVENTS_DB_PATH,
    FACE_DB_PATH,
    KNOWN_FACES_DIR,
    SNAPSHOT_DIR,
    ensure_dirs,
)
from .events import EventLog
from .facedb import FaceDB

WEB_DIR = Path(__file__).parent / "web"

ensure_dirs()  # snapshot dir must exist before StaticFiles mounts it


class AppState:
    def __init__(self) -> None:
        self.cfg = AppConfig.load()
        self.stage = "starting"  # starting -> loading-model -> scanning -> ready | error
        self.stage_detail = ""
        self.engine = None
        self.camera: Camera | None = None
        self.facedb: FaceDB | None = None
        self.events: EventLog | None = None
        self.worker = None
        self.scan_state: dict = {"running": False, "report": None}


state = AppState()


def _bootstrap() -> None:
    """Heavy startup work, off the event loop: model load, initial scan, worker."""
    try:
        state.stage = "loading-model"
        from .engine import FaceEngine  # imports insightface/onnxruntime (slow)

        state.engine = FaceEngine(state.cfg)
        state.facedb = FaceDB(FACE_DB_PATH)

        if len(state.facedb) == 0:
            state.stage = "scanning"
            from .enrollment import scan_known_faces

            state.scan_state["report"] = scan_known_faces(state.engine, state.facedb)

        from .worker import RecognitionWorker

        state.worker = RecognitionWorker(state.cfg, state.camera, state.engine, state.facedb, state.events)
        state.worker.start()
        state.stage = "ready"
    except Exception as exc:
        state.stage = "error"
        state.stage_detail = f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.events = EventLog(EVENTS_DB_PATH)
    state.camera = Camera(state.cfg)
    state.camera.start()
    threading.Thread(target=_bootstrap, name="bootstrap", daemon=True).start()
    yield
    if state.worker is not None:
        state.worker.stop()
    if state.camera is not None:
        state.camera.stop()


app = FastAPI(title="Real-Time Face Recognition", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/snapshots", StaticFiles(directory=SNAPSHOT_DIR), name="snapshots")


def _require_ready() -> None:
    if state.stage != "ready":
        raise HTTPException(503, f"Engine not ready (stage: {state.stage}) {state.stage_detail}".strip())


# ------------------------------------------------------------------ video

def _mjpeg():
    interval = 1.0 / max(state.cfg.stream_fps, 1)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), state.cfg.jpeg_quality]
    while True:
        t0 = time.monotonic()
        frame, _ = state.camera.read() if state.camera else (None, 0)
        if frame is None:
            text = (state.camera.error if state.camera and state.camera.error else None) or "No camera signal"
            frame = annotate.placeholder(text=text)
        else:
            worker = state.worker
            if worker is not None and time.monotonic() - worker.results_ts < 2.0:
                annotate.draw_results(frame, worker.results)
            session = worker.enrollment if worker is not None else None
            if session is not None and session.status == "collecting":
                annotate.draw_banner(
                    frame,
                    f"Enrolling {session.name}: {len(session.embeddings)}/{session.target} - look at the camera",
                    annotate.GREEN,
                )
            elif state.stage == "loading-model":
                annotate.draw_banner(frame, "Loading InsightFace model... (first run downloads ~300 MB)")
            elif state.stage == "scanning":
                annotate.draw_banner(frame, "Indexing photos from known_faces/ ...")
            elif state.stage == "error":
                annotate.draw_banner(frame, f"Engine error: {state.stage_detail}", annotate.RED)
        ok, jpg = cv2.imencode(".jpg", frame, encode_params)
        if ok:
            payload = jpg.tobytes()
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(payload)).encode()
                + b"\r\n\r\n"
                + payload
                + b"\r\n"
            )
        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, interval - elapsed))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/video")
def video() -> StreamingResponse:
    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------------------------ status

@app.get("/api/status")
def status() -> dict:
    worker = state.worker
    cam = state.camera
    fresh = worker is not None and time.monotonic() - worker.results_ts < 2.0
    return {
        "stage": state.stage,
        "detail": state.stage_detail,
        "provider": state.engine.provider_label if state.engine else None,
        "fps": round(worker.fps, 1) if worker else 0.0,
        "camera": {
            "ok": bool(cam and cam.error is None),
            "error": cam.error if cam else "not started",
            "resolution": cam.resolution if cam else None,
        },
        "people": len(state.facedb.people()) if state.facedb else 0,
        "embeddings": len(state.facedb) if state.facedb else 0,
        "faces": worker.results if fresh else [],
        "threshold": state.cfg.similarity_threshold,
        "enrollment": worker.enrollment.progress() if worker and worker.enrollment else None,
        "scan": state.scan_state,
        "worker_error": worker.last_error if worker else None,
    }


# ------------------------------------------------------------------ people

@app.get("/api/people")
def people() -> list[dict]:
    if state.facedb is None:
        return []
    return [{"name": n, "samples": c} for n, c in sorted(state.facedb.people().items())]


@app.delete("/api/people/{name}")
def delete_person(name: str) -> dict:
    _require_ready()
    removed = state.facedb.remove_person(name)
    if not removed:
        raise HTTPException(404, "No such person")
    state.facedb.save()
    # Archive the photo folder (folders starting with "_" are ignored by
    # rescans) instead of deleting anyone's photos.
    archived = None
    folder = KNOWN_FACES_DIR / name
    if folder.is_dir():
        archived = f"_removed_{name}_{datetime.now():%Y%m%d_%H%M%S}"
        folder.rename(KNOWN_FACES_DIR / archived)
    return {"removed_samples": removed, "archived_folder": archived}


@app.post("/api/rescan")
def rescan() -> dict:
    _require_ready()
    if state.scan_state["running"]:
        raise HTTPException(409, "A scan is already running")

    def _run() -> None:
        state.scan_state["running"] = True
        try:
            from .enrollment import scan_known_faces

            state.scan_state["report"] = scan_known_faces(state.engine, state.facedb)
        except Exception as exc:
            state.scan_state["report"] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            state.scan_state["running"] = False

    threading.Thread(target=_run, name="rescan", daemon=True).start()
    return {"started": True}


# --------------------------------------------------------------- enrollment

class EnrollRequest(BaseModel):
    name: str


@app.post("/api/enroll")
def enroll(req: EnrollRequest) -> dict:
    _require_ready()
    if state.camera is None or state.camera.error:
        raise HTTPException(409, f"Camera not available: {state.camera.error if state.camera else 'not started'}")
    ok, msg = state.worker.start_enrollment(req.name)
    if not ok:
        raise HTTPException(400, msg)
    return {"message": msg}


# ------------------------------------------------------------------ events

@app.get("/api/events")
def events(limit: int = 200) -> list[dict]:
    if state.events is None:
        return []
    return state.events.recent(min(max(limit, 1), 1000))


@app.get("/api/events/export")
def export_events() -> Response:
    csv_text = state.events.export_csv() if state.events else ""
    return Response(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="events.csv"'},
    )


# --------------------------------------------------------------- snapshots

@app.get("/api/snapshots")
def snapshots(limit: int = 60) -> list[dict]:
    files = sorted(SNAPSHOT_DIR.glob("*.jpg"), key=lambda p: p.name, reverse=True)
    return [{"file": f.name, "url": f"/snapshots/{f.name}"} for f in files[: min(max(limit, 1), 200)]]


class SnapshotEnrollRequest(BaseModel):
    file: str
    name: str


@app.post("/api/snapshots/enroll")
def snapshot_enroll(req: SnapshotEnrollRequest) -> dict:
    _require_ready()
    from .enrollment import promote_snapshot

    try:
        message = promote_snapshot(state.engine, state.facedb, req.file, req.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"message": message}


@app.delete("/api/snapshots")
def clear_snapshots() -> dict:
    deleted = 0
    for f in SNAPSHOT_DIR.glob("*.jpg"):
        try:
            f.unlink()
            deleted += 1
        except OSError:
            pass
    return {"deleted": deleted}


@app.delete("/api/snapshots/{filename}")
def delete_snapshot(filename: str) -> dict:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")
    path = SNAPSHOT_DIR / filename
    if not path.is_file():
        raise HTTPException(404, "Snapshot not found")
    path.unlink()
    return {"deleted": filename}
