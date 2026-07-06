"""Application configuration and project paths.

All tunables live in config.json at the project root. The file is created
with defaults on first run; edit it and restart to apply changes.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
KNOWN_FACES_DIR = PROJECT_ROOT / "known_faces"
DATA_DIR = PROJECT_ROOT / "data"
SNAPSHOT_DIR = PROJECT_ROOT / "snapshots" / "unknown"
FACE_DB_PATH = DATA_DIR / "face_db.npz"
EVENTS_DB_PATH = DATA_DIR / "events.db"


def ensure_dirs() -> None:
    for d in (KNOWN_FACES_DIR, DATA_DIR, SNAPSHOT_DIR):
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    # --- camera ---
    camera_index: int = 0
    camera_backend: str = "dshow"  # dshow | msmf | any (dshow is most reliable on Windows)
    frame_width: int = 1280
    frame_height: int = 720

    # --- model ---
    model_pack: str = "buffalo_l"  # buffalo_l (accurate) | buffalo_s (faster, lighter)
    detection_size: int = 640      # detector input size; lower (e.g. 480) = faster, misses small faces
    providers: str = "auto"        # auto | cpu | cuda
    min_face_detection_score: float = 0.5

    # --- matching ---
    # Cosine similarity between ArcFace embeddings. Higher = stricter.
    # 0.35-0.45 is the usual range for buffalo_l; raise it if you see false matches.
    similarity_threshold: float = 0.40

    # --- behaviour ---
    event_cooldown_seconds: float = 30.0             # min gap between logged sightings of the same person
    unknown_snapshot_cooldown_seconds: float = 10.0  # min gap between saved unknown-face snapshots
    unknown_dedupe_minutes: float = 15.0             # don't re-save the same unknown face within this window
    enroll_samples: int = 5                          # webcam samples captured per enrollment
    enroll_timeout_seconds: float = 40.0

    # --- streaming ---
    stream_fps: int = 20
    jpeg_quality: int = 80

    # --- server ---
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def load(cls) -> "AppConfig":
        raw: dict = {}
        if CONFIG_PATH.exists():
            try:
                raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = {}
        known = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        cfg.save()  # write back so the file always lists every available tunable
        return cfg

    def save(self) -> None:
        CONFIG_PATH.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
