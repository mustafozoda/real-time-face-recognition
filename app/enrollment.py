"""Enrollment from photo folders and from saved unknown snapshots.

Folder layout:  known_faces/<PersonName>/*.jpg|png|...
Folders starting with "_" or "." are skipped (used to archive removed people).
"""
from __future__ import annotations

import shutil

from .config import KNOWN_FACES_DIR, PROJECT_ROOT, SNAPSHOT_DIR
from .imutils import bbox_area, imread_unicode
from .worker import valid_name

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_known_faces(engine, facedb) -> dict:
    """Rebuild the whole face DB from the known_faces folder tree."""
    entries: list[tuple] = []
    skipped: list[dict] = []
    images_scanned = 0

    if KNOWN_FACES_DIR.is_dir():
        for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
            if not person_dir.is_dir() or person_dir.name.startswith(("_", ".")):
                continue
            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                images_scanned += 1
                rel = img_path.relative_to(PROJECT_ROOT).as_posix()
                img = imread_unicode(img_path)
                if img is None:
                    skipped.append({"file": rel, "reason": "unreadable image"})
                    continue
                faces = engine.analyze(img)
                if not faces:
                    skipped.append({"file": rel, "reason": "no face detected"})
                    continue
                # one embedding per photo, from the largest face in it
                face = max(faces, key=lambda f: bbox_area(f.bbox))
                entries.append((person_dir.name, face.normed_embedding, rel))

    facedb.rebuild(entries)
    facedb.save()
    return {
        "people": len({e[0] for e in entries}),
        "embeddings": len(entries),
        "images_scanned": images_scanned,
        "skipped": skipped,
    }


def promote_snapshot(engine, facedb, filename: str, name: str) -> str:
    """Turn a saved unknown-face snapshot into an enrolled person."""
    name = name.strip()
    if not valid_name(name):
        raise ValueError("Invalid name (used as a folder name)")
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise ValueError("Invalid snapshot filename")
    src = SNAPSHOT_DIR / filename
    if not src.is_file():
        raise ValueError("Snapshot not found (it may already be enrolled or deleted)")

    img = imread_unicode(src)
    if img is None:
        raise ValueError("Snapshot image is unreadable")
    faces = engine.analyze(img)
    if not faces:
        raise ValueError("No face detected in this snapshot - enroll from webcam instead")
    face = max(faces, key=lambda f: bbox_area(f.bbox))

    person_dir = KNOWN_FACES_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)
    dest = person_dir / f"promoted_{filename}"
    shutil.move(str(src), str(dest))

    facedb.add(name, face.normed_embedding, dest.relative_to(PROJECT_ROOT).as_posix())
    facedb.save()
    return f"Enrolled {name} from snapshot {filename}"
