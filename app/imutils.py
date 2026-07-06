"""Image helpers that work with non-ASCII Windows paths (cv2.imread/imwrite don't)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path: Path | str) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path | str, image: np.ndarray, quality: int = 92) -> bool:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    Path(path).write_bytes(buf.tobytes())
    return True


def crop_with_margin(frame: np.ndarray, bbox, margin: float) -> np.ndarray:
    """Crop a bbox expanded by `margin` (fraction of box size), clipped to the frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - bw * margin))
    y1 = int(max(0, y1 - bh * margin))
    x2 = int(min(w, x2 + bw * margin))
    y2 = int(min(h, y2 + bh * margin))
    return frame[y1:y2, x1:x2].copy()


def bbox_area(bbox) -> float:
    return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))
