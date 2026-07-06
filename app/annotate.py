"""Drawing helpers for the annotated video stream."""
from __future__ import annotations

import cv2
import numpy as np

GREEN = (80, 200, 80)
RED = (60, 60, 230)
YELLOW = (60, 200, 240)
WHITE = (240, 240, 240)
DARK = (24, 24, 24)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_results(frame: np.ndarray, results: list[dict]) -> None:
    for r in results:
        x1, y1, x2, y2 = (int(v) for v in r["bbox"])
        color = GREEN if r["known"] else RED
        label = f"{r['name']}  {r['similarity']:.2f}" if r["known"] else "Unknown"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        _label(frame, label, x1, y1, color)


def _label(frame: np.ndarray, text: str, x: int, y: int, color) -> None:
    (tw, th), baseline = cv2.getTextSize(text, _FONT, 0.6, 2)
    y_top = max(y - th - baseline - 6, 0)
    cv2.rectangle(frame, (x, y_top), (x + tw + 8, y_top + th + baseline + 6), color, -1)
    cv2.putText(frame, text, (x + 4, y_top + th + 3), _FONT, 0.6, DARK, 2, cv2.LINE_AA)


def draw_banner(frame: np.ndarray, text: str, color=YELLOW) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(frame, text[:110], (12, 23), _FONT, 0.6, color, 2, cv2.LINE_AA)


def placeholder(text: str = "No camera signal", width: int = 960, height: int = 540) -> np.ndarray:
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    y = height // 2 - 20
    for line in _wrap(text, 52):
        cv2.putText(frame, line, (40, y), _FONT, 0.8, WHITE, 2, cv2.LINE_AA)
        y += 36
    return frame


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]
