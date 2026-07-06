"""Threaded webcam reader that always holds only the latest frame.

Decouples capture from inference: the recognition worker and the MJPEG
stream each grab the freshest frame instead of queueing stale ones.
Reopens the camera automatically if it disappears (lid close, USB unplug).
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

_BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


class Camera:
    def __init__(self, cfg) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = "Camera starting..."
        self.resolution: tuple[int, int] | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _open(self) -> cv2.VideoCapture | None:
        backend = _BACKENDS.get(self._cfg.camera_backend, cv2.CAP_ANY)
        cap = cv2.VideoCapture(self._cfg.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            return None
        # MJPG lets most webcams deliver 720p+ at full frame rate over USB
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.frame_height)
        return cap

    def _run(self) -> None:
        cap: cv2.VideoCapture | None = None
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.error = (
                        f"Could not open camera {self._cfg.camera_index} "
                        f"(backend={self._cfg.camera_backend}). Retrying..."
                    )
                    if self._stop.wait(5.0):
                        break
                    continue
            ok, frame = cap.read()
            if not ok or frame is None:
                self.error = "Camera read failed. Reopening..."
                self.resolution = None
                cap.release()
                cap = None
                if self._stop.wait(2.0):
                    break
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1
            self.resolution = (frame.shape[1], frame.shape[0])
            self.error = None
        if cap is not None:
            cap.release()

    def read(self) -> tuple[np.ndarray | None, int]:
        """Return (copy of latest frame, sequence number). Frame is None until first capture."""
        with self._lock:
            if self._frame is None:
                return None, self._seq
            return self._frame.copy(), self._seq

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
