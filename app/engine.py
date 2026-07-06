"""InsightFace wrapper: SCRFD detection + ArcFace embeddings behind one lock.

The lock matters because the recognition worker and folder rescans share
one FaceAnalysis instance from different threads.
"""
from __future__ import annotations

import threading

import numpy as np


class FaceEngine:
    def __init__(self, cfg) -> None:
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        ort.set_default_logger_severity(3)  # hide onnxruntime's per-session warnings

        available = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available
        if cfg.providers == "cpu":
            use_cuda = False
        elif cfg.providers == "cuda":
            use_cuda = cuda_available
        else:  # auto
            use_cuda = cuda_available

        if use_cuda:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.provider_label = "CUDA (GPU)"
        else:
            providers = ["CPUExecutionProvider"]
            self.provider_label = "CPU"
            if cfg.providers == "cuda" and not cuda_available:
                self.provider_label = "CPU (CUDA requested but not available)"

        # buffalo_l ships detection, recognition, landmarks and gender/age models;
        # loading only det+rec roughly halves per-frame cost.
        self.app = FaceAnalysis(
            name=cfg.model_pack,
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        self.app.prepare(
            ctx_id=0,
            det_thresh=cfg.min_face_detection_score,
            det_size=(cfg.detection_size, cfg.detection_size),
        )
        self._lock = threading.Lock()

    def analyze(self, frame_bgr: np.ndarray) -> list:
        """Detect faces and compute embeddings.

        Returns insightface Face objects exposing .bbox (x1,y1,x2,y2),
        .det_score and .normed_embedding (L2-normalized, 512-d).
        """
        with self._lock:
            return self.app.get(frame_bgr)
