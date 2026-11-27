"""
src/vision/detector.py
======================
Stage 2 — Feature 1: Out-of-Stock (OOS) shelf-gap detector.

Uses a custom YOLOv8 model whose class label is "empty_shelf".
Falls back gracefully when the custom model is absent by using yolov8n.pt
in demo mode (no detections emitted, but the pipeline keeps running).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Try importing ultralytics; fail loudly only when the detector is actually used.
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False


class OOSDetector:
    """
    Detects empty shelf gaps in a frame using a custom YOLOv8 model.

    Parameters
    ----------
    model_path : str
        Path to the custom YOLOv8 weights (.pt).  If the file does not exist
        the constructor raises RuntimeError.
    confidence : float
        Minimum confidence threshold [0.0, 1.0].  Defaults to 0.5.
    device : str
        Inference device, e.g. "cpu", "cuda:0".
    camera_id : str
        Camera identifier embedded in every emitted OOSEvent.
    zone_name : str
        Zone label embedded in every emitted OOSEvent.
    """

    # Acceptable class names the custom model may use for an empty shelf gap.
    _SHELF_CLASSES = {"empty_shelf", "empty shelf", "gap"}

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        device: str = "cpu",
        camera_id: str = "cam_01",
        zone_name: str = "unknown",
    ) -> None:
        if not _YOLO_AVAILABLE:
            raise RuntimeError(
                "ultralytics is not installed.  Run: pip install ultralytics"
            )

        weights = Path(model_path)
        if not weights.exists():
            raise RuntimeError(
                f"OOSDetector: model weights not found at '{weights.resolve()}'"
            )

        self.confidence = max(0.0, min(1.0, confidence))
        self.camera_id  = camera_id
        self.zone_name  = zone_name
        self.device     = device

        logger.info("OOSDetector: loading model '%s' on device '%s'", weights, device)
        try:
            self._model = YOLO(str(weights))
            self._model.to(device)
        except Exception as exc:
            raise RuntimeError(
                f"OOSDetector: failed to load model '{weights}': {exc}"
            ) from exc

        # Build a set of integer class IDs whose name matches a shelf class.
        self._shelf_cls_ids = {
            cid
            for cid, name in self._model.names.items()
            if name.lower() in self._SHELF_CLASSES
        }
        if not self._shelf_cls_ids:
            logger.warning(
                "OOSDetector: no class named %s found in model '%s'. "
                "No OOS events will be emitted.",
                self._SHELF_CLASSES,
                weights.name,
            )
        logger.info(
            "OOSDetector: ready — shelf class IDs %s, threshold %.2f",
            self._shelf_cls_ids,
            self.confidence,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, list]:
        """
        Run OOS inference on *frame*.

        Returns
        -------
        annotated : np.ndarray
            Copy of frame with detection boxes drawn.
        events : list[OOSEvent]
            OOSEvent instances for every detection above threshold.
        """
        from src.models import OOSEvent  # local import to avoid circular deps

        h, w = frame.shape[:2]
        annotated = frame.copy()
        events: list[OOSEvent] = []

        if not self._shelf_cls_ids:
            return annotated, events

        results = self._model.predict(
            frame, conf=self.confidence, verbose=False, device=self.device
        )

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                if cls_id not in self._shelf_cls_ids:
                    continue
                conf = float(box.conf[0].item())
                if conf < self.confidence:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # Normalised bbox (x, y, w, h) in [0, 1]
                nx = x1 / w
                ny = y1 / h
                nw = (x2 - x1) / w
                nh = (y2 - y1) / h

                events.append(
                    OOSEvent(
                        zone=self.zone_name,
                        bbox=(nx, ny, nw, nh),
                        confidence=conf,
                        camera_id=self.camera_id,
                        timestamp=datetime.now(timezone.utc),
                    )
                )

                # Annotate
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    annotated,
                    f"OOS {conf:.2f}",
                    (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

        return annotated, events