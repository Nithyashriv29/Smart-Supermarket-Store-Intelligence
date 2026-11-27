"""
src/vision/tracker.py
=====================
Stage 2 — Feature 2: Footfall entry/exit counter.

Uses YOLOv8 person detection + ByteTrack.  A crossing is registered when a
tracked person'"'"'s centroid moves from one side of the configured boundary line
to the other between consecutive frames.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _centroid(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def _side(cy: int, line_y: int) -> int:
    """+1 = above line (entry side),  -1 = below line (exit side)."""
    return 1 if cy < line_y else -1


# ---------------------------------------------------------------------------
# Per-track state
# ---------------------------------------------------------------------------

class _TrackState:
    __slots__ = ("last_side", "last_seen_frame", "centroid")

    def __init__(self, side: int, frame_no: int, centroid: Tuple[int, int]):
        self.last_side       = side
        self.last_seen_frame = frame_no
        self.centroid        = centroid


# ---------------------------------------------------------------------------
# FootfallTracker
# ---------------------------------------------------------------------------

class FootfallTracker:
    """
    Counts customer entries and exits across a horizontal boundary line.

    Parameters
    ----------
    zones_path : str
        Path to config/zones.json.
    model_path : str
        YOLOv8 weights for person detection.
    confidence : float
        Minimum person-detection confidence [0.0, 1.0].
    reid_window : int
        Frames a track may be absent before its state is discarded.
    camera_id : str
        Identifier embedded in every FootfallEvent.
    device : str
        Inference device.
    """

    def __init__(
        self,
        zones_path: str,
        model_path: str,
        confidence: float = 0.5,
        reid_window: int = 30,
        camera_id: str = "cam_01",
        device: str = "cpu",
    ) -> None:
        if not _YOLO_AVAILABLE:
            raise RuntimeError("ultralytics not installed.")

        self.confidence  = confidence
        self.reid_window = reid_window
        self.camera_id   = camera_id
        self.device      = device

        self._zones_path = Path(zones_path)
        self._lock       = threading.Lock()
        self._zones: list = []
        self._load_zones()

        logger.info("FootfallTracker: loading model '%s'", model_path)
        self._model = YOLO(model_path)
        self._model.to(device)

        # State
        self._tracks: Dict[int, _TrackState] = {}
        self._frame_no: int   = 0
        self.entry_count: int = 0
        self.exit_count:  int = 0

    # ------------------------------------------------------------------
    # Zone management  (thread-safe reload called by ZoneWatcher)
    # ------------------------------------------------------------------

    def _load_zones(self) -> None:
        try:
            data = json.loads(self._zones_path.read_text())
            with self._lock:
                self._zones = data.get("zones", [])
            logger.info("FootfallTracker: loaded %d zone(s)", len(self._zones))
        except Exception as exc:
            logger.error("FootfallTracker: failed to load zones: %s", exc)

    def reload_zones(self) -> None:
        """Thread-safe hot-reload — called by the ZoneWatcher daemon."""
        self._load_zones()

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, list]:
        """
        Detect persons, update tracks, check boundary crossings.

        Returns
        -------
        annotated : np.ndarray
        events    : list[FootfallEvent]
        """
        from src.models import FootfallEvent

        self._frame_no += 1
        annotated = frame.copy()
        events: list[FootfallEvent] = []

        # Determine line_y from first zone definition
        with self._lock:
            zones_snapshot = list(self._zones)

        line_y = int(frame.shape[0] * 0.65)   # fallback
        zone_name = "default"
        if zones_snapshot:
            z = zones_snapshot[0]
            zone_name = z.get("name", "zone_0")
            bl = z.get("boundary_line")
            if bl and len(bl) >= 2:
                # Average y of the two endpoints
                line_y = int((bl[0][1] + bl[1][1]) / 2)

        # Run tracking (ByteTrack, persons only)
        results = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=self.confidence,
            verbose=False,
        )

        seen_ids: set = set()

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                if box.id is None:
                    continue
                tid     = int(box.id.item())
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                cx, cy  = _centroid(x1, y1, x2, y2)
                seen_ids.add(tid)
                current_side = _side(cy, line_y)

                if tid not in self._tracks:
                    self._tracks[tid] = _TrackState(
                        current_side, self._frame_no, (cx, cy)
                    )
                else:
                    st = self._tracks[tid]
                    # Crossing detected when side flips
                    if st.last_side != current_side:
                        if current_side == -1:          # above → below = exit
                            self.exit_count += 1
                            direction = "exit"
                        else:                           # below → above = entry
                            self.entry_count += 1
                            direction = "entry"

                        events.append(
                            FootfallEvent(
                                zone=zone_name,
                                direction=direction,
                                track_id=tid,
                                camera_id=self.camera_id,
                                timestamp=datetime.now(timezone.utc),
                            )
                        )
                        logger.debug(
                            "Footfall %s — track %d zone '%s'",
                            direction, tid, zone_name,
                        )

                    self._tracks[tid].last_side       = current_side
                    self._tracks[tid].last_seen_frame = self._frame_no
                    self._tracks[tid].centroid        = (cx, cy)

                # Draw bounding box + track ID
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(
                    annotated,
                    f"ID:{tid}",
                    (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 200, 255), 1, cv2.LINE_AA,
                )
                cv2.circle(annotated, (cx, cy), 4, (0, 200, 255), -1)

        # Purge stale tracks beyond reid_window
        stale = [
            tid for tid, st in self._tracks.items()
            if tid not in seen_ids
            and (self._frame_no - st.last_seen_frame) > self.reid_window
        ]
        for tid in stale:
            del self._tracks[tid]

        # Draw counting line
        cv2.line(annotated, (0, line_y), (frame.shape[1], line_y), (0, 220, 0), 2)
        cv2.putText(
            annotated,
            f"IN:{self.entry_count}  OUT:{self.exit_count}",
            (8, line_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 1, cv2.LINE_AA,
        )

        return annotated, events

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def active_track_ids(self) -> list[int]:
        return list(self._tracks.keys())