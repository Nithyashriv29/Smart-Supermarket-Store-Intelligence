"""
src/vision/assistance_detector.py
==================================
Stage 2 - Feature 4: Customer assistance detection.

Detects three scenarios per frame using YOLOv8-pose:

  1. raised_hand    — wrist keypoint y < shoulder keypoint y, confidence >= 0.50,
                      for >= 2 consecutive frames on the same side.
  2. prolonged_stop — centroid stays within STOP_RADIUS_PX of an anchor point for
                      longer than stop_threshold_seconds while inside a zone.
  3. mobility_aid   — IoU >= mobility_aid_iou between a detected person bbox and a
                      wheelchair (COCO class 61) bbox in the same frame.

Duplicate alerts are suppressed per (track_id, reason) for a configurable
cooldown window.  An annotated frame and a list of AssistanceAlert objects
are returned to the caller.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

# COCO 17-keypoint indices
_KP_L_SHOULDER = 5
_KP_R_SHOULDER = 6
_KP_L_WRIST    = 9
_KP_R_WRIST    = 10

# COCO class 61 = wheelchair
_WHEELCHAIR_CLASS = 61

# Alert annotation colours (BGR)  — overridden by config if passed
_ALERT_COLOURS = {
    "raised_hand":    (0,  30, 255),
    "prolonged_stop": (0, 165, 255),
    "mobility_aid":   (255, 50,  50),
}


# ---------------------------------------------------------------------------
# Per-track assistance state
# ---------------------------------------------------------------------------

class _AssistState:
    __slots__ = (
        "stop_anchor", "stop_start_t",
        "rh_consec",
        "last_alert_t",   # dict[reason -> last alert wall-clock time]
    )

    def __init__(self, cx: int, cy: int):
        self.stop_anchor = (cx, cy)
        self.stop_start_t: float = time.time()
        self.rh_consec: int = 0
        self.last_alert_t: Dict[str, float] = {}


# ---------------------------------------------------------------------------
# AssistanceDetector
# ---------------------------------------------------------------------------

class AssistanceDetector:
    """
    Runs YOLOv8-pose inference and applies three assistance-detection rules.

    Parameters
    ----------
    pose_model_path : str
        Path to yolov8n-pose.pt (or any COCO-pose weights).
    det_model_path : str
        Path to yolov8n.pt — used for wheelchair detection (class 61).
    zones_path : str
        Path to config/zones.json.
    camera_id : str
        Identifier written into every AssistanceAlert.
    device : str
        "cpu" | "cuda:0" etc.
    stop_threshold_seconds : float
        Seconds stationary before prolonged_stop alert.
    stop_radius_px : int
        Pixel radius for "stationary" test.
    raised_hand_conf : float
        Minimum keypoint confidence for raised-hand comparison.
    raised_frames_req : int
        Consecutive frames wrist-above-shoulder required.
    mobility_aid_iou : float
        Minimum IoU to associate a wheelchair box with a person box.
    cooldown_seconds : float
        Suppression window per (track_id, reason) pair.
    alert_colours : dict, optional
        BGR colour overrides keyed by reason string.
    """

    def __init__(
        self,
        pose_model_path: str,
        det_model_path: str,
        zones_path: str,
        camera_id: str = "cam_01",
        device: str = "cpu",
        stop_threshold_seconds: float = 45.0,
        stop_radius_px: int = 50,
        raised_hand_conf: float = 0.50,
        raised_frames_req: int = 2,
        mobility_aid_iou: float = 0.10,
        cooldown_seconds: float = 120.0,
        alert_colours: Optional[dict] = None,
    ) -> None:
        if not _YOLO_AVAILABLE:
            raise RuntimeError("ultralytics is not installed.")

        for path_str, label in [(pose_model_path, "pose"), (det_model_path, "det")]:
            p = Path(path_str)
            if not p.exists():
                raise RuntimeError(
                    f"AssistanceDetector: {label} model not found at '{p.resolve()}'"
                )

        self.camera_id              = camera_id
        self.device                 = device
        self.stop_threshold_seconds = stop_threshold_seconds
        self.stop_radius_px         = stop_radius_px
        self.raised_hand_conf       = raised_hand_conf
        self.raised_frames_req      = raised_frames_req
        self.mobility_aid_iou       = mobility_aid_iou
        self.cooldown_seconds       = cooldown_seconds
        self._colours               = {**_ALERT_COLOURS, **(alert_colours or {})}

        self._zones_path = Path(zones_path)
        self._lock       = threading.Lock()
        self._zones: list = []
        self._load_zones()

        logger.info("AssistanceDetector: loading pose model '%s'", pose_model_path)
        self._pose_model = YOLO(pose_model_path)
        self._pose_model.to(device)

        logger.info("AssistanceDetector: loading detection model '%s'", det_model_path)
        self._det_model = YOLO(det_model_path)
        self._det_model.to(device)

        # Per-track state
        self._state: Dict[int, _AssistState] = {}

    # ------------------------------------------------------------------
    # Zone management
    # ------------------------------------------------------------------

    def _load_zones(self) -> None:
        try:
            data = json.loads(self._zones_path.read_text())
            with self._lock:
                self._zones = data.get("zones", [])
        except Exception as exc:
            logger.error("AssistanceDetector: failed to load zones: %s", exc)

    def reload_zones(self) -> None:
        """Thread-safe hot-reload — called by ZoneWatcher."""
        self._load_zones()

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def process(
        self,
        frame: np.ndarray,
        track_ids_and_boxes: List[Tuple[int, int, int, int, int]],
    ) -> Tuple[np.ndarray, List]:
        """
        Run pose inference and apply all three assistance rules.

        Parameters
        ----------
        frame : np.ndarray
        track_ids_and_boxes : list of (track_id, x1, y1, x2, y2)
            Active tracked persons from the FootfallTracker.

        Returns
        -------
        annotated : np.ndarray
        alerts    : list[AssistanceAlert]
        """
        from src.models import AssistanceAlert

        annotated = frame.copy()
        alerts: List[AssistanceAlert] = []
        now = time.time()

        with self._lock:
            zones_snapshot = list(self._zones)

        zone_polys = self._build_zone_polys(zones_snapshot, frame.shape)

        # ── Pose inference ──────────────────────────────────────────────────
        pose_results = self._pose_model(frame, verbose=False)
        pose_people: List[Tuple[np.ndarray, np.ndarray]] = []
        if pose_results and pose_results[0].keypoints is not None:
            kps    = pose_results[0].keypoints.data.cpu().numpy()   # (N, 17, 3)
            pboxes = pose_results[0].boxes.xyxy.cpu().numpy()       # (N, 4)
            for i in range(len(kps)):
                pose_people.append((kps[i], pboxes[i]))

        # ── Wheelchair / mobility-aid detection ─────────────────────────────
        wheelchair_boxes: List[np.ndarray] = []
        det_results = self._det_model.predict(frame, verbose=False)
        if det_results and det_results[0].boxes is not None:
            for box in det_results[0].boxes:
                if int(box.cls[0].item()) == _WHEELCHAIR_CLASS:
                    wheelchair_boxes.append(box.xyxy[0].cpu().numpy())

        # ── Per-track evaluation ────────────────────────────────────────────
        seen_ids = {tid for (tid, *_) in track_ids_and_boxes}

        for (tid, x1, y1, x2, y2) in track_ids_and_boxes:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            person_box = np.array([x1, y1, x2, y2], dtype=float)

            # Initialise per-track state
            if tid not in self._state:
                self._state[tid] = _AssistState(cx, cy)
            st = self._state[tid]

            zone_name = self._find_zone(cx, cy, zone_polys)

            new_alerts: List[Tuple[str, float]] = []  # (reason, kp_conf)

            # ── Rule 1: raised_hand ─────────────────────────────────────────
            best_pose, best_iou_val = self._match_pose(person_box, pose_people)
            rh_conf = 0.0
            raised  = False
            if best_pose is not None and best_iou_val > 0.10:
                raised, rh_conf = self._check_raised_hand(best_pose)
            if raised:
                st.rh_consec += 1
            else:
                st.rh_consec = 0
            if st.rh_consec >= self.raised_frames_req:
                new_alerts.append(("raised_hand", rh_conf))

            # ── Rule 2: prolonged_stop ──────────────────────────────────────
            ax, ay = st.stop_anchor
            dist = math.hypot(cx - ax, cy - ay)
            if dist <= self.stop_radius_px:
                elapsed = now - st.stop_start_t
                if elapsed >= self.stop_threshold_seconds:
                    # Use mean of all available keypoint confidences as the score
                    kp_conf = rh_conf if best_pose is None else float(
                        best_pose[:, 2].mean()
                    )
                    new_alerts.append(("prolonged_stop", kp_conf))
            else:
                st.stop_anchor  = (cx, cy)
                st.stop_start_t = now

            # ── Rule 3: mobility_aid ────────────────────────────────────────
            for wbox in wheelchair_boxes:
                if self._iou(person_box, wbox) >= self.mobility_aid_iou:
                    new_alerts.append(("mobility_aid", 0.0))
                    break

            # ── Cooldown suppression + emit ─────────────────────────────────
            is_alert = False
            for reason, kp_conf in new_alerts:
                last_t = st.last_alert_t.get(reason, 0.0)
                if now - last_t >= self.cooldown_seconds:
                    st.last_alert_t[reason] = now
                    alert = AssistanceAlert(
                        track_id=tid,
                        zone=zone_name,
                        reason=reason,
                        keypoint_confidence=round(kp_conf, 4),
                        camera_id=self.camera_id,
                        timestamp=datetime.now(timezone.utc),
                    )
                    alerts.append(alert)
                    logger.debug(
                        "AssistanceAlert — track %d reason '%s' zone '%s'",
                        tid, reason, zone_name,
                    )
                is_alert = True

            # ── Annotate frame ──────────────────────────────────────────────
            if new_alerts:
                # Pick colour from first alert reason
                col = self._colours.get(new_alerts[0][0], (0, 30, 255))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 3)
                label = " | ".join(r for r, _ in new_alerts)
                cv2.putText(
                    annotated, f"ID:{tid} [{label}]",
                    (x1, max(y1 - 8, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA,
                )

        # Purge stale track states
        for stale_id in list(self._state.keys()):
            if stale_id not in seen_ids:
                del self._state[stale_id]

        return annotated, alerts

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------

    def _check_raised_hand(
        self, kps: np.ndarray
    ) -> Tuple[bool, float]:
        """
        Return (raised, mean_wrist_shoulder_conf).
        Raised when wrist_y < shoulder_y AND both confidences >= threshold.
        """
        def _check_side(sh_idx, wr_idx) -> Tuple[bool, float]:
            sh_conf = float(kps[sh_idx][2])
            wr_conf = float(kps[wr_idx][2])
            if sh_conf < self.raised_hand_conf or wr_conf < self.raised_hand_conf:
                return False, 0.0
            # In image coords: smaller y = higher in frame
            if float(kps[wr_idx][1]) < float(kps[sh_idx][1]):
                return True, (sh_conf + wr_conf) / 2.0
            return False, 0.0

        l_raised, l_conf = _check_side(_KP_L_SHOULDER, _KP_L_WRIST)
        r_raised, r_conf = _check_side(_KP_R_SHOULDER, _KP_R_WRIST)
        if l_raised or r_raised:
            return True, max(l_conf, r_conf)
        return False, 0.0

    @staticmethod
    def _match_pose(
        person_box: np.ndarray,
        pose_people: List[Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[Optional[np.ndarray], float]:
        """Return pose keypoints with the highest IoU against person_box."""
        best_kps  = None
        best_score = 0.0
        for kps, pbox in pose_people:
            score = AssistanceDetector._iou(person_box, pbox)
            if score > best_score:
                best_score = score
                best_kps   = kps
        return best_kps, best_score

    @staticmethod
    def _iou(b1: np.ndarray, b2: np.ndarray) -> float:
        ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0:
            return 0.0
        a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
        a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _build_zone_polys(
        zones: list, frame_shape: Tuple
    ) -> Dict[str, Optional[np.ndarray]]:
        polys: Dict[str, Optional[np.ndarray]] = {}
        for z in zones:
            name = z.get("name", "zone_0")
            pts  = z.get("polygon")
            polys[name] = np.array(pts, dtype=np.int32) if pts else None
        if not polys:
            polys["default"] = None
        return polys

    @staticmethod
    def _find_zone(
        cx: int, cy: int, zone_polys: Dict[str, Optional[np.ndarray]]
    ) -> str:
        for name, poly in zone_polys.items():
            if poly is None:
                return name
            if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                return name
        return next(iter(zone_polys))