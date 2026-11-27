"""
src/vision/heatmap.py
=====================
Stage 2 - Feature 3: Dwell-time tracking and heatmap overlay.

For every frame, each tracked person inside a zone polygon accumulates dwell
seconds.  A Gaussian splat is added to the per-zone heatmap grid at the
centroid position.  The normalised, colourised grid is blended onto the output
frame.  When a track exits or is lost, a DwellRecord is emitted to the caller
for persistence.  PNG snapshots are written to data/outputs/heatmaps/ at a
configurable interval.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-track dwell state
# ---------------------------------------------------------------------------

class _DwellState:
    __slots__ = ("zone", "entry_at", "last_seen_t", "dwell_seconds", "last_seen_frame")

    def __init__(self, zone: str, now: float, frame_no: int):
        self.zone           = zone
        self.entry_at       = datetime.now(timezone.utc)
        self.last_seen_t    = now
        self.dwell_seconds  = 0.0
        self.last_seen_frame = frame_no


# ---------------------------------------------------------------------------
# HeatmapModule
# ---------------------------------------------------------------------------

class HeatmapModule:
    """
    Tracks customer dwell time and renders a live heatmap overlay.

    Parameters
    ----------
    zones_path : str
        Path to config/zones.json.
    frame_width, frame_height : int
        Fixed output resolution (must match the frames passed to process()).
    fps : float
        Pipeline frame rate — used to convert frame counts to seconds.
    colormap_name : str
        OpenCV colormap name, e.g. "JET", "HOT", "INFERNO".
    opacity : float
        Heatmap blend weight [0.0, 1.0].
    decay : float
        Multiplicative decay applied to the grid each frame (0.0–1.0).
    export_interval_minutes : float
        How often to save a PNG snapshot to heatmap_dir.
    heatmap_dir : str
        Directory to write PNG snapshots.
    track_loss_threshold : int
        Frames without a detection before a track is considered lost.
    """

    _CMAP_MAP = {
        "JET":     cv2.COLORMAP_JET,
        "HOT":     cv2.COLORMAP_HOT,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "TURBO":   cv2.COLORMAP_TURBO,
        "PLASMA":  cv2.COLORMAP_PLASMA,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    }

    def __init__(
        self,
        zones_path: str,
        frame_width: int = 1280,
        frame_height: int = 720,
        fps: float = 10.0,
        colormap_name: str = "JET",
        opacity: float = 0.40,
        decay: float = 0.998,
        export_interval_minutes: float = 5.0,
        heatmap_dir: str = "data/outputs/heatmaps",
        track_loss_threshold: int = 15,
    ) -> None:
        self._zones_path   = Path(zones_path)
        self._lock         = threading.Lock()
        self._zones: list  = []
        self._load_zones()

        self._fw  = frame_width
        self._fh  = frame_height
        self._fps = fps
        self._decay   = decay
        self._opacity = opacity
        self._cmap    = self._CMAP_MAP.get(colormap_name.upper(), cv2.COLORMAP_JET)
        self._heatmap_dir = Path(heatmap_dir)
        self._heatmap_dir.mkdir(parents=True, exist_ok=True)
        self._track_loss_threshold = track_loss_threshold

        # One float32 accumulator per zone (key = zone name)
        self._grids: Dict[str, np.ndarray] = {}
        self._ensure_grids()

        # Per-track dwell state
        self._dwell: Dict[Tuple[int, str], _DwellState] = {}  # key = (track_id, zone)
        self._frame_no = 0

        # Background PNG export thread
        self._export_interval = export_interval_minutes * 60.0
        self._last_export_t   = time.time()
        self._stop_event      = threading.Event()
        self._export_thread   = threading.Thread(
            target=self._export_loop, daemon=True, name="heatmap-exporter"
        )
        self._export_thread.start()
        logger.info(
            "HeatmapModule ready — %dx%d, opacity=%.2f, decay=%.4f",
            frame_width, frame_height, opacity, decay,
        )

    # ------------------------------------------------------------------
    # Zone management
    # ------------------------------------------------------------------

    def _load_zones(self) -> None:
        try:
            data = json.loads(self._zones_path.read_text())
            with self._lock:
                self._zones = data.get("zones", [])
            logger.info("HeatmapModule: loaded %d zone(s)", len(self._zones))
        except Exception as exc:
            logger.error("HeatmapModule: failed to load zones: %s", exc)

    def reload_zones(self) -> None:
        """Thread-safe hot-reload — called by ZoneWatcher."""
        self._load_zones()
        self._ensure_grids()

    def _ensure_grids(self) -> None:
        """Create a zero grid for any zone that does not yet have one."""
        with self._lock:
            zones_snapshot = list(self._zones)
        for z in zones_snapshot:
            name = z.get("name", "zone_0")
            if name not in self._grids:
                self._grids[name] = np.zeros((self._fh, self._fw), dtype=np.float32)

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def process(
        self,
        frame: np.ndarray,
        track_ids_and_boxes: List[Tuple[int, int, int, int, int]],
    ) -> Tuple[np.ndarray, List]:
        """
        Update the heatmap grid and flush dwell records for lost tracks.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR frame (H x W x 3).
        track_ids_and_boxes : list of (track_id, x1, y1, x2, y2)
            Active tracks supplied by FootfallTracker (or main loop).

        Returns
        -------
        annotated : np.ndarray
            Frame with heatmap blended on top.
        dwell_records : list[DwellRecord]
            Completed dwell records ready for the EventLogger.
        """
        from src.models import DwellRecord

        self._frame_no += 1
        now_t  = time.time()
        now_dt = datetime.now(timezone.utc)

        with self._lock:
            zones_snapshot = list(self._zones)

        # Build zone name -> polygon array for containment testing
        zone_polys: Dict[str, Optional[np.ndarray]] = {}
        for z in zones_snapshot:
            name = z.get("name", "zone_0")
            pts  = z.get("polygon")
            if pts:
                zone_polys[name] = np.array(pts, dtype=np.int32)
            else:
                zone_polys[name] = None          # None = full frame

        if not zone_polys:
            zone_polys["default"] = None
            if "default" not in self._grids:
                self._grids["default"] = np.zeros((self._fh, self._fw), dtype=np.float32)

        # Decay all grids
        for grid in self._grids.values():
            grid *= self._decay

        seen_keys: set = set()
        dwell_records: List[DwellRecord] = []

        for (tid, x1, y1, x2, y2) in track_ids_and_boxes:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Find which zone(s) contain this centroid
            matched_zone = self._find_zone(cx, cy, zone_polys)

            key = (tid, matched_zone)
            seen_keys.add(key)

            # Initialise or update dwell state
            if key not in self._dwell:
                self._dwell[key] = _DwellState(matched_zone, now_t, self._frame_no)
            else:
                ds = self._dwell[key]
                elapsed = now_t - ds.last_seen_t
                if elapsed > 0:
                    ds.dwell_seconds  += elapsed
                ds.last_seen_t     = now_t
                ds.last_seen_frame = self._frame_no

            # Heat splat — Gaussian centred on centroid
            radius = max(10, (x2 - x1) // 3)
            grid   = self._grids.get(matched_zone)
            if grid is not None:
                self._add_splat(grid, cx, cy, radius)

        # Flush dwell records for tracks not seen this frame beyond threshold
        for key in list(self._dwell.keys()):
            if key not in seen_keys:
                ds = self._dwell[key]
                frames_absent = self._frame_no - ds.last_seen_frame
                if frames_absent >= self._track_loss_threshold:
                    if ds.dwell_seconds >= 1.0:
                        rec = DwellRecord(
                            zone=ds.zone,
                            track_id=key[0],
                            dwell_seconds=round(ds.dwell_seconds, 2),
                            entry_at=ds.entry_at,
                            exit_at=now_dt,
                        )
                        dwell_records.append(rec)
                        logger.debug(
                            "DwellRecord — track %d zone '%s' %.1fs",
                            key[0], ds.zone, ds.dwell_seconds,
                        )
                    del self._dwell[key]

        # Blend composite heatmap overlay
        annotated = frame.copy()
        composite = np.zeros((self._fh, self._fw), dtype=np.float32)
        for grid in self._grids.values():
            np.maximum(composite, grid, out=composite)

        h_norm = cv2.normalize(composite, None, 0, 255, cv2.NORM_MINMAX)
        h_u8   = h_norm.astype(np.uint8)
        h_col  = cv2.applyColorMap(h_u8, self._cmap)
        mask   = h_u8 > 5
        h_col[~mask] = 0
        cv2.addWeighted(annotated, 1.0, h_col, self._opacity, 0, annotated)

        # Trigger PNG export if interval elapsed (non-blocking — export loop handles it)
        self._last_export_t  # access to avoid lint warning

        return annotated, dwell_records

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_zone(
        cx: int, cy: int, zone_polys: Dict[str, Optional[np.ndarray]]
    ) -> str:
        """Return the first zone name whose polygon contains (cx, cy)."""
        for name, poly in zone_polys.items():
            if poly is None:
                return name
            if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                return name
        # Fallback to first zone if centroid is outside all polygons
        return next(iter(zone_polys))

    @staticmethod
    def _add_splat(
        grid: np.ndarray, cx: int, cy: int, radius: int
    ) -> None:
        """Add a normalised Gaussian splat centred at (cx, cy) to grid."""
        h, w = grid.shape
        x_lo = max(0, cx - radius); x_hi = min(w, cx + radius + 1)
        y_lo = max(0, cy - radius); y_hi = min(h, cy + radius + 1)
        if x_lo >= x_hi or y_lo >= y_hi:
            return
        yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
        sigma  = radius / 2.0
        dist2  = (xx - cx) ** 2 + (yy - cy) ** 2
        splat  = np.exp(-dist2 / (2 * sigma ** 2)).astype(np.float32)
        grid[y_lo:y_hi, x_lo:x_hi] += splat

    # ------------------------------------------------------------------
    # PNG export
    # ------------------------------------------------------------------

    def _export_loop(self) -> None:
        """Daemon thread: writes one PNG snapshot per zone on the interval."""
        while not self._stop_event.is_set():
            time.sleep(5)   # check every 5 s; fires at export interval
            if time.time() - self._last_export_t >= self._export_interval:
                self.save_snapshots()
                self._last_export_t = time.time()

    def save_snapshots(self) -> None:
        """Write one PNG per zone to heatmap_dir immediately."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        for zone_name, grid in list(self._grids.items()):
            h_norm = cv2.normalize(grid, None, 0, 255, cv2.NORM_MINMAX)
            h_u8   = h_norm.astype(np.uint8)
            h_col  = cv2.applyColorMap(h_u8, self._cmap)
            fname  = self._heatmap_dir / f"{zone_name}_{ts}.png"
            cv2.imwrite(str(fname), h_col)
            logger.info("Heatmap snapshot saved: %s", fname)

    def stop(self) -> None:
        """Signal the export thread to exit cleanly."""
        self._stop_event.set()