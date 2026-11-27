"""
src/database/logger.py
======================
Event logger with per-event-type cooldown suppression.

Each log_* method checks whether the same (alert_type, zone) or
(alert_type, track_id) combination was written within the configured cooldown
window.  If not, it writes to MySQL via DBConnector and updates the in-memory
timestamp cache.

Cooldown keys
-------------
  OOS alerts        : ("oos",         zone)
  Footfall events   : no cooldown — every crossing is logged
  Dwell records     : ("dwell",       track_id, zone)
  Assistance alerts : ("assistance",  track_id, reason)
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Tuple, Union

logger = logging.getLogger(__name__)


class EventLogger:
    """
    Writes analytics events to MySQL with duplicate-suppression cooldowns.

    Parameters
    ----------
    db : DBConnector
        Open database connection.  Pass None to run in log-only mode.
    oos_cooldown : float
        Seconds between OOS alerts for the same zone (0 = no suppression).
    dwell_cooldown : float
        Seconds between dwell records for the same (track_id, zone).
    assistance_cooldown : float
        Seconds between assistance alerts for the same (track_id, reason).
    """

    def __init__(
        self,
        db: Any,                      # DBConnector | None
        oos_cooldown:        float = 60.0,
        dwell_cooldown:      float = 30.0,
        assistance_cooldown: float = 120.0,
    ) -> None:
        self._db = db
        self._oos_cooldown        = oos_cooldown
        self._dwell_cooldown      = dwell_cooldown
        self._assistance_cooldown = assistance_cooldown

        # in-memory cooldown cache: key -> last_written_wall_clock_time
        self._last_written: Dict[Tuple, float] = {}

        # session counters for the summary log
        self.oos_count:        int = 0
        self.footfall_count:   int = 0
        self.dwell_count:      int = 0
        self.assistance_count: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_cooled_down(self, key: tuple, window: float) -> bool:
        """Return True when the cooldown window has elapsed for *key*."""
        if window <= 0:
            return True          # 0 = no suppression
        last = self._last_written.get(key, 0.0)
        return (time.time() - last) >= window

    def _mark(self, key: tuple) -> None:
        self._last_written[key] = time.time()

    # ------------------------------------------------------------------
    # OOS alerts
    # ------------------------------------------------------------------

    def log_oos(self, event: Any) -> bool:
        """
        Persist an OOSEvent.

        Returns True when the row was written, False when suppressed.
        """
        from src.models import OOSEvent
        key = ("oos", event.zone)
        if not self._is_cooled_down(key, self._oos_cooldown):
            logger.debug("OOS suppressed (cooldown) — zone '%s'", event.zone)
            return False

        nx, ny, nw, nh = event.bbox
        # Convert normalised coords to integer pixel values scaled to 1000
        # so they fit neatly in INT columns (avoids a schema change for FLOAT bbox).
        sql = (
            "INSERT INTO oos_alerts "
            "(zone, bbox_x, bbox_y, bbox_w, bbox_h, confidence, camera_id, created_at)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
        )
        params = (
            event.zone,
            round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6),
            round(event.confidence, 4),
            event.camera_id,
            event.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        )
        row_id = self._db.execute_insert(sql, params) if self._db else -1
        if row_id != -1 or self._db is None:
            self._mark(key)
            self.oos_count += 1
            logger.debug("OOS logged id=%s zone='%s' conf=%.3f", row_id, event.zone, event.confidence)
            return True
        return False

    # ------------------------------------------------------------------
    # Footfall logs
    # ------------------------------------------------------------------

    def log_footfall(self, event: Any) -> bool:
        """Persist a FootfallEvent (no cooldown — every crossing is logged)."""
        sql = (
            "INSERT INTO footfall_logs "
            "(zone, direction, track_id, camera_id, created_at)"
            " VALUES (%s, %s, %s, %s, %s)"
        )
        params = (
            event.zone,
            event.direction,
            event.track_id,
            event.camera_id,
            event.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        )
        row_id = self._db.execute_insert(sql, params) if self._db else -1
        self.footfall_count += 1
        logger.debug(
            "Footfall logged id=%s zone='%s' dir='%s' track=%d",
            row_id, event.zone, event.direction, event.track_id,
        )
        return True

    # ------------------------------------------------------------------
    # Dwell records
    # ------------------------------------------------------------------

    def log_dwell(self, record: Any) -> bool:
        """
        Persist a DwellRecord.

        Returns True when written, False when suppressed by cooldown.
        """
        key = ("dwell", record.track_id, record.zone)
        if not self._is_cooled_down(key, self._dwell_cooldown):
            logger.debug(
                "Dwell suppressed (cooldown) — track %d zone '%s'",
                record.track_id, record.zone,
            )
            return False

        sql = (
            "INSERT INTO dwell_records "
            "(zone, track_id, dwell_seconds, entry_at, exit_at, created_at)"
            " VALUES (%s, %s, %s, %s, %s, %s)"
        )
        now_str    = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        entry_str  = record.entry_at.strftime("%Y-%m-%d %H:%M:%S")
        exit_str   = record.exit_at.strftime("%Y-%m-%d %H:%M:%S")
        params = (
            record.zone,
            record.track_id,
            round(record.dwell_seconds, 2),
            entry_str,
            exit_str,
            now_str,
        )
        row_id = self._db.execute_insert(sql, params) if self._db else -1
        if row_id != -1 or self._db is None:
            self._mark(key)
            self.dwell_count += 1
            logger.debug(
                "Dwell logged id=%s track=%d zone='%s' %.1fs",
                row_id, record.track_id, record.zone, record.dwell_seconds,
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Assistance alerts
    # ------------------------------------------------------------------

    def log_assistance(self, alert: Any) -> bool:
        """
        Persist an AssistanceAlert.

        Returns True when written, False when suppressed by cooldown.
        """
        key = ("assistance", alert.track_id, alert.reason)
        if not self._is_cooled_down(key, self._assistance_cooldown):
            logger.debug(
                "Assistance suppressed (cooldown) — track %d reason '%s'",
                alert.track_id, alert.reason,
            )
            return False

        sql = (
            "INSERT INTO assistance_alerts "
            "(zone, track_id, reason, keypoint_confidence, camera_id, created_at)"
            " VALUES (%s, %s, %s, %s, %s, %s)"
        )
        params = (
            alert.zone,
            alert.track_id,
            alert.reason,
            round(alert.keypoint_confidence, 4),
            alert.camera_id,
            alert.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        )
        row_id = self._db.execute_insert(sql, params) if self._db else -1
        if row_id != -1 or self._db is None:
            self._mark(key)
            self.assistance_count += 1
            logger.debug(
                "Assistance logged id=%s track=%d reason='%s' zone='%s'",
                row_id, alert.track_id, alert.reason, alert.zone,
            )
            return True
        return False



    # ------------------------------------------------------------------
    # Billing logs
    # ------------------------------------------------------------------

    def log_billing(self, record: Any) -> bool:
        """
        Persist a completed BillingRecord.  No cooldown — every bill is logged.

        Returns True when written (or when db is None, for in-memory-only mode).
        """
        sql = (
            "INSERT INTO billing_logs "
            "(bill_id, items_json, total_amount, camera_id, created_at)"
            " VALUES (%s, %s, %s, %s, %s)"
        )
        params = (
            record.bill_id,
            record.items_json(),
            round(record.total_amount, 2),
            record.camera_id,
            record.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        )
        row_id = self._db.execute_insert(sql, params) if self._db else -1
        logger.debug(
            "Billing logged id=%s bill_id='%s' total=%.2f",
            row_id, record.bill_id, record.total_amount,
        )
        return True

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        return (
            f"EventLogger summary — "
            f"OOS: {self.oos_count}  "
            f"Footfall: {self.footfall_count}  "
            f"Dwell: {self.dwell_count}  "
            f"Assistance: {self.assistance_count}"
        )