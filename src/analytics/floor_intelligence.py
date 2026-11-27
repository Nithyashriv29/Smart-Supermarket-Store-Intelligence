"""Store Floor Intelligence & Operations analytics.

A thread-safe manager that powers four real-time retail-analytics features on
the NEXUS AI dashboard:

  1. Footfall & Peak-Hour Tracking
  2. Zone Engagement / Aisle Dwell Time
  3. Customer Assistance Alerts
  4. Real-Time Shelf Stock & Out-of-Stock (OOS) Monitoring

It supports two data sources so the dashboard stays fully live with or without
physical store cameras:

  * ``update_from_detections(tracks, frame_shape)`` - fed by real CV tracking
  * ``simulation_step()`` - a lightweight live-store tick driven by Auto-Demo
"""
from __future__ import annotations

import random
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Static configuration (matches the NEXUS AI product catalogue & store layout)
# ---------------------------------------------------------------------------
PRODUCTS: List[str] = [
    "Afia Drink",
    "Cadburry Chocolate",
    "Cocacola Soft Drink",
    "Kabras Sugar",
    "Monster Energy Drink",
    "RedBull",
    "Royco Mchuzi Mix",
    "Unga Wa Dola",
]

ZONES: List[str] = [
    "Beverages Aisle",
    "Snacks & Confectionery",
    "Energy & Soft Drinks",
    "Daily Staples & Groceries",
]

# 09:00 .. 21:00 hourly buckets
PEAK_HOURS: List[str] = [f"{h:02d}:00" for h in range(9, 22)]

ASSISTANCE_TRIGGERS = (
    "Hand Raised for Help",
    "Prolonged Lingering / Confusion",
    "Wheelchair Assistance Needed",
)

# Map each product to its home aisle (used by the simulation to distribute
# dwell / engagement across zones when items are billed).
_PRODUCT_ZONE: Dict[str, str] = {
    "Afia Drink": "Beverages Aisle",
    "Cadburry Chocolate": "Snacks & Confectionery",
    "Cocacola Soft Drink": "Energy & Soft Drinks",
    "Kabras Sugar": "Daily Staples & Groceries",
    "Monster Energy Drink": "Energy & Soft Drinks",
    "RedBull": "Energy & Soft Drinks",
    "Royco Mchuzi Mix": "Daily Staples & Groceries",
    "Unga Wa Dola": "Daily Staples & Groceries",
}


def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class StoreFloorAnalytics:
    """Thread-safe store-floor intelligence manager."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

        # 1) Footfall & peak-hour ------------------------------------------
        self.in_count = 0
        self.out_count = 0
        self.peak_hours: Dict[str, int] = {h: 0 for h in PEAK_HOURS}

        # 2) Zone engagement / dwell --------------------------------------
        self.zones: Dict[str, Dict[str, Any]] = {}
        for name in ZONES:
            self.zones[name] = {
                "name": name,
                "visitors": 0,
                "dwell_samples": [],     # rolling dwell durations (sec)
                "avg_dwell_sec": 0.0,
                "engagement_pct": 0.0,
                "status": "Normal",
            }

        # 3) Assistance alerts ---------------------------------------------
        self.assistance_alerts: List[Dict[str, Any]] = []
        self._alert_cooldown: Dict[str, float] = {}   # trigger -> next-allowed ts

        # 4) Shelf stock / OOS ---------------------------------------------
        self.shelf_stock: Dict[str, Dict[str, Any]] = {}
        for name in PRODUCTS:
            self.shelf_stock[name] = {
                "product_name": name,
                "current_stock": 40,
                "max_capacity": 40,
                "reorder_threshold": 8,
                "status": "In Stock",
            }

        # Simulation pacing timestamps
        self._sim_last_footfall = time.time()
        self._sim_last_dwell = time.time()
        self._sim_last_alert = time.time()

    # ------------------------------------------------------------------ #
    # Footfall & peak-hour
    # ------------------------------------------------------------------ #
    @property
    def live_occupancy(self) -> int:
        return max(0, self.in_count - self.out_count)

    @property
    def current_peak_hour(self) -> str:
        h = f"{datetime.now().hour:02d}:00"
        return h if h in self.peak_hours else PEAK_HOURS[0]

    @property
    def crowd_density_status(self) -> str:
        occ = self.live_occupancy
        if occ >= 18:
            return "Peak Crowd"
        if occ >= 8:
            return "Moderate"
        return "Low"

    def _bump_hour(self, n: int = 1) -> None:
        h = self.current_peak_hour
        if h not in self.peak_hours:
            self.peak_hours[h] = 0
        self.peak_hours[h] += n

    def _enter(self, n: int = 1) -> None:
        self.in_count += n
        self._bump_hour(n)

    def _exit(self, n: int = 1) -> None:
        self.out_count += n

    # ------------------------------------------------------------------ #
    # Zone engagement / dwell
    # ------------------------------------------------------------------ #
    def _add_dwell(self, zone: str, dwell_sec: float) -> None:
        z = self.zones.get(zone)
        if z is None:
            return
        z["visitors"] += 1
        z["dwell_samples"].append(float(dwell_sec))
        if len(z["dwell_samples"]) > 50:
            z["dwell_samples"] = z["dwell_samples"][-50:]
        z["avg_dwell_sec"] = round(
            sum(z["dwell_samples"]) / len(z["dwell_samples"]), 1
        )

    def _recompute_engagement(self) -> None:
        max_v = max((z["visitors"] for z in self.zones.values()), default=1) or 1
        for z in self.zones.values():
            z["engagement_pct"] = round(100.0 * z["visitors"] / max_v, 1)
            if z["engagement_pct"] >= 70:
                z["status"] = "Hot Zone"
            elif z["engagement_pct"] <= 25:
                z["status"] = "Cold / Ignored Aisle"
            else:
                z["status"] = "Normal"

    # ------------------------------------------------------------------ #
    # Assistance alerts
    # ------------------------------------------------------------------ #
    def add_alert(self, trigger: str, aisle: str,
                  meta: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Add an assistance alert (rate-limited per trigger). Called under the lock."""
        now = time.time()
        if now < self._alert_cooldown.get(trigger, 0.0):
            return None
        self._alert_cooldown[trigger] = now + 20.0
        alert = {
            "alert_id": f"ALERT-{uuid.uuid4().hex[:8].upper()}",
            "trigger": trigger,
            "aisle": aisle,
            "timestamp": _now_ts(),
            "created_epoch": now,
            "resolved": False,
        }
        self.assistance_alerts.insert(0, alert)
        if len(self.assistance_alerts) > 25:
            self.assistance_alerts = self.assistance_alerts[:25]
        return alert

    def acknowledge_alert(self, alert_id: str) -> bool:
        with self._lock:
            for a in self.assistance_alerts:
                if a["alert_id"] == alert_id:
                    a["resolved"] = True
                    a["resolved_at"] = _now_ts()
                    return True
            return False

    # ------------------------------------------------------------------ #
    # Shelf stock / OOS
    # ------------------------------------------------------------------ #
    def record_sale(self, product_name: str, qty: int = 1) -> None:
        """Deduct shelf stock for a billed item and credit its home aisle."""
        with self._lock:
            s = self.shelf_stock.get(product_name)
            if s is None:
                return
            s["current_stock"] = max(0, s["current_stock"] - qty)
            self._stock_status(s)
            zone = _PRODUCT_ZONE.get(product_name)
            if zone:
                self._add_dwell(zone, random.uniform(6.0, 30.0))
                self._recompute_engagement()

    def restock_item(self, product_name: str) -> bool:
        """Refill a product's shelf stock to max capacity."""
        with self._lock:
            s = self.shelf_stock.get(product_name)
            if s is None:
                return False
            s["current_stock"] = s["max_capacity"]
            self._stock_status(s)
            return True

    def _stock_status(self, s: Dict[str, Any]) -> None:
        if s["current_stock"] <= 0:
            s["status"] = "OUT OF STOCK"
        elif s["current_stock"] <= s["reorder_threshold"]:
            s["status"] = "Low Stock"
        else:
            s["status"] = "In Stock"

    # ------------------------------------------------------------------ #
    # Real CV integration
    # ------------------------------------------------------------------ #
    def update_from_detections(self, tracks: List[Dict[str, Any]],
                               frame_shape: Tuple[int, int]) -> None:
        """Merge real CV tracking output into the floor model.

        ``tracks`` is a list of dicts, e.g.::

            {"track_id": 1, "centroid": (x, y), "prev_cy": y_prev,
             "in_zone": "Beverages Aisle", "dwell_sec": 12.3,
             "hand_raised": False, "lingering": False, "wheelchair": False}

        ``frame_shape`` is ``(height, width)``.
        """
        with self._lock:
            h = frame_shape[0] if frame_shape else 720
            line_y = int(h * 0.65)        # virtual footfall counting line
            for t in tracks or []:
                cxy = t.get("centroid")
                if cxy:
                    cy = cxy[1]
                    prev = t.get("prev_cy")
                    if prev is not None:
                        if prev < line_y <= cy:
                            self._enter()
                        elif prev > line_y >= cy:
                            self._exit()
                zone = t.get("in_zone")
                if zone in self.zones and t.get("dwell_sec"):
                    self._add_dwell(zone, float(t["dwell_sec"]))
                aisle = zone or "Main Floor"
                if t.get("hand_raised"):
                    self.add_alert("Hand Raised for Help", aisle)
                if t.get("lingering"):
                    self.add_alert("Prolonged Lingering / Confusion", aisle)
                if t.get("wheelchair"):
                    self.add_alert("Wheelchair Assistance Needed", aisle)
            self._recompute_engagement()

    # ------------------------------------------------------------------ #
    # Live simulation (Auto-Demo)
    # ------------------------------------------------------------------ #
    def simulation_step(self) -> None:
        """Advance the live-store simulation by one tick.

        Called from the Auto-Demo loop so footfall, dwell, assistance alerts
        and (via :meth:`record_sale`) shelf stock all stay live without cameras.
        """
        with self._lock:
            now = time.time()

            # Footfall: a shopper event every ~4s (weighted toward entering so
            # occupancy builds toward a recognisable peak hour).
            if now - self._sim_last_footfall >= 4.0:
                self._sim_last_footfall = now
                if random.random() < 0.62:
                    self._enter()
                else:
                    self._exit()

            # Dwell: a visitor lands in an aisle every ~5s.
            if now - self._sim_last_dwell >= 5.0:
                self._sim_last_dwell = now
                self._add_dwell(random.choice(ZONES),
                                round(random.uniform(8.0, 45.0), 1))
                self._recompute_engagement()

            # Assistance alert: occasional, every ~11s.
            if now - self._sim_last_alert >= 11.0:
                self._sim_last_alert = now
                self.add_alert(random.choice(ASSISTANCE_TRIGGERS),
                               random.choice(ZONES))

    # ------------------------------------------------------------------ #
    # Snapshot for the API
    # ------------------------------------------------------------------ #
    def overview(self) -> Dict[str, Any]:
        """Return a JSON-serialisable snapshot of all four features."""
        with self._lock:
            now = time.time()
            alerts = []
            for a in self.assistance_alerts:
                alerts.append({
                    "alert_id": a["alert_id"],
                    "trigger": a["trigger"],
                    "aisle": a["aisle"],
                    "timestamp": a["timestamp"],
                    "elapsed_sec": round(max(0.0, now - a.get("created_epoch", now)), 1),
                    "resolved": a["resolved"],
                    "resolved_at": a.get("resolved_at"),
                })
            return {
                "footfall": {
                    "in_count": self.in_count,
                    "out_count": self.out_count,
                    "live_occupancy": self.live_occupancy,
                    "current_peak_hour": self.current_peak_hour,
                    "crowd_density_status": self.crowd_density_status,
                    "peak_hours": dict(self.peak_hours),
                },
                "zones": [
                    {
                        "name": z["name"],
                        "visitors": z["visitors"],
                        "avg_dwell_sec": z["avg_dwell_sec"],
                        "engagement_pct": z["engagement_pct"],
                        "status": z["status"],
                    }
                    for z in self.zones.values()
                ],
                "assistance_alerts": alerts,
                "shelf_stock": [dict(s) for s in self.shelf_stock.values()],
            }
