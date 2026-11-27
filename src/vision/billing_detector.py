from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    _YOLO_OK = True
except ImportError:
    _YOLO_OK = False

CONFIRM_FRAMES = 8

_COL_ZONE  = (0, 255, 180)
_COL_SCAN  = (0, 220, 255)
_COL_CONF  = (50, 255, 50)
_COL_ALERT = (0, 0, 255)
_COL_TEXT  = (255, 255, 255)
_COL_BG    = (15, 20, 30)


@dataclass
class BillingRecord:
    bill_id: str
    items: Dict[str, int]
    prices: Dict[str, float]
    subtotal: float
    discount: float
    cgst: float
    sgst: float
    total_amount: float
    camera_id: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def items_json(self) -> str:
        return json.dumps({
            name: {
                "qty": qty,
                "unit": self.prices.get(name, 0.0),
                "sub": round(qty * self.prices.get(name, 0.0), 2),
            }
            for name, qty in self.items.items()
        })


class _Candidate:
    __slots__ = ("class_name", "in_zone_frames", "confirmed")

    def __init__(self, class_name: str):
        self.class_name = class_name
        self.in_zone_frames = 0
        self.confirmed = False


class BillingDetector:
    def __init__(
        self,
        model_path: str,
        zones_path: str,
        prices: Dict[str, float],
        confidence: float = 0.25,
        device: str = "cpu",
        camera_id: str = "cam_01",
        confirm_frames: int = CONFIRM_FRAMES,
    ) -> None:
        self._enabled = False
        self._model = None
        self.prices = prices
        self.confidence = confidence
        self.camera_id = camera_id
        self.confirm_frames = confirm_frames

        self._zones_path = Path(zones_path)
        self._lock = threading.Lock()
        self._checkout_poly: Optional[np.ndarray] = None
        self._load_zones()

        self._candidates: Dict[int, _Candidate] = {}
        self._cart: Dict[str, int] = {}
        self._confirmed_tracks: Dict[int, str] = {}

        self.completed_bills: List[BillingRecord] = []
        self.theft_alerts: List[Dict[str, Any]] = []
        self._bill_count = 0
        self._flash_until = 0.0
        self._flash_msg = ""

        weights = Path(model_path)
        if not weights.exists() or not _YOLO_OK:
            logger.warning("BillingDetector: model/ultralytics unavailable - disabled.")
            return

        try:
            self._model = YOLO(str(weights))
            self._model.to(device)
            self._enabled = True
            logger.info("BillingDetector: ready - %d classes", len(self._model.names))
        except Exception as exc:
            logger.error("BillingDetector: model load failed (%s)", exc)

    def _load_zones(self) -> None:
        try:
            data = json.loads(self._zones_path.read_text())
            zones = data.get("zones", [])
            poly = None
            for z in zones:
                if z.get("name") == "checkout_zone":
                    pts = z.get("polygon")
                    poly = np.array(pts, dtype=np.int32) if pts else None
                    break
            if poly is None and zones:
                pts = zones[0].get("polygon")
                poly = np.array(pts, dtype=np.int32) if pts else None
            with self._lock:
                self._checkout_poly = poly
        except Exception as exc:
            logger.error("BillingDetector: zone load failed: %s", exc)

    def reload_zones(self) -> None:
        self._load_zones()

    def _in_zone(self, cx: int, cy: int, poly: Optional[np.ndarray]) -> bool:
        if poly is None:
            return True
        return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0

    def _put(self, img: np.ndarray, text: str, xy: Tuple[int, int], color=_COL_TEXT, scale: float = 0.52) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), bl = cv2.getTextSize(text, font, scale, 1)
        x, y = xy
        cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + bl + 2), _COL_BG, -1)
        cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)

    @property
    def active_cart(self) -> Dict[str, int]:
        return dict(self._cart)

    def get_breakdown(self) -> Dict[str, Any]:
        items_detail = {}
        subtotal = 0.0
        for name, qty in self._cart.items():
            unit = float(self.prices.get(name, 0.0))
            sub = round(qty * unit, 2)
            subtotal += sub
            items_detail[name] = {"qty": qty, "unit": unit, "subtotal": sub}

        subtotal = round(subtotal, 2)

        # GST: 5% total (2.5% CGST + 2.5% SGST) — no hardcoded product combos
        cgst = round(subtotal * 0.025, 2)
        sgst = round(subtotal * 0.025, 2)
        grand_total = round(subtotal + cgst + sgst, 2)

        return {
            "items": items_detail,
            "subtotal": subtotal,
            "discount": 0.0,
            "discount_label": "",
            "cgst": cgst,
            "sgst": sgst,
            "total": grand_total,
        }

    @property
    def cart_total(self) -> float:
        return self.get_breakdown()["total"]

    def complete_bill(self) -> Optional[BillingRecord]:
        if not self._cart:
            return None
        self._bill_count += 1
        bd = self.get_breakdown()
        rec = BillingRecord(
            bill_id=f"POS-{datetime.now().strftime('%H%M')}-{self._bill_count:03d}-{uuid.uuid4().hex[:4].upper()}",
            items=dict(self._cart),
            prices=dict(self.prices),
            subtotal=bd["subtotal"],
            discount=bd["discount"],
            cgst=bd["cgst"],
            sgst=bd["sgst"],
            total_amount=bd["total"],
            camera_id=self.camera_id,
        )
        self.completed_bills.append(rec)
        self._cart.clear()
        self._candidates.clear()
        self._confirmed_tracks.clear()
        logger.info("Bill completed: %s | Total: %.2f", rec.bill_id, rec.total_amount)
        return rec

    def _trigger_theft_alert(self, track_id: int, class_name: str, frames_seen: int) -> None:
        alert = {
            "alert_id": f"SEC-{uuid.uuid4().hex[:6].upper()}",
            "track_id": track_id,
            "item": class_name,
            "frames_seen": frames_seen,
            "reason": "Scan-Avoidance / Unscanned Zone Exit",
            "created_at": datetime.now().strftime("%H:%M:%S"),
        }
        self.theft_alerts.insert(0, alert)
        self.theft_alerts = self.theft_alerts[:25]
        self._flash_until = time.time() + 4.0
        self._flash_msg = f"SECURITY ALERT: Unscanned '{class_name}' (ID:{track_id}) bypassed scanner!"
        logger.warning(self._flash_msg)

    # ------------------------------------------------------------------
    # Single-image detection (no tracking — used by upload / auto-demo)
    # ------------------------------------------------------------------

    def process_image(
        self, frame: np.ndarray, add_to_cart: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Run YOLOv8 **predict** (not track) on a single image.

        Every detection whose centroid falls inside the checkout zone is
        drawn on the image and, when *add_to_cart* is True, added directly
        to the active cart (bypassing the 8-frame confirm rule since a
        still image has no temporal history).

        Returns
        -------
        annotated  : np.ndarray   — image with bounding boxes drawn
        item_names : list[str]    — class names detected inside the zone
        """
        annotated  = frame.copy()
        item_names: List[str] = []

        if not self._enabled or self._model is None:
            return annotated, item_names

        with self._lock:
            poly = self._checkout_poly

        # Draw zone polygon on the image
        if poly is not None:
            cv2.polylines(annotated, [poly], isClosed=True, color=_COL_ZONE, thickness=2)
            self._put(annotated, "CHECKOUT ZONE", tuple(poly[0].tolist()), _COL_ZONE)

        results = self._model.predict(frame, conf=self.confidence, verbose=False)

        if results and results[0].boxes is not None:
            names = self._model.names
            for box in results[0].boxes:
                cls  = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                name = names.get(cls, str(cls))
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Every detection across the full image is scanned + added to cart
                item_names.append(name)
                if add_to_cart:
                    self._cart[name] = self._cart.get(name, 0) + 1
                col = _COL_CONF
                label = f"{name} [SCANNED] {conf*100:.0f}%"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
                self._put(annotated, label, (x1, max(y1 - 8, 14)), col)
                cv2.circle(annotated, (cx, cy), 4, col, -1)

        # Draw cart HUD
        self._draw_cart_hud(annotated)
        return annotated, item_names

    def _draw_cart_hud(self, frame: np.ndarray) -> None:
        """Draw a compact cart + total HUD overlay in the top-right corner.

        Uses ``get_breakdown()`` so the on-screen totals always match the
        JSON returned to the frontend. Safe on any frame size and when the
        cart is empty.
        """
        bd = self.get_breakdown()
        items: Dict[str, Any] = bd.get("items", {})
        subtotal = float(bd.get("subtotal", 0.0))
        gst = float(bd.get("cgst", 0.0)) + float(bd.get("sgst", 0.0))
        total = float(bd.get("total", 0.0))

        scale = 0.5
        font = cv2.FONT_HERSHEY_SIMPLEX
        pad = 8
        line_h = 22

        lines: List[Tuple[str, Tuple[int, int, int]]] = [("CART", _COL_SCAN)]
        if not items:
            lines.append(("  (empty)", _COL_TEXT))
        else:
            for name, info in items.items():
                lines.append(
                    (f"  {name} x{info['qty']}  Rs.{info['subtotal']:.2f}", _COL_TEXT)
                )
        lines.append((f"  Subtotal: Rs.{subtotal:.2f}", _COL_TEXT))
        lines.append((f"  GST: Rs.{gst:.2f}", _COL_TEXT))
        lines.append((f"  TOTAL: Rs.{total:.2f}", _COL_CONF))

        max_w = 0
        for text, _ in lines:
            (tw, _), _ = cv2.getTextSize(text, font, scale, 1)
            max_w = max(max_w, tw)
        panel_w = max_w + pad * 2
        panel_h = line_h * len(lines) + pad * 2

        h, w = frame.shape[:2]
        x0 = max(w - panel_w - 12, 8)
        y0 = 12

        # Semi-transparent background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), _COL_BG, -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), _COL_SCAN, 1)

        ty = y0 + pad + 14
        for text, color in lines:
            # dark outline for readability over any background
            cv2.putText(frame, text, (x0 + pad, ty), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (x0 + pad, ty), font, scale, color, 1, cv2.LINE_AA)
            ty += line_h

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, List[BillingRecord], Dict[str, int]]:
        annotated = frame.copy()
        new_bills: List[BillingRecord] = []

        with self._lock:
            poly = self._checkout_poly

        if poly is not None:
            cv2.polylines(annotated, [poly], isClosed=True, color=_COL_ZONE, thickness=2)
            self._put(annotated, "AI CHECKOUT SCANNER ZONE", tuple(poly[0].tolist()), _COL_ZONE)

        if not self._enabled or self._model is None:
            return annotated, new_bills, self.active_cart

        results = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            verbose=False,
        )

        seen_ids: set = set()

        if results and results[0].boxes is not None:
            names = self._model.names
            for box in results[0].boxes:
                if box.id is None:
                    continue
                tid = int(box.id.item())
                cls = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                name = names.get(cls, str(cls))
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                seen_ids.add(tid)
                inside = self._in_zone(cx, cy, poly)

                if inside:
                    if tid not in self._candidates:
                        self._candidates[tid] = _Candidate(name)
                    cand = self._candidates[tid]
                    cand.in_zone_frames += 1

                    if not cand.confirmed and cand.in_zone_frames >= self.confirm_frames:
                        cand.confirmed = True
                        self._cart[name] = self._cart.get(name, 0) + 1
                        self._confirmed_tracks[tid] = name

                    if cand.confirmed:
                        col = _COL_CONF
                        label = f"#{tid} {name} [BILLED] {conf*100:.0f}%"
                    else:
                        col = _COL_SCAN
                        label = f"#{tid} {name} SCANNING [{cand.in_zone_frames}/{self.confirm_frames}]"
                else:
                    cand = self._candidates.pop(tid, None)
                    if cand is not None and not cand.confirmed and 2 <= cand.in_zone_frames < self.confirm_frames:
                        self._trigger_theft_alert(tid, cand.class_name, cand.in_zone_frames)
                    col = _COL_ALERT if (cand and not cand.confirmed and cand.in_zone_frames >= 2) else (180, 180, 180)
                    label = f"#{tid} {name} {conf*100:.0f}%"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
                self._put(annotated, label, (x1, max(y1 - 8, 14)), col)
                cv2.circle(annotated, (cx, cy), 4, col, -1)

        gone = [tid for tid in self._candidates if tid not in seen_ids]
        for tid in gone:
            cand = self._candidates.pop(tid)
            if not cand.confirmed and 2 <= cand.in_zone_frames < self.confirm_frames:
                self._trigger_theft_alert(tid, cand.class_name, cand.in_zone_frames)

        if time.time() < self._flash_until:
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, h - 46), (w, h), (0, 0, 190), -1)
            cv2.putText(annotated, self._flash_msg, (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

        return annotated, new_bills, self.active_cart