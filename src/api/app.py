from __future__ import annotations

import base64
import collections
import glob
import logging
import os
import pathlib
import threading
import time
import tempfile
from datetime import datetime
from typing import Any, Dict, Optional

from flask import Flask, Response, jsonify, request

import cv2
import numpy as np

from src.analytics.floor_intelligence import StoreFloorAnalytics

logger = logging.getLogger(__name__)
app = Flask(__name__)

# Allow large video uploads (up to 500 MB); always return JSON on 413 instead
# of Flask's default HTML error page.
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


@app.errorhandler(413)
def _payload_too_large(_e):
    return jsonify({"error": "File too large (max 500 MB)"}), 413


_MEM_MAXLEN = 50

_state: Dict[str, Any] = {
    "db": None,
    "entry_count": 0,
    "exit_count": 0,
    "oos_count": 0,
    "dwell_count": 0,
    "assistance_count": 0,
    "frame_count": 0,
    "start_time": None,
    "stop_flag": False,
    "active_banners": [],
    "mem_footfall": collections.deque(maxlen=_MEM_MAXLEN),
    "mem_dwell": collections.deque(maxlen=_MEM_MAXLEN),
    "mem_alerts": collections.deque(maxlen=_MEM_MAXLEN),
    "mem_oos": collections.deque(maxlen=_MEM_MAXLEN),
    "mem_billing": collections.deque(maxlen=_MEM_MAXLEN),
    "billing_detector": None,
    "event_logger": None,
    "latest_jpeg": None,
    "demo_thread": None,
    "demo_stop": threading.Event(),
    "demo_running": False,
}


def init_app(db: Any, session_state: Dict[str, Any]) -> None:
    _state["_live"] = session_state
    session_state.setdefault("floor_analytics", StoreFloorAnalytics())
    _state["db"] = db
    _state["start_time"] = datetime.utcnow()


def _live() -> Dict[str, Any]:
    return _state.get("_live") or _state


def _floor() -> Any:
    """Return the shared StoreFloorAnalytics instance, creating it lazily."""
    s = _live()
    fa = s.get("floor_analytics")
    if fa is None:
        fa = StoreFloorAnalytics()
        s["floor_analytics"] = fa
    return fa


def _db_select(sql: str, params: tuple = ()) -> list:
    db = _state.get("db")
    if db is None:
        return []
    try:
        return db.execute_select(sql, params)
    except Exception:
        return []


def _ts(row: dict) -> dict:
    v = row.get("created_at")
    if v is not None and hasattr(v, "isoformat"):
        row["created_at"] = v.isoformat()
    return row


# Placeholder JPEG (solid dark frame with text) shown when no frame has been
# processed yet — keeps the MJPEG stream alive instead of going black.
def _placeholder_jpeg() -> bytes:
    import numpy as np
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:] = (10, 14, 22)
    cv2.putText(img, "Waiting for feed...", (440, 360),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 110, 130), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes() if ok else b""


@app.get("/video_feed")
def video_feed():
    def generate():
        while not _live().get("stop_flag", False):
            jpg = _live().get("latest_jpeg") or _placeholder_jpeg()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            time.sleep(0.08)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/billing/latest_frame")
def api_billing_latest_frame():
    """Return the latest annotated frame as base64 JPEG (polled by dashboard JS)."""
    try:
        # Always access the live state dict directly (never a captured ref) so
        # the feed reflects the current demo/live frame. Prefer the demo's
        # annotated frame while the auto-demo runs.
        if _live().get("demo_running") and _live().get("demo_latest_jpeg"):
            jpg = _live()["demo_latest_jpeg"]
        else:
            jpg = _live().get("latest_jpeg")
        if not jpg:
            jpg = _placeholder_jpeg()
        b64 = base64.b64encode(jpg).decode()
        return jsonify({"image": f"data:image/jpeg;base64,{b64}"})
    except Exception:
        logger.exception("latest_frame error, returning placeholder")
        jpg = _placeholder_jpeg()
        b64 = base64.b64encode(jpg).decode()
        return jsonify({"image": f"data:image/jpeg;base64,{b64}"})


@app.get("/api/summary")
def api_summary():
    s = _live()
    start = _state.get("start_time")
    uptime = str(datetime.utcnow() - start).split(".")[0] if start else "00:00:00"
    entries = s.get("entry_count", 0)
    exits = s.get("exit_count", 0)
    return jsonify({
        "entries": entries,
        "exits": exits,
        "in_store": max(0, entries - exits),
        "oos_alerts": s.get("oos_count", 0),
        "dwell_records": s.get("dwell_count", 0),
        "assist_alerts": s.get("assistance_count", 0),
        "frames_processed": s.get("frame_count", 0),
        "uptime": uptime,
    })


@app.post("/api/stop")
def api_stop():
    s = _live()
    # Stop demo loop
    s.setdefault("demo_stop", threading.Event())
    s["demo_stop"].set()
    s["demo_running"] = False
    s["demo_thread"] = None
    # Stop any in-progress video upload playback thread
    upload_stop = s.get("upload_stop")
    if upload_stop is not None:
        upload_stop.set()
    s["upload_stop"] = None
    # Clear frame caches so /api/billing/latest_frame returns nothing
    s["latest_jpeg"] = None
    s["demo_latest_jpeg"] = None
    # Signal main.py pipeline (keeps Flask alive)
    s["stop_flag"] = True
    _state["stop_flag"] = True
    return jsonify({"status": "stopping"}), 200


@app.get("/api/billing/cart")
def api_billing_cart():
    bd = _live().get("billing_detector")
    if bd is None:
        return jsonify({"enabled": False, "cart": {}, "subtotal": 0, "discount": 0, "cgst": 0, "sgst": 0, "total": 0, "theft_alerts": [], "revenue_by_item": {}})

    breakdown = bd.get_breakdown()
    # Aggregate revenue across completed bills + active cart
    rev: Dict[str, float] = {k: 0.0 for k in bd.prices.keys()}
    for b in bd.completed_bills:
        for name, qty in b.items.items():
            rev[name] = round(rev.get(name, 0.0) + qty * b.prices.get(name, 0.0), 2)
    for name, info in breakdown["items"].items():
        rev[name] = round(rev.get(name, 0.0) + info["subtotal"], 2)

    return jsonify({
        "enabled": bd._enabled,
        "cart": breakdown["items"],
        "subtotal": breakdown["subtotal"],
        "discount": breakdown["discount"],
        "discount_label": breakdown["discount_label"],
        "cgst": breakdown["cgst"],
        "sgst": breakdown["sgst"],
        "total": breakdown["total"],
        "theft_alerts": bd.theft_alerts[:8],
        "revenue_by_item": rev,
        "frames_processed": _live().get("frame_count", 0),
    })


@app.post("/api/billing/complete")
def api_billing_complete():
    bd = _live().get("billing_detector")
    if bd is None:
        return jsonify({"error": "billing detector not initialised"}), 503

    record = bd.complete_bill()
    if record is None:
        return jsonify({"status": "empty_cart"}), 200

    el = _live().get("event_logger")
    if el is not None:
        try:
            el.log_billing(record)
        except Exception:
            pass

    entry = {
        "bill_id": record.bill_id,
        "items": record.items,
        "subtotal": record.subtotal,
        "discount": record.discount,
        "cgst": record.cgst,
        "sgst": record.sgst,
        "total_amount": record.total_amount,
        "camera_id": record.camera_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _live().get("mem_billing", collections.deque()).appendleft(entry)

    # Deplete shelf stock live with every billed item
    try:
        _fa = _floor()
        for _name, _qty in (entry.get("items") or {}).items():
            _fa.record_sale(_name, int(_qty))
    except Exception:
        logger.exception("floor record_sale failed on manual complete")

    return jsonify({"status": "completed", **entry})


@app.get("/api/billing/history")
def api_billing_history():
    rows = _db_select("SELECT bill_id, items_json, total_amount, camera_id, created_at FROM billing_logs ORDER BY created_at DESC LIMIT 15")
    if not rows:
        rows = list(_live().get("mem_billing", []))[:15]
    return jsonify([_ts(dict(r)) for r in rows])


# ---------------------------------------------------------------------------
# Upload + Auto-Demo endpoints
# ---------------------------------------------------------------------------

@app.post("/api/billing/upload")
def api_billing_upload():
    """Accept an image or video file, run YOLO detection, add items to cart,
    and return the annotated JPEG + scan date. Any backend error returns
    clean JSON instead of an HTML error page.
    """
    try:
        return _do_billing_upload()
    except Exception as exc:
        logger.exception("Upload failed")
        return jsonify({"error": str(exc)}), 500


def _do_billing_upload():
    """Accept an image or video file, run YOLO detection, add items to cart,
    and return the annotated JPEG + scan date.

    Pauses Auto-Demo (if running) so the uploaded media shows immediately in
    #cv-feed instead of being overwritten by the demo loop.
    """
    if "file" not in request.files:
        return jsonify({"error": "no file uploaded"}), 400
    f = request.files["file"]
    raw = f.read()
    if not raw:
        return jsonify({"error": "empty file"}), 400

    bd = _live().get("billing_detector")
    if bd is None or not bd._enabled:
        return jsonify({"error": "billing detector not enabled"}), 503

    # Pause Auto-Demo so the uploaded media is shown immediately and is not
    # overwritten by the demo loop's frames.
    if _live().get("demo_running"):
        try:
            _live()["demo_stop"].set()
            _live()["demo_running"] = False
        except Exception:
            logger.exception("upload: failed to pause auto-demo")
    _live()["demo_latest_jpeg"] = None

    fname = (f.filename or "").lower()
    img_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif")
    vid_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")

    def _stamp(frame, ts: str):
        # clean scan date stamp with a dark outline for readability
        cv2.putText(frame, "Scanned: " + ts, (14, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, "Scanned: " + ts, (14, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (16, 185, 129), 2, cv2.LINE_AA)
        return frame

    # ---- Image ----
    if fname.endswith(img_exts) or "." not in fname:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "not a valid image"}), 400
        scan_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        annotated, items = bd.process_image(img, add_to_cart=True)
        _stamp(annotated, scan_ts)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            _live()["latest_jpeg"] = buf.tobytes()
        # keep floor analytics live without cameras
        try:
            _floor().simulation_step()
        except Exception:
            logger.exception("floor simulation_step failed on image upload")
        b64 = base64.b64encode(buf).decode() if ok else ""
        return jsonify({
            "status": "ok",
            "items": items,
            "scan_date": scan_ts,
            "image": f"data:image/jpeg;base64,{b64}" if b64 else "",
            "cart": getattr(bd, "active_cart", dict(getattr(bd, "_cart", {}))),
        })

    # ---- Video ----
    if fname.endswith(vid_exts):
        suffix = os.path.splitext(fname)[1] or ".mp4"
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
        except Exception as exc:
            logger.exception("upload: failed to save video temp file")
            return jsonify({"error": f"could not save video: {exc}"}), 500

        scan_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Stop any previously-running upload video thread before starting a new one.
        prev_stop = _live().get("upload_stop")
        if prev_stop is not None:
            prev_stop.set()

        # Decode Frame 0 synchronously so #cv-feed shows it immediately and
        # never falls back to the "Waiting for feed..." placeholder.
        cap0 = cv2.VideoCapture(tmp_path)
        ok0, first_frame = cap0.read()
        if not ok0 or first_frame is None:
            cap0.release()
            try:
                os.remove(tmp_path)
            except Exception:
                pass
            return jsonify({"error": "Could not decode video file — try MP4 (H.264)"}), 400
        first_annotated, first_items = bd.process_image(first_frame, add_to_cart=True)
        _stamp(first_annotated, scan_ts)
        ok_f, buf_f = cv2.imencode(".jpg", first_annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok_f:
            _live()["latest_jpeg"] = buf_f.tobytes()
        first_b64 = base64.b64encode(buf_f).decode() if ok_f else ""

        # Fresh stop event for this playback (cleared); the thread stops if it is
        # set, or if Auto-Demo is (re)started.
        new_stop = threading.Event()
        _live()["upload_stop"] = new_stop

        def _vid_thread(cap, stamp_ts, stop_event):
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                step = max(1, int(fps * 0.45))   # sample ~0.45s of video per step
                processed = 0
                while processed < 120:
                    if stop_event.is_set() or _live().get("demo_running"):
                        break
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    # keep adding detected items to the cart (live POS billing)
                    annotated, items = bd.process_image(frame, add_to_cart=True)
                    _stamp(annotated, stamp_ts)
                    ok2, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok2:
                        _live()["latest_jpeg"] = buf.tobytes()
                    try:
                        _floor().simulation_step()
                    except Exception:
                        logger.exception("floor simulation_step failed in video scan")
                    processed += 1
                    # skip (step-1) frames to sample across the clip
                    for _ in range(step - 1):
                        if not cap.read()[0]:
                            break
                    stop_event.wait(0.45)   # ~0.45s pacing for smooth playback
            except Exception:
                logger.exception("video scan thread failed")
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        threading.Thread(target=_vid_thread, args=(cap0, scan_ts, new_stop),
                         daemon=True, name="upload-video-playback").start()
        return jsonify({
            "status": "ok",
            "items": first_items,
            "scan_date": scan_ts,
            "image": f"data:image/jpeg;base64,{first_b64}" if first_b64 else "",
            "video": True,
            "cart": getattr(bd, "active_cart", dict(getattr(bd, "_cart", {}))),
        })

    return jsonify({"error": "unsupported file type"}), 400


@app.post("/api/billing/demo/start")
def api_billing_demo_start():
    """Start auto-demo: cycle through test images every N seconds."""
    s = _live()
    s.setdefault("demo_stop", threading.Event())
    s.setdefault("demo_running", False)
    s.setdefault("demo_thread", None)
    if s.get("demo_running"):
        return jsonify({"status": "already_running"}), 200

    bd = s.get("billing_detector")
    if bd is None or not bd._enabled:
        return jsonify({"error": "billing detector not enabled"}), 503

    # Find demo images — gather from train / valid / test splits and group by
    # YOLO class id (0–7) using model prediction, keep up to 3 images
    # per class, then interleave round-robin so all 8 products rotate.
    root = pathlib.Path(__file__).resolve().parents[2]
    ds_root = root / "data" / "billing_dataset"
    per_class = {c: [] for c in range(8)}
    for split in ("train", "valid", "test"):
        img_dir = ds_root / split / "images"
        for img_path in sorted(
            glob.glob(str(img_dir / "*.jpg")) + glob.glob(str(img_dir / "*.png"))
        ):
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            try:
                results = bd._model.predict(frame, conf=0.35, verbose=False)
            except Exception as exc:
                logger.warning("Demo image predict failed (%s): %s", img_path, exc)
                continue
            if results and results[0].boxes is not None:
                seen = set()
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    if 0 <= cls_id < 8 and cls_id not in seen:
                        seen.add(cls_id)
                        if len(per_class[cls_id]) < 3 and img_path not in per_class[cls_id]:
                            per_class[cls_id].append(img_path)

    # Keep up to 3 images per class, then interleave by class so all 8
    # products rotate: c0img0, c1img0, …, c7img0, c0img1, c1img1, …
    for c in range(8):
        per_class[c] = per_class[c][:3]
    images = []
    for r in range(3):
        for c in range(8):
            if r < len(per_class[c]):
                images.append(per_class[c][r])

    if not images:
        return jsonify({"error": "no product images detected in billing_dataset"}), 404

    display_seconds = 2   # show each annotated image before auto-completing bill
    pause_seconds   = 1   # pause between bills

    def _demo_loop():
        idx = 0
        while not _live()["demo_stop"].is_set():
            try:
                # Advance the live store simulation so the floor intelligence
                # features stay active during Auto-Demo without cameras.
                try:
                    _floor().simulation_step()
                except Exception:
                    logger.exception("floor simulation_step failed")
                img_path = images[idx % len(images)]
                img = cv2.imread(img_path)
                if img is not None:
                    # Run detection. If process_image raises partway (after
                    # adding items to the cart), fall back to the raw frame so
                    # #cv-feed never goes dark, and bill whatever landed in cart.
                    annotated = img
                    items = []
                    try:
                        annotated, items = bd.process_image(img, add_to_cart=True)
                    except Exception:
                        logger.exception("process_image failed (image %d) - using raw frame", idx)
                    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        # Store the frame BEFORE any bill-completion call, and
                        # access the live state dict directly so #cv-feed stays
                        # current.
                        _jpg = buf.tobytes()
                        _live()["latest_jpeg"] = _jpg
                        _live()["demo_latest_jpeg"] = _jpg
                    logger.info(
                        "Demo %d/%d: %s -> %s",
                        idx % len(images) + 1, len(images),
                        os.path.basename(img_path), items,
                    )

                    # If the cart has items, show the frame for display_seconds
                    # then auto-complete the bill using the exact manual
                    # 'COMPLETE BILL' endpoint logic. getattr keeps field access
                    # safe so an AttributeError can never break the loop.
                    if bd._cart:
                        _live()["demo_stop"].wait(display_seconds)
                        if _live()["demo_stop"].is_set():
                            break
                        record = bd.complete_bill()
                        if record is not None:
                            el = _live().get("event_logger")
                            if el is not None:
                                try:
                                    el.log_billing(record)
                                except Exception:
                                    pass
                            entry = {
                                "bill_id": getattr(record, "bill_id", ""),
                                "items": getattr(record, "items", {}),
                                "subtotal": getattr(record, "subtotal", 0.0),
                                "discount": getattr(record, "discount", 0.0),
                                "cgst": getattr(record, "cgst", 0.0),
                                "sgst": getattr(record, "sgst", 0.0),
                                "total_amount": getattr(record, "total_amount", 0.0),
                                "camera_id": getattr(record, "camera_id", ""),
                                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            }
                            _live().setdefault("mem_billing", collections.deque(maxlen=50)).appendleft(entry)
                            logger.info(
                                "Auto-bill %s completed: total=%.2f items=%s",
                                getattr(record, "bill_id", "?"),
                                getattr(record, "total_amount", 0.0),
                                getattr(record, "items", {}),
                            )
                            # Deplete shelf stock live with every billed item
                            try:
                                _fa = _floor()
                                for _name, _qty in (getattr(record, "items", {}) or {}).items():
                                    _fa.record_sale(_name, int(_qty))
                            except Exception:
                                logger.exception("floor record_sale failed in demo")
                # Pause between images
                _live()["demo_stop"].wait(pause_seconds)
            except Exception as exc:
                logger.exception("Demo loop error (image %d): %s — continuing", idx, exc)
                _live()["demo_stop"].wait(2)
            finally:
                # Always reset the active cart after each scanned image so
                # items never accumulate across images, even if completion
                # raised before reaching a clear.
                try:
                    bd._cart.clear()
                except Exception:
                    logger.exception("Failed to clear billing cart")
            idx += 1

    # ── Process first image immediately so the feed updates before returning ──
    try:
        first_img = cv2.imread(images[0])
        if first_img is not None:
            annotated, items = bd.process_image(first_img, add_to_cart=False)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                _jpg = buf.tobytes()
                s["latest_jpeg"] = _jpg
                s["demo_latest_jpeg"] = _jpg
            logger.info("Demo first image processed: %s -> %s", os.path.basename(images[0]), items)
    except Exception as exc:
        logger.error("Demo first-image error: %s", exc)

    s["demo_stop"].clear()
    s["demo_running"] = True
    t = threading.Thread(target=_demo_loop, daemon=True, name="auto-demo")
    s["demo_thread"] = t
    t.start()
    logger.info("Auto-demo started — %d images, %ds display, %ds pause", len(images), display_seconds, pause_seconds)
    return jsonify({"status": "started", "image_count": len(images)})


@app.post("/api/billing/demo/stop")
def api_billing_demo_stop():
    """Stop auto-demo."""
    s = _live()
    s.setdefault("demo_stop", threading.Event())
    s.setdefault("demo_running", False)
    s.setdefault("demo_thread", None)
    s["demo_stop"].set()
    s["demo_running"] = False
    if s.get("demo_thread"):
        s["demo_thread"].join(timeout=5)
        s["demo_thread"] = None
    logger.info("Auto-demo stopped.")
    return jsonify({"status": "stopped"})


@app.get("/api/billing/demo/status")
def api_billing_demo_status():
    s = _live()
    s.setdefault("demo_running", False)
    return jsonify({"running": s.get("demo_running", False)})


# ---------------------------------------------------------------------------
# Store Floor Intelligence & Operations
# ---------------------------------------------------------------------------
@app.get("/api/analytics/floor_overview")
def api_floor_overview():
    """Footfall, peak hours, aisle engagement, assistance alerts, shelf stock."""
    return jsonify(_floor().overview())


@app.post("/api/analytics/ack_alert/<alert_id>")
def api_ack_alert(alert_id: str):
    ok = _floor().acknowledge_alert(alert_id)
    return jsonify({"status": "resolved" if ok else "not_found", "alert_id": alert_id})


@app.post("/api/analytics/restock/<product_name>")
def api_restock(product_name: str):
    ok = _floor().restock_item(product_name)
    return jsonify({"status": "restocked" if ok else "not_found", "product_name": product_name})


@app.get("/")
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RetailIQ — AI-Powered Store Intelligence</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/qrcodejs/1.0.0/qrcode.min.js"></script>
<style>
/* ── Design tokens ───────────────────────────────────────────── */
:root {
  /* Slate UI palette */
  --canvas:   #f1f5f9;   /* page background          */
  --surface:  #ffffff;   /* card / panel background  */
  --sidebar:  #1e293b;   /* left nav background      */
  --sidebar-hover: #334155;
  --border:   #e2e8f0;   /* subtle card border       */
  --text:     #0f172a;   /* primary text             */
  --muted:    #64748b;   /* secondary / labels       */
  --accent:   #10b981;   /* emerald — primary action */
  --accent2:  #0ea5e9;   /* sky blue — secondary     */
  --danger:   #ef4444;
  --warn:     #f59e0b;
  --radius:   10px;

  /* Legacy alias kept so existing JS color refs still resolve */
  --bg:       var(--canvas);
  --panel:    var(--surface);
  --card:     #f8fafc;
  --cyan:     var(--accent2);
}

/* ── Reset ───────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  background: var(--canvas);
  color: var(--text);
  min-height: 100vh;
  line-height: 1.5;
}

/* ══════════════════════════════════════════════════════════════
   LANDING / AUTH PAGE
══════════════════════════════════════════════════════════════ */
#page-landing {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
  padding: 24px;
}
.landing-logo {
  display: flex; align-items: center; gap: 14px; margin-bottom: 10px;
}
.landing-logo .logo-mark {
  width: 48px; height: 48px; border-radius: 14px;
  background: linear-gradient(135deg, #10b981, #0ea5e9);
  display: flex; align-items: center; justify-content: center;
  font-size: 1.5rem; box-shadow: 0 8px 24px rgba(16,185,129,0.4);
}
.landing-logo h1 {
  font-size: 2rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.5px;
}
.landing-logo h1 span { color: #10b981; }
.landing-tagline {
  color: #94a3b8; font-size: 0.95rem; text-align: center; margin-bottom: 36px; max-width: 400px;
}
.auth-card {
  background: #ffffff; border-radius: 18px; padding: 36px 40px;
  width: 100%; max-width: 420px;
  box-shadow: 0 20px 60px rgba(0,0,0,0.4);
}
.auth-tabs {
  display: flex; background: #f1f5f9; border-radius: 8px; padding: 4px; margin-bottom: 28px;
}
.auth-tab {
  flex: 1; padding: 8px 0; text-align: center; font-size: 0.88rem; font-weight: 600;
  border-radius: 6px; cursor: pointer; transition: 0.2s; color: #64748b; border: none;
  background: transparent;
}
.auth-tab.active { background: #ffffff; color: #0f172a; box-shadow: 0 1px 4px rgba(0,0,0,0.12); }
.auth-panel { display: none; flex-direction: column; gap: 14px; }
.auth-panel.active { display: flex; }
.auth-panel label { font-size: 0.82rem; font-weight: 600; color: #334155; margin-bottom: 2px; display: block; }
.auth-panel input {
  width: 100%; padding: 10px 14px; border: 1.5px solid #e2e8f0; border-radius: 8px;
  font-size: 0.9rem; color: #0f172a; outline: none; transition: border-color 0.2s;
}
.auth-panel input:focus { border-color: #10b981; }
.btn-auth {
  width: 100%; padding: 12px; background: linear-gradient(135deg, #10b981, #059669);
  color: #fff; border: none; border-radius: 8px; font-size: 0.95rem; font-weight: 700;
  cursor: pointer; margin-top: 4px; transition: filter 0.2s;
  box-shadow: 0 4px 14px rgba(16,185,129,0.35);
}
.btn-auth:hover { filter: brightness(1.07); }
.auth-divider { text-align: center; color: #94a3b8; font-size: 0.78rem; margin: 2px 0; }
.auth-footer { margin-top: 20px; text-align: center; font-size: 0.78rem; color: #94a3b8; }

/* ══════════════════════════════════════════════════════════════
   DASHBOARD SHELL  (sidebar + main)
══════════════════════════════════════════════════════════════ */
#dashboard {
  display: none;          /* hidden until auth */
  min-height: 100vh;
}
#dashboard.visible { display: flex; }

/* ── Sidebar ─────────────────────────────────────────────────── */
.sidebar {
  width: 230px; flex-shrink: 0;
  background: var(--sidebar);
  display: flex; flex-direction: column;
  position: fixed; top: 0; left: 0; bottom: 0; z-index: 100;
  overflow-y: auto;
}
.sidebar-brand {
  padding: 20px 20px 14px;
  border-bottom: 1px solid rgba(255,255,255,0.08);
}
.sidebar-brand .brand-row {
  display: flex; align-items: center; gap: 10px; margin-bottom: 2px;
}
.sidebar-brand .s-logo {
  width: 32px; height: 32px; border-radius: 8px;
  background: linear-gradient(135deg, #10b981, #0ea5e9);
  display: flex; align-items: center; justify-content: center; font-size: 1rem;
}
.sidebar-brand h2 { font-size: 1rem; font-weight: 700; color: #f8fafc; letter-spacing: -0.2px; }
.sidebar-brand h2 span { color: #10b981; }
.sidebar-brand .s-sub { font-size: 0.68rem; color: #64748b; letter-spacing: 0.5px; }
.sidebar-user {
  padding: 14px 20px 10px;
  border-bottom: 1px solid rgba(255,255,255,0.08);
}
.user-pill {
  display: flex; align-items: center; gap: 10px;
}
.user-avatar {
  width: 34px; height: 34px; border-radius: 50%;
  background: linear-gradient(135deg, #0ea5e9, #10b981);
  display: flex; align-items: center; justify-content: center;
  font-size: 0.9rem; color: #fff; font-weight: 700; flex-shrink: 0;
}
.user-info .u-name { font-size: 0.82rem; font-weight: 600; color: #e2e8f0; }
.user-info .u-role { font-size: 0.68rem; color: #64748b; }
.sidebar-nav { padding: 14px 10px; flex: 1; }
.nav-section-label {
  font-size: 0.6rem; font-weight: 700; letter-spacing: 1px; color: #475569;
  text-transform: uppercase; padding: 10px 10px 6px;
}
.nav-link {
  display: flex; align-items: center; gap: 10px; padding: 9px 12px; border-radius: 8px;
  color: #94a3b8; font-size: 0.84rem; font-weight: 500; cursor: pointer;
  transition: background 0.15s, color 0.15s; text-decoration: none; border: none;
  background: transparent; width: 100%; text-align: left;
}
.nav-link:hover { background: var(--sidebar-hover); color: #e2e8f0; }
.nav-link.active { background: rgba(16,185,129,0.15); color: #10b981; font-weight: 600; }
.nav-link .nav-icon { width: 18px; text-align: center; font-size: 1rem; flex-shrink: 0; }
.sidebar-footer {
  padding: 14px 10px; border-top: 1px solid rgba(255,255,255,0.08);
}
.status-pill {
  display: flex; align-items: center; gap: 8px;
  background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.25);
  border-radius: 8px; padding: 8px 12px; font-size: 0.75rem; color: #6ee7b7;
}
.pulse-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #10b981; flex-shrink: 0;
  animation: pulse-anim 1.6s ease-in-out infinite;
}
@keyframes pulse-anim {
  0%,100% { opacity: 1; transform: scale(1); }
  50%      { opacity: 0.5; transform: scale(0.85); }
}

/* ── Main content area ───────────────────────────────────────── */
.main-area {
  margin-left: 230px;
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

/* ── Top bar ─────────────────────────────────────────────────── */
.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 12px 28px;
  display: flex; justify-content: space-between; align-items: center;
  position: sticky; top: 0; z-index: 90;
}
.topbar-left { display: flex; align-items: center; gap: 10px; }
.topbar-title { font-size: 1rem; font-weight: 700; color: var(--text); }
.topbar-breadcrumb { font-size: 0.78rem; color: var(--muted); }
.topbar-actions { display: flex; gap: 8px; align-items: center; }
#frame-stat {
  font-size: 0.75rem; color: var(--muted);
  background: var(--canvas); border: 1px solid var(--border);
  padding: 4px 10px; border-radius: 6px;
}
/* Buttons */
button { cursor: pointer; border: none; border-radius: 8px; font-weight: 600; padding: 8px 14px; font-size: 0.82rem; transition: 0.18s; }
.btn-outline {
  background: var(--surface); color: var(--text);
  border: 1.5px solid var(--border);
}
.btn-outline:hover { border-color: #94a3b8; }
.btn-outline.on { border-color: var(--accent); color: var(--accent); background: rgba(16,185,129,0.06); }
/* Keep legacy class names so existing JS (btn-sound) still works */
.btn-sound { background: var(--surface); color: var(--text); border: 1.5px solid var(--border); }
.btn-sound:hover { border-color: #94a3b8; }
.btn-sound.on { border-color: var(--accent); color: var(--accent); background: rgba(16,185,129,0.06); }
.btn-stop {
  background: rgba(239,68,68,0.08); color: #dc2626;
  border: 1.5px solid rgba(239,68,68,0.3);
}
.btn-stop:hover { background: #ef4444; color: #fff; }
.btn-primary {
  background: linear-gradient(135deg, #10b981, #059669);
  color: #fff; box-shadow: 0 2px 8px rgba(16,185,129,0.3);
}
.btn-primary:hover { filter: brightness(1.07); }

/* ── Page containers ────────────────────────────────────────── */
.page { display: none; padding: 24px 28px; }
.page.active { display: block; }

/* ── Cards / panels ─────────────────────────────────────────── */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px;
  box-shadow: 0 1px 4px rgba(15,23,42,0.06);
}
/* Keep legacy class "panel" working */
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px;
  box-shadow: 0 1px 4px rgba(15,23,42,0.06);
}
.card-title, .panel-title {
  font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.8px;
  color: var(--muted); font-weight: 700; margin-bottom: 14px;
  display: flex; justify-content: space-between; align-items: center;
}
.card-title span:last-child, .panel-title span:last-child { text-transform: none; letter-spacing: 0; }

/* Page heading */
.page-header { margin-bottom: 20px; }
.page-header h2 { font-size: 1.25rem; font-weight: 700; color: var(--text); }
.page-header p  { font-size: 0.84rem; color: var(--muted); margin-top: 2px; }

/* Two-column grid shorthand */
.col-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
.col-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }
@media (max-width: 1100px) { .col-2 { grid-template-columns: 1fr; } }
@media (max-width: 900px)  { .col-3 { grid-template-columns: 1fr 1fr; } }

/* ── KPI stat chips ─────────────────────────────────────────── */
.kpi-row { display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin-bottom: 20px; }
@media (max-width: 900px) { .kpi-row { grid-template-columns: repeat(2,1fr); } }
.kpi {
  background: var(--canvas); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 12px; text-align: center;
}
.kpi-label { display: block; font-size: 0.62rem; letter-spacing: 0.6px; color: var(--muted); text-transform: uppercase; }
.kpi-val   { display: block; font-size: 1.55rem; font-weight: 800; color: var(--accent); margin-top: 4px; }

/* ── Video / CV feed ─────────────────────────────────────────── */
.video-box {
  position: relative; background: #0f172a; border-radius: 10px; overflow: hidden;
  border: 1px solid var(--border); aspect-ratio: 16/9;
  display: flex; align-items: center; justify-content: center;
}
.video-box img { width: 100%; height: 100%; object-fit: cover; }
.live-badge {
  position: absolute; top: 10px; left: 10px;
  background: rgba(239,68,68,0.9); color: #fff;
  font-size: 0.65rem; font-weight: 700; padding: 3px 8px; border-radius: 5px;
  letter-spacing: 0.5px;
}
#scan-date-pill {
  position: absolute; bottom: 10px; left: 12px;
  background: rgba(15,23,42,0.82); color: var(--accent);
  font-size: 0.7rem; font-weight: 600; padding: 4px 10px;
  border-radius: 6px; border: 1px solid rgba(16,185,129,0.3);
  pointer-events: none;
}

/* ── Loss Prevention box ─────────────────────────────────────── */
.sec-box {
  margin-top: 14px; border-radius: 10px; padding: 14px;
  border: 1px solid rgba(16,185,129,0.25); background: rgba(16,185,129,0.04);
}
.sec-box.alert-active {
  border-color: var(--danger); background: rgba(239,68,68,0.06);
  animation: alert-pulse 1.4s ease-in-out infinite;
}
@keyframes alert-pulse {
  0%,100% { box-shadow: 0 0 0 rgba(239,68,68,0); }
  50%      { box-shadow: 0 0 16px rgba(239,68,68,0.35); }
}
.sec-header { display: flex; justify-content: space-between; font-weight: 700; font-size: 0.85rem; }
.sec-list { margin-top: 8px; font-size: 0.78rem; color: #b91c1c; max-height: 90px; overflow-y: auto; }

/* ── Revenue bars ────────────────────────────────────────────── */
.rev-grid { display: grid; gap: 10px; }
.rev-row { display: grid; grid-template-columns: 100px 1fr 70px; align-items: center; gap: 10px; font-size: 0.8rem; }
.bar-bg { background: var(--canvas); border: 1px solid var(--border); height: 10px; border-radius: 99px; overflow: hidden; }
.bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent2), var(--accent)); border-radius: 99px; transition: width 0.4s ease; }

/* ── POS Receipt ─────────────────────────────────────────────── */
.receipt-paper {
  background: var(--canvas); border: 1.5px dashed #cbd5e1; border-radius: 12px; padding: 20px;
}
.receipt-head { text-align: center; border-bottom: 1px dashed #cbd5e1; padding-bottom: 14px; margin-bottom: 14px; }
.receipt-head h2 { font-size: 1rem; letter-spacing: 0.5px; color: var(--text); }
.receipt-head p  { font-size: 0.74rem; color: var(--muted); margin-top: 3px; }
table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
th { text-align: left; color: var(--muted); font-size: 0.72rem; text-transform: uppercase; padding-bottom: 8px; border-bottom: 1.5px solid var(--border); }
td { padding: 8px 0; border-bottom: 1px solid var(--border); color: var(--text); }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.totals { margin-top: 14px; border-top: 1px dashed #cbd5e1; padding-top: 12px; display: grid; gap: 7px; font-size: 0.84rem; }
.tot-row { display: flex; justify-content: space-between; color: var(--muted); }
.tot-row.discount { color: var(--accent); font-weight: 600; }
.grand-total {
  display: flex; justify-content: space-between; align-items: center;
  margin-top: 10px; padding-top: 10px; border-top: 2px solid var(--border);
  font-size: 1.3rem; font-weight: 800; color: var(--accent);
}
.btn-pay {
  width: 100%; margin-top: 16px; padding: 13px;
  font-size: 0.92rem; font-weight: 700;
  background: linear-gradient(135deg, #10b981, #059669);
  color: #fff; border-radius: 10px;
  box-shadow: 0 4px 14px rgba(16,185,129,0.28);
}
.btn-pay:hover { filter: brightness(1.07); }

/* ── QR modal card ───────────────────────────────────────────── */
.qr-card {
  display: none; margin-top: 16px; background: var(--canvas);
  border: 1px solid var(--border); border-radius: 12px; padding: 18px; text-align: center;
  color: var(--text);
}
.qr-card.show { display: block; }
#qrcode { display: flex; justify-content: center; margin: 10px auto; }
.history-box { margin-top: 18px; }
.hist-item {
  display: flex; justify-content: space-between; align-items: center;
  background: var(--canvas); border: 1px solid var(--border);
  padding: 10px 14px; border-radius: 8px; margin-top: 8px; font-size: 0.82rem; color: var(--text);
}

/* ── Floor intelligence ──────────────────────────────────────── */
.footfall-chart {
  display: flex; align-items: flex-end; gap: 5px; height: 88px; padding-top: 10px;
  border-top: 1px solid var(--border); margin-bottom: 8px;
}
.ff-bar {
  flex: 1; background: linear-gradient(180deg, var(--accent2), var(--accent));
  border-radius: 4px 4px 0 0; min-height: 3px; position: relative; transition: height 0.4s ease;
}
.ff-bar.now { background: linear-gradient(180deg, var(--warn), var(--danger)); box-shadow: 0 0 8px rgba(245,158,11,0.5); }
.ff-bar span { position: absolute; bottom: -16px; left: 50%; transform: translateX(-50%); font-size: 0.52rem; color: var(--muted); white-space: nowrap; }
.zone-list, .stock-list { display: grid; gap: 10px; }
.zone-row { display: grid; grid-template-columns: 1.2fr 46px 1fr auto; align-items: center; gap: 10px; font-size: 0.8rem; }
.z-name { color: var(--text); font-weight: 600; }
.z-dwell { color: var(--muted); font-size: 0.72rem; text-align: right; }
.fbadge { font-size: 0.6rem; font-weight: 700; padding: 3px 8px; border-radius: 99px; text-transform: uppercase; letter-spacing: 0.4px; white-space: nowrap; }
.fbadge.hot    { background: rgba(239,68,68,0.1);  color: #dc2626; border: 1px solid rgba(239,68,68,0.3); }
.fbadge.normal { background: rgba(16,185,129,0.1); color: #059669; border: 1px solid rgba(16,185,129,0.3); }
.fbadge.cold   { background: rgba(100,116,139,0.1); color: var(--muted); border: 1px solid var(--border); }
.fbadge.oos    { background: rgba(239,68,68,0.1);  color: #dc2626; border: 1px solid rgba(239,68,68,0.3); animation: alert-pulse 1.2s infinite; }
.fbadge.low    { background: rgba(245,158,11,0.1); color: #d97706; border: 1px solid rgba(245,158,11,0.3); }
.alert-list { display: grid; gap: 8px; max-height: 260px; overflow-y: auto; }
.alert-row {
  display: grid; grid-template-columns: 28px 1fr auto; gap: 10px; align-items: center;
  background: rgba(245,158,11,0.06); border: 1px solid rgba(245,158,11,0.3);
  border-radius: 10px; padding: 10px 14px;
}
.alert-row.resolved { opacity: 0.5; border-color: var(--border); background: var(--canvas); }
.alert-ico { font-size: 1.1rem; text-align: center; }
.alert-body { font-size: 0.78rem; }
.alert-body strong { color: var(--text); display: block; }
.alert-body span   { color: var(--muted); font-size: 0.7rem; }
.btn-dispatch { background: var(--warn); color: #451a03; border: none; border-radius: 7px; font-size: 0.68rem; font-weight: 700; padding: 6px 10px; cursor: pointer; }
.btn-dispatch:disabled { background: var(--canvas); color: var(--muted); border: 1px solid var(--border); cursor: default; }
.stock-row { display: grid; grid-template-columns: 1.1fr 1fr auto auto; align-items: center; gap: 10px; font-size: 0.78rem; }
.s-name { color: var(--text); font-weight: 600; }
.stock-bar { background: var(--canvas); border: 1px solid var(--border); height: 9px; border-radius: 99px; overflow: hidden; }
.stock-bar > div { height: 100%; border-radius: 99px; transition: width 0.4s ease; }
.stock-bar > div.in  { background: linear-gradient(90deg, var(--accent2), var(--accent)); }
.stock-bar > div.low { background: var(--warn); }
.stock-bar > div.oos { background: var(--danger); animation: alert-pulse 1.2s infinite; }
.btn-restock { background: var(--accent); color: #fff; border: none; border-radius: 7px; font-size: 0.64rem; font-weight: 700; padding: 5px 10px; cursor: pointer; }
.btn-restock:hover { filter: brightness(1.08); }

/* ── Scrollbar (webkit) ──────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }

/* ── Transition utility ──────────────────────────────────────── */
.fade-in { animation: fadein 0.22s ease; }
@keyframes fadein { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
</style>
</head>
<body>

<!-- ══════════════════════════════════════════════════════════════
     LANDING / AUTH PAGE
══════════════════════════════════════════════════════════════ -->
<div id="page-landing">
  <div class="landing-logo">
    <div class="logo-mark">🛒</div>
    <h1>Retail<span>IQ</span></h1>
  </div>
  <p class="landing-tagline">
    AI-powered store intelligence — YOLOv8 vision checkout, footfall analytics, shelf monitoring, and loss prevention in one platform.
  </p>
  <div class="auth-card">
    <div class="auth-tabs">
      <button class="auth-tab active" id="tab-login"  onclick="switchAuthTab('login')">Sign In</button>
      <button class="auth-tab"        id="tab-signup" onclick="switchAuthTab('signup')">Sign Up</button>
    </div>

    <!-- Login panel -->
    <div id="auth-login" class="auth-panel active">
      <div>
        <label>Email</label>
        <input type="email" id="login-email" placeholder="you@store.com" autocomplete="username">
      </div>
      <div>
        <label>Password</label>
        <input type="password" id="login-pass" placeholder="••••••••" autocomplete="current-password">
      </div>
      <button class="btn-auth" onclick="doLogin()">Sign In to Dashboard</button>
      <p class="auth-divider">— or continue as —</p>
      <button class="btn-auth" style="background:linear-gradient(135deg,#0ea5e9,#0284c7);box-shadow:0 4px 14px rgba(14,165,233,0.3);" onclick="doGuest()">
        👁 View as Guest
      </button>
    </div>

    <!-- Sign-up panel -->
    <div id="auth-signup" class="auth-panel">
      <div>
        <label>Full Name</label>
        <input type="text" id="su-name" placeholder="Store Manager">
      </div>
      <div>
        <label>Email</label>
        <input type="email" id="su-email" placeholder="you@store.com">
      </div>
      <div>
        <label>Password</label>
        <input type="password" id="su-pass" placeholder="Create a password">
      </div>
      <button class="btn-auth" onclick="doSignup()">Create Account</button>
    </div>
  </div>
  <p class="auth-footer">RetailIQ v2.0 &nbsp;·&nbsp; Wipro AI Lab &nbsp;·&nbsp; Secure local deployment</p>
</div>

<!-- ══════════════════════════════════════════════════════════════
     DASHBOARD SHELL
══════════════════════════════════════════════════════════════ -->
<div id="dashboard">

  <!-- ── Sidebar ───────────────────────────────────────────── -->
  <nav class="sidebar">
    <div class="sidebar-brand">
      <div class="brand-row">
        <div class="s-logo">🛒</div>
        <h2>Retail<span>IQ</span></h2>
      </div>
      <div class="s-sub">AI STORE INTELLIGENCE</div>
    </div>

    <div class="sidebar-user">
      <div class="user-pill">
        <div class="user-avatar" id="user-avatar">M</div>
        <div class="user-info">
          <div class="u-name" id="user-name-display">Manager</div>
          <div class="u-role">Store Administrator</div>
        </div>
      </div>
    </div>

    <div class="sidebar-nav">
      <div class="nav-section-label">Operations</div>
      <button class="nav-link active" onclick="showPage('pos')" id="nav-pos">
        <span class="nav-icon">🧾</span> POS &amp; Vision Checkout
      </button>
      <button class="nav-link" onclick="showPage('footfall')" id="nav-footfall">
        <span class="nav-icon">👣</span> Footfall &amp; Traffic
      </button>
      <button class="nav-link" onclick="showPage('dwell')" id="nav-dwell">
        <span class="nav-icon">⏱</span> Aisle Dwell
      </button>

      <div class="nav-section-label" style="margin-top:8px;">Alerts &amp; Stock</div>
      <button class="nav-link" onclick="showPage('assistance')" id="nav-assistance">
        <span class="nav-icon">🤝</span> Customer Assistance
      </button>
      <button class="nav-link" onclick="showPage('stock')" id="nav-stock">
        <span class="nav-icon">📦</span> Shelf Stock
      </button>
      <button class="nav-link" onclick="showPage('revenue')" id="nav-revenue">
        <span class="nav-icon">📊</span> Revenue
      </button>
    </div>

    <div class="sidebar-footer">
      <div class="status-pill">
        <div class="pulse-dot"></div>
        <span>AI Pipeline Active</span>
      </div>
      <button class="btn-stop" style="width:100%;margin-top:10px;font-size:0.78rem;padding:7px;" onclick="stopPipeline()">
        ⏻ Stop System
      </button>
    </div>
  </nav>

  <!-- ── Main area ─────────────────────────────────────────── -->
  <div class="main-area">

    <!-- Top bar -->
    <header class="topbar">
      <div class="topbar-left">
        <div>
          <div class="topbar-title" id="topbar-title">POS &amp; Vision Checkout</div>
          <div class="topbar-breadcrumb" id="topbar-crumb">RetailIQ &rsaquo; Operations &rsaquo; POS</div>
        </div>
      </div>
      <div class="topbar-actions">
        <span id="frame-stat">Frames: 0</span>
        <input type="file" id="upload-input" accept="image/*,video/*" style="display:none" onchange="uploadFile()">
        <button class="btn-sound" onclick="document.getElementById('upload-input').click()">📤 Upload</button>
        <button id="demo-btn" class="btn-sound" onclick="toggleDemo()">▶ Auto-Demo</button>
        <button id="sound-btn" class="btn-sound" onclick="toggleSound()">🔇 Beep</button>
      </div>
    </header>

    <!-- ══════════════════════════════════════════
         PAGE: POS & Vision Checkout
    ══════════════════════════════════════════ -->
    <section class="page active fade-in" id="page-pos">
      <div class="page-header">
        <h2>POS &amp; Vision Checkout</h2>
        <p>Live YOLOv8 object detection feed with zero-barcode autonomous billing.</p>
      </div>

      <div style="display:grid;grid-template-columns:1.4fr 1fr;gap:20px;" class="pos-grid">
        <!-- Left column -->
        <div style="display:flex;flex-direction:column;gap:20px;">
          <div class="card">
            <div class="card-title">
              <span>Live CV Feed</span>
              <span style="color:var(--accent);font-size:0.72rem;">● 99.5% mAP@0.5</span>
            </div>
            <div class="video-box">
              <span class="live-badge">LIVE AI</span>
              <img id="cv-feed" alt="Live AI Camera Stream">
              <span id="scan-date-pill">Last Scan: —</span>
            </div>
            <div id="sec-box" class="sec-box">
              <div class="sec-header">
                <span id="sec-title" style="color:var(--accent)">🛡️ Loss Prevention: Secure</span>
                <span id="sec-count" style="font-size:0.78rem;color:var(--muted);">0 Alerts</span>
              </div>
              <div id="sec-list" class="sec-list" style="color:var(--muted);">Monitoring checkout zone…</div>
            </div>
          </div>
        </div>

        <!-- Right column -->
        <div>
          <div class="card">
            <div class="card-title">
              <span>Autonomous POS Terminal</span>
              <span>TERMINAL #01</span>
            </div>
            <div class="receipt-paper">
              <div class="receipt-head">
                <h2>SMART SUPERMARKET</h2>
                <p>AI Vision Self-Checkout &nbsp;·&nbsp; Zero-Barcode Billing</p>
              </div>
              <table>
                <thead>
                  <tr><th>Item</th><th class="num">Qty</th><th class="num">Rate</th><th class="num">Amount</th></tr>
                </thead>
                <tbody id="cart-body">
                  <tr><td colspan="4" style="text-align:center;color:var(--muted);padding:22px 0;">Place items in AI Checkout Zone…</td></tr>
                </tbody>
              </table>
              <div class="totals">
                <div class="tot-row"><span>Subtotal</span><span id="sub-val">₹0.00</span></div>
                <div id="disc-row" class="tot-row discount" style="display:none;">
                  <span id="disc-lbl">Combo Discount</span><span id="disc-val">-₹0.00</span>
                </div>
                <div class="tot-row"><span>CGST (2.5%)</span><span id="cgst-val">₹0.00</span></div>
                <div class="tot-row"><span>SGST (2.5%)</span><span id="sgst-val">₹0.00</span></div>
                <div class="grand-total"><span>NET PAYABLE</span><span id="tot-val">₹0.00</span></div>
              </div>
              <button class="btn-pay" onclick="completeBill()">✓ Complete Bill &amp; Generate QR Receipt</button>
            </div>

            <div id="qr-card" class="qr-card">
              <strong style="font-size:0.9rem;color:var(--text);">Digital E-Receipt Generated</strong>
              <p id="qr-meta" style="font-size:0.75rem;color:var(--muted);margin-top:2px;"></p>
              <div id="qrcode"></div>
              <p style="font-size:0.72rem;color:var(--muted);">Scan with mobile camera to verify receipt</p>
            </div>

            <div class="history-box">
              <div class="card-title" style="margin-bottom:8px;"><span>Completed Transactions</span></div>
              <div id="hist-list"><p style="font-size:0.8rem;color:var(--muted);">No completed bills yet.</p></div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ══════════════════════════════════════════
         PAGE: Footfall & Traffic
    ══════════════════════════════════════════ -->
    <section class="page fade-in" id="page-footfall">
      <div class="page-header">
        <h2>Footfall &amp; Traffic</h2>
        <p>Hourly entry/exit counts, live occupancy, and peak-hour heat map.</p>
      </div>
      <div class="kpi-row">
        <div class="kpi"><span class="kpi-label">Entries</span><span class="kpi-val" id="ff-in">0</span></div>
        <div class="kpi"><span class="kpi-label">Exits</span><span class="kpi-val" id="ff-out">0</span></div>
        <div class="kpi"><span class="kpi-label">Live Occupancy</span><span class="kpi-val" id="ff-occ">0</span></div>
        <div class="kpi"><span class="kpi-label">Peak Hour</span><span class="kpi-val" id="ff-peak">--:--</span></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>Peak-Hour Traffic Chart</span>
          <span id="crowd-density" style="color:var(--accent);font-weight:700;">Low</span>
        </div>
        <div class="footfall-chart" id="ff-chart"></div>
      </div>
    </section>

    <!-- ══════════════════════════════════════════
         PAGE: Aisle Dwell
    ══════════════════════════════════════════ -->
    <section class="page fade-in" id="page-dwell">
      <div class="page-header">
        <h2>Aisle Dwell Time</h2>
        <p>Engagement percentage and average dwell time per store zone.</p>
      </div>
      <div class="card">
        <div class="card-title">
          <span>Aisle Engagement &amp; Dwell</span>
          <span style="color:var(--accent2);">4 Store Zones</span>
        </div>
        <div id="zone-list" class="zone-list"></div>
      </div>
    </section>

    <!-- ══════════════════════════════════════════
         PAGE: Customer Assistance
    ══════════════════════════════════════════ -->
    <section class="page fade-in" id="page-assistance">
      <div class="page-header">
        <h2>Customer Assistance</h2>
        <p>Live alerts — lingering customers, hand-raise signals, accessibility needs.</p>
      </div>
      <div class="card">
        <div class="card-title">
          <span>Active Assistance Alerts</span>
          <span id="alert-count" style="color:var(--warn);font-weight:700;">0 Active</span>
        </div>
        <div id="alert-list" class="alert-list"><p style="font-size:0.8rem;color:var(--muted);">No active alerts.</p></div>
      </div>
    </section>

    <!-- ══════════════════════════════════════════
         PAGE: Shelf Stock
    ══════════════════════════════════════════ -->
    <section class="page fade-in" id="page-stock">
      <div class="page-header">
        <h2>Shelf Stock</h2>
        <p>Real-time inventory levels with out-of-stock and low-stock alerts.</p>
      </div>
      <div class="card">
        <div class="card-title">
          <span>Shelf Stock &amp; OOS Monitor</span>
          <span id="stock-ok" style="color:var(--accent);font-weight:700;">All In Stock</span>
        </div>
        <div id="stock-list" class="stock-list"></div>
      </div>
    </section>

    <!-- ══════════════════════════════════════════
         PAGE: Revenue
    ══════════════════════════════════════════ -->
    <section class="page fade-in" id="page-revenue">
      <div class="page-header">
        <h2>Revenue</h2>
        <p>Live revenue breakdown by product from the AI checkout pipeline.</p>
      </div>
      <div class="card">
        <div class="card-title">
          <span>Product Revenue Breakdown (INR)</span>
          <span style="color:var(--accent2);">Live Telemetry</span>
        </div>
        <div id="rev-grid" class="rev-grid"></div>
      </div>
    </section>

  </div><!-- /.main-area -->
</div><!-- /#dashboard -->

<script>
/* ═══════════════════════════════════════════════════════════════
   AUTH & LANDING
═══════════════════════════════════════════════════════════════ */
function switchAuthTab(tab) {
  document.getElementById('auth-login').classList.toggle('active', tab === 'login');
  document.getElementById('auth-signup').classList.toggle('active', tab === 'signup');
  document.getElementById('tab-login').classList.toggle('active', tab === 'login');
  document.getElementById('tab-signup').classList.toggle('active', tab === 'signup');
}
function _enterDashboard(name, role) {
  document.getElementById('page-landing').style.display = 'none';
  const dash = document.getElementById('dashboard');
  dash.classList.add('visible');
  const initials = (name || 'M').trim().split(' ').map(w => w[0]).join('').slice(0,2).toUpperCase();
  document.getElementById('user-avatar').textContent = initials;
  document.getElementById('user-name-display').textContent = name || 'Manager';
}
function doLogin() {
  const email = document.getElementById('login-email').value.trim();
  const pass  = document.getElementById('login-pass').value;
  if (!email) { alert('Please enter your email.'); return; }
  if (!pass)  { alert('Please enter your password.'); return; }
  const name = email.split('@')[0].replace(/[._]/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  _enterDashboard(name, 'Store Administrator');
}
function doGuest() { _enterDashboard('Guest User', 'Read-Only'); }
function doSignup() {
  const name  = document.getElementById('su-name').value.trim();
  const email = document.getElementById('su-email').value.trim();
  const pass  = document.getElementById('su-pass').value;
  if (!name)  { alert('Please enter your name.'); return; }
  if (!email) { alert('Please enter your email.'); return; }
  if (!pass || pass.length < 6) { alert('Password must be at least 6 characters.'); return; }
  _enterDashboard(name, 'Store Administrator');
}

/* ═══════════════════════════════════════════════════════════════
   SIDEBAR NAVIGATION
═══════════════════════════════════════════════════════════════ */
const PAGE_META = {
  pos:        { title: 'POS & Vision Checkout',  crumb: 'Operations › POS' },
  footfall:   { title: 'Footfall & Traffic',      crumb: 'Operations › Footfall' },
  dwell:      { title: 'Aisle Dwell Time',         crumb: 'Operations › Aisle Dwell' },
  assistance: { title: 'Customer Assistance',      crumb: 'Alerts & Stock › Assistance' },
  stock:      { title: 'Shelf Stock',              crumb: 'Alerts & Stock › Shelf Stock' },
  revenue:    { title: 'Revenue',                  crumb: 'Alerts & Stock › Revenue' },
};
function showPage(id) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-link').forEach(n => n.classList.remove('active'));
  const pg = document.getElementById('page-' + id);
  if (pg) { pg.classList.add('active'); pg.classList.add('fade-in'); }
  const nav = document.getElementById('nav-' + id);
  if (nav) nav.classList.add('active');
  const meta = PAGE_META[id] || {};
  document.getElementById('topbar-title').textContent = meta.title || '';
  document.getElementById('topbar-crumb').textContent = 'RetailIQ \u203a ' + (meta.crumb || id);
  // Show upload/demo controls only on POS page
  const posCtls = ['upload-input'];
  const demoBtn = document.getElementById('demo-btn');
  const uploadTrigger = document.querySelector('.topbar-actions button:first-of-type');
  const isPOS = (id === 'pos');
  if (demoBtn) demoBtn.style.display = isPOS ? '' : 'none';
  if (uploadTrigger) uploadTrigger.style.display = isPOS ? '' : 'none';
}

/* ═══════════════════════════════════════════════════════════════
   SOUND
═══════════════════════════════════════════════════════════════ */
let soundEnabled = false;
let audioCtx = null;
let prevItemCount = 0;
let prevAlertCount = 0;

function toggleSound() {
  soundEnabled = !soundEnabled;
  const btn = document.getElementById('sound-btn');
  if (soundEnabled) {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    btn.textContent = '🔊 Beep ON';
    btn.classList.add('on');
    playBeep(1046, 0.09);
  } else {
    btn.textContent = '🔇 Beep';
    btn.classList.remove('on');
  }
}
function playBeep(freq = 1150, duration = 0.11) {
  if (!soundEnabled || !audioCtx) return;
  const osc  = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'sine';
  osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
  gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + duration);
}

/* ═══════════════════════════════════════════════════════════════
   POS — cart, totals, revenue, theft alerts
═══════════════════════════════════════════════════════════════ */
async function refreshPOS() {
  try {
    const res  = await fetch('/api/billing/cart');
    const data = await res.json();
    document.getElementById('frame-stat').textContent = `Frames: ${data.frames_processed || 0}`;

    const tbody  = document.getElementById('cart-body');
    const entries = Object.entries(data.cart || {});
    let totalQty  = 0;
    if (entries.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--muted);padding:22px 0;">Place items in AI Checkout Zone…</td></tr>';
    } else {
      tbody.innerHTML = entries.map(([name, info]) => {
        totalQty += info.qty;
        return `<tr>
          <td><strong>${name}</strong></td>
          <td class="num">${info.qty}</td>
          <td class="num">₹${info.unit.toFixed(2)}</td>
          <td class="num"><strong>₹${info.subtotal.toFixed(2)}</strong></td>
        </tr>`;
      }).join('');
    }
    if (totalQty > prevItemCount) playBeep(1200, 0.12);
    prevItemCount = totalQty;

    document.getElementById('sub-val').textContent  = `₹${data.subtotal.toFixed(2)}`;
    const discRow = document.getElementById('disc-row');
    if (data.discount > 0) {
      discRow.style.display = 'flex';
      document.getElementById('disc-lbl').textContent = data.discount_label;
      document.getElementById('disc-val').textContent = `-₹${data.discount.toFixed(2)}`;
    } else { discRow.style.display = 'none'; }
    document.getElementById('cgst-val').textContent = `₹${data.cgst.toFixed(2)}`;
    document.getElementById('sgst-val').textContent = `₹${data.sgst.toFixed(2)}`;
    document.getElementById('tot-val').textContent  = `₹${data.total.toFixed(2)}`;

    // Theft / loss prevention
    const alerts = data.theft_alerts || [];
    const secBox = document.getElementById('sec-box');
    document.getElementById('sec-count').textContent = `${alerts.length} Alert(s)`;
    if (alerts.length > 0) {
      secBox.classList.add('alert-active');
      document.getElementById('sec-title').style.color = '#dc2626';
      document.getElementById('sec-title').textContent = '⚠️ Loss Prevention Alarm!';
      document.getElementById('sec-list').innerHTML = alerts.map(a =>
        `<div>[${a.created_at}] <strong>${a.item}</strong> (Track #${a.track_id}) — ${a.reason} (${a.frames_seen} frames)</div>`
      ).join('');
      if (alerts.length > prevAlertCount) playBeep(420, 0.28);
    } else {
      secBox.classList.remove('alert-active');
      document.getElementById('sec-title').style.color = 'var(--accent)';
      document.getElementById('sec-title').textContent = '🛡️ Loss Prevention: Secure';
      document.getElementById('sec-list').style.color  = 'var(--muted)';
    }
    prevAlertCount = alerts.length;

    // Revenue bars (revenue page)
    const rev    = data.revenue_by_item || {};
    const maxRev = Math.max(100, ...Object.values(rev));
    document.getElementById('rev-grid').innerHTML = Object.entries(rev).map(([k, v]) => `
      <div class="rev-row">
        <span style="color:var(--text)">${k}</span>
        <div class="bar-bg"><div class="bar-fill" style="width:${(v / maxRev) * 100}%"></div></div>
        <span class="num" style="color:var(--text)">₹${v.toFixed(0)}</span>
      </div>`).join('');
  } catch (e) {}
}

async function completeBill() {
  const res  = await fetch('/api/billing/complete', { method: 'POST' });
  const data = await res.json();
  if (data.status === 'completed') {
    playBeep(1560, 0.18);
    prevItemCount = 0;
    const qrCard = document.getElementById('qr-card');
    const qrDiv  = document.getElementById('qrcode');
    qrDiv.innerHTML = '';
    qrCard.classList.add('show');
    document.getElementById('qr-meta').textContent = `${data.bill_id} · Paid ₹${data.total_amount.toFixed(2)}`;
    const summaryTxt = `SMART SUPERMARKET RECEIPT\nBill: ${data.bill_id}\nItems: ${JSON.stringify(data.items)}\nTotal Paid: INR ${data.total_amount.toFixed(2)}`;
    if (window.QRCode) {
      new QRCode(qrDiv, { text: summaryTxt, width: 132, height: 132 });
    } else {
      qrDiv.innerHTML = `<div style="padding:10px;border:2px solid #cbd5e1;font-family:monospace;font-size:0.75rem;">${summaryTxt}</div>`;
    }
    loadHistory();
    refreshPOS();
  }
}

async function loadHistory() {
  const res  = await fetch('/api/billing/history');
  const rows = await res.json();
  const box  = document.getElementById('hist-list');
  if (!rows.length) return;
  box.innerHTML = rows.map(r => `
    <div class="hist-item">
      <div>
        <strong style="color:var(--text)">${r.bill_id}</strong><br>
        <span style="color:var(--muted);font-size:0.74rem;">${r.created_at || ''}</span>
      </div>
      <div style="color:var(--accent);font-weight:700;">₹${Number(r.total_amount).toFixed(2)}</div>
    </div>`).join('');
}

async function stopPipeline() {
  await fetch('/api/stop', { method: 'POST' });
  // Reset demo button state
  demoRunning = false;
  const demoBtn = document.getElementById('demo-btn');
  if (demoBtn) { demoBtn.textContent = '▶ Auto-Demo'; demoBtn.classList.remove('on'); }
  // Update sidebar status pill
  _setStatusPill(false);
}

function _setStatusPill(active) {
  const pill = document.querySelector('.status-pill');
  if (!pill) return;
  const dot  = pill.querySelector('.pulse-dot');
  const lbl  = pill.querySelector('span:not(.pulse-dot)');
  if (active) {
    pill.style.background = '';
    pill.style.borderColor = '';
    if (dot) { dot.style.background = '#10b981'; dot.style.animationName = 'pulse-anim'; }
    if (lbl) lbl.textContent = 'AI Pipeline Active';
  } else {
    pill.style.background = 'rgba(239,68,68,0.08)';
    pill.style.borderColor = 'rgba(239,68,68,0.3)';
    if (dot) { dot.style.background = '#ef4444'; dot.style.animationName = 'none'; }
    if (lbl) lbl.textContent = 'System Stopped';
  }
}

/* ═══════════════════════════════════════════════════════════════
   UPLOAD IMAGE / VIDEO
═══════════════════════════════════════════════════════════════ */
async function uploadFile() {
  const input = document.getElementById('upload-input');
  if (!input.files || !input.files[0]) return;
  const file = input.files[0];
  const formData = new FormData();
  formData.append('file', file);
  _setStatusPill(true);

  if (typeof demoRunning !== 'undefined' && demoRunning) {
    demoRunning = false;
    const dbtn = document.getElementById('demo-btn');
    if (dbtn) { dbtn.textContent = '▶ Auto-Demo'; dbtn.classList.remove('on'); }
  }

  const feedImg = document.querySelector('.video-box img');
  feedImg.src = 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><rect width="100%" height="100%" fill="%23f1f5f9"/><text x="50%" y="50%" text-anchor="middle" fill="%2364748b" font-size="24" font-family="sans-serif">Processing…</text></svg>';

  try {
    const res = await fetch('/api/billing/upload', { method: 'POST', body: formData });
    const rawText = await res.text();
    let data;
    try {
      data = JSON.parse(rawText);
    } catch (_) {
      alert('Upload failed (HTTP ' + res.status + '): ' + rawText.slice(0, 140));
      return;
    }
    if (data.error) { alert('Upload error: ' + data.error); return; }
    if (data.image) { feedImg.src = data.image; }
    if (data.scan_date) {
      const pill = document.getElementById('scan-date-pill');
      if (pill) pill.textContent = 'Last Scan: ' + data.scan_date;
    }
    if (data.items && data.items.length > 0) { playBeep(1200, 0.12); refreshPOS(); }
    if (data.video) { refreshPOS(); if (typeof refreshFloor === 'function') refreshFloor(); }
    input.value = '';
  } catch (e) { alert('Upload failed: ' + e.message); }
}

/* ═══════════════════════════════════════════════════════════════
   AUTO-DEMO
═══════════════════════════════════════════════════════════════ */
let demoRunning = false;

async function toggleDemo() {
  const btn = document.getElementById('demo-btn');
  if (demoRunning) {
    await fetch('/api/billing/demo/stop', { method: 'POST' });
    demoRunning = false;
    btn.textContent = '▶ Auto-Demo';
    btn.classList.remove('on');
  } else {
    const res  = await fetch('/api/billing/demo/start', { method: 'POST' });
    const data = await res.json();
    if (data.error) { alert('Demo error: ' + data.error); return; }
    demoRunning = true;
    btn.textContent = '⏹ Stop Demo';
    btn.classList.add('on');
    _setStatusPill(true);
  }
}

setInterval(async () => {
  try {
    const res  = await fetch('/api/billing/demo/status');
    const data = await res.json();
    const btn  = document.getElementById('demo-btn');
    if (data.running && !demoRunning) {
      demoRunning = true;
      btn.textContent = '⏹ Stop Demo';
      btn.classList.add('on');
    } else if (!data.running && demoRunning) {
      demoRunning = false;
      btn.textContent = '▶ Auto-Demo';
      btn.classList.remove('on');
    }
  } catch (e) {}
}, 2000);

/* ═══════════════════════════════════════════════════════════════
   LATEST FRAME POLL
═══════════════════════════════════════════════════════════════ */
async function refreshFrame() {
  try {
    const res  = await fetch('/api/billing/latest_frame');
    const data = await res.json();
    if (data.image) {
      const img = document.getElementById('cv-feed');
      if (img && img.src !== data.image) img.src = data.image;
    }
  } catch (e) {}
}

/* ═══════════════════════════════════════════════════════════════
   STORE FLOOR INTELLIGENCE
═══════════════════════════════════════════════════════════════ */
async function refreshFloor() {
  try {
    const res = await fetch('/api/analytics/floor_overview');
    const d   = await res.json();
    if (!d) return;

    // Footfall page
    const ff = d.footfall || {};
    document.getElementById('ff-in').textContent   = ff.in_count      || 0;
    document.getElementById('ff-out').textContent  = ff.out_count     || 0;
    document.getElementById('ff-occ').textContent  = ff.live_occupancy || 0;
    document.getElementById('ff-peak').textContent = ff.current_peak_hour || '--:--';
    const cd = document.getElementById('crowd-density');
    cd.textContent  = ff.crowd_density_status || 'Low';
    cd.style.color  = ff.crowd_density_status === 'Peak Crowd' ? 'var(--danger)' :
                      ff.crowd_density_status === 'Moderate'   ? 'var(--warn)'   : 'var(--accent)';
    const ph   = ff.peak_hours || {};
    const maxFf = Math.max(1, ...Object.values(ph));
    const curH  = ff.current_peak_hour;
    document.getElementById('ff-chart').innerHTML = Object.entries(ph).map(([h, v]) =>
      `<div class="ff-bar ${h === curH ? 'now' : ''}" style="height:${Math.max(3, (v / maxFf) * 100)}%"><span>${h.slice(0,2)}</span></div>`
    ).join('');

    // Aisle dwell page
    const zones = d.zones || [];
    document.getElementById('zone-list').innerHTML = zones.map(z => {
      const cls = z.status === 'Hot Zone' ? 'hot' : (z.status === 'Cold / Ignored Aisle' ? 'cold' : 'normal');
      const lbl = z.status === 'Hot Zone' ? 'HOT' : (z.status === 'Cold / Ignored Aisle' ? 'COLD' : 'NORMAL');
      return `<div class="zone-row">
        <div class="z-name">${z.name}<div style="font-size:0.65rem;color:var(--muted);">${z.visitors} visitors</div></div>
        <div class="z-dwell">${z.avg_dwell_sec}s</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${z.engagement_pct}%"></div></div>
        <span class="fbadge ${cls}">${lbl}</span>
      </div>`;
    }).join('');

    // Customer assistance page
    const alerts  = d.assistance_alerts || [];
    const activeN = alerts.filter(a => !a.resolved).length;
    document.getElementById('alert-count').textContent = `${activeN} Active`;
    const iconFor = t => t.indexOf('Hand') >= 0 ? '✋' : t.indexOf('Lingering') >= 0 ? '⏳' : '♿';
    document.getElementById('alert-list').innerHTML = alerts.length ? alerts.map(a => `
      <div class="alert-row ${a.resolved ? 'resolved' : ''}">
        <div class="alert-ico">${iconFor(a.trigger)}</div>
        <div class="alert-body"><strong>${a.trigger}</strong><span>${a.aisle} · ${a.elapsed_sec}s ago · ${a.timestamp}</span></div>
        <button class="btn-dispatch" ${a.resolved ? 'disabled' : ''} onclick="ackAlert('${a.alert_id}')">${a.resolved ? 'Dispatched' : 'Dispatch'}</button>
      </div>`).join('') : '<p style="font-size:0.8rem;color:var(--muted);">No active alerts.</p>';

    // Shelf stock page
    const stock = d.shelf_stock || [];
    const oosN  = stock.filter(s => s.status === 'OUT OF STOCK').length;
    const lowN  = stock.filter(s => s.status === 'Low Stock').length;
    const okEl  = document.getElementById('stock-ok');
    if      (oosN > 0) { okEl.textContent = `${oosN} Out of Stock`; okEl.style.color = 'var(--danger)'; }
    else if (lowN > 0) { okEl.textContent = `${lowN} Low Stock`;    okEl.style.color = 'var(--warn)'; }
    else               { okEl.textContent = 'All In Stock';          okEl.style.color = 'var(--accent)'; }
    document.getElementById('stock-list').innerHTML = stock.map(s => {
      const pct    = Math.round(100 * s.current_stock / s.max_capacity);
      const bcls   = s.status === 'OUT OF STOCK' ? 'oos' : (s.status === 'Low Stock' ? 'low' : 'in');
      const lblcls = s.status === 'OUT OF STOCK' ? 'oos' : (s.status === 'Low Stock' ? 'low' : 'normal');
      const lbl    = s.status === 'OUT OF STOCK' ? 'OOS' : (s.status === 'Low Stock' ? 'LOW' : 'OK');
      const enc    = encodeURIComponent(s.product_name);
      return `<div class="stock-row">
        <div class="s-name">${s.product_name}</div>
        <div class="stock-bar"><div class="${bcls}" style="width:${pct}%"></div></div>
        <span class="fbadge ${lblcls}">${lbl}</span>
        <button class="btn-restock" onclick="restockProduct('${enc}')">Restock</button>
      </div>`;
    }).join('');
  } catch (e) {}
}

async function ackAlert(id) {
  try { await fetch('/api/analytics/ack_alert/' + id, { method: 'POST' }); refreshFloor(); } catch (e) {}
}
async function restockProduct(name) {
  try { await fetch('/api/analytics/restock/' + name, { method: 'POST' }); refreshFloor(); } catch (e) {}
}

/* ═══════════════════════════════════════════════════════════════
   POLLING INTERVALS  (identical timings to original)
═══════════════════════════════════════════════════════════════ */
setInterval(refreshFrame,  500);
setInterval(refreshPOS,    900);
setInterval(loadHistory,  1500);
setInterval(refreshFloor, 1500);

refreshPOS();
loadHistory();
refreshFloor();
refreshFrame();
</script>
</body>
</html>"""