"""
main.py
=======
Retail Analytics CV — Pipeline Orchestrator
============================================
Loads config/config.yaml, wires up all four CV modules and the database
layer, starts the Flask API in a background thread, then runs the main
frame-processing loop until the video ends, the user presses Q/ESC, or
POST /api/stop is called.

Usage
-----
    # From the Retail_Analytics_CV/ project root:
    python main.py                      # default: display CV window
    python main.py --no-display         # headless / server mode
    python main.py --config path/to/config.yaml

Environment
-----------
    Set DISPLAY_CV=0 to suppress the OpenCV window (same as --no-display).
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Logging setup  (before any project imports so sub-modules inherit the level)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Project root on sys.path  (makes "from src.xxx import" work when running
# from any working directory)
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from src.vision.detector            import OOSDetector
from src.vision.tracker             import FootfallTracker
from src.vision.heatmap             import HeatmapModule
from src.vision.assistance_detector import AssistanceDetector
from src.vision.billing_detector    import BillingDetector
from src.database.db_connector      import DBConnector
from src.database.logger            import EventLogger
from src.api.app                    import app as flask_app, init_app


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

_REQUIRED_KEYS = [
    "video_source", "camera_id", "target_fps", "frame_width", "frame_height",
    "tracking_model", "pose_model", "det_model",
    "tracking_confidence", "device",
    "db_host", "db_port", "db_name", "db_user", "db_password",
    "api_host", "api_port",
]

def load_config(path: str) -> dict:
    cfg_path = pathlib.Path(path)
    if not cfg_path.exists():
        log.error("Config file not found: %s", cfg_path.resolve())
        sys.exit(1)
    cfg = yaml.safe_load(cfg_path.read_text())
    missing = [k for k in _REQUIRED_KEYS if k not in cfg]
    if missing:
        log.error("Missing required config key(s): %s", ", ".join(missing))
        sys.exit(1)
    return cfg


# ---------------------------------------------------------------------------
# Output directory setup
# ---------------------------------------------------------------------------

def prepare_dirs(cfg: dict) -> None:
    for key in ("output_dir", "heatmap_dir"):
        d = PROJECT_ROOT / cfg.get(key, f"data/outputs/{key}")
        d.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "data" / "outputs" / "heatmaps").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Video capture with reconnect
# ---------------------------------------------------------------------------

def open_capture(source: str, retries: int = 3, wait: float = 3.0) -> cv2.VideoCapture:
    for attempt in range(1, retries + 1):
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            return cap
        log.warning("VideoCapture open failed (attempt %d/%d): %s", attempt, retries, source)
        if attempt < retries:
            time.sleep(wait)
    log.error("Cannot open video source after %d attempts: %s", retries, source)
    sys.exit(1)


def read_frame(cap: cv2.VideoCapture, source: str,
               width: int, height: int) -> tuple[bool, np.ndarray | None]:
    """Read one frame; return (success, frame).  Returns (False, None) on EOF."""
    ret, frame = cap.read()
    if not ret:
        return False, None
    frame = cv2.resize(frame, (width, height))
    return True, frame


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def _put(img, text: str, xy: tuple, color=(255,255,255), scale=0.55, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, scale, thickness)
    x, y = xy
    cv2.rectangle(img, (x-3, y-th-3), (x+tw+3, y+bl+3), (15,15,15), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, state: dict, line_y: int) -> None:
    """Overlay footfall counters, alert banner, and timestamp."""
    h, w = frame.shape[:2]

    # Counting line
    cv2.line(frame, (0, line_y), (w, line_y), (0, 220, 0), 2)

    # Top-right counter panel
    panel_x = w - 230
    _put(frame, f"  ENTRIES : {state['entry_count']}",  (panel_x, 28),  color=(0,255,100))
    _put(frame, f"  EXITS   : {state['exit_count']}",   (panel_x, 54),  color=(0,80,255))
    _put(frame, f"  IN-STORE: {max(0, state['entry_count']-state['exit_count'])}",
         (panel_x, 80), color=(255,255,255))
    _put(frame, f"  OOS     : {state['oos_count']}",    (panel_x, 106), color=(0,80,255))
    _put(frame, f"  ALERTS  : {state['assistance_count']}", (panel_x, 132), color=(0,30,255))

    # Banner for active assistance alerts
    banners = state.get("active_banners", [])
    if banners:
        bh = 26 * len(banners) + 6
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bh), (0, 0, 160), -1)
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
        for i, msg in enumerate(banners):
            cv2.putText(frame, msg, (10, 22 + i*26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 220, 220), 1, cv2.LINE_AA)

    # Timestamp bottom-left
    _put(frame, datetime.now().strftime("%H:%M:%S"), (8, h - 10), scale=0.44)


# ---------------------------------------------------------------------------
# Flask thread
# ---------------------------------------------------------------------------

def start_flask(cfg: dict) -> None:
    import logging as _l
    _l.getLogger("werkzeug").setLevel(logging.WARNING)
    flask_app.run(
        host=cfg.get("api_host", "0.0.0.0"),
        port=int(cfg.get("api_port", 5000)),
        debug=False,
        use_reloader=False,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Retail Analytics CV Pipeline")
    parser.add_argument("--config",      default="config/config.yaml")
    parser.add_argument("--no-display",  action="store_true",
                        help="Suppress the OpenCV window (headless mode)")
    args = parser.parse_args()

    display = not args.no_display and os.environ.get("DISPLAY_CV", "1") != "0"

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    prepare_dirs(cfg)

    raw_src      = cfg.get("video_source")
    no_video     = raw_src is None or (isinstance(raw_src, str) and raw_src.strip().lower() in ("null", "none"))
    is_cam       = isinstance(raw_src, int) or (isinstance(raw_src, str) and raw_src.isdigit())
    video_source = int(raw_src) if is_cam else str(PROJECT_ROOT / raw_src) if not no_video else None
    cam_id       = cfg["camera_id"]
    fps_target   = float(cfg.get("target_fps", 10) or 10)
    fw           = int(cfg["frame_width"])
    fh           = int(cfg["frame_height"])
    device       = cfg.get("device", "cpu")

    # Derived geometry
    line_y = int(fh * float(cfg.get("line_y_fraction", 0.65)))

    # ── Shared mutable state (also passed to Flask) ───────────────────────────
    import collections as _col
    state = {
        "db":               None,
        "entry_count":      0,
        "exit_count":       0,
        "oos_count":        0,
        "dwell_count":      0,
        "assistance_count": 0,
        "frame_count":      0,
        "start_time":       None,
        "stop_flag":        False,
        "active_banners":   [],
        # In-memory ring buffers (newest first via appendleft); used by Flask
        # when MySQL is offline.  Mirrored into _state by init_app().
        "mem_footfall":    _col.deque(maxlen=50),
        "mem_dwell":       _col.deque(maxlen=50),
        "mem_alerts":      _col.deque(maxlen=50),
        "mem_oos":         _col.deque(maxlen=50),
        "mem_billing":     _col.deque(maxlen=50),
        # Injected after construction so Flask sees them via _state["_live"]
        "billing_detector": None,
        "event_logger":     None,
    }

    # ── Database ──────────────────────────────────────────────────────────────
    db = None
    try:
        db = DBConnector.from_config(
            str(PROJECT_ROOT / args.config),
            schema_path=str(PROJECT_ROOT / "src" / "database" / "schema.sql"),
        )
        state["db"] = db
        log.info("Database connection established.")
    except Exception as exc:
        log.warning("Database unavailable (%s) — running without persistence.", exc)

    event_logger = EventLogger(
        db=db,
        oos_cooldown=float(cfg.get("oos_cooldown", 60)),
        dwell_cooldown=float(cfg.get("dwell_cooldown", 30)),
        assistance_cooldown=float(cfg.get("assistance_cooldown", 120)),
    )

    # ── Flask (daemon thread) ─────────────────────────────────────────────────
    init_app(db=db, session_state=state)
    flask_thread = threading.Thread(
        target=start_flask, args=(cfg,), daemon=True, name="flask"
    )
    flask_thread.start()
    log.info(
        "Flask API started at http://%s:%s",
        cfg.get("api_host", "0.0.0.0"),
        cfg.get("api_port", 5000),
    )

    # ── CV modules ────────────────────────────────────────────────────────────
    # OOS detector — only if the custom weights file exists
    oos_detector = None
    oos_model_path = str(PROJECT_ROOT / cfg.get("oos_model", "models/oos_yolov8.pt"))
    if pathlib.Path(oos_model_path).exists():
        try:
            oos_detector = OOSDetector(
                model_path=oos_model_path,
                confidence=float(cfg.get("oos_confidence", 0.5)),
                device=device,
                camera_id=cam_id,
                zone_name="shelf",
            )
            log.info("OOSDetector ready.")
        except Exception as exc:
            log.warning("OOSDetector failed to load (%s) — OOS detection disabled.", exc)
    else:
        log.warning("OOS model not found at '%s' — skipping OOS detection.", oos_model_path)

    tracker = FootfallTracker(
        zones_path=str(PROJECT_ROOT / "config" / "zones.json"),
        model_path=cfg["tracking_model"],
        confidence=float(cfg.get("tracking_confidence", 0.5)),
        reid_window=int(cfg.get("reid_window", 30)),
        camera_id=cam_id,
        device=device,
    )
    log.info("FootfallTracker ready.")

    heatmap = HeatmapModule(
        zones_path=str(PROJECT_ROOT / "config" / "zones.json"),
        frame_width=fw,
        frame_height=fh,
        fps=fps_target,
        colormap_name=cfg.get("heatmap_colormap", "JET"),
        opacity=float(cfg.get("heatmap_opacity", 0.40)),
        decay=float(cfg.get("heatmap_decay", 0.998)),
        export_interval_minutes=float(cfg.get("heatmap_export_interval_minutes", 5)),
        heatmap_dir=str(PROJECT_ROOT / cfg.get("heatmap_dir", "data/outputs/heatmaps")),
        track_loss_threshold=int(cfg.get("track_loss_threshold", 15)),
    )
    log.info("HeatmapModule ready.")

    assist_detector = AssistanceDetector(
        pose_model_path=cfg["pose_model"],
        det_model_path=cfg["det_model"],
        zones_path=str(PROJECT_ROOT / "config" / "zones.json"),
        camera_id=cam_id,
        device=device,
        stop_threshold_seconds=float(cfg.get("prolonged_stop_seconds", 45)),
        stop_radius_px=int(cfg.get("stop_radius_px", 50)),
        raised_hand_conf=float(cfg.get("raised_hand_conf", 0.50)),
        raised_frames_req=int(cfg.get("raised_frames_req", 2)),
        mobility_aid_iou=float(cfg.get("mobility_aid_iou", 0.10)),
        cooldown_seconds=float(cfg.get("assistance_cooldown", 120)),
        alert_colours={
            k: tuple(v)
            for k, v in cfg.get("alert_colours", {}).items()
        },
    )
    log.info("AssistanceDetector ready.")

    # ── BillingDetector ───────────────────────────────────────────────────────
    billing_detector = BillingDetector(
        model_path=str(PROJECT_ROOT / cfg.get("billing_model", "models/billing_yolov8.pt")),
        zones_path=str(PROJECT_ROOT / "config" / "zones.json"),
        prices=cfg.get("product_prices", {}),
        confidence=float(cfg.get("billing_confidence", 0.50)),
        device=device,
        camera_id=cam_id,
        confirm_frames=int(cfg.get("billing_confirm_frames", 8)),
    )
    # Inject into shared state so Flask /api/billing/* endpoints can access them.
    # init_app() already stored a reference to this dict, so no re-init needed.
    state["billing_detector"] = billing_detector
    state["event_logger"]     = event_logger
    log.info("BillingDetector ready (enabled=%s).", billing_detector._enabled)

    # ── Video output writer ───────────────────────────────────────────────────
    out_dir  = PROJECT_ROOT / cfg.get("output_dir", "data/outputs")
    out_name = f"{cam_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
    writer   = cv2.VideoWriter(
        str(out_dir / out_name),
        cv2.VideoWriter_fourcc(*"XVID"),
        fps_target,
        (fw, fh),
    )

    # ── Open video (skipped in dashboard-only mode) ──────────────────────────
    if no_video:
        log.info("video_source is null — running in dashboard-only mode.")
        log.info("Use http://localhost:%s to upload images or start auto-demo.", cfg.get("api_port", 5000))
        cap = None
    else:
        if not is_cam and not pathlib.Path(video_source).exists():
            log.error("Video not found: %s", video_source)
            log.error("Place a video at  data/raw_videos/sample.mp4  and retry.")
            sys.exit(1)
        cap = open_capture(video_source)
        log.info("Pipeline started — video: %s", video_source)

    state["start_time"] = datetime.utcnow()
    frame_interval = 1.0 / fps_target
    last_t         = time.time()

    # ── Frame loop (skipped in dashboard-only mode) ──────────────────────────
    try:
        while cap is not None and not state["stop_flag"]:
            ret, frame = read_frame(cap, video_source, fw, fh)
            if not ret:
                if not is_cam:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                # Attempt reconnect (handles network drops); EOF just exits
                log.info("Frame read failed — attempting reconnect …")
                cap.release()
                for attempt in range(1, 4):
                    time.sleep(3)
                    cap = cv2.VideoCapture(video_source)
                    if cap.isOpened():
                        log.info("Reconnected (attempt %d).", attempt)
                        break
                else:
                    log.info("End of video or unrecoverable read failure.")
                    break
                continue

            state["frame_count"] += 1
            now = time.time()

            # ── Frame-rate throttle ───────────────────────────────────────────
            elapsed = now - last_t
            if elapsed < frame_interval:
                # Drop frame — CV stage is ahead of target rate
                continue
            last_t = now

            # ── Stage 2a: OOS detection ───────────────────────────────────────
            if oos_detector is not None:
                frame, oos_events = oos_detector.process(frame)
                for ev in oos_events:
                    if event_logger.log_oos(ev):
                        state["oos_count"] += 1
                        log.info("OOS alert — zone '%s' conf=%.2f", ev.zone, ev.confidence)
                    state["mem_oos"].appendleft({
                        "zone": ev.zone,
                        "confidence": round(ev.confidence, 3),
                        "camera_id": ev.camera_id,
                        "created_at": ev.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    })

            # ── Stage 2b: Footfall tracking ───────────────────────────────────
            frame, footfall_events = tracker.process(frame)
            for ev in footfall_events:
                event_logger.log_footfall(ev)
                if ev.direction == "entry":
                    state["entry_count"] += 1
                else:
                    state["exit_count"] += 1
                state["mem_footfall"].appendleft({
                    "zone": ev.zone, "direction": ev.direction,
                    "track_id": ev.track_id, "camera_id": ev.camera_id,
                    "created_at": ev.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                })

            # Build track list for heatmap + assist
            track_boxes: list = []
            if hasattr(tracker, "_tracks"):
                for tid, ts in tracker._tracks.items():
                    cx, cy = ts.centroid
                    r = 40  # approximate half-width when bbox not stored
                    track_boxes.append((tid, cx-r, cy-r, cx+r, cy+r))

            # ── Stage 2c: Heatmap / dwell ─────────────────────────────────────
            frame, dwell_records = heatmap.process(frame, track_boxes)
            for rec in dwell_records:
                if event_logger.log_dwell(rec):
                    state["dwell_count"] += 1
                state["mem_dwell"].appendleft({
                    "zone": rec.zone, "track_id": rec.track_id,
                    "dwell_seconds": round(rec.dwell_seconds, 2),
                    "created_at": rec.exit_at.strftime("%Y-%m-%d %H:%M:%S"),
                })

            # ── Stage 2d: Assistance detection ───────────────────────────────
            frame, assist_alerts = assist_detector.process(frame, track_boxes)
            banners = []
            for al in assist_alerts:
                if event_logger.log_assistance(al):
                    state["assistance_count"] += 1
                    log.info(
                        "Assistance alert — track %d zone '%s' reason '%s'",
                        al.track_id, al.zone, al.reason,
                    )
                banners.append(
                    f"  ID {al.track_id}  "
                    f"[{al.reason.replace('_', ' ').upper()}]  "
                    f"Zone: {al.zone}  — Staff attention needed"
                )
                state["mem_alerts"].appendleft({
                    "zone": al.zone, "track_id": al.track_id,
                    "reason": al.reason,
                    "keypoint_confidence": round(al.keypoint_confidence, 3),
                    "camera_id": al.camera_id,
                    "created_at": al.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                })
            state["active_banners"] = banners

            # ── Stage 3: HUD overlay ──────────────────────────────────────────
            # Stage 2e: Self-checkout billing
            frame, _, _ = billing_detector.process(frame)

            draw_hud(frame, state, line_y)
            _ok_j, _buf_j = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if _ok_j:
                state['latest_jpeg'] = _buf_j.tobytes()

            # ── Write to disk ─────────────────────────────────────────────────
            writer.write(frame)

            # ── Display ───────────────────────────────────────────────────────
            if display:
                cv2.imshow("Retail Analytics CV  |  Q to quit", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    log.info("User quit.")
                    break

            # Log progress every 100 frames
            if state["frame_count"] % 100 == 0:
                log.info(
                    "Frame %d | IN:%d OUT:%d OOS:%d Dwell:%d Assist:%d",
                    state["frame_count"],
                    state["entry_count"], state["exit_count"],
                    state["oos_count"], state["dwell_count"],
                    state["assistance_count"],
                )

    except KeyboardInterrupt:
        log.info("KeyboardInterrupt — shutting down.")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    finally:
        if cap is not None:
            cap.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()
        heatmap.stop()
        heatmap.save_snapshots()
        if db:
            db.close()

        log.info("=" * 60)
        log.info("SESSION SUMMARY")
        log.info("  Frames processed : %d", state["frame_count"])
        log.info("  Entries          : %d", state["entry_count"])
        log.info("  Exits            : %d", state["exit_count"])
        log.info("  OOS alerts       : %d", state["oos_count"])
        log.info("  Dwell records    : %d", state["dwell_count"])
        log.info("  Assist alerts    : %d", state["assistance_count"])
        log.info("  Bills completed  : %d", len(billing_detector.completed_bills))
        log.info("  Output video     : %s", out_dir / out_name)
        log.info(event_logger.summary())
        log.info("=" * 60)

    # Keep Flask alive so the dashboard remains browsable after the video ends.
    # Skipped when the pipeline was stopped via POST /api/stop (stop_flag=True).
    if not state.get("stop_flag"):
        try:
            input(
                "\n[INFO] Video complete. Dashboard is live at "
                f"http://localhost:{cfg.get('api_port', 5000)}\n"
                "[INFO] Press ENTER to stop the server and exit ... "
            )
        except (EOFError, KeyboardInterrupt):
            pass  # non-interactive shell or Ctrl-C — just exit cleanly


if __name__ == "__main__":
    main()