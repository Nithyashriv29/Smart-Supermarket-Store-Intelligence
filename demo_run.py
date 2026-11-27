"""
demo_run.py  —  Retail Analytics CV  (self-contained, no MySQL / Flask / project modules)
=========================================================================================
Reads  data/raw_videos/sample.mp4  and runs three analytics features in a single window:

  1. Footfall counter  — entry / exit counts across a configurable horizontal line.
  2. Dwell-time heatmap — cumulative per-pixel heat blended onto every frame.
  3. Assistance detection — flags raised-hand gestures (wrist above shoulder, >= 2
     consecutive frames, keypoint confidence >= 0.50) and prolonged stationary stops
     (centroid stays within STOP_RADIUS_PX pixels for > STOP_THRESHOLD_S seconds).

Dependencies (pip install):
    ultralytics   opencv-python   numpy

Models downloaded automatically by Ultralytics on first run:
    yolov8n.pt        — person detection + ByteTrack tracking
    yolov8n-pose.pt   — 17-keypoint COCO pose estimation

Controls:
    q  or  ESC  — quit
"""

import time
import math
import pathlib
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# ── CONFIGURATION  (edit these values to suit your footage) ─────────────────
# ---------------------------------------------------------------------------

VIDEO_PATH        = "data/raw_videos/sample.mp4"

# Fraction of frame height where the counting line sits (0.0 = top, 1.0 = bottom)
LINE_Y_FRACTION   = 0.65

# Heatmap
HEATMAP_COLORMAP  = cv2.COLORMAP_JET   # any cv2.COLORMAP_* constant
HEATMAP_OPACITY   = 0.40               # 0.0 (invisible) – 1.0 (fully opaque)
HEATMAP_DECAY     = 0.998              # multiply heat grid by this each frame (1.0 = no decay)

# Assistance – raised hand
RAISED_HAND_CONF  = 0.50               # minimum keypoint confidence
RAISED_FRAMES_REQ = 2                  # consecutive frames wrist must be above shoulder

# Assistance – prolonged stop
STOP_THRESHOLD_S  = 5.0               # seconds stationary before alert
STOP_RADIUS_PX    = 50                # pixel radius within which centroid is "stationary"

# Display
WINDOW_TITLE      = "Retail Analytics CV  |  press Q to quit"
DISPLAY_FPS_TARGET = 30               # cap display rate; set 0 to run as fast as possible

# Models
DET_MODEL_NAME    = "yolov8n.pt"
POSE_MODEL_NAME   = "yolov8n-pose.pt"

# COCO 17-keypoint indices
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_WRIST,    KP_R_WRIST    = 9, 10

# Colours (BGR)
COL_LINE         = (0,   220,  0)
COL_BOX_NORMAL   = (0,   200, 255)
COL_BOX_ALERT    = (0,    30, 255)
COL_TEXT_BG      = (20,   20,  20)
COL_WHITE        = (255, 255, 255)
COL_YELLOW       = (0,   220, 220)
COL_ENTRY        = (0,   255, 100)
COL_EXIT         = (0,    80, 255)

# ---------------------------------------------------------------------------
# ── DATA STRUCTURES ──────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

@dataclass
class TrackState:
    """Per-track mutable state kept across frames."""
    track_id:      int
    last_centroid: tuple           # (cx, cy)
    last_side:     int             # +1 above line, -1 below line, 0 unknown
    # Prolonged-stop
    stop_anchor:   tuple  = None   # centroid when person first went stationary
    stop_start_t:  float  = None   # wall-clock time the stationary period began
    # Raised-hand
    rh_consec:     int    = 0      # consecutive frames with wrist-above-shoulder
    # Alert state (suppresses repeated banner flicker)
    alerted_stop:  bool   = False
    alerted_hand:  bool   = False


# ---------------------------------------------------------------------------
# ── HELPER FUNCTIONS ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def centroid_of_box(x1: float, y1: float, x2: float, y2: float) -> tuple:
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def side_of_line(cy: int, line_y: int) -> int:
    """Returns +1 if the centroid is above the line, -1 if below."""
    return 1 if cy < line_y else -1


def iou(b1, b2) -> float:
    """Axis-aligned IoU between two (x1,y1,x2,y2) boxes."""
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / (a1 + a2 - inter)


def put_text_with_bg(img, text, origin, font_scale=0.55, thickness=1,
                     text_color=COL_WHITE, bg_color=COL_TEXT_BG, padding=4):
    """Draws text with a solid background rectangle for legibility."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    cv2.rectangle(img, (x - padding, y - th - padding),
                  (x + tw + padding, y + bl + padding), bg_color, -1)
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_alert_banner(img, messages: list[str], h: int, w: int):
    """Draws a stacked alert banner at the top of the frame."""
    if not messages:
        return
    banner_h = 28 * len(messages) + 8
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    for i, msg in enumerate(messages):
        cv2.putText(img, msg, (10, 24 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, COL_YELLOW, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# ── MAIN DEMO ────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def run():
    # ── Resolve paths ────────────────────────────────────────────────────────
    script_dir = pathlib.Path(__file__).parent.resolve()
    video_path = script_dir / VIDEO_PATH

    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        print("  Place a sample video at  data/raw_videos/sample.mp4  and re-run.")
        sys.exit(1)

    # ── Load models ──────────────────────────────────────────────────────────
    print("[INFO] Loading detection model …")
    det_model  = YOLO(DET_MODEL_NAME)   # auto-downloads if absent
    print("[INFO] Loading pose model …")
    pose_model = YOLO(POSE_MODEL_NAME)
    print("[INFO] Models ready.")

    # ── Open video ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        sys.exit(1)

    vid_w, vid_h = 1280, 720          # fixed output resolution for smooth demo playback
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    line_y = int(vid_h * LINE_Y_FRACTION)

    print(f"[INFO] Video resized to {vid_w}x{vid_h}  @{vid_fps:.1f} fps")
    print(f"[INFO] Counting line at y={line_y}  (LINE_Y_FRACTION={LINE_Y_FRACTION})")

    # ── State ────────────────────────────────────────────────────────────────
    # Heatmap accumulator (float32, single channel, same size as frame)
    heat_grid = np.zeros((vid_h, vid_w), dtype=np.float32)

    # Footfall counters
    entry_count = 0
    exit_count  = 0

    # Per-track state
    tracks: dict[int, TrackState] = {}

    # Set of track IDs whose stop / hand alerts are currently active (for banner)
    active_stop_ids: set[int] = set()
    active_hand_ids: set[int] = set()

    # Frame timing
    frame_interval = (1.0 / DISPLAY_FPS_TARGET) if DISPLAY_FPS_TARGET > 0 else 0.0
    last_frame_t   = 0.0

    # ── Frame loop ───────────────────────────────────────────────────────────
    print("[INFO] Starting pipeline — press Q or ESC in the window to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video.")
            break

        frame = cv2.resize(frame, (vid_w, vid_h))
        now = time.time()

        # ── 1. Detection + ByteTrack tracking ────────────────────────────────
        # track only class 0 (person)
        det_results = det_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            verbose=False,
        )

        boxes_data = []  # list of (track_id, x1,y1,x2,y2, cx,cy)
        if det_results and det_results[0].boxes is not None:
            for box in det_results[0].boxes:
                if box.id is None:
                    continue
                tid   = int(box.id.item())
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                cx,cy = centroid_of_box(x1,y1,x2,y2)
                boxes_data.append((tid, x1, y1, x2, y2, cx, cy))

        # ── 2. Pose estimation ────────────────────────────────────────────────
        pose_results = pose_model(frame, verbose=False)
        # Build list of (kp_array[17,3], bbox_xyxy) where kp_array[:,2] = confidence
        pose_people = []
        if pose_results and pose_results[0].keypoints is not None:
            kps   = pose_results[0].keypoints.data.cpu().numpy()   # (N,17,3)
            pboxes = pose_results[0].boxes.xyxy.cpu().numpy()       # (N,4)
            for i in range(len(kps)):
                pose_people.append((kps[i], pboxes[i]))

        # ── 3. Update heat grid ───────────────────────────────────────────────
        heat_grid *= HEATMAP_DECAY
        for (tid, x1,y1,x2,y2, cx,cy) in boxes_data:
            # Gaussian splat centred on (cx,cy), radius ~ half box width
            radius = max(10, (x2-x1)//3)
            x_lo = max(0, cx-radius); x_hi = min(vid_w, cx+radius+1)
            y_lo = max(0, cy-radius); y_hi = min(vid_h, cy+radius+1)
            yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
            dist2  = (xx-cx)**2 + (yy-cy)**2
            splat  = np.exp(-dist2 / (2*(radius/2)**2)).astype(np.float32)
            heat_grid[y_lo:y_hi, x_lo:x_hi] += splat

        # ── 4. Footfall counting & assistance per track ───────────────────────
        active_stop_ids.clear()
        active_hand_ids.clear()
        seen_ids = set()

        for (tid, x1,y1,x2,y2, cx,cy) in boxes_data:
            seen_ids.add(tid)
            if tid not in tracks:
                tracks[tid] = TrackState(
                    track_id=tid,
                    last_centroid=(cx,cy),
                    last_side=side_of_line(cy, line_y),
                )
            st = tracks[tid]

            # ── 4a. Footfall crossing ─────────────────────────────────────────
            current_side = side_of_line(cy, line_y)
            if st.last_side != 0 and current_side != st.last_side:
                if current_side == -1:          # moved from above → below  = exit
                    exit_count += 1
                else:                           # moved from below → above  = entry
                    entry_count += 1
            st.last_side     = current_side
            st.last_centroid = (cx, cy)

            # ── 4b. Prolonged-stop detection ──────────────────────────────────
            if st.stop_anchor is None:
                st.stop_anchor  = (cx, cy)
                st.stop_start_t = now
                st.alerted_stop = False
            else:
                ax, ay = st.stop_anchor
                dist = math.hypot(cx - ax, cy - ay)
                if dist <= STOP_RADIUS_PX:
                    elapsed = now - st.stop_start_t
                    if elapsed >= STOP_THRESHOLD_S:
                        active_stop_ids.add(tid)
                        st.alerted_stop = True
                else:
                    # Person moved — reset anchor
                    st.stop_anchor  = (cx, cy)
                    st.stop_start_t = now
                    st.alerted_stop = False

            # ── 4c. Raised-hand detection (via nearest pose bbox) ─────────────
            best_pose = None
            best_iou  = 0.0
            for (kps, pbox) in pose_people:
                person_box = (x1,y1,x2,y2)
                score = iou(person_box, tuple(pbox.astype(int)))
                if score > best_iou:
                    best_iou  = score
                    best_pose = kps

            raised = False
            if best_pose is not None and best_iou > 0.10:
                # Check left side: wrist (9) above shoulder (5)
                l_sh_conf  = best_pose[KP_L_SHOULDER][2]
                l_wr_conf  = best_pose[KP_L_WRIST][2]
                l_raised   = (best_pose[KP_L_WRIST][1]   < best_pose[KP_L_SHOULDER][1] and
                              l_sh_conf >= RAISED_HAND_CONF and l_wr_conf >= RAISED_HAND_CONF)
                # Check right side: wrist (10) above shoulder (6)
                r_sh_conf  = best_pose[KP_R_SHOULDER][2]
                r_wr_conf  = best_pose[KP_R_WRIST][2]
                r_raised   = (best_pose[KP_R_WRIST][1]   < best_pose[KP_R_SHOULDER][1] and
                              r_sh_conf >= RAISED_HAND_CONF and r_wr_conf >= RAISED_HAND_CONF)
                raised = l_raised or r_raised

            if raised:
                st.rh_consec += 1
            else:
                st.rh_consec = 0

            if st.rh_consec >= RAISED_FRAMES_REQ:
                active_hand_ids.add(tid)
                st.alerted_hand = True
            else:
                st.alerted_hand = False

        # Purge stale tracks (not seen this frame)
        for stale_id in list(tracks.keys()):
            if stale_id not in seen_ids:
                del tracks[stale_id]

        # ── 5. Build the display frame ────────────────────────────────────────
        display = frame.copy()

        # 5a. Heatmap overlay
        h_norm = cv2.normalize(heat_grid, None, 0, 255, cv2.NORM_MINMAX)
        h_u8   = h_norm.astype(np.uint8)
        h_col  = cv2.applyColorMap(h_u8, HEATMAP_COLORMAP)
        # Only show heat where it is non-trivial (avoids grey wash on cold areas)
        mask   = h_u8 > 5
        h_col[~mask] = 0
        cv2.addWeighted(display, 1.0, h_col, HEATMAP_OPACITY, 0, display)

        # 5b. Counting line
        cv2.line(display, (0, line_y), (vid_w, line_y), COL_LINE, 2)
        put_text_with_bg(display, "COUNTING LINE", (8, line_y - 6),
                         font_scale=0.45, text_color=COL_LINE, bg_color=(0,0,0))

        # 5c. Bounding boxes + per-track info
        for (tid, x1,y1,x2,y2, cx,cy) in boxes_data:
            is_alert = (tid in active_stop_ids) or (tid in active_hand_ids)
            colour   = COL_BOX_ALERT if is_alert else COL_BOX_NORMAL
            thickness = 2 if not is_alert else 3
            cv2.rectangle(display, (x1,y1), (x2,y2), colour, thickness)

            label = f"ID:{tid}"
            if tid in active_stop_ids:
                label += "  [STATIONARY]"
            if tid in active_hand_ids:
                label += "  [HAND RAISED]"
            put_text_with_bg(display, label, (x1, y1 - 6),
                             font_scale=0.48,
                             text_color=COL_YELLOW if is_alert else COL_WHITE)

            # Centroid dot
            cv2.circle(display, (cx,cy), 4, colour, -1)

        # 5d. Footfall counter panel (top-right)
        panel_x = vid_w - 220
        put_text_with_bg(display, f"  ENTRIES : {entry_count}",
                         (panel_x, 30), font_scale=0.65,
                         text_color=COL_ENTRY, bg_color=(0,50,0))
        put_text_with_bg(display, f"  EXITS   : {exit_count}",
                         (panel_x, 60), font_scale=0.65,
                         text_color=COL_EXIT,  bg_color=(0,0,50))
        put_text_with_bg(display, f"  IN-STORE: {max(0, entry_count - exit_count)}",
                         (panel_x, 90), font_scale=0.65,
                         text_color=COL_WHITE, bg_color=(40,40,40))

        # 5e. Alert banners
        banners = []
        for tid in sorted(active_stop_ids):
            st = tracks.get(tid)
            if st:
                dur = now - (st.stop_start_t or now)
                banners.append(f"  ID {tid}  PROLONGED STOP  {dur:.0f}s  —  Staff assistance needed")
        for tid in sorted(active_hand_ids):
            banners.append(f"  ID {tid}  RAISED HAND GESTURE  —  Customer requesting help")
        draw_alert_banner(display, banners, vid_h, vid_w)

        # 5f. Frame timestamp (bottom-left)
        ts = datetime.now().strftime("%H:%M:%S")
        put_text_with_bg(display, ts, (8, vid_h - 10), font_scale=0.45)

        # ── 6. Display ────────────────────────────────────────────────────────
        cv2.imshow(WINDOW_TITLE, display)

        # Throttle to DISPLAY_FPS_TARGET
        elapsed = time.time() - last_frame_t
        wait_ms = max(1, int((frame_interval - elapsed) * 1000))
        last_frame_t = time.time()

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord('q'), ord('Q'), 27):   # Q or ESC
            print("[INFO] User quit.")
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[SUMMARY]  Entries: {entry_count}  |  Exits: {exit_count}  "
          f"|  Net in-store: {max(0, entry_count - exit_count)}")


if __name__ == "__main__":
    run()
