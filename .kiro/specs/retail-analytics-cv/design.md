# Design Document — Retail Analytics CV

## Overview

The Retail Shelf, Footfall & Customer Assistance Analytics System is a Python modular pipeline that ingests live or recorded CCTV footage and derives four categories of retail intelligence:

- **Out-of-Stock (OOS) detection** — locates empty shelf gaps frame-by-frame.
- **Footfall counting** — counts customer entries and exits across zone boundary lines.
- **Dwell-time heatmapping** — accumulates time-in-zone and renders spatial heatmap overlays.
- **Customer-assistance detection** — flags mobility-aid users, prolonged stationary stops, and raised-hand gestures.

Events are written to MySQL with cooldown-based duplicate suppression and exposed through a Flask REST API for PowerBI dashboard consumption.

The system is delivered inside the `Retail_Analytics_CV/` workspace folder.

---

## Architecture

The pipeline consists of four sequential stages, each implemented as an independent Python module. Frames flow from the ingestion stage through three parallel CV stages and then into the persistence and API layer.

```mermaid
flowchart TD
    subgraph Ingestion["Stage 1 — Video Ingestion (main.py)"]
        VC[OpenCV VideoCapture]
        FR[Frame-rate throttle]
        RC[Reconnect logic ×3]
    end

    subgraph CV["Stage 2 — Computer Vision (src/vision/)"]
        DT[detector.py\nYOLOv8 OOS]
        TR[tracker.py\nYOLOv8 + ByteTrack]
        HM[heatmap.py\nDwell accumulator]
        AD[assistance_detector.py\nYOLOv8-Pose]
    end

    subgraph DB["Stage 3 — Persistence (src/database/)"]
        DBC[db_connector.py\nMySQL + backoff]
        LG[logger.py\nCooldown suppression]
    end

    subgraph API["Stage 4 — REST API (src/api/app.py)"]
        FL[Flask endpoints]
    end

    CFG[config/config.yaml] --> Ingestion
    ZJ[config/zones.json] --> TR
    ZJ --> HM
    ZJ --> AD

    VC --> FR --> RC
    RC --> DT
    RC --> TR
    RC --> HM
    RC --> AD

    DT -- OOS event --> LG
    TR -- Footfall event --> LG
    HM -- Dwell record --> LG
    AD -- Assistance alert --> LG

    LG --> DBC --> MySQL[(MySQL)]
    MySQL --> FL
```

**Key design decisions:**

| Decision | Choice | Rationale |
|---|---|---|
| Tracking algorithm | ByteTrack (Ultralytics built-in) | No extra dependency; stable track IDs across occlusions |
| DB driver | PyMySQL (pure-Python) | Zero compiled extensions; easy pip install |
| Hot-reload mechanism | `watchdog` file-watcher thread | Sub-second detection of `zones.json` changes without polling overhead |
| Pose model | `yolov8n-pose.pt` (COCO 17-keypoint) | Lightweight; runs at real-time rates on CPU |
| Mobility-aid detection | YOLOv8n COCO class 61 (wheelchair) + custom `walker` class | COCO already includes wheelchair; walker added via fine-tuning |

---

## Components and Interfaces

### 1. `main.py` — Pipeline Entry Point

Responsibilities:
- Load `config/config.yaml` (exit non-zero on missing required key).
- Instantiate all CV components and the DB connector.
- Open `VideoCapture`; apply frame-rate throttling by measuring wall-clock elapsed time.
- Dispatch each decoded BGR frame to all active CV components.
- Handle `KeyboardInterrupt` and API stop-signal: release `VideoCapture`, log session summary.
- Reconnect loop: on frame-read failure, attempt `VideoCapture.open()` up to 3 times with 3-second waits.

```python
# Simplified frame dispatch loop
while True:
    ret, frame = cap.read()
    if not ret:
        frame = reconnect(cap, source, retries=3, wait=3)
    annotated = frame.copy()
    for component in [detector, tracker, heatmap_mod, assist_detector]:
        annotated = component.process(annotated)
    writer.write(annotated)
```

### 2. `src/vision/detector.py` — OOS Detector

**Interface:**

```python
class OOSDetector:
    def __init__(self, model_path: str, confidence: float, device: str): ...
    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[OOSEvent]]: ...
```

- Loads the custom YOLOv8 weights at construction; raises `RuntimeError` if the file is absent.
- Filters results to class `empty_shelf` and confidence ≥ threshold.
- Returns the annotated frame and a list of `OOSEvent` dataclass instances.
- Target latency: ≤ 200 ms per frame on the reference hardware.

**OOSEvent dataclass:**

```python
@dataclass
class OOSEvent:
    zone: str
    bbox: tuple[int, int, int, int]   # x, y, w, h
    confidence: float
    camera_id: str
    timestamp: datetime               # UTC
```

### 3. `src/vision/tracker.py` — Footfall Tracker

**Interface:**

```python
class FootfallTracker:
    def __init__(self, zones_path: str, model_path: str, confidence: float, reid_window: int): ...
    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[FootfallEvent]]: ...
    def reload_zones(self): ...        # called by file-watcher thread
```

- Calls `model.track(frame, tracker='bytetrack.yaml', persist=True, classes=[0])` — class 0 = person.
- For each tracked person, computes centroid and checks boundary-line crossing via signed-line equation.
- Maintains a `dict[int, str]` mapping track ID → last-seen side; emits a `FootfallEvent` on side change.
- Re-identification window: if a track ID disappears and re-appears within `reid_window` frames on the same side, no double-count is recorded.
- `reload_zones()` is thread-safe (uses `threading.Lock`).

**FootfallEvent dataclass:**

```python
@dataclass
class FootfallEvent:
    zone: str
    direction: str    # "entry" | "exit"
    track_id: int
    camera_id: str
    timestamp: datetime
```

**Boundary-line crossing detection:**

Given line endpoints P1 and P2, the signed distance for centroid C is:

```
sign = (P2.x - P1.x) * (C.y - P1.y) - (P2.y - P1.y) * (C.x - P1.x)
```

A crossing is detected when `sign` changes polarity between consecutive frames for the same track ID.

### 4. `src/vision/heatmap.py` — Dwell-Time & Heatmap Module

**Interface:**

```python
class HeatmapModule:
    def __init__(self, zones_path: str, config: dict): ...
    def process(self, frame: np.ndarray, tracks: list[Track]) -> np.ndarray: ...
    def flush_dwell(self, track_id: int, zone: str) -> DwellRecord | None: ...
    def save_snapshot(self): ...
```

- Maintains a `dict[str, np.ndarray]` of float32 heatmap grids (one per zone, same pixel dimensions as frame).
- On each frame, for each tracked person inside a zone polygon (`cv2.pointPolygonTest`), increments the grid cell at the centroid and accumulates elapsed seconds.
- When a track exits or is lost, emits a `DwellRecord` and resets accumulator.
- Applies `cv2.applyColorMap` + `cv2.addWeighted` for overlay blending.
- Background thread saves PNG snapshots to `data/outputs/heatmaps/` at the configured interval.

**DwellRecord dataclass:**

```python
@dataclass
class DwellRecord:
    zone: str
    track_id: int
    dwell_seconds: float
    entry_at: datetime
    exit_at: datetime
```

### 5. `src/vision/assistance_detector.py` — Customer Assistance Detector

**Interface:**

```python
class AssistanceDetector:
    def __init__(self, pose_model_path: str, det_model_path: str, config: dict, zones_path: str): ...
    def process(self, frame: np.ndarray, tracks: list[Track]) -> tuple[np.ndarray, list[AssistanceAlert]]: ...
```

**Detection rules (COCO 17-keypoint layout):**

| Keypoint index | Joint |
|---|---|
| 5 | Left shoulder |
| 6 | Right shoulder |
| 9 | Left wrist |
| 10 | Right wrist |

- **raised_hand**: wrist keypoint y-coordinate < shoulder keypoint y-coordinate (image origin = top-left) for the same side, in two or more consecutive frames, with keypoint confidence ≥ 0.50.
- **mobility_aid**: IoU between person bounding box and a detected `wheelchair` (COCO class 61) or `walker` bounding box ≥ 0.10.
- **prolonged_stop**: track centroid stays within 50-pixel radius of initial position for ≥ 45 consecutive seconds while inside a zone polygon.
- Cooldown suppression per `(track_id, reason)` pair using configurable window (default 120 s).

**AssistanceAlert dataclass:**

```python
@dataclass
class AssistanceAlert:
    track_id: int
    zone: str
    reason: str    # "mobility_aid" | "prolonged_stop" | "raised_hand"
    keypoint_confidence: float
    camera_id: str
    timestamp: datetime
```

### 6. `src/database/db_connector.py` — DB Connector

**Interface:**

```python
class DBConnector:
    def __init__(self, config: dict): ...
    def execute_insert(self, sql: str, params: tuple) -> int: ...    # returns lastrowid
    def execute_select(self, sql: str, params: tuple) -> list[dict]: ...
    def execute_update(self, sql: str, params: tuple) -> int: ...    # returns rowcount
    def close(self): ...
```

- Opens a persistent connection via `PyMySQL`; on `OperationalError`, retries up to 3 times with exponential backoff (1 s, 2 s, 4 s).
- All `execute_*` methods use parameterised queries (`%s` placeholders) — no string interpolation.
- Verifies schema on startup by executing `schema.sql` with `CREATE TABLE IF NOT EXISTS`.

### 7. `src/database/logger.py` — Event Logger

**Interface:**

```python
class EventLogger:
    def __init__(self, db: DBConnector, cooldowns: dict): ...
    def log_oos(self, event: OOSEvent): ...
    def log_footfall(self, event: FootfallEvent): ...
    def log_dwell(self, record: DwellRecord): ...
    def log_assistance(self, alert: AssistanceAlert): ...
```

- Maintains an in-memory `dict[(type, location), last_written_time]` for cooldown enforcement.
- Before each write: checks elapsed time since last write for the same `(alert_type, zone)` key.
- If within the cooldown window, discards the event without a DB write.

### 8. `src/api/app.py` — Flask REST API

**Endpoints:**

| Method | Path | Query params | Description |
|---|---|---|---|
| GET | `/api/oos-alerts` | `zone`, `start_time`, `end_time` | Returns JSON array of OOS alerts |
| GET | `/api/footfall` | `zone`, `direction`, `start_time`, `end_time` | Returns JSON array of footfall logs |
| GET | `/api/dwell` | `zone`, `date` | Returns JSON array of dwell summaries per zone |
| GET | `/api/assistance-alerts` | `zone`, `reason`, `start_time`, `end_time` | Returns JSON array of assistance alerts |
| POST | `/api/stop` | — | Signals pipeline shutdown |

- Returns HTTP 400 with `{"error": "<description>"}` on invalid parameter values.
- Runs in a daemon thread alongside the pipeline; host/port/debug driven from `config.yaml`, defaulting to `0.0.0.0:5000`.

### 9. `src/database/schema.sql` and `dashboard/views.sql`

Schema and views are plain SQL files executed at startup and during BI setup respectively. See the Data Models section for column definitions.

### 10. `config/zones.json` Hot-Reload

A background daemon thread (using the `watchdog` library or `os.path.getmtime` polling at 5-second intervals) watches `zones.json` for modifications. On change detection, it acquires a `threading.Lock` and calls `reload_zones()` on `FootfallTracker`, `HeatmapModule`, and `AssistanceDetector` simultaneously.

---

## Data Models

### MySQL Tables (`src/database/schema.sql`)

```sql
CREATE TABLE IF NOT EXISTS oos_alerts (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    zone        VARCHAR(100)   NOT NULL,
    bbox_x      INT            NOT NULL,
    bbox_y      INT            NOT NULL,
    bbox_w      INT            NOT NULL,
    bbox_h      INT            NOT NULL,
    confidence  FLOAT          NOT NULL,
    camera_id   VARCHAR(100)   NOT NULL,
    created_at  DATETIME       NOT NULL,
    INDEX idx_oos_zone (zone),
    INDEX idx_oos_ts   (created_at)
);

CREATE TABLE IF NOT EXISTS footfall_logs (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    zone        VARCHAR(100)                NOT NULL,
    direction   ENUM('entry','exit')        NOT NULL,
    track_id    INT                         NOT NULL,
    camera_id   VARCHAR(100)               NOT NULL,
    created_at  DATETIME                   NOT NULL,
    INDEX idx_fl_zone (zone),
    INDEX idx_fl_ts   (created_at)
);

CREATE TABLE IF NOT EXISTS dwell_records (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    zone            VARCHAR(100)   NOT NULL,
    track_id        INT            NOT NULL,
    dwell_seconds   FLOAT          NOT NULL,
    entry_at        DATETIME       NOT NULL,
    exit_at         DATETIME       NOT NULL,
    created_at      DATETIME       NOT NULL,
    INDEX idx_dr_zone (zone),
    INDEX idx_dr_ts   (created_at)
);

CREATE TABLE IF NOT EXISTS assistance_alerts (
    id                  INT AUTO_INCREMENT PRIMARY KEY,
    zone                VARCHAR(100)                                     NOT NULL,
    track_id            INT                                              NOT NULL,
    reason              ENUM('mobility_aid','prolonged_stop','raised_hand') NOT NULL,
    keypoint_confidence FLOAT                                            NOT NULL,
    camera_id           VARCHAR(100)                                    NOT NULL,
    created_at          DATETIME                                        NOT NULL,
    INDEX idx_aa_zone (zone),
    INDEX idx_aa_ts   (created_at)
);
```

### Aggregated Views (`dashboard/views.sql`)

```sql
CREATE OR REPLACE VIEW v_hourly_footfall AS
SELECT
    zone,
    DATE_FORMAT(created_at, '%Y-%m-%d %H:00:00') AS hour,
    direction,
    COUNT(*) AS crossing_count
FROM footfall_logs
GROUP BY zone, hour, direction;

CREATE OR REPLACE VIEW v_zone_dwell_summary AS
SELECT
    zone,
    AVG(dwell_seconds)   AS avg_dwell_seconds,
    MAX(dwell_seconds)   AS max_dwell_seconds,
    COUNT(*)             AS total_visits
FROM dwell_records
GROUP BY zone;

CREATE OR REPLACE VIEW v_oos_frequency AS
SELECT
    zone,
    DATE(created_at) AS date,
    COUNT(*)         AS alert_count
FROM oos_alerts
GROUP BY zone, date;

CREATE OR REPLACE VIEW v_assistance_summary AS
SELECT
    zone,
    DATE(created_at) AS date,
    reason,
    COUNT(*)         AS alert_count
FROM assistance_alerts
GROUP BY zone, date, reason;
```

### Configuration Files

**`config/config.yaml` (annotated skeleton):**

```yaml
# Video source — RTSP URL or local file path
video_source: "rtsp://camera1/stream"
camera_id: "cam_01"

# Frame processing rate (frames per second; 0 = unlimited)
target_fps: 10

# Model paths
oos_model: "models/oos_yolov8.pt"
tracking_model: "models/yolov8n.pt"
pose_model: "models/yolov8n-pose.pt"
det_model: "models/yolov8n.pt"      # for mobility-aid detection

# Confidence thresholds (default 0.5 if omitted)
oos_confidence: 0.5
tracking_confidence: 0.5
pose_confidence: 0.5

# GPU acceleration ("cpu" | "cuda:0" | "cuda:1" ...)
device: "cpu"

# Cooldown intervals (seconds)
oos_cooldown: 60
assistance_cooldown: 120

# Prolonged-stop threshold (seconds)
prolonged_stop_seconds: 45

# Heatmap settings
heatmap_save_interval_minutes: 5
heatmap_colormap: "JET"       # OpenCV colormap name
heatmap_opacity: 0.4

# Database credentials
db_host: "localhost"
db_port: 3306
db_name: "retail_analytics"
db_user: "retail_user"
db_password: "changeme"

# API settings
api_host: "0.0.0.0"
api_port: 5000
api_debug: false

# Output directory
output_dir: "data/outputs"
```

**`config/zones.json` (example):**

```json
{
  "zones": [
    {
      "name": "aisle_1",
      "polygon": [[100,200],[400,200],[400,600],[100,600]],
      "boundary_line": [[250,200],[250,600]]
    }
  ]
}
```

### Python Dataclasses Summary

All inter-component messages use typed dataclasses (no raw dicts), enabling static analysis and unit testing:

| Dataclass | Fields |
|---|---|
| `OOSEvent` | zone, bbox, confidence, camera_id, timestamp |
| `FootfallEvent` | zone, direction, track_id, camera_id, timestamp |
| `DwellRecord` | zone, track_id, dwell_seconds, entry_at, exit_at |
| `AssistanceAlert` | track_id, zone, reason, keypoint_confidence, camera_id, timestamp |
| `Track` | track_id, bbox, centroid, class_id |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Confidence threshold filtering

*For any* frame and any configured confidence threshold value T, every OOS event emitted by the Detector SHALL have a confidence score ≥ T, and no detection below T SHALL appear in the output event list.

**Validates: Requirements 2.1, 2.6**

---

### Property 2: Cooldown suppression — no duplicate writes within window

*For any* sequence of events of the same type and location, if two events arrive within the cooldown window, only the first SHALL be written to the database; the in-database count for that (type, location) pair SHALL equal the number of cooldown windows elapsed.

**Validates: Requirements 6.3**

---

### Property 3: Boundary-line crossing is direction-aware and non-duplicate

*For any* zone and tracked person, the total entry count minus the total exit count SHALL never exceed 1 and never be less than -1 (a person cannot be counted twice on the same side without crossing back), and direction SHALL be the complement of the previous crossing for that track ID.

**Validates: Requirements 3.2, 3.3**

---

### Property 4: Dwell record round-trip integrity

*For any* dwell record emitted for a track ID and zone, the record written to MySQL (retrieved via SELECT) SHALL contain identical `zone`, `track_id`, `dwell_seconds`, `entry_at`, and `exit_at` values to the emitted `DwellRecord` dataclass instance.

**Validates: Requirements 4.2, 6.1**

---

### Property 5: Assistance alert suppression per (track_id, reason)

*For any* stream of assistance events with the same track_id and reason within a cooldown window W, the number of rows inserted into `assistance_alerts` SHALL equal ⌈(number of events) / (events_per_window)⌉, never more.

**Validates: Requirements 5.5**

---

### Property 6: Raised-hand detection requires two consecutive frames

*For any* person track, an Assistance Alert with reason `raised_hand` SHALL be emitted if and only if the wrist-above-shoulder condition (wrist y < shoulder y, confidence ≥ 0.50) holds for two or more consecutive frames; a single-frame condition SHALL NOT produce an alert.

**Validates: Requirements 5.4**

---

### Property 7: Parameterised query safety

*For any* string value supplied as a database write parameter (zone name, camera ID, etc.), executing the write through `DBConnector` SHALL produce exactly one SQL statement with `%s` placeholders and SHALL never interpolate the value directly into the SQL string.

**Validates: Requirements 6.4**

---

### Property 8: Config round-trip — all loaded parameters preserved

*For any* valid `config.yaml` file, loading it via the Ingestion_Module's config loader and then reading back each key SHALL return the same typed value that was written, and no key SHALL be silently dropped or given a different default.

**Validates: Requirements 9.1, 9.4**

---

## Error Handling

| Failure scenario | Component | Behaviour |
|---|---|---|
| Model weights file absent | OOSDetector / AssistanceDetector | Raise `RuntimeError` with file path; pipeline does not start |
| Video source cannot be opened | Ingestion_Module | Log error with source identifier; exit with code 1 |
| Frame read failure mid-stream | Ingestion_Module | Retry `VideoCapture.open()` up to 3 times (3 s wait each); log fatal and stop after 3 failures |
| MySQL connection lost | DBConnector | Retry up to 3 times with exponential backoff (1 s, 2 s, 4 s); raise `ConnectionError` on third failure |
| Required config key missing | Ingestion_Module | Log descriptive error naming the missing key; exit with code 1 |
| Invalid API query parameter | Flask endpoint | Return HTTP 400 `{"error": "<description>"}` |
| zones.json parse error on hot-reload | File-watcher thread | Log error and retain the previous in-memory zone definitions |
| Keypoint confidence below threshold | AssistanceDetector | Skip raised-hand check for that keypoint; do not emit alert |
| GPU unavailable but device set to CUDA | OOSDetector | Fall back to CPU; log a warning |

---

## Testing Strategy

### Unit Tests

Unit tests cover pure functions and component logic in isolation, using mocks for all I/O.

**Coverage targets:**

| Module | Test focus |
|---|---|
| `detector.py` | Confidence filtering, event dataclass field population |
| `tracker.py` | Boundary-line crossing logic (signed-distance direction), re-ID window |
| `heatmap.py` | Zone polygon containment, dwell accumulation arithmetic, snapshot filename format |
| `assistance_detector.py` | Raised-hand condition (two-frame check, confidence threshold), IoU calculation, prolonged-stop timer |
| `logger.py` | Cooldown suppression logic (in-memory dict), event discard path |
| `db_connector.py` | Parameterised query construction, retry/backoff count |
| `app.py` | Parameter validation for each endpoint (valid, missing, out-of-range) |
| Config loader | Missing key detection, type coercion, default application |

**Edge cases to cover explicitly:**

- Empty frame (black image) → no detections emitted.
- Track centroid exactly on boundary line → no crossing emitted (boundary is strict).
- Cooldown window boundary (event at exactly T=0 and T=cooldown) → first event written, second suppressed, third written.
- `zones.json` with zero zones → tracker processes frame normally, no events emitted.
- Keypoint array shorter than expected (incomplete pose) → no raised-hand alert.

### Property-Based Tests

Property-based tests use **[Hypothesis](https://hypothesis.readthedocs.io/)** (Python), configured to run a minimum of **100 iterations** per property.

Each test is tagged with a comment in the following format:

```python
# Feature: retail-analytics-cv, Property N: <property_text>
```

**Property test mapping:**

| Property | Test file | Generator strategy |
|---|---|---|
| P1 — Confidence filtering | `tests/test_detector_props.py` | Generate random float confidence lists; threshold drawn from `floats(0.0, 1.0)` |
| P2 — Cooldown suppression | `tests/test_logger_props.py` | Generate event sequences with random inter-arrival times; cooldown from `integers(1, 300)` |
| P3 — Boundary-line crossing | `tests/test_tracker_props.py` | Generate random centroid trajectories crossing the line from either side |
| P4 — Dwell record round-trip | `tests/test_logger_props.py` | Generate random `DwellRecord` instances; write then read back via in-memory SQLite |
| P5 — Assistance alert suppression | `tests/test_logger_props.py` | Generate streams of assistance alerts with varying inter-arrival times |
| P6 — Raised-hand two-frame check | `tests/test_assistance_props.py` | Generate pose keypoint sequences of length 1–10 with wrist-above condition toggling |
| P7 — Parameterised query safety | `tests/test_db_connector_props.py` | Generate arbitrary strings (including SQL metacharacters) as parameter values |
| P8 — Config round-trip | `tests/test_config_props.py` | Generate valid YAML dicts with all required keys; write to temp file; load and compare |

### Integration Tests

Integration tests use a local MySQL instance (or `pytest-mysql` fixture) and representative video clips from `data/raw_videos/`.

- Three example clips: empty-shelf visible, person crossing boundary, person holding up hand.
- Verify that events appear in MySQL within one cooldown window after the frame is processed.
- Verify Flask endpoint responses against known DB state.

### Test File Layout

```
tests/
├── unit/
│   ├── test_detector.py
│   ├── test_tracker.py
│   ├── test_heatmap.py
│   ├── test_assistance.py
│   ├── test_logger.py
│   ├── test_db_connector.py
│   └── test_api.py
├── property/
│   ├── test_detector_props.py
│   ├── test_tracker_props.py
│   ├── test_logger_props.py
│   ├── test_assistance_props.py
│   ├── test_db_connector_props.py
│   └── test_config_props.py
└── integration/
    └── test_pipeline_integration.py
```

**Run unit + property tests (single execution, no watch mode):**

```
pytest tests/unit tests/property --tb=short
```
