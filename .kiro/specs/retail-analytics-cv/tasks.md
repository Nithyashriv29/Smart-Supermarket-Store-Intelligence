# Implementation Plan: Retail Analytics CV

## Overview

Implement a modular Python computer-vision pipeline inside `Retail_Analytics_CV/` that ingests CCTV footage and produces four categories of retail intelligence: OOS shelf-gap detection, footfall counting, dwell-time heatmapping, and customer-assistance detection. Events are persisted in MySQL with cooldown-based duplicate suppression and exposed via a Flask REST API.

The implementation follows the four-stage architecture: Video Ingestion → Computer Vision → Data Persistence → REST API / BI.

---

## Tasks

- [ ] 1. Set up project structure, shared dataclasses, and dependencies
  - Create all directories: `config/`, `data/datasets/`, `data/raw_videos/`, `data/outputs/heatmaps/`, `models/`, `src/vision/`, `src/database/`, `src/api/`, `dashboard/`, `tests/unit/`, `tests/property/`, `tests/integration/`
  - Create `src/__init__.py`, `src/vision/__init__.py`, `src/database/__init__.py`, `src/api/__init__.py`
  - Create `src/models.py` with all shared Python dataclasses: `OOSEvent`, `FootfallEvent`, `DwellRecord`, `AssistanceAlert`, `Track` — each with typed fields as specified in the design
  - Create `requirements.txt` listing: `ultralytics`, `opencv-python`, `pymysql`, `flask`, `numpy`, `watchdog`, `hypothesis`, `pytest`, `pyyaml`
  - Create `config/config.yaml` with all parameters fully documented with inline comments (video_source, camera_id, target_fps, model paths, confidence thresholds, device, cooldown intervals, prolonged_stop_seconds, heatmap settings, DB credentials, API settings, output_dir)
  - Create `config/zones.json` with one example zone entry (name, polygon, boundary_line)
  - _Requirements: 9.1, 9.2, 9.5, 10.1_

- [ ] 2. Implement database layer
  - [ ] 2.1 Create `src/database/schema.sql`
    - Define `oos_alerts`, `footfall_logs`, `dwell_records`, `assistance_alerts` tables using `CREATE TABLE IF NOT EXISTS`
    - Each table uses `INT AUTO_INCREMENT PRIMARY KEY`, `VARCHAR(100)` for zone/camera_id, correct ENUM types for direction/reason, `FLOAT` for confidence/dwell_seconds, `DATETIME` for timestamps
    - Add composite indexes on `zone` and `created_at` for each table
    - _Requirements: 6.5, 6.6, 8.1, 8.2, 8.3, 8.4_

  - [ ] 2.2 Create `dashboard/views.sql`
    - Define `v_hourly_footfall`, `v_zone_dwell_summary`, `v_oos_frequency`, `v_assistance_summary` using `CREATE OR REPLACE VIEW`
    - _Requirements: 8.5, 8.6, 8.7, 8.8_

  - [ ] 2.3 Implement `src/database/db_connector.py`
    - Implement `DBConnector.__init__` that opens a persistent PyMySQL connection using credentials from config dict and executes `schema.sql` via `CREATE TABLE IF NOT EXISTS`
    - Implement `execute_insert(sql, params) -> int` returning `lastrowid`
    - Implement `execute_select(sql, params) -> list[dict]`
    - Implement `execute_update(sql, params) -> int` returning `rowcount`
    - Implement `close()`
    - On `OperationalError`, retry up to 3 times with exponential backoff (1 s, 2 s, 4 s); raise `ConnectionError` on third failure
    - All queries MUST use `%s` placeholders — no string interpolation
    - _Requirements: 6.1, 6.2, 6.4, 6.6_

  - [ ]* 2.4 Write property test for parameterised query safety (Property 7)
    - **Property 7: Parameterised query safety**
    - **Validates: Requirements 6.4**
    - File: `tests/property/test_db_connector_props.py`
    - Use Hypothesis `text()` strategy (including SQL metacharacters) as parameter values; assert no interpolation occurs and query succeeds without syntax error
    - Tag: `# Feature: retail-analytics-cv, Property 7: Parameterised query safety`
    - Minimum 100 iterations

  - [ ] 2.5 Implement `src/database/logger.py`
    - Implement `EventLogger.__init__(db: DBConnector, cooldowns: dict)` initialising in-memory `dict[(type, location), last_written_time]`
    - Implement `log_oos(event: OOSEvent)`, `log_footfall(event: FootfallEvent)`, `log_dwell(record: DwellRecord)`, `log_assistance(alert: AssistanceAlert)`
    - Each method checks elapsed time since last write for the `(alert_type, zone)` key; if within cooldown, discard; otherwise write to DB and update the dict
    - _Requirements: 6.3, 3.7, 4.6, 5.6_

  - [ ]* 2.6 Write property test for cooldown suppression (Property 2)
    - **Property 2: Cooldown suppression — no duplicate writes within window**
    - **Validates: Requirements 6.3**
    - File: `tests/property/test_logger_props.py`
    - Generate event sequences with random inter-arrival times and cooldown drawn from `integers(1, 300)`; assert DB write count equals number of elapsed cooldown windows
    - Tag: `# Feature: retail-analytics-cv, Property 2: Cooldown suppression`
    - Minimum 100 iterations

  - [ ]* 2.7 Write property test for dwell record round-trip integrity (Property 4)
    - **Property 4: Dwell record round-trip integrity**
    - **Validates: Requirements 4.2, 6.1**
    - File: `tests/property/test_logger_props.py`
    - Generate random `DwellRecord` instances; write then read back via in-memory SQLite (or mock DB); assert all fields match exactly
    - Tag: `# Feature: retail-analytics-cv, Property 4: Dwell record round-trip integrity`
    - Minimum 100 iterations

- [ ] 3. Implement OOS detector
  - [ ] 3.1 Implement `src/vision/detector.py`
    - Implement `OOSDetector.__init__(model_path, confidence, device)`: load custom YOLOv8 weights; raise `RuntimeError` with file path if absent; move model to specified device (fall back to CPU with warning if CUDA unavailable)
    - Implement `process(frame) -> tuple[np.ndarray, list[OOSEvent]]`: run inference, filter to class `empty_shelf` and confidence ≥ threshold, populate `OOSEvent` dataclass instances with zone, bbox (x,y,w,h), confidence, camera_id, UTC timestamp; return annotated frame + event list
    - Target: ≤ 200 ms per frame
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

  - [ ]* 3.2 Write property test for confidence threshold filtering (Property 1)
    - **Property 1: Confidence threshold filtering**
    - **Validates: Requirements 2.1, 2.6**
    - File: `tests/property/test_detector_props.py`
    - Generate random float confidence lists and threshold drawn from `floats(0.0, 1.0)`; assert every emitted event has confidence ≥ threshold and no detection below threshold appears
    - Tag: `# Feature: retail-analytics-cv, Property 1: Confidence threshold filtering`
    - Minimum 100 iterations

- [ ] 4. Implement footfall tracker
  - [ ] 4.1 Implement `src/vision/tracker.py`
    - Implement `FootfallTracker.__init__(zones_path, model_path, confidence, reid_window)`: load zones JSON, initialise ByteTrack via `model.track(..., tracker='bytetrack.yaml', persist=True)`, initialise `threading.Lock`
    - Implement `process(frame) -> tuple[np.ndarray, list[FootfallEvent]]`:
      - Detect persons (class 0) and obtain persistent track IDs
      - For each track, compute centroid and evaluate signed-distance boundary-line crossing: `sign = (P2.x-P1.x)*(C.y-P1.y) - (P2.y-P1.y)*(C.x-P1.x)`
      - On sign polarity change for a track ID, emit a `FootfallEvent` with correct direction (`entry`/`exit`); update `dict[track_id, last_side]`
      - Re-ID window: if track ID disappears and reappears within `reid_window` frames on same side, suppress double-count
      - Annotate frame with bounding boxes, track IDs, and boundary-line overlay
    - Implement `reload_zones()` as thread-safe method (acquire lock before mutating zone state)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7_

  - [ ]* 4.2 Write property test for boundary-line crossing (Property 3)
    - **Property 3: Boundary-line crossing is direction-aware and non-duplicate**
    - **Validates: Requirements 3.2, 3.3**
    - File: `tests/property/test_tracker_props.py`
    - Generate random centroid trajectories crossing the line from either side; assert total entries minus total exits is never > 1 or < -1 and each crossing direction is the complement of the previous
    - Tag: `# Feature: retail-analytics-cv, Property 3: Boundary-line crossing`
    - Minimum 100 iterations

- [ ] 5. Implement heatmap module
  - [ ] 5.1 Implement `src/vision/heatmap.py`
    - Implement `HeatmapModule.__init__(zones_path, config)`: load zones JSON, initialise per-zone `dict[str, np.ndarray]` float32 grids (same pixel dimensions as frame), initialise dwell accumulators, start background thread for PNG snapshot export at `heatmap_save_interval_minutes`
    - Implement `process(frame, tracks) -> np.ndarray`: for each tracked person inside a zone polygon (`cv2.pointPolygonTest`), increment grid cell at centroid and accumulate elapsed seconds; apply `cv2.applyColorMap` + `cv2.addWeighted` overlay using configured colormap and opacity
    - Implement `flush_dwell(track_id, zone) -> DwellRecord | None`: emit `DwellRecord` and reset accumulators for the track when it exits or is lost
    - Implement `save_snapshot()`: write PNG to `data/outputs/heatmaps/{zone}_{YYYYMMDD_HHMMSS}.png`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 10.2_

- [ ] 6. Implement assistance detector
  - [ ] 6.1 Implement `src/vision/assistance_detector.py`
    - Implement `AssistanceDetector.__init__(pose_model_path, det_model_path, config, zones_path)`: load YOLOv8n-pose and YOLOv8n detection models; raise `RuntimeError` if either file is absent
    - Implement `process(frame, tracks) -> tuple[np.ndarray, list[AssistanceAlert]]`:
      - Run pose inference; extract COCO keypoints 5 (left shoulder), 6 (right shoulder), 9 (left wrist), 10 (right wrist)
      - **raised_hand**: wrist y < shoulder y (image origin = top-left) for the same side AND keypoint confidence ≥ 0.50 in two or more consecutive frames → emit alert with reason `raised_hand`
      - **mobility_aid**: IoU between person bbox and detected `wheelchair` (class 61) or `walker` bbox ≥ 0.10 → emit alert with reason `mobility_aid`
      - **prolonged_stop**: centroid stays within 50-pixel radius of initial position for ≥ 45 consecutive seconds while inside a zone polygon → emit alert with reason `prolonged_stop`
      - Apply per-`(track_id, reason)` cooldown suppression (default 120 s, configurable)
      - Annotate frame with coloured bounding box and reason label for each active alert
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [ ]* 6.2 Write property test for raised-hand two-frame check (Property 6)
    - **Property 6: Raised-hand detection requires two consecutive frames**
    - **Validates: Requirements 5.4**
    - File: `tests/property/test_assistance_props.py`
    - Generate pose keypoint sequences of length 1–10 with wrist-above condition toggling; assert alert is emitted iff condition holds for ≥ 2 consecutive frames; single-frame condition must NOT produce an alert
    - Tag: `# Feature: retail-analytics-cv, Property 6: Raised-hand two-frame check`
    - Minimum 100 iterations

  - [ ]* 6.3 Write property test for assistance alert suppression (Property 5)
    - **Property 5: Assistance alert suppression per (track_id, reason)**
    - **Validates: Requirements 5.5**
    - File: `tests/property/test_logger_props.py`
    - Generate streams of assistance alerts with varying inter-arrival times; assert DB insert count equals ⌈event_count / events_per_window⌉
    - Tag: `# Feature: retail-analytics-cv, Property 5: Assistance alert suppression`
    - Minimum 100 iterations

- [ ] 7. Checkpoint — core CV components complete
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 8. Implement zones.json hot-reload watcher
  - [ ] 8.1 Implement background zone-watcher thread in `src/vision/zone_watcher.py`
    - Poll `os.path.getmtime` on `config/zones.json` every 5 seconds in a daemon thread
    - On change detection: acquire `threading.Lock` and call `reload_zones()` on `FootfallTracker`, `HeatmapModule`, and `AssistanceDetector` simultaneously
    - On JSON parse error: log error and retain previous in-memory zone definitions (do not crash)
    - _Requirements: 3.4, 9.3_

- [ ] 9. Implement Flask REST API
  - [ ] 9.1 Implement `src/api/app.py`
    - Implement `GET /api/oos-alerts`: accept optional query params `zone`, `start_time`, `end_time` (ISO 8601); query `oos_alerts` table; return JSON array; cap at 1000 records
    - Implement `GET /api/footfall`: accept optional `zone`, `direction`, `start_time`, `end_time`; query `footfall_logs`; return JSON array
    - Implement `GET /api/dwell`: accept optional `zone`, `date`; query `dwell_records` aggregated by zone; return JSON array
    - Implement `GET /api/assistance-alerts`: accept optional `zone`, `reason`, `start_time`, `end_time`; query `assistance_alerts`; return JSON array
    - Implement `POST /api/stop`: set a shared stop-signal flag that `main.py` checks; return 200
    - Return HTTP 400 `{"error": "<description>"}` for any invalid parameter value
    - Load host, port, debug flag from config; default to `0.0.0.0:5000`, debug=false
    - Run Flask in a daemon thread alongside the pipeline
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_

- [ ] 10. Implement pipeline entry point
  - [ ] 10.1 Implement `main.py`
    - Implement config loader: read `config/config.yaml` using PyYAML; on missing required key, log descriptive error naming the key and exit with code 1
    - Instantiate `DBConnector`, `EventLogger`, `OOSDetector`, `FootfallTracker`, `HeatmapModule`, `AssistanceDetector`, `ZoneWatcher`, Flask app daemon thread
    - Open `VideoCapture` from configured source; if source cannot be opened, log error with source identifier and exit with code 1
    - Implement frame-rate throttle: measure wall-clock elapsed time and skip frames when CV stage falls behind `target_fps`
    - Implement frame dispatch loop: for each frame, call `process()` on each CV component; collect emitted events; pass to `EventLogger`; write annotated frame to `data/outputs/{camera_id}_{YYYYMMDD_HHMMSS}.avi`
    - Implement reconnect logic: on frame-read failure, attempt `VideoCapture.open()` up to 3 times with 3-second waits; log fatal and stop after 3 failures
    - On `KeyboardInterrupt` or stop-signal: release `VideoCapture`, log session summary (total frames, OOS events, footfall crossings, dwell records, assistance alerts)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 9.1, 9.4, 10.1, 10.3, 10.4_

  - [ ]* 10.2 Write property test for config round-trip (Property 8)
    - **Property 8: Config round-trip — all loaded parameters preserved**
    - **Validates: Requirements 9.1, 9.4**
    - File: `tests/property/test_config_props.py`
    - Generate valid YAML dicts with all required keys; write to temp file; load via config loader; assert every key returns the same typed value with no silent drops or type changes
    - Tag: `# Feature: retail-analytics-cv, Property 8: Config round-trip`
    - Minimum 100 iterations

- [ ] 11. Write unit tests for all modules
  - [ ] 11.1 Write unit tests for `detector.py`
    - `tests/unit/test_detector.py`: confidence filtering, `OOSEvent` field population, missing-weights `RuntimeError`, empty-frame (black image) → no detections, GPU unavailable → CPU fallback warning
    - _Requirements: 2.1, 2.2, 2.3, 2.6_

  - [ ]* 11.2 Write unit tests for `tracker.py`
    - `tests/unit/test_tracker.py`: boundary-line crossing logic (signed-distance direction), re-ID window deduplication, centroid exactly on boundary → no crossing, `zones.json` with zero zones → no events
    - _Requirements: 3.1, 3.2, 3.3, 3.5_

  - [ ]* 11.3 Write unit tests for `heatmap.py`
    - `tests/unit/test_heatmap.py`: zone polygon containment (`cv2.pointPolygonTest`), dwell accumulation arithmetic, snapshot filename format `{zone}_{YYYYMMDD_HHMMSS}.png`
    - _Requirements: 4.1, 4.3, 4.5, 10.2_

  - [ ]* 11.4 Write unit tests for `assistance_detector.py`
    - `tests/unit/test_assistance.py`: raised-hand two-frame condition, keypoint confidence threshold (< 0.50 → no alert), IoU calculation for mobility-aid detection, prolonged-stop timer, keypoint array shorter than expected → no alert
    - _Requirements: 5.2, 5.3, 5.4_

  - [ ]* 11.5 Write unit tests for `logger.py`
    - `tests/unit/test_logger.py`: cooldown suppression in-memory dict logic, event discard path, cooldown window boundary (event at T=0 and T=cooldown → first written, second suppressed, third written)
    - _Requirements: 6.3_

  - [ ]* 11.6 Write unit tests for `db_connector.py`
    - `tests/unit/test_db_connector.py`: parameterised query construction (`%s` placeholders), retry/backoff count (1 s → 2 s → 4 s, max 3 attempts), `ConnectionError` raised on third failure
    - _Requirements: 6.1, 6.2, 6.4_

  - [ ]* 11.7 Write unit tests for `app.py`
    - `tests/unit/test_api.py`: valid params → 200, missing optional params → 200, invalid `start_time` format → 400, invalid `direction` value → 400, invalid `reason` value → 400
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.6_

- [ ] 12. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

---

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- All property-based tests use **Hypothesis** with a minimum of 100 iterations per property
- Property tests are tagged with `# Feature: retail-analytics-cv, Property N: <text>` for traceability
- Each task references specific requirements for end-to-end traceability
- Checkpoints validate incremental correctness before moving to the next stage
- The `ZoneWatcher` daemon thread must be started after all CV components are instantiated in `main.py`
- Use `pytest tests/unit tests/property --tb=short` for single-execution test runs (no watch mode)

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["2.1", "2.2", "2.3"] },
    { "id": 2, "tasks": ["2.4", "2.5", "3.1", "4.1", "5.1", "6.1"] },
    { "id": 3, "tasks": ["2.6", "2.7", "3.2", "4.2", "6.2", "6.3", "8.1"] },
    { "id": 4, "tasks": ["9.1", "10.1"] },
    { "id": 5, "tasks": ["10.2", "11.1", "11.2", "11.3", "11.4", "11.5", "11.6", "11.7"] }
  ]
}
```
