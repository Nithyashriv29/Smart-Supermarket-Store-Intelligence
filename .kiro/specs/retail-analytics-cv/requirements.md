# Requirements Document

## Introduction

The Retail Shelf, Footfall & Customer Assistance Analytics System is a Python-based, modular computer-vision pipeline that processes live and recorded CCTV footage to deliver four categories of retail intelligence:

1. **Out-of-Stock (OOS) Detection** – identifies empty shelf gaps in real time using a custom YOLOv8 model.
2. **Footfall Counting** – counts customer entries and exits across configurable zone boundary lines.
3. **Dwell-Time Heatmapping** – tracks how long customers linger in shelf zones and renders spatial heatmap overlays.
4. **Customer Assistance Detection** – identifies customers who need staff help via mobility-aid detection, prolonged stationary stops, or raised-hand gestures using YOLOv8-pose.

All events are persisted in MySQL with duplicate-suppression cooldown logic and exposed through a Flask REST API. SQL schema and aggregated views are provided for PowerBI dashboard integration.

The system is delivered inside the `Retail_Analytics_CV/` workspace folder with the directory layout specified in the project brief.

---

## Glossary

- **Pipeline**: The four-stage processing sequence: Video Ingestion → Computer Vision → Data Persistence → BI Readiness.
- **Ingestion_Module**: The component (main.py entry point, OpenCV reader) responsible for opening video sources and feeding frames to the CV stage.
- **Detector**: The YOLOv8-based model component in `src/vision/detector.py` that locates empty shelf gaps (OOS events).
- **Tracker**: The footfall-counting component in `src/vision/tracker.py` that counts customer crossings across a configurable boundary line.
- **Heatmap_Module**: The dwell-time and heatmap-overlay component in `src/vision/heatmap.py`.
- **Assistance_Detector**: The YOLOv8-pose-based component in `src/vision/assistance_detector.py` that identifies customers needing staff help.
- **DB_Connector**: The MySQL connection and query abstraction in `src/database/db_connector.py`.
- **Logger**: The event-logging component in `src/database/logger.py` that writes alerts to MySQL with cooldown enforcement.
- **API**: The Flask REST API in `src/api/app.py` that exposes stored analytics data.
- **OOS Alert**: A database record representing a detected empty-shelf-gap event at a specific shelf location and timestamp.
- **Footfall Log**: A database record representing a single customer entry or exit crossing event.
- **Dwell Record**: A database record representing the time a customer spent stationary or moving within a shelf zone.
- **Assistance Alert**: A database record representing a detected customer-needs-help event (mobility aid, prolonged stop, or raised hand).
- **Zone**: A named, polygon-bounded area of the store floor defined in `config/zones.json`.
- **Boundary Line**: A configurable two-point line segment within a Zone used by the Tracker to detect crossings.
- **Cooldown Timer**: A per-alert-type, per-location interval (in seconds) that prevents duplicate alerts from being written to MySQL within that window.
- **Frame**: A single decoded image from the video source, passed through the Pipeline at each processing tick.
- **YOLOv8**: The object-detection model family from Ultralytics used for shelf-gap and person detection.
- **YOLOv8-pose**: The pose-estimation variant of YOLOv8 used to detect raised-hand gestures and body keypoints.
- **Confidence_Threshold**: A float between 0.0 and 1.0 above which a model detection is considered valid.
- **config.yaml**: The central configuration file at `config/config.yaml` that holds video source paths, model paths, confidence thresholds, cooldown intervals, database credentials, and API settings.
- **zones.json**: The zone-definition file at `config/zones.json` that holds named zones, their polygon vertices, and boundary line coordinates.
- **schema.sql**: The MySQL DDL file at `src/database/schema.sql` that defines all tables.
- **views.sql**: The MySQL DDL file at `dashboard/views.sql` that defines aggregated views for PowerBI.

---

## Requirements

### Requirement 1: Video Ingestion

**User Story:** As a retail operations engineer, I want the system to open live CCTV streams and recorded video files, so that the CV pipeline always has a steady stream of frames to analyse regardless of source type.

#### Acceptance Criteria

1. WHEN a video source path or RTSP URL is provided in `config.yaml`, THE Ingestion_Module SHALL open the source using OpenCV's `VideoCapture` and begin reading frames sequentially.
2. WHEN a frame is successfully read from the video source, THE Ingestion_Module SHALL pass the decoded BGR frame to each active CV component in the Pipeline.
3. IF the video source cannot be opened, THEN THE Ingestion_Module SHALL log an error message containing the source identifier and exit with a non-zero status code.
4. IF a frame read fails mid-stream (e.g. end of file, network drop), THEN THE Ingestion_Module SHALL attempt to reconnect or reopen the source up to 3 times before logging a fatal error and stopping the Pipeline.
5. THE Ingestion_Module SHALL respect the target frame-processing rate specified in `config.yaml` by skipping frames when the CV stage falls behind.
6. WHEN the Pipeline is stopped via keyboard interrupt or API signal, THE Ingestion_Module SHALL release the OpenCV VideoCapture handle and free all associated resources.

---

### Requirement 2: Out-of-Stock (OOS) Shelf Gap Detection

**User Story:** As a store manager, I want the system to automatically identify empty shelf gaps in CCTV footage, so that I can dispatch restocking staff before customers notice missing products.

#### Acceptance Criteria

1. WHEN a Frame is received, THE Detector SHALL run inference using the custom YOLOv8 model weights specified in `config.yaml` and return all bounding boxes whose class label is `empty_shelf` and whose confidence score meets or exceeds the configured `Confidence_Threshold`.
2. WHEN one or more empty-shelf bounding boxes are detected in a Frame, THE Detector SHALL emit an OOS event containing the shelf zone identifier, bounding-box coordinates, confidence score, camera identifier, and UTC timestamp.
3. IF the Detector cannot load the model weights file at startup, THEN THE Detector SHALL raise a descriptive `RuntimeError` and prevent the Pipeline from starting.
4. THE Detector SHALL process each Frame and return results within 200 ms on the target hardware specification (CPU inference with optional GPU acceleration).
5. WHERE GPU acceleration is enabled in `config.yaml`, THE Detector SHALL load the model onto the specified CUDA device.
6. THE Detector SHALL expose a configurable `Confidence_Threshold` per detection class via `config.yaml`, defaulting to 0.5 when not specified.

---

### Requirement 3: Footfall Counting

**User Story:** As a retail analyst, I want the system to count customers entering and exiting each store zone across a defined boundary line, so that I can measure zone traffic volume by time of day.

#### Acceptance Criteria

1. WHEN a Frame is received, THE Tracker SHALL detect all persons in the frame using a YOLOv8 person-detection model and assign each detection a persistent track ID using a multi-object tracking algorithm.
2. WHEN a tracked person's centroid crosses the Boundary Line defined for a Zone in `zones.json` from the entry side to the exit side, THE Tracker SHALL increment the exit count for that Zone and emit a Footfall Log event.
3. WHEN a tracked person's centroid crosses the Boundary Line from the exit side to the entry side, THE Tracker SHALL increment the entry count for that Zone and emit a Footfall Log event.
4. THE Tracker SHALL load Zone definitions and Boundary Line coordinates from `zones.json` at startup and reload them without restarting the Pipeline when the file is updated.
5. IF a track ID is lost (occlusion or detection gap) and reappears within the configured re-identification window, THE Tracker SHALL attempt to reassign the same track ID to avoid double-counting.
6. THE Tracker SHALL annotate each processed Frame with bounding boxes, track IDs, and a visual overlay of the Boundary Line for monitoring purposes.
7. WHEN a Footfall Log event is emitted, THE Logger SHALL write a record to the `footfall_logs` MySQL table containing zone name, direction (entry/exit), track ID, camera identifier, and UTC timestamp.

---

### Requirement 4: Dwell-Time Tracking and Heatmap Generation

**User Story:** As a store planner, I want to see how long customers spend in each shelf zone and where they congregate most, so that I can optimise product placement and store layout.

#### Acceptance Criteria

1. WHEN a tracked person is present within a Zone polygon for two or more consecutive frames, THE Heatmap_Module SHALL accumulate the elapsed time (in seconds) attributed to that Zone for the current track ID.
2. WHEN a tracked person exits a Zone or their track is lost, THE Heatmap_Module SHALL emit a Dwell Record containing zone name, track ID, total dwell time in seconds, entry timestamp, and exit timestamp.
3. THE Heatmap_Module SHALL maintain a spatial heatmap grid per Zone, incrementing cell weights at the sub-pixel centroid positions of tracked persons on each Frame.
4. WHEN a Frame is processed, THE Heatmap_Module SHALL blend the current heatmap overlay onto the annotated output Frame using a configurable colour map and opacity setting from `config.yaml`.
5. THE Heatmap_Module SHALL write the heatmap overlay as an image file to `data/outputs/` at a configurable interval (in minutes) specified in `config.yaml`.
6. WHEN a Dwell Record is emitted, THE Logger SHALL write it to the `dwell_records` MySQL table, applying the Cooldown Timer to suppress duplicate records for the same track ID and Zone within the cooldown window.

---

### Requirement 5: Customer Assistance Detection

**User Story:** As a customer-service manager, I want the system to automatically flag customers who may need staff assistance, so that staff can be proactively dispatched before a customer has to seek help themselves.

#### Acceptance Criteria

1. WHEN a Frame is received, THE Assistance_Detector SHALL run YOLOv8-pose inference to obtain body keypoints and bounding boxes for all persons detected in the frame.
2. WHEN a person detection includes a bounding box that overlaps with a bounding box classified as `wheelchair` or `walker` by the object-detection model, THE Assistance_Detector SHALL emit an Assistance Alert with reason `mobility_aid`.
3. WHEN a tracked person's centroid remains within a 50-pixel radius for more than 45 consecutive seconds while located within a Zone, THE Assistance_Detector SHALL emit an Assistance Alert with reason `prolonged_stop`.
4. WHEN the keypoint positions for a person's wrist joint rises above the shoulder joint in two or more consecutive frames, THE Assistance_Detector SHALL emit an Assistance Alert with reason `raised_hand`.
5. THE Assistance_Detector SHALL suppress duplicate Assistance Alerts for the same track ID and reason within a cooldown window specified in `config.yaml`, defaulting to 120 seconds.
6. WHEN an Assistance Alert is emitted, THE Logger SHALL write it to the `assistance_alerts` MySQL table containing track ID, zone name, reason, keypoint confidence score, camera identifier, and UTC timestamp.
7. THE Assistance_Detector SHALL annotate the output Frame with a coloured bounding box and reason label for each active Assistance Alert.

---

### Requirement 6: Data Persistence and Cooldown Logic

**User Story:** As a backend engineer, I want all analytics events stored reliably in MySQL with duplicate suppression, so that the database stays clean and dashboards show accurate alert counts.

#### Acceptance Criteria

1. THE DB_Connector SHALL establish a MySQL connection using credentials loaded from `config.yaml` and expose methods for executing parameterised INSERT, SELECT, and UPDATE queries.
2. IF the MySQL connection is lost during operation, THEN THE DB_Connector SHALL attempt to reconnect up to 3 times with exponential backoff before raising a connection error.
3. THE Logger SHALL enforce a per-alert-type, per-location Cooldown Timer: WHEN an alert of a given type and location was written within the cooldown window, THE Logger SHALL discard the new event without writing to MySQL.
4. THE DB_Connector SHALL execute all write operations using parameterised queries to prevent SQL injection.
5. THE schema.sql file SHALL define the `oos_alerts`, `footfall_logs`, `dwell_records`, and `assistance_alerts` tables with appropriate column types, indexes on timestamp and zone columns, and foreign key constraints where applicable.
6. WHEN the Pipeline starts, THE DB_Connector SHALL verify that all required tables exist by running schema.sql and skipping table creation for tables that already exist (`CREATE TABLE IF NOT EXISTS`).

---

### Requirement 7: Flask REST API

**User Story:** As a dashboard developer, I want a REST API to query stored analytics data, so that I can build operational dashboards without direct MySQL access.

#### Acceptance Criteria

1. THE API SHALL expose a `GET /api/oos-alerts` endpoint that returns a JSON array of OOS Alert records, supporting optional query parameters `zone`, `start_time`, and `end_time` for filtering.
2. THE API SHALL expose a `GET /api/footfall` endpoint that returns a JSON array of Footfall Log records, supporting optional query parameters `zone`, `direction`, `start_time`, and `end_time`.
3. THE API SHALL expose a `GET /api/dwell` endpoint that returns a JSON array of Dwell Record summaries aggregated by zone, supporting optional query parameters `zone` and `date`.
4. THE API SHALL expose a `GET /api/assistance-alerts` endpoint that returns a JSON array of Assistance Alert records, supporting optional query parameters `zone`, `reason`, `start_time`, and `end_time`.
5. THE API SHALL expose a `POST /api/stop` endpoint that signals the Ingestion_Module to stop the Pipeline cleanly.
6. IF a request to any endpoint contains an invalid parameter value, THEN THE API SHALL return HTTP 400 with a JSON body containing an `error` key describing the invalid parameter.
7. THE API SHALL be configurable via `config.yaml` for host, port, and debug mode, and SHALL default to `0.0.0.0:5000` with debug disabled.

---

### Requirement 8: BI Readiness — SQL Schema and Aggregated Views

**User Story:** As a BI analyst, I want ready-made SQL views that pre-aggregate the raw event tables, so that I can connect PowerBI directly to MySQL and build dashboards without writing complex SQL.

#### Acceptance Criteria

1. THE schema.sql file SHALL create the `oos_alerts` table with columns: `id` (auto-increment PK), `zone` (VARCHAR), `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h` (INT), `confidence` (FLOAT), `camera_id` (VARCHAR), `created_at` (DATETIME, indexed).
2. THE schema.sql file SHALL create the `footfall_logs` table with columns: `id` (auto-increment PK), `zone` (VARCHAR), `direction` (ENUM `entry`/`exit`), `track_id` (INT), `camera_id` (VARCHAR), `created_at` (DATETIME, indexed).
3. THE schema.sql file SHALL create the `dwell_records` table with columns: `id` (auto-increment PK), `zone` (VARCHAR), `track_id` (INT), `dwell_seconds` (FLOAT), `entry_at` (DATETIME), `exit_at` (DATETIME), `created_at` (DATETIME, indexed).
4. THE schema.sql file SHALL create the `assistance_alerts` table with columns: `id` (auto-increment PK), `zone` (VARCHAR), `track_id` (INT), `reason` (ENUM `mobility_aid`/`prolonged_stop`/`raised_hand`), `keypoint_confidence` (FLOAT), `camera_id` (VARCHAR), `created_at` (DATETIME, indexed).
5. THE views.sql file SHALL define a `v_hourly_footfall` view that aggregates `footfall_logs` by zone, direction, and hour-truncated `created_at`, exposing columns `zone`, `hour`, `direction`, `crossing_count`.
6. THE views.sql file SHALL define a `v_zone_dwell_summary` view that aggregates `dwell_records` by zone, exposing columns `zone`, `avg_dwell_seconds`, `max_dwell_seconds`, `total_visits`.
7. THE views.sql file SHALL define a `v_oos_frequency` view that aggregates `oos_alerts` by zone and calendar date, exposing columns `zone`, `date`, `alert_count`.
8. THE views.sql file SHALL define a `v_assistance_summary` view that aggregates `assistance_alerts` by zone, reason, and calendar date, exposing columns `zone`, `date`, `reason`, `alert_count`.

---

### Requirement 9: Configuration and Zone Management

**User Story:** As a system integrator, I want all runtime parameters in a single config file and zone definitions in a separate JSON file, so that I can reconfigure the system for a new store layout without touching source code.

#### Acceptance Criteria

1. THE Ingestion_Module SHALL load all runtime parameters exclusively from `config/config.yaml` at startup, including video source paths, model weight file paths, confidence thresholds, cooldown intervals, database credentials, API host/port, heatmap save interval, and frame-processing rate.
2. THE Tracker SHALL load Zone polygon vertices and Boundary Line coordinates from `config/zones.json` at startup, applying them immediately without requiring a Pipeline restart.
3. WHEN `config/zones.json` is updated on disk while the Pipeline is running, THE Tracker SHALL reload the file within 5 seconds and apply the new Zone and Boundary Line definitions without dropping tracked objects.
4. IF a required key is missing from `config.yaml`, THEN THE Ingestion_Module SHALL log a descriptive error naming the missing key and exit with a non-zero status code.
5. THE config.yaml file SHALL document every configurable parameter with inline comments.

---

### Requirement 10: Output Artefacts and Logging

**User Story:** As a QA engineer, I want annotated output video frames written to disk and structured console logs produced, so that I can verify the pipeline's behaviour during development and troubleshooting.

#### Acceptance Criteria

1. WHEN the Pipeline is running, THE Ingestion_Module SHALL write annotated output frames to `data/outputs/` as a video file or image sequence, using the filename format `{camera_id}_{YYYYMMDD_HHMMSS}.avi` or `.jpg`.
2. THE Heatmap_Module SHALL write heatmap snapshots to `data/outputs/heatmaps/` using the filename format `{zone}_{YYYYMMDD_HHMMSS}.png` at the configured save interval.
3. THE Pipeline SHALL emit structured console log messages at INFO level for normal operations (frame processed, event emitted, alert written) and at ERROR level for failures, using Python's standard `logging` module.
4. WHEN the Pipeline stops, THE Ingestion_Module SHALL log a summary message containing total frames processed, total OOS events, total footfall crossings, total dwell records, and total assistance alerts recorded in that session.
