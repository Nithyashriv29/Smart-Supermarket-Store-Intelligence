-- =============================================================================
--  Retail Analytics CV  —  PowerBI / Dashboard Aggregated Views
--  Run against the retail_analytics database after schema.sql.
--  All statements use CREATE OR REPLACE — safe to re-run at any time.
-- =============================================================================

USE retail_analytics;

-- ---------------------------------------------------------------------------
-- vw_daily_footfall
--    Total entries, exits, and net occupancy per zone per calendar day.
--    PowerBI: KPI cards + daily traffic bar chart.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_daily_footfall AS
SELECT
    zone,
    DATE(created_at)                                        AS day,
    SUM(direction = 'entry')                                AS total_entries,
    SUM(direction = 'exit')                                 AS total_exits,
    SUM(IF(direction = 'entry', 1, -1))                     AS net_occupancy,
    COUNT(*)                                                AS total_crossings
FROM footfall_logs
GROUP BY zone, day;


-- ---------------------------------------------------------------------------
-- vw_hourly_footfall
--    Crossing counts by zone, direction, and hour of day.
--    PowerBI: Line chart of intra-day traffic patterns.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_hourly_footfall AS
SELECT
    zone,
    DATE_FORMAT(created_at, '%Y-%m-%d %H:00:00')           AS hour,
    direction,
    COUNT(*)                                                AS crossing_count
FROM footfall_logs
GROUP BY zone, hour, direction;


-- ---------------------------------------------------------------------------
-- vw_zone_dwell_summary
--    Average, max, and total dwell time per zone across all recorded sessions.
--    PowerBI: Heatmap / table — which zones hold customers longest.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_zone_dwell_summary AS
SELECT
    zone,
    COUNT(*)                                AS total_visits,
    ROUND(AVG(dwell_seconds), 2)            AS avg_dwell_seconds,
    ROUND(MAX(dwell_seconds), 2)            AS max_dwell_seconds,
    ROUND(SUM(dwell_seconds), 2)            AS total_dwell_seconds
FROM dwell_records
GROUP BY zone;


-- ---------------------------------------------------------------------------
-- vw_oos_frequency
--    Out-of-stock alert count and average confidence per zone per day.
--    PowerBI: Bar chart of restocking hotspots.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_oos_frequency AS
SELECT
    zone,
    DATE(created_at)                        AS day,
    COUNT(*)                                AS alert_count,
    ROUND(AVG(confidence), 3)               AS avg_confidence
FROM oos_alerts
GROUP BY zone, day;


-- ---------------------------------------------------------------------------
-- vw_assistance_by_reason
--    Assistance alert count broken down by zone, reason, and day.
--    PowerBI: Stacked bar chart — raised_hand vs prolonged_stop vs mobility_aid.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_assistance_by_reason AS
SELECT
    zone,
    reason,
    DATE(created_at)                        AS day,
    COUNT(*)                                AS alert_count
FROM assistance_alerts
GROUP BY zone, reason, day;


-- ---------------------------------------------------------------------------
-- vw_recent_alerts
--    Last 200 events across all alert types, newest first.
--    PowerBI: Live notification table for store staff.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_recent_alerts AS
SELECT
    'oos'               AS alert_type,
    id,
    zone,
    NULL                AS track_id,
    NULL                AS reason,
    ROUND(confidence, 3) AS score,
    camera_id,
    created_at
FROM oos_alerts

UNION ALL

SELECT
    'footfall'          AS alert_type,
    id,
    zone,
    track_id,
    direction           AS reason,
    NULL                AS score,
    camera_id,
    created_at
FROM footfall_logs

UNION ALL

SELECT
    'assistance'        AS alert_type,
    id,
    zone,
    track_id,
    reason,
    ROUND(keypoint_confidence, 3) AS score,
    camera_id,
    created_at
FROM assistance_alerts

ORDER BY created_at DESC
LIMIT 200;