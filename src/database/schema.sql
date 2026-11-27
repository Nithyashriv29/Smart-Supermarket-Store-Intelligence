-- =============================================================================
--  Retail Analytics CV  —  MySQL Schema
--  Fully idempotent: safe to run on every pipeline startup.
--  Column order mirrors src/models.py dataclasses exactly.
-- =============================================================================

CREATE DATABASE IF NOT EXISTS retail_analytics
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE retail_analytics;

-- ---------------------------------------------------------------------------
-- oos_alerts  (matches OOSEvent dataclass)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS oos_alerts (
    id          INT UNSIGNED  NOT NULL AUTO_INCREMENT,
    zone        VARCHAR(100)  NOT NULL,
    bbox_x      FLOAT         NOT NULL,   -- normalised x  [0, 1]
    bbox_y      FLOAT         NOT NULL,   -- normalised y  [0, 1]
    bbox_w      FLOAT         NOT NULL,   -- normalised w  [0, 1]
    bbox_h      FLOAT         NOT NULL,   -- normalised h  [0, 1]
    confidence  FLOAT         NOT NULL,
    camera_id   VARCHAR(50)   NOT NULL,
    created_at  DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_oos_zone       (zone),
    INDEX idx_oos_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ---------------------------------------------------------------------------
-- footfall_logs  (matches FootfallEvent dataclass)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS footfall_logs (
    id          INT UNSIGNED         NOT NULL AUTO_INCREMENT,
    zone        VARCHAR(100)         NOT NULL,
    direction   ENUM('entry','exit') NOT NULL,
    track_id    INT UNSIGNED         NOT NULL,
    camera_id   VARCHAR(50)          NOT NULL,
    created_at  DATETIME             NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_fl_zone       (zone),
    INDEX idx_fl_created_at (created_at),
    INDEX idx_fl_track      (track_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ---------------------------------------------------------------------------
-- dwell_records  (matches DwellRecord dataclass)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dwell_records (
    id             INT UNSIGNED NOT NULL AUTO_INCREMENT,
    zone           VARCHAR(100) NOT NULL,
    track_id       INT UNSIGNED NOT NULL,
    dwell_seconds  FLOAT        NOT NULL,
    entry_at       DATETIME     NOT NULL,
    exit_at        DATETIME     NOT NULL,
    created_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_dr_zone       (zone),
    INDEX idx_dr_created_at (created_at),
    INDEX idx_dr_track      (track_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ---------------------------------------------------------------------------
-- assistance_alerts  (matches AssistanceAlert dataclass)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS assistance_alerts (
    id                  INT UNSIGNED NOT NULL AUTO_INCREMENT,
    zone                VARCHAR(100) NOT NULL,
    track_id            INT UNSIGNED NOT NULL,
    reason              ENUM('mobility_aid','prolonged_stop','raised_hand') NOT NULL,
    keypoint_confidence FLOAT        NOT NULL,
    camera_id           VARCHAR(50)  NOT NULL,
    created_at          DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_aa_zone       (zone),
    INDEX idx_aa_created_at (created_at),
    INDEX idx_aa_reason     (reason),
    INDEX idx_aa_track      (track_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
-- ---------------------------------------------------------------------------
-- billing_logs  (matches BillingRecord dataclass)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS billing_logs (
    id            INT UNSIGNED NOT NULL AUTO_INCREMENT,
    bill_id       VARCHAR(40)  NOT NULL,
    items_json    JSON         NOT NULL,   -- {name:{qty,unit,sub}, ...}
    total_amount  FLOAT        NOT NULL,
    camera_id     VARCHAR(50)  NOT NULL,
    created_at    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_bl_bill_id   (bill_id),
    INDEX idx_bl_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;