-- Migration 002: load_model for TIC/NS calibration
CREATE TABLE IF NOT EXISTS load_model (
    method     TEXT PRIMARY KEY,
    a          REAL NOT NULL,
    b          REAL NOT NULL,
    ref        REAL NOT NULL,
    n          INTEGER,
    rms        REAL,
    load_min   REAL,
    load_max   REAL,
    updated_at TEXT,
    source     TEXT
);

UPDATE schema_meta SET version = 2;
