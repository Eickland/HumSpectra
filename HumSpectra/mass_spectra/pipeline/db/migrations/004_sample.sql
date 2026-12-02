-- Migration 004: samples and spectrum.sample_id
CREATE TABLE IF NOT EXISTS sample (
    sample_id  TEXT PRIMARY KEY,
    project_id TEXT REFERENCES project(project_id),
    code       TEXT,
    meta_json  TEXT,
    created_at TEXT
);

ALTER TABLE spectrum ADD COLUMN sample_id TEXT REFERENCES sample(sample_id);

UPDATE schema_meta SET version = 4;
