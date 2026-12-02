-- Migration 003: projects/experiments
CREATE TABLE IF NOT EXISTS project (
    project_id  TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    description TEXT,
    created_at  TEXT
);

CREATE TABLE IF NOT EXISTS experiment (
    experiment_id TEXT PRIMARY KEY,
    project_id    TEXT REFERENCES project(project_id),
    title         TEXT,
    created_at    TEXT
);

ALTER TABLE run ADD COLUMN project_id TEXT REFERENCES project(project_id);
ALTER TABLE run ADD COLUMN experiment_id TEXT REFERENCES experiment(experiment_id);

UPDATE schema_meta SET version = 3;
