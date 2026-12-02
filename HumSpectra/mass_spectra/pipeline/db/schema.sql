-- Provenance schema, version 1 (SQLite; Postgres-совместимое подмножество)
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER NOT NULL
);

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

CREATE TABLE IF NOT EXISTS sample (
    sample_id  TEXT PRIMARY KEY,
    project_id TEXT REFERENCES project(project_id),
    code       TEXT,
    meta_json  TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS run (
    run_id          TEXT PRIMARY KEY,
    recipe          TEXT NOT NULL,
    config_json     TEXT NOT NULL,
    config_hash     TEXT NOT NULL,
    project_id      TEXT REFERENCES project(project_id),
    experiment_id   TEXT REFERENCES experiment(experiment_id),
    package_version TEXT,
    git_commit      TEXT,
    python          TEXT,
    numpy           TEXT,
    pandas          TEXT,
    pyopenms        TEXT,
    host            TEXT,
    user            TEXT,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS spectrum (
    spectrum_id      TEXT PRIMARY KEY,
    run_id           TEXT NOT NULL REFERENCES run(run_id) ON DELETE CASCADE,
    sample           TEXT NOT NULL,
    sample_id        TEXT REFERENCES sample(sample_id),
    source_path      TEXT,
    source_format    TEXT,
    source_sha256    TEXT,
    converted_path   TEXT,
    converted_sha256 TEXT,
    polarity         TEXT,
    ms_level         INTEGER,
    ns               INTEGER,
    tic              REAL,
    meta_json        TEXT
);

CREATE TABLE IF NOT EXISTS step (
    step_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL REFERENCES run(run_id) ON DELETE CASCADE,
    spectrum_id       TEXT REFERENCES spectrum(spectrum_id) ON DELETE CASCADE,
    scope             TEXT NOT NULL CHECK (scope IN ('spectrum', 'dataset')),
    stage             TEXT NOT NULL,
    algorithm         TEXT NOT NULL,
    algorithm_version TEXT NOT NULL,
    params_json       TEXT NOT NULL,
    params_hash       TEXT NOT NULL,
    input_hash        TEXT,
    output_hash       TEXT,
    status            TEXT NOT NULL,
    started_at        TEXT,
    duration_s        REAL,
    metrics_json      TEXT,
    error             TEXT,
    UNIQUE (run_id, spectrum_id, stage, params_hash)
);

CREATE TABLE IF NOT EXISTS artifact (
    artifact_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    step_id        INTEGER NOT NULL REFERENCES step(step_id) ON DELETE CASCADE,
    kind           TEXT NOT NULL,
    path           TEXT NOT NULL,
    sha256         TEXT NOT NULL,
    rows           INTEGER,
    schema_version TEXT
);

CREATE TABLE IF NOT EXISTS algorithm (
    stage              TEXT NOT NULL,
    algorithm          TEXT NOT NULL,
    version            TEXT NOT NULL,
    params_schema_json TEXT,
    deterministic      INTEGER,
    citation           TEXT,
    PRIMARY KEY (stage, algorithm, version)
);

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

CREATE INDEX IF NOT EXISTS idx_step_run ON step(run_id);
CREATE INDEX IF NOT EXISTS idx_step_spectrum ON step(spectrum_id, stage);
CREATE INDEX IF NOT EXISTS idx_step_stage ON step(stage, algorithm, params_hash);
CREATE INDEX IF NOT EXISTS idx_artifact_step ON artifact(step_id);
CREATE INDEX IF NOT EXISTS idx_spectrum_run ON spectrum(run_id, sample);
