"""SQLite-репозиторий провенанса (этап 1.4)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.provenance import Recorder, utcnow

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 4


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


class ProvenanceDB:
    """Тонкая обёртка над SQLite; один писатель, WAL."""

    def __init__(self, path: str = ":memory:"):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.initialize()

    def initialize(self) -> None:
        self.conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        self._migrate_run_columns()
        cur = self.conn.execute("SELECT COUNT(*) FROM schema_meta")
        if cur.fetchone()[0] == 0:
            self.conn.execute("INSERT INTO schema_meta(version) VALUES (?)", (SCHEMA_VERSION,))
            self.conn.commit()
        else:
            version = int(self.conn.execute("SELECT version FROM schema_meta").fetchone()[0])
            if version < SCHEMA_VERSION:
                with self.conn:
                    self.conn.execute("UPDATE schema_meta SET version=?", (SCHEMA_VERSION,))

    def _migrate_run_columns(self) -> None:
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(run)")}
        for col in ("project_id", "experiment_id"):
            if col not in cols:
                self.conn.execute(f"ALTER TABLE run ADD COLUMN {col} TEXT")
        scols = {r[1] for r in self.conn.execute("PRAGMA table_info(spectrum)")}
        if "sample_id" not in scols:
            self.conn.execute("ALTER TABLE spectrum ADD COLUMN sample_id TEXT")
        self.conn.commit()

    @property
    def schema_version(self) -> int:
        return int(self.conn.execute("SELECT version FROM schema_meta").fetchone()[0])

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------- запись ----------
    def record(self, recorder: Recorder) -> None:
        run = recorder.run
        if run is None:
            raise ValueError("recorder has no run")
        with self.conn:
            self.conn.execute(
                "INSERT INTO run(run_id, recipe, config_json, config_hash, project_id,"
                " experiment_id, package_version, git_commit, python, numpy, pandas, pyopenms,"
                " host, user, started_at, finished_at, status)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run.run_id, run.recipe, _dumps(run.config), run.config_hash,
                 run.project_id, run.experiment_id, run.package_version, run.git_commit,
                 run.python, run.numpy, run.pandas, run.pyopenms, run.host, run.user,
                 run.started_at, run.finished_at, run.status))
            for sp in recorder.spectra:
                self.conn.execute(
                    "INSERT INTO spectrum(spectrum_id, run_id, sample, sample_id, source_path,"
                    " source_format, source_sha256, converted_path, converted_sha256,"
                    " polarity, ms_level, ns, tic, meta_json)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sp.spectrum_id, sp.run_id, sp.sample, sp.sample_id, sp.source_path,
                     sp.source_format, sp.source_sha256, sp.converted_path, sp.converted_sha256,
                     sp.polarity, sp.ms_level, sp.ns, sp.tic, _dumps(sp.meta)))
            for st in recorder.steps:
                cur = self.conn.execute(
                    "INSERT INTO step(run_id, spectrum_id, scope, stage, algorithm,"
                    " algorithm_version, params_json, params_hash, input_hash, output_hash,"
                    " status, started_at, duration_s, metrics_json, error)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (st.run_id, st.spectrum_id, st.scope, st.stage, st.algorithm,
                     st.algorithm_version, _dumps(st.params), st.params_hash, st.input_hash,
                     st.output_hash, st.status, st.started_at, st.duration_s,
                     _dumps(st.metrics), st.error))
                st.step_id = int(cur.lastrowid)
                for a in st.artifacts:
                    self.conn.execute(
                        "INSERT INTO artifact(step_id, kind, path, sha256, rows, schema_version)"
                        " VALUES (?,?,?,?,?,?)",
                        (st.step_id, a.kind, a.path, a.sha256, a.rows, a.schema_version))

    def insert_algorithm(self, card) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO algorithm(stage, algorithm, version,"
                " params_schema_json, deterministic, citation) VALUES (?,?,?,?,?,?)",
                (card.stage, card.id, card.version, _dumps(card.params_schema()),
                 int(card.deterministic), card.citation))

    def finish_run(self, run_id: str, status: str = "ok",
                   finished_at: Optional[str] = None) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE run SET status=?, finished_at=? WHERE run_id=?",
                (status, finished_at or utcnow(), run_id))

    def upsert_load_model(self, model) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO load_model(method, a, b, ref, n, rms, load_min,"
                " load_max, updated_at, source) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (model.method, model.a, model.b, model.ref, model.n, model.rms,
                 model.load_min, model.load_max, model.updated_at, model.source))

    def get_load_model(self, method: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM load_model WHERE method=?", (method,)).fetchone()
        return dict(row) if row is not None else None

    def load_models(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM load_model ORDER BY method")]

    # ---------- чтение ----------
    def runs(self, project_id: Optional[str] = None,
             experiment_id: Optional[str] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM run", []
        cond = []
        if project_id is not None:
            cond.append("project_id=?"); args.append(project_id)
        if experiment_id is not None:
            cond.append("experiment_id=?"); args.append(experiment_id)
        if cond:
            q += " WHERE " + " AND ".join(cond)
        q += " ORDER BY started_at, run_id"
        return [dict(r) for r in self.conn.execute(q, args)]

    def upsert_project(self, project_id: str, name: str, description: str = "") -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO project(project_id, name, description, created_at)"
                " VALUES (?,?,?,?)", (project_id, name, description, utcnow()))

    def projects(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM project ORDER BY created_at, project_id")]

    def upsert_experiment(self, experiment_id: str, project_id: Optional[str],
                          title: str = "") -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO experiment(experiment_id, project_id, title, created_at)"
                " VALUES (?,?,?,?)", (experiment_id, project_id, title, utcnow()))

    def experiments(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if project_id is None:
            cur = self.conn.execute("SELECT * FROM experiment ORDER BY created_at, experiment_id")
        else:
            cur = self.conn.execute(
                "SELECT * FROM experiment WHERE project_id=? ORDER BY created_at, experiment_id",
                (project_id,))
        return [dict(r) for r in cur]

    def upsert_sample(self, sample_id: str, project_id: Optional[str], code: str,
                      meta: Optional[Dict[str, Any]] = None) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO sample(sample_id, project_id, code, meta_json, created_at)"
                " VALUES (?,?,?,?,?)", (sample_id, project_id, code, _dumps(meta or {}), utcnow()))

    def samples(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if project_id is None:
            cur = self.conn.execute("SELECT * FROM sample ORDER BY created_at, sample_id")
        else:
            cur = self.conn.execute(
                "SELECT * FROM sample WHERE project_id=? ORDER BY created_at, sample_id",
                (project_id,))
        return [dict(r) for r in cur]

    def run(self, run_id: str) -> Dict[str, Any]:
        row = self.conn.execute("SELECT * FROM run WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return dict(row)

    def spectrum(self, spectrum_id: str) -> Dict[str, Any]:
        row = self.conn.execute("SELECT * FROM spectrum WHERE spectrum_id=?",
                                (spectrum_id,)).fetchone()
        if row is None:
            raise KeyError(spectrum_id)
        return dict(row)

    def spectra(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if run_id is None:
            cur = self.conn.execute("SELECT * FROM spectrum ORDER BY sample")
        else:
            cur = self.conn.execute("SELECT * FROM spectrum WHERE run_id=? ORDER BY sample",
                                    (run_id,))
        return [dict(r) for r in cur]

    def steps(self, spectrum_id: Optional[str] = None,
              run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM step", []
        cond = []
        if spectrum_id is not None:
            cond.append("spectrum_id=?"); args.append(spectrum_id)
        if run_id is not None:
            cond.append("run_id=?"); args.append(run_id)
        if cond:
            q += " WHERE " + " AND ".join(cond)
        q += " ORDER BY step_id"
        return [dict(r) for r in self.conn.execute(q, args)]

    def artifacts(self, step_id: int) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM artifact WHERE step_id=? ORDER BY artifact_id", (step_id,))]

    def find_param(self, stage: str, key: str, value: Any) -> List[Dict[str, Any]]:
        path = f"$.{key}"
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM step WHERE stage=? AND json_extract(params_json, ?)=? ORDER BY step_id",
            (stage, path, value))]

    def count_steps(self, spectrum_id: str) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM step WHERE spectrum_id=?", (spectrum_id,)).fetchone()[0])

    def algorithm_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM algorithm").fetchone()[0])
