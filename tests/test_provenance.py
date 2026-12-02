"""Тесты провенанса и SQLite-репозитория (этап 1.4)."""
import json
import sqlite3

import pytest

from HumSpectra.mass_spectra.pipeline.core import AlgorithmCard
from HumSpectra.mass_spectra.pipeline.core.provenance import ArtifactRecord, Recorder
from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB
from HumSpectra.mass_spectra.pipeline.db.repository import SCHEMA_VERSION
from HumSpectra.mass_spectra.pipeline.stages import PeaksParams


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "provenance.sqlite"
    database = ProvenanceDB(str(path))
    yield database
    database.close()


def _recorder(run_id="run1", spectrum_id="sp1"):
    r = Recorder()
    r.begin_run(run_id, "classic_2026", {"steps": []}, "confighash",
                package_version="0.8.1", python="3.12", numpy="2.1.3")
    r.add_spectrum(spectrum_id, "B-1-1", tic=2.8e11, ns=200, polarity="-",
                   source_path="B-1-1.d", source_sha256="a" * 64)
    return r


def test_schema_and_record(db):
    assert db.schema_version == SCHEMA_VERSION
    r = _recorder()
    s1 = r.add_step("peaks", "local_max_parabola", "1.0.0", {"sn": 6.0},
                    spectrum_id="sp1", metrics={"n_peaks": 10},
                    artifacts=[ArtifactRecord("peaks_csv", "peaks/B-1-1.csv", "b" * 64, rows=10)])
    s2 = r.add_step("calibrate", "hough_lowess", "1.0.0", {"max_shift_ppm": 5.0},
                    spectrum_id="sp1")
    r.flush(db)
    assert s1.step_id and s2.step_id and s1.step_id != s2.step_id

    assert len(db.runs()) == 1
    assert len(db.spectra()) == 1
    assert len(db.steps(spectrum_id="sp1")) == 2
    assert db.count_steps("sp1") == 2
    assert len(db.artifacts(s1.step_id)) == 1
    assert db.artifacts(s1.step_id)[0]["kind"] == "peaks_csv"

    block = r.provenance_block()
    assert block["run_id"] == "run1"
    assert block["config_hash"] == "confighash"
    assert len(block["steps"]) == 2
    assert block["steps"][0]["step_id"] == s1.step_id


def test_params_query(db):
    r = _recorder()
    r.add_step("peaks", "local_max_parabola", "1.0.0", {"sn": 6.0, "noise_window": 50.0},
               spectrum_id="sp1")
    r.flush(db)
    found = db.find_param("peaks", "sn", 6.0)
    assert len(found) == 1
    assert json.loads(found[0]["params_json"])["sn"] == 6.0
    assert db.find_param("peaks", "sn", 5.0) == []


def test_duplicate_step_rolls_back(db):
    r = _recorder("run2", "sp2")
    for _ in range(2):
        r.add_step("peaks", "local_max_parabola", "1.0.0", {"sn": 6.0}, spectrum_id="sp2")
    with pytest.raises(sqlite3.IntegrityError):
        r.flush(db)
    assert not [x for x in db.runs() if x["run_id"] == "run2"]
    assert db.count_steps("sp2") == 0


def test_cascade_delete(db):
    r = _recorder()
    r.add_step("peaks", "local_max_parabola", "1.0.0", {"sn": 6.0}, spectrum_id="sp1",
               artifacts=[ArtifactRecord("peaks_csv", "x.csv", "c" * 64, rows=1)])
    r.flush(db)
    with db.conn:
        db.conn.execute("DELETE FROM run WHERE run_id='run1'")
    assert db.steps(spectrum_id="sp1") == []
    assert db.algorithm_count() == 0


def test_algorithm_insert(db):
    card = AlgorithmCard("peaks", "local_max_parabola", "1.0.0", PeaksParams)
    db.insert_algorithm(card)
    assert db.algorithm_count() == 1
    row = db.conn.execute("SELECT * FROM algorithm").fetchone()
    assert row["algorithm"] == "local_max_parabola"
    assert "sn" in json.loads(row["params_schema_json"])["properties"]


def test_wal_mode(db):
    mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode in ("wal", "memory")


def test_finish_run(db):
    r = _recorder()
    r.flush(db)
    db.finish_run("run1", "ok")
    row = db.runs()[0]
    assert row["status"] == "ok"
    assert row["finished_at"]


def test_project_and_experiment(db):
    db.upsert_project("P1", "Baikal")
    db.upsert_experiment("E1", "P1", "DOM 2026")
    r = Recorder()
    r.begin_run("runP", "classic_2026", {}, "hash", project_id="P1",
                experiment_id="E1")
    r.add_spectrum("spP", "B-1-1")
    r.flush(db)
    assert db.projects()[0]["project_id"] == "P1"
    assert db.experiments("P1")[0]["experiment_id"] == "E1"
    runs = db.runs(project_id="P1")
    assert len(runs) == 1 and runs[0]["experiment_id"] == "E1"


def test_sample(db):
    db.upsert_project("P1", "Baikal")
    db.upsert_sample("S1", "P1", "B-1-1", {"depth_m": 10})
    assert db.samples("P1")[0]["code"] == "B-1-1"
    r = Recorder()
    r.begin_run("runS", "classic_2026", {}, "hash", project_id="P1")
    r.add_spectrum("spS", "B-1-1", sample_id="S1")
    r.flush(db)
    assert db.spectrum("spS")["sample_id"] == "S1"
