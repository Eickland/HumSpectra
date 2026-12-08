"""Web: табличные входы, рецепт peaks_table_2026 и отдельные NOMspectra-пайплайны."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from HumSpectra.mass_spectra.pipeline.web.app import create_app
from test_nomspectra_port import make_peaks


@pytest.fixture()
def client(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    make_peaks(0).to_csv(root / "a.csv", index=False)
    make_peaks(1).to_excel(root / "b.xlsx", index=False)
    (root / "S.mzML").write_text("x", encoding="utf-8")
    app = create_app(allowed_roots=[str(root)], work_dir=str(tmp_path / "work"))
    return TestClient(app), root


def _wait(c: TestClient, job_id: str, timeout: float = 90.0) -> dict:
    started = time.time()
    while time.time() - started < timeout:
        job = c.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} не завершился за {timeout}s")


def test_recipes_list(client):
    c, _ = client
    recipes = c.get("/api/recipes").json()
    by_kind: dict[str, list[str]] = {}
    recipes_id = {item["id"] for item in recipes}
    for item in recipes:
        by_kind.setdefault(item["kind"], []).append(item["id"])
    assert set(by_kind) == {"classic", "table", "nom"}
    assert "peaks_table_2026" in by_kind["table"]
    assert {"peaks_table_nomcal_2026", "classic_nomcal_2026"} <= set(recipes_id)
    assert {"classic_tmds_2026", "classic_tmds_auto_2026",
            "peaks_table_tmds_2026", "peaks_table_tmds_auto_2026"} <= set(recipes_id)
    assert {"nomspectra_2026", "nomspectra_tmds_2026", "nomspectra_recal_2026"} <= set(by_kind["nom"])


def test_scan_includes_tables(client):
    c, root = client
    r = c.post("/api/scan", json={"path": str(root)})
    assert r.status_code == 200
    names = {item["name"]: item for item in r.json()["inputs"]}
    assert {"a", "b", "S"} <= set(names)
    assert names["a"]["is_table"] is True
    assert names["a"]["format"] == "csv"
    assert names["b"]["format"] == "xlsx"
    assert names["S"]["is_table"] is False


def test_pipeline_builder_table(client):
    c, _ = client
    r = c.post("/api/pipeline", json={"recipe": "peaks_table_2026"})
    assert r.status_code == 200
    data = r.json()
    assert data["kind"] == "table"
    steps = data["steps"]
    assert steps[0]["algorithm"] == "peak_table"
    stages = {s["stage"] for s in steps}
    assert "convert" not in stages and "read" not in stages and "peaks" not in stages
    calibrate = next(s for s in steps if s["stage"] == "calibrate")
    assert {"auto", "composite", "hough_lowess", "mass_diff"} <= {o["id"] for o in calibrate["options"]}
    descriptors = next(s for s in steps if s["stage"] == "descriptors")
    assert {"formula_metrics", "nomspectra_metrics"} <= {o["id"] for o in descriptors["options"]}


def test_pipeline_builder_table_nom(client):
    """[NOM-EXT] единый NOM-алгоритм дескрипторов доступен в конструкторе."""
    c, _ = client
    r = c.post("/api/pipeline", json={"recipe": "peaks_table_nom_2026"})
    assert r.status_code == 200
    data = r.json()
    assert data["kind"] == "table"
    descriptors = next(s for s in data["steps"] if s["stage"] == "descriptors")
    assert descriptors["algorithm"] == "nomspectra_metrics"
    assert "mol_class" in descriptors["params"]
    assert {"formula_metrics", "nomspectra_metrics"} <= {o["id"] for o in descriptors["options"]}


def test_pipeline_builder_nomcal(client):
    """[NOM-EXT] nomspectra_error — вариант калибровки до assign."""
    c, _ = client
    r = c.post("/api/pipeline", json={"recipe": "peaks_table_nomcal_2026"})
    assert r.status_code == 200
    data = r.json()
    steps = data["steps"]
    calibrate = next(s for s in steps if s["stage"] == "calibrate")
    assert calibrate["algorithm"] == "nomspectra_error"
    assert "method" in calibrate["params"]
    assert "nomspectra_error" in {o["id"] for o in calibrate["options"]}
    order = [s["stage"] for s in steps]
    assert order.index("calibrate") < order.index("assign")

    r = c.post("/api/pipeline", json={"recipe": "classic_nomcal_2026"})
    assert r.status_code == 200
    calibrate = next(s for s in r.json()["steps"] if s["stage"] == "calibrate")
    assert calibrate["algorithm"] == "nomspectra_error"


def test_pipeline_builder_nom(client):
    c, _ = client
    r = c.post("/api/pipeline", json={"recipe": "nomspectra_2026"})
    assert r.status_code == 200
    data = r.json()
    assert data["kind"] == "nom"
    assert data["steps"][0]["algorithm"] == "nom_table"
    descriptors = next(s for s in data["steps"] if s["stage"] == "descriptors")
    assert {"nom_calc_all", "nom_ai", "nom_cram"} <= {o["id"] for o in descriptors["options"]}

    r = c.post("/api/pipeline", json={"recipe": "nomspectra_recal_2026"})
    assert r.status_code == 200
    calibrate = next(s for s in r.json()["steps"] if s["stage"] == "calibrate")
    assert {"nom_error_table", "nom_recalibrate"} <= {o["id"] for o in calibrate["options"]}


def test_input_family_validation(client):
    c, root = client
    r = c.post("/api/jobs", json={"recipe": "classic_2026", "inputs": [str(root / "a.csv")]})
    assert r.status_code == 422 and "peaks_table_2026" in r.json()["detail"]

    r = c.post("/api/jobs", json={"recipe": "peaks_table_2026", "inputs": [str(root / "S.mzML")]})
    assert r.status_code == 422 and "таблиц" in r.json()["detail"]

    r = c.post("/api/jobs", json={"recipe": "nomspectra_2026", "inputs": [str(root / "a.csv")],
                                  "blank": str(root / "a.csv")})
    assert r.status_code == 422 and "бланк" in r.json()["detail"]


def test_table_job_runs(client):
    c, root = client
    r = c.post("/api/jobs", json={"recipe": "peaks_table_2026",
                                  "inputs": [str(root / "a.csv"), str(root / "b.xlsx")]})
    assert r.status_code == 200
    job = _wait(c, r.json()["job_id"])
    assert job["status"] == "done", job.get("error")
    assert job["summary"]["n_spectra"] == 2

    results = c.get(f"/api/jobs/{job['job_id']}/results").json()
    assert len(results["qc"]) == 2
    assert results["qc"][0]["quality"] in {"good", "reduced mass accuracy", "poor"}
    assert results["qc"][0]["final_formulas"] is not None
    assert c.get(f"/api/jobs/{job['job_id']}/download").status_code == 200

    out = Path(job["out_dir"])
    assert (out / "peaks" / "a.csv").exists()
    assert (out / "formulas" / "b.csv").exists()


def test_nom_job_runs(client):
    c, root = client
    r = c.post("/api/jobs", json={"recipe": "nomspectra_2026", "inputs": [str(root / "a.csv")]})
    assert r.status_code == 200
    job = _wait(c, r.json()["job_id"])
    assert job["status"] == "done", job.get("error")
    results = c.get(f"/api/jobs/{job['job_id']}/results").json()
    assert len(results["qc"]) == 1
    assert results["qc"][0]["assigned"] > 0
    assert results["descriptors"], "summary_descriptors.csv должен быть для web-выдачи"
    assert (Path(job["out_dir"]) / "peaks" / "a.csv").exists()


def test_table_nomcal_job_runs(client):
    """[NOM-EXT] web-задание с NOM-калибровкой до assign."""
    c, root = client
    r = c.post("/api/jobs", json={"recipe": "peaks_table_nomcal_2026",
                                  "inputs": [str(root / "a.csv")]})
    assert r.status_code == 200, r.text
    job = _wait(c, r.json()["job_id"])
    assert job["status"] == "done", job.get("error")
    results = c.get(f"/api/jobs/{job['job_id']}/results").json()
    row = results["qc"][0]
    assert row["calib_n"] is not None
    assert "calib_corr_median_ppm" in row
    assert row["quality"] in {"good", "reduced mass accuracy", "poor"}


def test_pipeline_builder_tmds(client):
    c, _ = client
    for recipe in ("peaks_table_tmds_auto_2026", "classic_tmds_auto_2026"):
        r = c.post("/api/pipeline", json={"recipe": recipe})
        assert r.status_code == 200, r.text
        assign = next(s for s in r.json()["steps"] if s["stage"] == "assign")
        assert assign["algorithm"] == "tmds_auto"
        assert {"nearest", "tmds_auto"} <= {o["id"] for o in assign["options"]}
        assert "max_anchors" in assign["params"]["tmds"]


def test_table_tmds_auto_job_runs(client):
    c, root = client
    r = c.post("/api/jobs", json={"recipe": "peaks_table_tmds_auto_2026",
                                  "inputs": [str(root / "a.csv")]})
    assert r.status_code == 200, r.text
    job = _wait(c, r.json()["job_id"])
    assert job["status"] == "done", job.get("error")
    results = c.get(f"/api/jobs/{job['job_id']}/results").json()
    assert len(results["qc"]) == 1


def test_classic_nomcal_blank_rejected(client):
    c, root = client
    r = c.post("/api/jobs", json={"recipe": "classic_nomcal_2026",
                                  "inputs": [str(root / "S.mzML")],
                                  "blank": str(root / "S.mzML")})
    assert r.status_code == 422
    assert "бланк" in r.json()["detail"]


def test_custom_nom_pipeline_roundtrip(client):
    c, _ = client
    seed = c.post("/api/pipeline", json={"recipe": "nomspectra_2026"}).json()
    steps = [{"stage": s["stage"], "algorithm": s["algorithm"], "params": s["params"]}
             for s in seed["steps"]]
    r = c.post("/api/pipeline", json={"recipe": "nomspectra_2026", "steps": steps})
    assert r.status_code == 200, r.text
    assert r.json()["steps"][0]["algorithm"] == "nom_table"

    r = c.post("/api/pipeline", json={"recipe": "classic_2026", "steps": steps})
    assert r.status_code == 422
