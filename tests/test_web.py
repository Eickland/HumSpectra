"""Локальный web API (без запуска обработки)."""
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from HumSpectra.mass_spectra.pipeline.web import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from HumSpectra.mass_spectra.pipeline import settings, tools
    monkeypatch.setenv(settings.SETTINGS_ENV, str(tmp_path / "settings.json"))
    monkeypatch.delenv(tools.MSCONVERT_ENV, raising=False)
    monkeypatch.setattr(tools, "_standard_candidates", lambda: [])
    monkeypatch.setattr(tools, "_python_candidates", lambda: [])
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    tools.clear_cache()
    root = tmp_path / "data"
    root.mkdir()
    (root / "S1.mzML").write_text("x", encoding="utf-8")
    app = create_app(allowed_roots=[str(root)], work_dir=str(tmp_path / "work"))
    return TestClient(app), root


def test_index(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert "HumSpectra" in r.text
    assert "Pipeline" in r.text
    assert "pipeline-edit" in r.text
    assert "Рецепт" not in r.text


def test_page_routes_serve_the_shell(client):
    c, _ = client
    for path in ("/process", "/pipeline", "/runs", "/runs/abc123", "/settings"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert "HumSpectra" in r.text, path
        assert 'id="pipeline-edit"' in r.text, path


def test_theme_toggle_present(client):
    c, _ = client
    html = c.get("/").text
    assert 'id="theme-toggle"' in html
    assert "humspectra.theme" in html
    assert 'aria-pressed="false"' in html


def test_index_preset_and_group_hints(client):
    c, _ = client
    html = c.get("/").text
    assert "Пресет параметров" in html
    assert "id=\"preset-hint\"" in html
    assert "id=\"groups-warning\"" in html
    assert "title=\"Полуширина поиска" in html      # подсказка «Макс. сдвиг»
    assert "title=\"Регулярное выражение" in html   # подсказка группы A


def test_job_bad_group_regex_rejected(client):
    c, root = client
    r = c.post("/api/jobs", json={
        "inputs": [str(root / "S1.mzML")],
        "groups": {"A": "(", "B": r"SL\d"},
    })
    assert r.status_code == 422
    assert "группа A" in r.json()["detail"]


def test_algorithms_and_recipes(client):
    c, _ = client
    assert c.get("/api/algorithms").status_code == 200
    stages = c.get("/api/algorithms").json()
    assert any(x["stage"] == "calibrate" and x["id"] == "reference_offset" for x in stages)
    recipes = c.get("/api/recipes").json()
    ids = {r["id"] for r in recipes}
    assert {"classic_2026", "recommended_2026", "peaks_table_2026",
            "nomspectra_2026", "nomspectra_tmds_2026", "nomspectra_recal_2026"} <= ids
    assert {r["kind"] for r in recipes} == {"classic", "table", "nom"}


def test_scan(client):
    c, root = client
    r = c.post("/api/scan", json={"path": str(root)})
    assert r.status_code == 200
    assert any(x["name"] == "S1" for x in r.json()["inputs"])


def test_path_guard(client):
    c, _ = client
    r = c.post("/api/scan", json={"path": "C:/Windows"})
    assert r.status_code == 403


def test_bad_recipe(client):
    c, root = client
    r = c.post("/api/jobs", json={"inputs": [str(root / "S1.mzML")], "recipe": "nope"})
    assert r.status_code == 422


def test_browse_roots(client):
    c, root = client
    data = c.get("/api/browse").json()
    assert data["path"] is None
    assert data["roots"] == [str(root.resolve())]
    assert data["dirs"] == []


def test_browse_lists_subdirectories(client):
    c, root = client
    (root / "day1" / "A.d").mkdir(parents=True)
    (root / "day2").mkdir()
    (root / ".hidden").mkdir()
    (root / "__pycache__").mkdir()
    data = c.get("/api/browse", params={"path": str(root)}).json()
    assert data["path"] == str(root.resolve())
    assert data["parent"] is None
    assert [item["name"] for item in data["dirs"]] == ["day1", "day2"]

    day = c.get("/api/browse", params={"path": str(root / "day1")}).json()
    assert day["root"] == str(root.resolve())
    assert day["parent"] == str(root.resolve())
    assert [item["name"] for item in day["dirs"]] == ["A.d"]
    assert day["dirs"][0]["is_dot_d"] is True


def test_browse_file_returns_parent(client):
    c, root = client
    data = c.get("/api/browse", params={"path": str(root / "S1.mzML")}).json()
    assert data["path"] == str(root.resolve())


def test_browse_outside_roots(client):
    c, _ = client
    r = c.get("/api/browse", params={"path": "C:/Windows"})
    assert r.status_code == 403


def test_browse_missing_path(client):
    c, root = client
    r = c.get("/api/browse", params={"path": str(root / "nope")})
    assert r.status_code == 404


def test_results_records_are_json_safe(tmp_path):
    from HumSpectra.mass_spectra.pipeline.web.app import _read_csv_records, _records
    p = tmp_path / "summary_qc.csv"
    p.write_text("sample,group,calib_n,sigma\nA,,3,0.5\nB,g,,\n", encoding="utf-8")
    recs = _read_csv_records(p)
    assert recs[0]["group"] is None
    assert recs[0]["calib_n"] == 3
    assert recs[1]["calib_n"] is None
    assert recs[1]["sigma"] is None
    assert json.dumps(recs, allow_nan=False)

    df = pd.DataFrame({"x": [1.0, float("nan"), float("inf")], "y": [True, False, True]})
    assert [row["x"] for row in _records(df)] == [1.0, None, None]


def test_existing_jobs_restored_from_disk(tmp_path):
    work = tmp_path / "work"
    out = work / "abc123" / "out"
    out.mkdir(parents=True)
    (out / "job.json").write_text(json.dumps({
        "job_id": "abc123", "inputs": [], "blank": None, "recipe": "classic_2026",
        "groups": None, "out_dir": str(out), "params": {}, "status": "done",
        "progress": 100, "message": "готово", "created": "2026-12-03T14:10:20",
        "pipeline": [{"stage": "peaks", "algorithm": "local_max_parabola",
                      "params": {"sn": 6.0}, "enabled": True}],
        "summary": {"n_spectra": 1},
    }), encoding="utf-8")
    (out / "summary_qc.csv").write_text("sample,group,calib_n\nA,,3\n", encoding="utf-8")
    app = create_app(allowed_roots=[str(tmp_path)], work_dir=str(work))
    c = TestClient(app)
    jobs = c.get("/api/jobs").json()
    assert [job["job_id"] for job in jobs] == ["abc123"]
    assert jobs[0]["pipeline"][0]["stage"] == "peaks"
    r = c.get("/api/jobs/abc123/results")
    assert r.status_code == 200
    qc = r.json()["qc"]
    assert qc[0]["group"] is None
    assert qc[0]["calib_n"] == 3

    archive = c.get("/api/jobs/abc123/download")
    assert archive.status_code == 200
    assert "zip" in archive.headers["content-type"]
    assert "summary_qc.csv" in zipfile.ZipFile(io.BytesIO(archive.content)).namelist()


def test_pipeline_seed(client):
    c, _ = client
    r = c.post("/api/pipeline", json={"recipe": "classic_2026", "params": {"sn": 7}})
    assert r.status_code == 200
    steps = r.json()["steps"]
    assert len(steps) == 13
    peaks = next(step for step in steps if step["stage"] == "peaks")
    assert peaks["params"]["sn"] == 7
    calibrate = next(step for step in steps if step["stage"] == "calibrate")
    ids = {option["id"] for option in calibrate["options"]}
    # [NOM-EXT] nomspectra_error доступен как альтернатива калибровки до assign
    assert ids == {"auto", "composite", "hough_lowess", "mass_diff", "nomspectra_error"}


def test_pipeline_custom_validation(client):
    c, _ = client
    seed = c.post("/api/pipeline", json={"recipe": "classic_2026"}).json()
    steps = [{"stage": step["stage"], "algorithm": step["algorithm"],
              "params": step["params"]} for step in seed["steps"]]
    for step in steps:
        if step["stage"] == "calibrate":
            step["algorithm"] = "composite"
            step["params"] = {}
    r = c.post("/api/pipeline", json={"recipe": "classic_2026", "steps": steps})
    assert r.status_code == 200
    calibrate = next(step for step in r.json()["steps"] if step["stage"] == "calibrate")
    assert calibrate["algorithm"] == "composite"
    assert calibrate["params"]["load_a"] == 0.0

    without_blank = [step for step in steps
                     if not (step["stage"] == "cleanup" and step["algorithm"] == "blank")]
    assert c.post("/api/pipeline", json={"recipe": "classic_2026",
                                         "steps": without_blank}).status_code == 422


def test_job_bad_pipeline_rejected(client):
    c, root = client
    r = c.post("/api/jobs", json={"inputs": [str(root / "S1.mzML")],
                                  "pipeline": [{"stage": "peaks",
                                                "algorithm": "local_max_parabola"}]})
    assert r.status_code == 422
    assert "pipeline" in r.json()["detail"]


def test_zip_excludes_spectra(tmp_path):
    from HumSpectra.mass_spectra.pipeline.web.app import _zip_job
    out = tmp_path / "out"
    (out / "mzml").mkdir(parents=True)
    (out / "mzml" / "sample.mzML").write_text("big", encoding="utf-8")
    (out / "peaks").mkdir()
    (out / "peaks" / "sample.csv").write_text("a\n1\n", encoding="utf-8")
    (out / "raw" / "A.d").mkdir(parents=True)
    (out / "raw" / "A.d" / "fid").write_text("x", encoding="utf-8")
    (out / "sample.raw").write_text("x", encoding="utf-8")
    (out / "job.json").write_text("{}", encoding="utf-8")

    archive = zipfile.ZipFile(_zip_job(out))
    assert set(archive.namelist()) == {"peaks/sample.csv", "job.json"}


def test_settings_defaults(client):
    c, _ = client
    r = c.get("/api/settings")
    assert r.status_code == 200
    data = r.json()
    assert data["msconvert"]["found"] is False
    assert data["msconvert"]["saved"] is None
    assert data["settings_path"].endswith("settings.json")


def test_settings_put_and_clear(client, tmp_path):
    c, _ = client
    exe = tmp_path / "bin" / "msconvert.exe"
    exe.parent.mkdir()
    exe.write_text("stub", encoding="utf-8")
    r = c.put("/api/settings", json={"msconvert": str(exe)})
    assert r.status_code == 200
    info = r.json()["msconvert"]
    assert info["found"] is True
    assert Path(info["path"]) == exe.resolve()
    assert info["saved"] == str(exe.resolve())
    assert c.get("/api/settings").json()["msconvert"]["saved"] == str(exe.resolve())

    r = c.put("/api/settings", json={"msconvert": None})
    assert r.json()["msconvert"]["saved"] is None


def test_settings_put_bad_path(client):
    c, _ = client
    r = c.put("/api/settings", json={"msconvert": "C:/nope/msconvert.exe"})
    assert r.status_code == 422
    assert "msconvert" in r.json()["detail"]


def test_job_bad_msconvert_rejected(client):
    c, root = client
    r = c.post("/api/jobs", json={"inputs": [str(root / "S1.mzML")],
                                  "msconvert": "C:/nope/msconvert.exe"})
    assert r.status_code == 422


def test_create_app_explicit_msconvert(tmp_path, monkeypatch):
    from HumSpectra.mass_spectra.pipeline import settings
    monkeypatch.setenv(settings.SETTINGS_ENV, str(tmp_path / "settings.json"))
    root = tmp_path / "data"
    root.mkdir()
    exe = tmp_path / "msconvert.exe"
    exe.write_text("stub", encoding="utf-8")
    app = create_app(allowed_roots=[str(root)], work_dir=str(tmp_path / "work"),
                     msconvert=str(exe))
    c = TestClient(app)
    assert c.get("/api/config").json()["msconvert"] == str(exe.resolve())
    assert c.get("/api/settings").json()["server_default"] == str(exe.resolve())


def test_create_app_bad_msconvert(tmp_path):
    from HumSpectra.mass_spectra.pipeline import tools
    root = tmp_path / "data"
    root.mkdir()
    with pytest.raises(tools.MsconvertNotFound):
        create_app(allowed_roots=[str(root)], work_dir=str(tmp_path / "work"),
                   msconvert=str(tmp_path / "nope.exe"))
