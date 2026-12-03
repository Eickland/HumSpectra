"""Локальный web API (без запуска обработки)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from HumSpectra.mass_spectra.pipeline.web import create_app


@pytest.fixture()
def client(tmp_path):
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


def test_algorithms_and_recipes(client):
    c, _ = client
    assert c.get("/api/algorithms").status_code == 200
    stages = c.get("/api/algorithms").json()
    assert any(x["stage"] == "calibrate" and x["id"] == "reference_offset" for x in stages)
    assert len(c.get("/api/recipes").json()) == 2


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
