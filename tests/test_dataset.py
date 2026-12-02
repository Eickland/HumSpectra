"""Тесты dataset-уровня (этап 3)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.dataset import (
    align_peaks, blank_filter, consolidate, dataset_statistics, export_dataset,
    flag_errors, run_dataset, sample_summary,
)
from HumSpectra.mass_spectra.pipeline.dataset_run import run_dataset_recorded
from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB
from HumSpectra.mass_spectra.pipeline.db.repository import SCHEMA_VERSION
from HumSpectra.mass_spectra.pipeline.replay import replay_dataset_run


def _peaks(rows):
    return pd.DataFrame(rows, columns=["mz_cal", "intensity", "err_ppm", "formula", "SN"])


@pytest.fixture()
def peaks_by_sample():
    return {
        "A1": _peaks([[300.0000, 100.0, 0.05, "C10H20O5", 50],
                      [400.0000, 200.0, 0.02, "C15H30O6", 80],
                      [500.0000, 150.0, -0.03, "C20H40O7", 60]]),
        "A2": _peaks([[300.0001, 110.0, 0.04, "C10H20O5", 55],
                      [400.0000, 190.0, 0.03, "C15H30O6", 75],
                      [500.0001, 140.0, -0.02, "C20H40O7", 58]]),
        "B1": _peaks([[300.0001, 90.0, 0.06, "C10H20O5", 45],
                      [400.0001, 180.0, 0.01, "C14H32O7", 70],
                      [500.0000, 120.0, 0.00, "C20H40O7", 50]]),
    }


def test_consolidation_confidence_and_replacements():
    long = pd.DataFrame([
        dict(feature_id="F1", sample="A", mz=300.0, intensity=100.0, err_ppm=0.1,
             formula="C10H19NO5", SN=50.0, rt=None),
        dict(feature_id="F1", sample="B", mz=300.0, intensity=90.0, err_ppm=0.2,
             formula="C10H19NO5", SN=50.0, rt=None),
        dict(feature_id="F1", sample="C", mz=300.0, intensity=80.0, err_ppm=0.3,
             formula="C11H21O5", SN=50.0, rt=None),
    ])
    cons, lc = consolidate(long)
    row = cons.iloc[0]
    assert row["formula"] == "C10H19NO5"
    assert 0.0 <= row["confidence"] <= 1.0
    assert "N/CH2" in row["replacement_pairs"]
    assert "feature_confidence" in lc.columns


def test_isotope_support_in_confidence():
    long = pd.DataFrame([
        dict(feature_id="F1", sample="A", mz=300.0, intensity=100.0, err_ppm=0.1,
             formula="C10H20O5", SN=50.0, rt=None, S34_check=True, isotope="34S"),
        dict(feature_id="F1", sample="B", mz=300.0, intensity=90.0, err_ppm=0.2,
             formula="C10H20O5", SN=50.0, rt=None, S34_check=True, isotope="34S"),
        dict(feature_id="F1", sample="C", mz=300.0, intensity=80.0, err_ppm=0.3,
             formula="C11H22O5", SN=50.0, rt=None, S34_check=False, isotope=""),
    ])
    cons, _ = consolidate(long)
    row = cons.iloc[0]
    assert row["formula"] == "C10H20O5"
    assert row["isotope_support"] > 0.5


def test_align_and_consolidate(peaks_by_sample):
    features, long = align_peaks(peaks_by_sample, mz_tol_ppm=1.0)
    assert len(features) == 3
    assert len(long) == 9
    assert features["n_samples"].tolist() == [3, 3, 3]
    cons, lc = consolidate(long)
    f400 = cons[cons["mz"].between(399.9, 400.1)].iloc[0]
    assert f400["formula"] == "C15H30O6"          # 2 против 1
    assert f400["n_formulas"] == 2
    assert "C14H32O7" in f400["alternatives"]
    assert "formula_final" in lc.columns


def test_align_with_sample_ids(peaks_by_sample):
    _, long = align_peaks(peaks_by_sample, mz_tol_ppm=1.0,
                          sample_ids={"A1": "S1", "A2": "S2", "B1": "S3"})
    assert set(long["sample_id"]) == {"S1", "S2", "S3"}


def test_blank_filter(peaks_by_sample):
    features, long = align_peaks(peaks_by_sample, mz_tol_ppm=1.0)
    cons, _ = consolidate(long)
    out = blank_filter(cons, {"C10H20O5"})
    assert out.loc[out["formula"] == "C10H20O5", "in_blank"].all()
    assert not out.loc[out["formula"] == "C15H30O6", "in_blank"].any()


def test_flag_errors():
    n = 25
    mz = np.linspace(250, 650, n)
    err = np.full(n, 0.05)
    err[12] = 5.0
    long = pd.DataFrame(dict(feature_id=[f"F{i:06d}" for i in range(n)],
                             sample="A", mz=mz, intensity=1.0, err_ppm=err,
                             formula="C10H20O5", SN=10.0, rt=None))
    flags = flag_errors(long, window_frac=0.1, n_sigma=4.0)
    assert bool(flags.iloc[12])
    assert flags.sum() == 1


def test_sample_summary_and_stats(peaks_by_sample):
    _, long = align_peaks(peaks_by_sample, mz_tol_ppm=1.0)
    s = sample_summary(long)
    assert len(s) == 3
    assert (s["n_features"] == 3).all()
    stats = dataset_statistics(long, {"A1": "A", "A2": "A", "B1": "B"})
    assert len(stats) > 0
    assert "p" in stats.columns
    assert "ci_low_A" in stats.columns and "ci_high_B" in stats.columns


def test_export_dataset(tmp_path, peaks_by_sample):
    features, long = align_peaks(peaks_by_sample, mz_tol_ppm=1.0)
    cons, _ = consolidate(long)
    stats = dataset_statistics(long, {"A1": "A", "A2": "A", "B1": "B"})
    out = export_dataset(tmp_path / "dataset", cons, long, stats, {"recipe": "test"})
    for f in ("dataset_features.csv", "dataset_long.csv", "dataset_statistics.csv",
              "dataset_manifest.json", "methods.md"):
        assert (Path(out) / f).exists(), f
    man = json.loads((Path(out) / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == "dataset_v1"


def test_run_dataset(tmp_path, peaks_by_sample):
    root = tmp_path / "results"
    (root / "peaks").mkdir(parents=True)
    for sample, df in peaks_by_sample.items():
        df.to_csv(root / "peaks" / f"{sample}.csv", index=False)
    pd.DataFrame({"formula": ["C10H20O5"]}).to_csv(root / "blank_formulas.csv", index=False)
    out = tmp_path / "dataset"
    res = run_dataset(root, out, groups={"A": "A", "B": "B"})
    assert len(res["features"]) == 2          # C10 удалён бланком
    assert (out / "dataset_features.csv").exists()
    assert (out / "methods.md").exists()


def test_run_dataset_recorded(tmp_path, peaks_by_sample):
    root = tmp_path / "results"
    (root / "peaks").mkdir(parents=True)
    for sample, df in peaks_by_sample.items():
        df.to_csv(root / "peaks" / f"{sample}.csv", index=False)
    pd.DataFrame({"formula": ["C10H20O5"]}).to_csv(root / "blank_formulas.csv", index=False)
    db = ProvenanceDB(str(tmp_path / "prov.sqlite"))
    db.upsert_project("P1", "Baikal")
    db.upsert_experiment("E1", "P1", "DOM")
    for code in ("A1", "A2", "B1"):
        db.upsert_sample(f"S_{code}", "P1", code,
                         {"depth_m": 10} if code == "A1" else {})
    res = run_dataset_recorded(root, tmp_path / "dataset", groups={"A": "A", "B": "B"},
                               db=db, project_id="P1", experiment_id="E1")
    assert db.schema_version == SCHEMA_VERSION
    assert db.runs(project_id="P1")[0]["run_id"] == res["run_id"]
    steps = db.steps(run_id=res["run_id"])
    assert len(steps) >= 5
    assert all(s["scope"] == "dataset" for s in steps)
    assert all(s["status"] == "ok" for s in steps)
    assert res["provenance"]["steps"][0]["step_id"] is not None
    assert set(res["long"]["sample_id"]) == {"S_A1", "S_A2", "S_B1"}
    assert res["long"]["meta_json"].str.contains("depth_m").any()
    report = replay_dataset_run(db, res["run_id"])
    assert report["n_diff"] == 0
    assert report["n_matched"] >= 5
    assert len(db.runs()) == 2
    db.close()
