"""Paper export: methods, S1–S3, checksums (этап 3.3)."""
import hashlib
import json

import pandas as pd

from HumSpectra.mass_spectra.pipeline.cli import main as cli_main
from HumSpectra.mass_spectra.pipeline.paper import export_paper


def _frames():
    features = pd.DataFrame([
        dict(feature_id="F1", mz=300.0, formula="C10H19NO5", n_samples=3, n_formulas=2,
             confidence=0.9, formula_freq=0.67, err_median=0.1,
             alternatives="C11H21O5", replacement_pairs="C11H21O5->C10H19NO5:N/CH2:-12.6mDa"),
        dict(feature_id="F2", mz=400.0, formula="C15H30O6", n_samples=3, n_formulas=1,
             confidence=0.95, formula_freq=1.0, err_median=0.05),
    ])
    long = pd.DataFrame([
        dict(feature_id="F1", sample="A1", mz=300.0, intensity=10.0, err_ppm=0.1,
             formula="C10H19NO5", SN=50.0, rt=None),
        dict(feature_id="F1", sample="B1", mz=300.0, intensity=9.0, err_ppm=0.1,
             formula="C10H19NO5", SN=50.0, rt=None),
        dict(feature_id="F2", sample="A1", mz=400.0, intensity=20.0, err_ppm=0.05,
             formula="C15H30O6", SN=60.0, rt=None),
        dict(feature_id="F2", sample="B1", mz=400.0, intensity=18.0, err_ppm=0.06,
             formula="C15H30O6", SN=60.0, rt=None),
    ])
    stats = pd.DataFrame([dict(metric="n_features", p=0.5, cliff_delta=0.2)])
    return features, long, stats


def test_export_paper(tmp_path):
    features, long, stats = _frames()
    out = export_paper(tmp_path / "paper", features, long, stats,
                       title="Baikal DOM", project="P1",
                       provenance={"run_id": "run1", "steps": [
                           dict(stage="align", algorithm="mz_tol_cluster", version="1.0.0",
                                params_hash="abc123")]})
    for f in ("paper_methods.md", "table_s1_features.csv", "table_s2_samples.csv",
              "table_s3_statistics.csv", "manifest.json"):
        assert (out / f).exists(), f
    assert (out / "figure_van_krevelen.png").exists()
    assert (out / "figure_error.png").exists()
    text = (out / "paper_methods.md").read_text(encoding="utf-8")
    assert "N/CH2" in text and "mz_tol_cluster" in text
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in man["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha


def test_paper_cli(tmp_path):
    features, long, _ = _frames()
    d = tmp_path / "dataset"
    d.mkdir()
    features.to_csv(d / "dataset_features.csv", index=False)
    long.to_csv(d / "dataset_long.csv", index=False)
    assert cli_main(["paper", "--dataset", str(d), "--out", str(tmp_path / "paper"),
                     "--title", "T"]) == 0
    assert (tmp_path / "paper" / "paper_methods.md").exists()
