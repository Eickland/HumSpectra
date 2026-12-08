"""Golden-тест: текущий пайплайн на синтетических сценариях должен совпадать с эталоном."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synthetic_contracts import GoldenManifest  # noqa: E402
from synthetic_generator import generate  # noqa: E402
from synthetic_scenarios import SCENARIOS  # noqa: E402

from HumSpectra.mass_spectra.pipeline import PipelineParams, process_spectrum  # noqa: E402
from HumSpectra.mass_spectra.pipeline.contracts import (  # noqa: E402
    CONTRACTS_VERSION, validate_formulas, validate_peaks, validate_qc,
)

GOLDEN = ROOT / "tests" / "golden" / "classic_2026"
MANIFEST = GOLDEN / "manifest.json"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="golden manifest not generated")

NUMERIC_PEAKS = {"mz_raw", "mz_cal", "calib_ppm", "intensity", "noise", "SN", "apex",
                 "C", "H", "O", "N", "S", "theo_mz", "err_ppm", "n_candidates", "parent",
                 "charge"}
BOOL_PEAKS = {"assigned", "duplicate_formula", "polyether_series", "in_blank", "passes_filters", "final"}

NUMERIC_FORMULAS = {"C", "H", "O", "N", "S", "theo_mz", "mz_cal", "err_ppm", "n_candidates",
                    "intensity", "rel_intensity", "SN", "H/C", "O/C", "DBE", "DBE-O", "DBE-OC",
                    "AI", "AI_mod", "NOSC", "charge"}
BOOL_FORMULAS = {"CRAM"}


def _read_manifest() -> GoldenManifest:
    return GoldenManifest.model_validate_json(MANIFEST.read_text(encoding="utf-8"))


CASES = _read_manifest().cases if MANIFEST.exists() else []


def _params_from_manifest(d: dict) -> PipelineParams:
    d = dict(d)
    d["elements"] = {k: tuple(v) for k, v in d["elements"].items()}
    d["hc_range"] = tuple(d["hc_range"])
    d["fatty_acids"] = tuple(d["fatty_acids"])
    return PipelineParams(**d)


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


def _compare_frames(actual: pd.DataFrame, expected_path: Path, numeric: set, bools: set):
    expected = pd.read_csv(expected_path, keep_default_na=False)
    assert list(actual.columns) == list(expected.columns), "column order changed"
    assert len(actual) == len(expected), f"row count {len(actual)} != {len(expected)}"
    for col in actual.columns:
        a, e = actual[col], expected[col]
        if col in numeric:
            np.testing.assert_allclose(
                _to_num(a).to_numpy(float), _to_num(e).to_numpy(float),
                rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=f"column {col}")
        elif col in bools:
            assert (_to_bool(a).to_numpy() == _to_bool(e).to_numpy()).all(), f"column {col}"
        else:
            av = a.fillna("").astype(str).to_numpy()
            ev = e.fillna("").astype(str).to_numpy()
            assert (av == ev).all(), f"column {col}"


def _assert_close(a, e, path=""):
    if isinstance(e, dict):
        assert isinstance(a, dict), f"{path}: type"
        assert set(a) == set(e), f"{path}: keys {set(a) ^ set(e)}"
        for k in e:
            _assert_close(a[k], e[k], f"{path}.{k}")
    elif isinstance(e, (list, tuple)):
        assert isinstance(a, (list, tuple)), f"{path}: type"
        assert len(a) == len(e), f"{path}: length"
        for i, (ai, ei) in enumerate(zip(a, e)):
            _assert_close(ai, ei, f"{path}[{i}]")
    elif isinstance(e, (int, float)) and not isinstance(e, bool):
        assert abs(float(a) - float(e)) <= 1e-9 * max(1.0, abs(float(e))), f"{path}: {a} != {e}"
    else:
        assert a == e, f"{path}: {a!r} != {e!r}"


def test_manifest_contract_version():
    assert _read_manifest().contract_version == CONTRACTS_VERSION


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.scenario)
def test_golden(case):
    pytest.importorskip("pyopenms")
    scen = SCENARIOS[case.scenario]
    synth = generate(scen)
    assert synth.sha256() == case.input_sha256, "synthetic input changed"

    params = _params_from_manifest(_read_manifest().pipeline_params)
    with tempfile.TemporaryDirectory() as td:
        mzml = Path(td) / f"{case.scenario}.mzML"
        synth.write_mzml(mzml)
        peaks, formulas, qc = process_spectrum(mzml, params, name=case.scenario)

    peaks.insert(0, "sample", case.scenario)
    qc["sample"] = case.scenario
    qc["file"] = f"{case.scenario}.mzML"
    validate_peaks(peaks, require_sample=True)
    validate_formulas(formulas)
    validate_qc(qc)

    case_dir = GOLDEN / case.scenario
    _compare_frames(peaks, case_dir / "peaks.csv", NUMERIC_PEAKS, BOOL_PEAKS)
    _compare_frames(formulas, case_dir / "formulas.csv", NUMERIC_FORMULAS, BOOL_FORMULAS)

    expected_qc = json.loads((case_dir / "qc.json").read_text(encoding="utf-8"))
    assert expected_qc["contract"]["version"] == CONTRACTS_VERSION
    for key in ("peaks", "assigned", "final", "duplicate", "iso13C", "iso34S", "quality", "assign_tol_ppm"):
        _assert_close(qc[key], expected_qc[key], key)
    _assert_close(qc["calibration"], expected_qc["calibration"], "calibration")
    _assert_close(qc["params"], expected_qc["params"], "params")
