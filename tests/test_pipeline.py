"""Parity нового пайплайна с golden и запись провенанса (этап 1.5)."""
import json
from pathlib import Path

import pytest

from HumSpectra.mass_spectra.pipeline.contracts import CONTRACTS_VERSION
from HumSpectra.mass_spectra.pipeline.core import Registry, resolve_config
from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.recipes import CLASSIC_2026
from HumSpectra.mass_spectra.pipeline.run import run_batch
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from synthetic_ftms import make_spectrum, write_mzml
from synthetic_generator import generate
from synthetic_scenarios import GOLDEN_SCENARIOS, SCENARIOS
from test_golden import (
    BOOL_FORMULAS, BOOL_PEAKS, NUMERIC_FORMULAS, NUMERIC_PEAKS, _compare_frames,
)

GOLDEN = Path(__file__).resolve().parent / "golden" / "classic_2026"


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    return reg


@pytest.fixture(scope="module")
def config(registry):
    return resolve_config(CLASSIC_2026, registry)


@pytest.mark.parametrize("name", GOLDEN_SCENARIOS)
def test_pipeline_matches_golden(name, registry, config, tmp_path):
    synth = generate(SCENARIOS[name])
    mzml = tmp_path / f"{name}.mzML"
    synth.write_mzml(mzml)
    T, F, qc = run_spectrum(str(mzml), config, registry, name=name)
    T.insert(0, "sample", name)

    case = GOLDEN / name
    _compare_frames(T, case / "peaks.csv", NUMERIC_PEAKS, BOOL_PEAKS)
    _compare_frames(F, case / "formulas.csv", NUMERIC_FORMULAS, BOOL_FORMULAS)

    expected = json.loads((case / "qc.json").read_text(encoding="utf-8"))
    for key in ("peaks", "assigned", "final", "quality", "assign_tol_ppm", "duplicate",
                "iso13C", "iso34S"):
        assert qc[key] == expected[key], key
    if expected["calibration"] is None:
        assert qc["calibration"] is None
    else:
        assert qc["calibration"]["n"] == expected["calibration"]["n"]
        assert qc["calibration"]["rms"] == pytest.approx(expected["calibration"]["rms"], abs=1e-12)


def test_provenance_written(registry, config, tmp_path):
    synth = generate(SCENARIOS["cho_easy"])
    mzml = tmp_path / "cho_easy.mzML"
    synth.write_mzml(mzml)
    db_path = tmp_path / "prov.sqlite"
    with ProvenanceDB(str(db_path)) as db:
        T, F, qc = run_spectrum(str(mzml), config, registry, db=db, name="cho_easy",
                                run_id="run-test")
        assert db.runs()[0]["run_id"] == "run-test"
        assert db.runs()[0]["status"] == "ok"
        spectra = db.spectra("run-test")
        assert len(spectra) == 1
        steps = db.steps(run_id="run-test")
        assert len(steps) == 13
        assert all(s["status"] == "ok" for s in steps)
        assert len({s["params_hash"] for s in steps}) == 13
        assert [s["stage"] for s in steps][:6] == ["convert", "read", "noise", "peaks",
                                                   "library", "calibrate"]
        assert db.find_param("peaks", "sn", 6.0)
        assert db.count_steps(spectra[0]["spectrum_id"]) == 13

    assert qc["provenance"]["run_id"] == "run-test"
    assert len(qc["provenance"]["steps"]) == 13
    assert all(s["step_id"] is not None for s in qc["provenance"]["steps"])
    assert qc["provenance"]["contract_version"] == CONTRACTS_VERSION


def test_run_batch_writes_provenance(tmp_path):
    pytest.importorskip("pyopenms")
    mz, I, F, truth = make_spectrum(seed=5, n_formulas=150)
    d = tmp_path / "data" / "day1" / "S1"
    d.mkdir(parents=True)
    write_mzml(d / "S1.mzML", mz, I)
    out = tmp_path / "out"
    run_batch(tmp_path / "data", out, groups={"g": "S1"})
    qc = json.loads((out / "qc" / "S1.json").read_text(encoding="utf-8"))
    assert len(qc["provenance"]["steps"]) == 13
    assert all(s["step_id"] is not None for s in qc["provenance"]["steps"])
    with ProvenanceDB(str(out / "provenance.sqlite")) as db:
        runs = db.runs()
        assert len(runs) == 1 and runs[0]["status"] == "ok"
        assert len(db.steps(run_id=runs[0]["run_id"])) == 13
