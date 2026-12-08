"""Контракт v2: заряд пика/формулы и многозарядное приписывание."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.assignment import assign_nearest, label_isotopes
from HumSpectra.mass_spectra.pipeline.contracts import (
    CONTRACTS_VERSION, FORMULAS_COLUMNS, PEAKS_COLUMNS, validate_formulas, validate_peaks,
)
from HumSpectra.mass_spectra.pipeline.core.config import RunConfig, StepConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry
from HumSpectra.mass_spectra.pipeline.library import (
    C13_ABUNDANCE, C13_DELTA, DEFAULT_ELEMENTS, brutto_string, formula_library, ion_shift,
)
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.run import PipelineParams, _config_from_params
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners

GOLDEN = __import__("pathlib").Path(__file__).resolve().parent / "golden" / "classic_2026"


def _peaks_row(**over) -> dict:
    row = {
        "sample": "s", "mz_raw": 100.0, "mz_cal": 100.0, "calib_ppm": 0.0,
        "intensity": 1.0, "noise": 0.1, "SN": 10.0, "apex": 1.0,
        "C": 6, "H": 6, "O": 2, "N": 0, "S": 0, "theo_mz": 100.0, "err_ppm": 0.0,
        "assigned": True, "charge": 1, "n_candidates": 1, "formula": "C6H6O2",
        "isotope": "", "parent": -1, "S34_check": "", "duplicate_formula": False,
        "contaminant": "", "polyether_series": False, "in_blank": False,
        "passes_filters": True, "final": True,
    }
    row.update(over)
    return row


def test_contract_v2_columns():
    assert CONTRACTS_VERSION == "2"
    assert "charge" in PEAKS_COLUMNS and "charge" in FORMULAS_COLUMNS
    assert PEAKS_COLUMNS.index("charge") == PEAKS_COLUMNS.index("assigned") + 1
    assert FORMULAS_COLUMNS[:2] == ("formula", "charge")


def test_validate_peaks_charge():
    df = pd.DataFrame([_peaks_row()])
    validate_peaks(df, require_sample=True)
    with pytest.raises(ValueError, match="assigned peaks"):
        validate_peaks(pd.DataFrame([_peaks_row(assigned=True, charge=0)]), require_sample=True)
    with pytest.raises(ValueError, match="unassigned peaks"):
        validate_peaks(pd.DataFrame([_peaks_row(assigned=False, charge=1)]), require_sample=True)
    with pytest.raises(ValueError, match="integer"):
        validate_peaks(pd.DataFrame([_peaks_row(charge=1.5)]), require_sample=True)


def test_validate_formulas_charge():
    if not (GOLDEN / "cho_easy" / "formulas.csv").exists():
        pytest.skip("golden missing")
    F = pd.read_csv(GOLDEN / "cho_easy" / "formulas.csv")
    validate_formulas(F)
    bad = F.copy()
    bad["charge"] = 0
    with pytest.raises(ValueError):
        validate_formulas(bad)


def test_multi_charge_assignment():
    lib = formula_library()
    lib = lib[(lib["N"] == 0) & (lib["S"] == 0)]
    sel = lib[(lib["C"].between(8, 16)) & (lib["O"].between(0, 6))]
    sel = sel.iloc[np.linspace(0, len(sel) - 1, 8).astype(int)]
    mass = sel["mass"].to_numpy(float)
    shift = ion_shift("-")
    mz1 = mass - shift
    mz2 = mass / 2 - shift
    A = assign_nearest(np.concatenate([mz1, mz2]), lib, 1.0, charge_max=2)
    assert A["charge"].tolist()[:8] == [1] * 8
    assert A["charge"].tolist()[8:] == [2] * 8
    expected = [brutto_string(int(r.C), int(r.H), int(r.O), int(r.N), int(r.S))
                for r in sel.itertuples()]
    assert A["formula"].tolist()[:8] == expected
    assert A["formula"].tolist()[8:] == expected
    assert np.all(A["err_ppm"].abs() < 0.5)
    assert A["n_candidates"].min() >= 1

    # пик вне библиотеки остаётся без заряда и формулы
    B = assign_nearest(np.array([1234.5678]), lib, 0.5, charge_max=2)
    assert B.loc[0, "assigned"] == False and B.loc[0, "charge"] == 0  # noqa: E712


def test_multi_charge_isotope_delta():
    z = 2
    shift = ion_shift("-")
    lib = formula_library()
    row = lib[(lib["C"] == 20) & (lib["O"] == 5) & (lib["N"] == 0) & (lib["S"] == 0)].iloc[0]
    mz = float(row["mass"]) / z - shift
    ratio = C13_ABUNDANCE * 20
    table = pd.DataFrame({
        "mz_cal": [mz, mz + C13_DELTA / z],
        "intensity": [1000.0, 1000.0 * ratio],
        "noise": [1.0, 1.0],
        "assigned": [True, False],
        "charge": [z, 0],
        "C": [20, 0], "H": [int(row["H"]), 0], "O": [5, 0], "N": [0, 0], "S": [0, 0],
        "theo_mz": [mz, np.nan], "err_ppm": [0.0, np.nan],
        "formula": ["C20H30O5", ""], "n_candidates": [1, 0],
    })
    T = label_isotopes(table, ppm=1.0)
    assert T.loc[1, "isotope"] == "13C"
    assert T.loc[1, "parent"] == 0
    assert T.loc[1, "assigned"] == False  # noqa: E712
    assert T.loc[1, "charge"] == 0
    assert T.loc[0, "charge"] == 2


def test_charge_max_in_config():
    cfg = _config_from_params(PipelineParams(charge_max=2))
    step = cfg.step("assign", "nearest")
    assert step.params["charge_max"] == 2


def test_pipeline_multi_charge_table(tmp_path):
    """Табличный pipeline: assign с charge_max=2 → заряд в peaks и formulas."""
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    lib = formula_library()
    sel = lib[(lib["N"] == 0) & (lib["S"] == 0) & lib["C"].between(8, 16)]
    sel = sel.iloc[np.linspace(0, len(sel) - 1, 40).astype(int)]
    mz2 = sel["mass"].to_numpy(float) / 2 - ion_shift("-")
    # оставляем только массы, где нет однозарядного кандидата в том же окне:
    # иначе m/z при z=2 физически неотличим от [M−H]⁻ другой формулы
    one = assign_nearest(mz2, lib, 1.0, charge_max=1)
    unique = ~one["assigned"].to_numpy()
    sel = sel[unique].head(10)
    mz = sel["mass"].to_numpy(float) / 2 - ion_shift("-")
    path = tmp_path / "z2.csv"
    pd.DataFrame({"mass": mz, "intensity": np.full(len(mz), 1000.0)}).to_csv(path, index=False)

    steps = (
        StepConfig(stage="load", algorithm="peak_table", params={}),
        StepConfig(stage="library", algorithm="brutto_rules",
                   params={"elements": {k: list(v) for k, v in DEFAULT_ELEMENTS.items()},
                           "sign": "-"}),
        StepConfig(stage="assign", algorithm="nearest",
                   params={"charge_max": 2, "tol_ppm": 1.0}),
        StepConfig(stage="descriptors", algorithm="formula_metrics", params={}),
    )
    cfg = resolve_config(RunConfig(recipe="z2", steps=steps), reg)
    T, F, qc = run_spectrum(str(path), cfg, reg, name="z2")
    validate_formulas(F)
    assert len(F) == len(sel)
    assert set(F["charge"]) == {2}
    assert set(T.loc[T["assigned"], "charge"]) == {2}
    assert qc["n_multi_charge"] == len(sel)
    assert qc["charge_states"].get("2") == len(sel)
