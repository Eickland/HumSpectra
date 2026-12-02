"""Генератор синтетических профильных FT-ICR спектров DOM/гуминовых веществ.

Детерминирован сценарием (seed + параметры). Возвращает профиль (mz, intensity),
truth-таблицу и метаданные; умеет писать mzML.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from HumSpectra.mass_spectra.pipeline.library import (
    C13_ABUNDANCE,
    C13_DELTA,
    S34_ABUNDANCE,
    S34_DELTA,
    ELECTRON,
    PROTON_H,
    formula_library,
    brutto_string,
)

from synthetic_contracts import Scenario

TRUE_COLUMNS = ("formula", "C", "H", "O", "N", "S", "charge",
                "theo_mz", "meas_mz", "intensity", "sn", "isotope", "parent", "role")

_ELEM_MASS = {"C": 12.0, "H": 1.007825, "O": 15.994915, "N": 14.003074, "S": 31.972071}


def _neutral_mass(c, h, o, n, s) -> float:
    return c * _ELEM_MASS["C"] + h * _ELEM_MASS["H"] + o * _ELEM_MASS["O"] \
        + n * _ELEM_MASS["N"] + s * _ELEM_MASS["S"]


def _expand_series(F: pd.DataFrame, scen: Scenario) -> pd.DataFrame:
    """Добавить гомологические ряды CH2/O к базовым формулам."""
    if not scen.series_length:
        return F
    mz0, mz1 = scen.mz_range
    rows = [r for _, r in F.iterrows()]
    seen = {(int(r.C), int(r.H), int(r.O), int(r.N), int(r.S)) for _, r in F.iterrows()}
    for _, f in F.iterrows():
        for k in range(1, scen.series_length + 1):
            if scen.series_step == "CH2":
                c, h, o = int(f.C) + k, int(f.H) + 2 * k, int(f.O)
            else:
                c, h, o = int(f.C), int(f.H), int(f.O) + k
            n, s = int(f.N), int(f.S)
            key = (c, h, o, n, s)
            if key in seen:
                continue
            mass = _neutral_mass(c, h, o, n, s)
            mz = _ion_mz(mass, 1, scen.sign)
            if not (mz0 + 5.0 <= mz <= mz1 - 10.0):
                continue
            seen.add(key)
            row = f.copy()
            row["C"], row["H"], row["O"], row["N"], row["S"] = c, h, o, n, s
            row["mass"], row["mz"] = mass, mz
            rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(subset=["C", "H", "O", "N", "S"]).reset_index(drop=True)


def _ion_mz(mass: float, z: int, sign: str) -> float:
    """m/z иона для нейтральной массы mass при заряде z."""
    if z < 1:
        raise ValueError("charge must be >= 1")
    if sign == "-":
        return (mass - z * (PROTON_H - ELECTRON)) / z
    if sign == "+":
        return (mass + z * (PROTON_H - ELECTRON)) / z
    return mass / z


def _error_ppm(mz: np.ndarray, scen: Scenario, rng: np.random.Generator) -> np.ndarray:
    mz = np.asarray(mz, float)
    e = np.full_like(mz, scen.error.offset_ppm, dtype=float)
    e += scen.error.slope_ppm_per_100da * (mz - 400.0) / 100.0
    if scen.error.periodic_ppm and scen.error.period:
        e += scen.error.periodic_ppm * np.sin(2.0 * np.pi * (1.0 / mz) / scen.error.period)
    if scen.error.jitter_ppm:
        e += rng.normal(0.0, scen.error.jitter_ppm, size=mz.shape)
    return e


def _sample_sn(n: int, scen: Scenario, rng: np.random.Generator) -> np.ndarray:
    lo, hi = scen.sn_range
    if scen.intensity_distribution == "lognormal":
        med = np.sqrt(lo * hi)
        sigma = 0.8
        sn = rng.lognormal(mean=np.log(med), sigma=sigma, size=n)
        sn = np.clip(sn, lo, hi)
    else:
        sn = np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))
    return sn


def _select_formulas(scen: Scenario, rng: np.random.Generator) -> pd.DataFrame:
    lib = formula_library(scen.composition, scen.sign).copy()
    mz0, mz1 = scen.mz_range
    lib = lib[(lib["mz"] > mz0 + 5.0) & (lib["mz"] < mz1 - 10.0)]
    lib = lib[lib["H"] / lib["C"] >= scen.hc_range[0]]
    lib = lib[lib["H"] / lib["C"] <= scen.hc_range[1]]
    lib = lib[lib["O"] / lib["C"] >= scen.oc_range[0]]
    lib = lib[lib["O"] / lib["C"] <= scen.oc_range[1]]
    if scen.min_separation_ppm > 0 and len(lib):
        lib = lib.sort_values("mz")
        keep, last = [], -np.inf
        for idx, m in zip(lib.index, lib["mz"].to_numpy()):
            if m - last > m * scen.min_separation_ppm * 1e-6:
                keep.append(idx)
                last = m
        lib = lib.loc[keep]
    if len(lib) == 0:
        raise ValueError(f"{scen.id}: no formulas satisfy constraints")
    n = min(scen.n_formulas, len(lib))
    idx = rng.choice(len(lib), size=n, replace=False)
    return lib.iloc[np.sort(idx)].reset_index(drop=True)


def generate(scen: Scenario) -> "SyntheticSpectrum":
    rng = np.random.default_rng(scen.seed)
    mz0, mz1 = scen.mz_range
    mz = mz0 * np.exp(np.arange(0.0, np.log(mz1 / mz0), scen.grid_step_rel))
    if mz[-1] >= mz1:
        mz = mz[mz < mz1]

    level = scen.noise.level_200 * (1.0 + (scen.noise.growth - 1.0) * (mz - mz0) / (mz1 - mz0))
    if scen.noise.kind == "gaussian":
        intensity = rng.normal(0.0, level, size=mz.shape)
        intensity = np.clip(intensity, 0.0, None)
    else:
        intensity = rng.rayleigh(level / 1.1774)

    truth_rows = []
    if not scen.blank:
        F = _select_formulas(scen, rng)
        if scen.series_length:
            F = _expand_series(F, scen)
        sn_true = _sample_sn(len(F), scen, rng)
        for (_, f), sn in zip(F.iterrows(), sn_true):
            z = (int(scen.charge_states[0]) if len(scen.charge_states) == 1
                 else int(rng.choice(scen.charge_states)))
            mono = _ion_mz(float(f["mass"]), z, scen.sign)
            cluster = [(mono, 1.0, "", -1, "monoisotopic")]
            if "13C" in scen.isotopes and f["C"] > 0:
                cluster.append((mono + C13_DELTA / z, C13_ABUNDANCE * f["C"], "13C", 0, "isotopologue"))
            if "34S" in scen.isotopes and f["S"] > 0:
                cluster.append((mono + S34_DELTA / z, S34_ABUNDANCE * f["S"], "34S", 0, "isotopologue"))
            base_row = len(truth_rows)
            for theo, amp, iso, parent_off, role in cluster:
                e = float(_error_ppm(np.array([theo]), scen, rng)[0])
                meas = theo * (1.0 + e * 1e-6)
                local = float(np.interp(meas, mz, level))
                height = sn * amp * local
                sigma = meas / scen.resolution / 2.355
                sl = slice(np.searchsorted(mz, meas - 6 * sigma), np.searchsorted(mz, meas + 6 * sigma))
                if sl.stop > sl.start:
                    if scen.peak_shape == "lorentzian":
                        g = 1.0 / (1.0 + ((mz[sl] - meas) / (sigma * 1.1774)) ** 2)
                    else:
                        g = np.exp(-0.5 * ((mz[sl] - meas) / sigma) ** 2)
                    intensity[sl] += height * g
                truth_rows.append(dict(
                    formula=brutto_string(int(f["C"]), int(f["H"]), int(f["O"]), int(f["N"]), int(f["S"])),
                    C=int(f["C"]), H=int(f["H"]), O=int(f["O"]), N=int(f["N"]), S=int(f["S"]),
                    charge=z, theo_mz=theo, meas_mz=meas, intensity=height, sn=height / local,
                    isotope=iso, parent=base_row if iso else -1, role=role,
                ))

    truth = pd.DataFrame(truth_rows, columns=list(TRUE_COLUMNS))
    meta = dict(
        scenario=scen.id, seed=scen.seed, generator_version=scen.generator_version,
        grid_points=int(len(mz)), n_formulas=int(len(truth[truth["role"] == "monoisotopic"])) if len(truth) else 0,
        n_peaks=int(len(truth)), mz_min=float(mz[0]), mz_max=float(mz[-1]),
        noise_kind=scen.noise.kind, noise_level_200=scen.noise.level_200, noise_growth=scen.noise.growth,
        error_offset_ppm=scen.error.offset_ppm, error_slope_ppm_per_100da=scen.error.slope_ppm_per_100da,
        error_periodic_ppm=scen.error.periodic_ppm, error_period=scen.error.period,
        scenario_json=scen.model_dump_json(),
    )
    return SyntheticSpectrum(scenario=scen, mz=mz, intensity=intensity.astype(np.float64), truth=truth, meta=meta)


@dataclass
class SyntheticSpectrum:
    scenario: Scenario
    mz: np.ndarray
    intensity: np.ndarray
    truth: pd.DataFrame
    meta: Dict[str, object] = field(default_factory=dict)

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.mz.astype("<f8").tobytes())
        h.update(self.intensity.astype("<f8").tobytes())
        h.update(self.scenario.model_dump_json().encode("utf-8"))
        return h.hexdigest()

    def write_mzml(self, path) -> None:
        from pyopenms import MSExperiment, MSSpectrum, MzMLFile
        s = MSSpectrum()
        s.setMSLevel(1)
        s.set_peaks((self.mz, self.intensity))
        e = MSExperiment()
        e.addSpectrum(s)
        MzMLFile().store(str(path), e)
