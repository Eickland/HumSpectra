"""Синтетический профильный FT-ICR спектр с известными формулами, шумом и ошибкой калибровки (для тестов pipeline)."""
import numpy as np
import pandas as pd

from HumSpectra.mass_spectra.pipeline.library import C13_DELTA, formula_library


def true_error_ppm(m, a=1.5, b=0.3):
    return a + b * (np.asarray(m, float) - 400) / 100


def make_spectrum(seed=0, n_formulas=900, mz_range=(200, 700), resolution=450_000, noise_200=1000.0,
                  noise_growth=2.0, err=(1.5, 0.3), formulas=None, step_rel=1.1e-6):
    rng = np.random.default_rng(seed)
    lib = formula_library()
    lib = lib[(lib.mz > mz_range[0] + 5) & (lib.mz < mz_range[1] - 10) & (lib.O >= 2) & (lib.N == 0)]
    lib = lib[(lib.H / lib.C).between(0.8, 1.7) & (lib.O / lib.C).between(0.2, 0.7)]
    if formulas is None:
        # формулы, далеко отстоящие друг от друга (> 10 ppm), чтобы пики не сливались
        cand = lib.sample(frac=1, random_state=seed).sort_values("mz")
        keep, last = [], -1.0
        for i, m in zip(cand.index, cand.mz):
            if m - last > m * 15e-6:
                keep.append(i); last = m
        F = cand.loc[keep].sample(min(n_formulas, len(keep)), random_state=seed).reset_index(drop=True)
    else:
        F = formulas.reset_index(drop=True)
    mz = mz_range[0] * np.exp(np.arange(0, np.log(mz_range[1] / mz_range[0]), step_rel))
    med = noise_200 * (1 + (noise_growth - 1) * (mz - mz_range[0]) / (mz_range[1] - mz_range[0]))
    I = rng.rayleigh(med / 1.1774)
    F["SN_true"] = np.exp(rng.uniform(np.log(12), np.log(600), len(F)))
    a, b = err
    rows = []
    for _, f in F.iterrows():
        for mm, amp, iso in ((f.mz, 1.0, ""), (f.mz + C13_DELTA, 0.0107 * f.C, "13C")):
            meas = mm * (1 + true_error_ppm(mm, a, b) * 1e-6)
            local = np.interp(meas, mz, med)
            height = f.SN_true * amp * local
            w = meas / resolution / 2.355
            sl = slice(np.searchsorted(mz, meas - 6 * w), np.searchsorted(mz, meas + 6 * w))
            I[sl] += height * np.exp(-0.5 * ((mz[sl] - meas) / w) ** 2)
            rows.append(dict(theo=mm, meas=meas, iso=iso, C=f.C, H=f.H, O=f.O, N=f.N, S=f.S, height=height, sn=height / local))
    return mz, I, F, pd.DataFrame(rows)


def write_mzml(path, mz, I):
    from pyopenms import MSExperiment, MSSpectrum, MzMLFile
    s = MSSpectrum(); s.setMSLevel(1); s.set_peaks((mz, I))
    e = MSExperiment(); e.addSpectrum(s); MzMLFile().store(str(path), e)
