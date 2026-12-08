import json

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline import (PipelineParams, assign_nearest, calibrate_peaks, cho_subset, cliffs_delta,
                                              compare_groups, esi_negative_contaminants, formula_library, formula_metrics,
                                              label_isotopes, local_noise, mark_duplicates, mass_accuracy, pick_peaks,
                                              polyether_series, process_spectrum, run_batch, sn_to_percentile)
from HumSpectra.mass_spectra.pipeline.library import nearest
from synthetic_ftms import make_spectrum, true_error_ppm, write_mzml


@pytest.fixture(scope="module")
def spectrum():
    return make_spectrum(seed=1)


@pytest.fixture(scope="module")
def picked(spectrum):
    mz, I, F, truth = spectrum
    noise, cen, val = local_noise(mz, I)
    return pick_peaks(mz, I, noise, sn=6), noise, cen, val


def test_local_noise_follows_growth(spectrum, picked):
    mz, I, F, truth = spectrum
    _, noise, cen, val = picked
    assert val[-1] / val[0] == pytest.approx(2.0 * (1 - 0) * 0.95, rel=0.15)   # шум растёт ~вдвое
    true_med = 1000 * (1 + (cen - 200) / 500)
    assert np.median(np.abs(val / true_med - 1)) < 0.05


def test_pick_peaks_finds_injected_peaks(spectrum, picked):
    mz, I, F, truth = spectrum
    pk = picked[0]
    t = truth[truth.sn >= 8]
    j, e = nearest(np.sort(pk.mz.to_numpy()), t.meas.to_numpy())
    assert np.mean(np.abs(e) < 0.3) > 0.97
    assert np.median(np.abs(e[np.abs(e) < 0.3])) < 0.03          # центроид точнее 0.03 ppm


def test_no_upper_cut(spectrum, picked):
    pk = picked[0]
    assert pk.intensity.max() >= 0.9 * spectrum[3].height.max()


def test_calibration_recovers_error(spectrum, picked):
    pk = picked[0]
    cho = cho_subset(formula_library())
    model, rep = calibrate_peaks(pk, cho)
    assert rep is not None and rep["n"] > 100
    for m in (250, 400, 600):
        assert model(np.array([m]))[0] == pytest.approx(true_error_ppm(m), abs=0.1)


def test_assignment_and_isotopes(spectrum, picked):
    mz, I, F, truth = spectrum
    pk = picked[0].copy()
    lib = formula_library()
    model, _ = calibrate_peaks(pk, cho_subset(lib))
    pk["mz_cal"] = pk.mz / (1 + model(pk.mz.to_numpy()) * 1e-6)
    sigma, n = mass_accuracy(pk, pk.mz_cal.to_numpy(), cho_subset(lib))
    assert sigma < 0.1
    A = assign_nearest(pk.mz_cal.to_numpy(), lib, 0.5)
    T = label_isotopes(pd.concat([pk.reset_index(drop=True), A], axis=1))
    mono = truth[(truth.iso == "") & (truth.sn >= 10)]
    j, e = nearest(np.sort(T.mz.to_numpy()), mono.meas.to_numpy())
    o = np.argsort(T.mz.to_numpy())
    got = T.iloc[o[j]]
    same = (got.C.to_numpy() == mono.C.to_numpy()) & (got.H.to_numpy() == mono.H.to_numpy()) & (got.O.to_numpy() == mono.O.to_numpy())
    assert same.mean() > 0.95
    iso = truth[(truth.iso == "13C") & (truth.sn >= 10)]
    j, e = nearest(np.sort(T.mz.to_numpy()), iso.meas.to_numpy())
    assert (T.iloc[o[j]].isotope == "13C").mean() > 0.9
    assert not T.loc[T.isotope != "", "assigned"].any()
    assert not mark_duplicates(T[T.assigned].assign(intensity=T.intensity)).any()


def test_squares_standard_numbering():
    F = pd.DataFrame(dict(C=[18, 10, 10], H=[36, 16, 16], O=[2, 6, 9], N=0, S=0))
    sq = formula_metrics(F)["square"].tolist()
    assert sq == ["D05", "D14", "D19"]          # жирная кислота C18:0 → D05


def test_contaminants_and_polyether():
    c = esi_negative_contaminants()
    assert c["C16H32O2"] == "fatty acid" and c["C18H30O3S1"] == "LAS" and "C22H44O2" not in c
    F = pd.DataFrame(dict(C=[6, 8, 10, 12, 15], H=[14, 18, 22, 26, 22], O=[4, 5, 6, 7, 6], N=0, S=0))
    pe = polyether_series(F)
    assert pe[:4].all() and not pe[4]


def test_statistics():
    a, b = [1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]
    assert cliffs_delta([5, 6], [1, 2]) == 1.0
    D = pd.DataFrame(dict(group=["a"] * 5 + ["b"] * 6, x=a + b))
    S = compare_groups(D, "group", ["a", "b"], ["x"])
    from scipy.stats import mannwhitneyu
    assert S.p.iloc[0] == pytest.approx(mannwhitneyu(a, b).pvalue)


def test_sn_to_percentile():
    I = np.arange(1, 1001, dtype=float)
    p = sn_to_percentile(I, 9.0, 100.0)
    assert np.percentile(I, p) == pytest.approx(900.0)


def test_run_batch_end_to_end(tmp_path):
    pytest.importorskip("pyopenms")
    mz, I, F, truth = make_spectrum(seed=5, n_formulas=600)
    d = tmp_path / "data" / "day1"
    (d / "S1").mkdir(parents=True); (d / "MeOH").mkdir()
    write_mzml(d / "S1" / "S1.mzML", mz, I)
    # бланк: шум + 40 формул пробы
    mzb, Ib, _, _ = make_spectrum(seed=6, formulas=F.head(40), noise_200=1000.0)
    write_mzml(d / "MeOH" / "MeOH.mzML", mzb, Ib)
    res = run_batch(tmp_path / "data", tmp_path / "out", blank=d / "MeOH", groups={"g": "S"})
    out = tmp_path / "out"
    for f in ("summary_descriptors.csv", "summary_qc.csv", "all_formulas.csv", "blank_formulas.csv", "formulas/S1.csv", "peaks/S1.csv"):
        assert (out / f).exists(), f
    P = pd.read_csv(out / "peaks" / "S1.csv")
    blank_hits = P[P.in_blank]
    assert len(blank_hits) >= 30                       # формулы бланка помечены
    assert not P.loc[P.in_blank, "final"].any()
    Q = res["qc"].iloc[0]
    assert Q.quality == "good" and Q.assign_tol_ppm == 0.5


def test_blank_params_from_steps_use_step_values():
    """Бланк калибруется по шагам своего pipeline, а не по пресету боковой панели."""
    from HumSpectra.mass_spectra.pipeline.core.config import StepConfig
    from HumSpectra.mass_spectra.pipeline.run import _blank_params_from_steps

    steps = [
        StepConfig(stage="noise", algorithm="local_robust",
                   params={"window": 30.0, "min_points": 100}),
        StepConfig(stage="peaks", algorithm="local_max_parabola", params={"sn": 4.0}),
        StepConfig(stage="calibrate", algorithm="composite",
                   params={"hough": {"calib_sn": 12.0, "max_shift_ppm": 7.5,
                                     "max_slope_ppm_per_100da": 1.5, "periodic": False}}),
    ]
    p = _blank_params_from_steps(steps)
    assert (p.sn, p.calib_sn, p.max_shift_ppm, p.max_slope, p.noise_window) == \
        (4.0, 12.0, 7.5, 1.5, 30.0)
    assert p.periodic is False

    plain = [
        {"stage": "peaks", "algorithm": "local_max_parabola", "params": {"sn": 8.5}},
        {"stage": "calibrate", "algorithm": "hough_lowess",
         "params": {"calib_sn": 20.0, "max_shift_ppm": 3.0}},
    ]
    q = _blank_params_from_steps(plain)
    assert (q.sn, q.calib_sn, q.max_shift_ppm) == (8.5, 20.0, 3.0)


def test_recommended_preset_applies_to_nested_hough():
    """Пресет SN/сдвига действует и для composite-калибровки recommended_2026."""
    from HumSpectra.mass_spectra.pipeline.run import _config_from_params

    cfg = _config_from_params(
        PipelineParams(calib_sn=20.0, max_shift_ppm=9.0, max_slope=1.0, periodic=False),
        recipe="recommended_2026")
    step = cfg.step("calibrate", "composite")
    hough = step.params["hough"]
    assert (hough["calib_sn"], hough["max_shift_ppm"],
            hough["max_slope_ppm_per_100da"], hough["periodic"]) == (20.0, 9.0, 1.0, False)
    assert step.params["load_ppm"] == 0.0          # остальные настройки composite сохранены
    assert step.params["use_sigma_curve"] is True


def test_convert_helpers(tmp_path):
    from HumSpectra.mass_spectra.pipeline import find_inputs, msconvert_args
    a = msconvert_args("x.d", "out")
    assert "--mzML" in a and "zeroSamples removeExtra 1-" in a and not any("peakPicking" in s for s in a)
    (tmp_path / "day1" / "A.d" / "inner").mkdir(parents=True)
    (tmp_path / "day1" / "A.d" / "inner" / "analysis.baf").write_text("x")
    (tmp_path / "day1" / "B").mkdir()
    (tmp_path / "day1" / "B" / "B.mzML").write_text("x")
    (tmp_path / "SN_5" / "B").mkdir(parents=True)
    (tmp_path / "SN_5" / "B" / "B.mzML").write_text("x")
    found = sorted(p.name for p in find_inputs(tmp_path))
    assert found == ["A.d", "B.mzML"]


def test_run_batch_custom_pipeline(tmp_path):
    pytest.importorskip("pyopenms")
    from HumSpectra.mass_spectra.pipeline.core.config import StepConfig
    from HumSpectra.mass_spectra.pipeline.run import _config_from_params
    mz, I, F, truth = make_spectrum(seed=8, n_formulas=250)
    d = tmp_path / "data" / "S1"
    d.mkdir(parents=True)
    write_mzml(d / "S1.mzML", mz, I)
    base = _config_from_params(PipelineParams())
    steps = [StepConfig(stage=step.stage, algorithm=step.algorithm, params=step.params)
             for step in base.steps]
    steps = [StepConfig(stage="calibrate", algorithm="composite", params={})
             if step.stage == "calibrate" else step for step in steps]
    res = run_batch(d, tmp_path / "out", steps=steps, provenance=False)
    assert (tmp_path / "out" / "summary_qc.csv").exists()
    assert len(res["qc"]) == 1
    qc = json.loads((tmp_path / "out" / "qc" / "S1.json").read_text(encoding="utf-8"))
    assert qc["params"]["recipe"] == "custom"      # в qc — шаги, а не пресет боковой панели
    assert qc["params"]["steps"]
