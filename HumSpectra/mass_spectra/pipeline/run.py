"""
Полный конвейер FT-ICR MS: файл прибора (.d) → профильный mzML → пики → калибровка → формулы → изотопы →
загрязнения → дескрипторы → сравнение групп.

Пример
------
>>> from HumSpectra.mass_spectra.pipeline import PipelineParams, run_batch
>>> run_batch("D:/lab/monitoring", "D:/lab/final_spectra", blank="D:/lab/monitoring/2026_01_28/MeOH_000001",
...           groups={"Baikal": r"SLB", "Solzan": r"SL\\d"}, exclude=["ADOM-SLB-BO-3_000001"])
"""
import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from . import assignment as asg
from .contaminants import esi_negative_contaminants, polyether_series
from .convert import RAW_SUFFIXES, convert_to_mzml, find_inputs
from .descriptors import formula_metrics, sample_descriptors
from .library import DEFAULT_ELEMENTS, cho_subset, formula_library
from .noise import local_noise
from .peak_calibration import calibrate_peaks, mass_accuracy, offset_calibration
from .peaks import looks_centroided, pick_peaks, read_profile
from .statistics import compare_groups


@dataclass
class PipelineParams:
    """Параметры обработки (значения по умолчанию — те, что использованы для серии Солзан/Байкал, 11.11.2026)."""
    sn: float = 6.0                          # порог пиков: вершина >= sn · локальный шум
    noise_window: float = 50.0               # окно оценки локального шума, Да
    sign: str = "-"                          # режим ионизации
    elements: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_ELEMENTS))
    calib_sn: float = 10.0                   # калибранты — пики не слабее
    max_shift_ppm: float = 5.0               # поиск грубого сдвига
    max_slope: float = 2.0                   # ppm на 100 Да
    periodic: bool = True                    # проверять периодическую ошибку по 1/m
    tol_sigma: float = 3.0                   # окно приписывания = tol_sigma · σ сильных пиков ...
    tol_min: float = 0.5                     # ... но не меньше ...
    tol_max: float = 1.0                     # ... и не больше, ppm
    hc_range: Tuple[float, float] = (0.3, 2.0)   # фильтр итоговых формул (включительно)
    oc_max: float = 1.0                      # O/C < oc_max
    o_min: int = 1                           # O >= o_min
    fatty_acids: Tuple[int, int] = (12, 18)  # жирные кислоты-загрязнители CnH2nO2, n включительно
    remove_blank: bool = True
    remove_contaminants: bool = True
    remove_polyether: bool = True
    poor_sigma_ppm: float = 0.5              # σ сильных пиков выше — quality = 'poor'


def _quality(report, sigma, tol, p: PipelineParams) -> str:
    if report is None or (sigma is not None and np.isfinite(sigma) and sigma > p.poor_sigma_ppm):
        return "poor"
    return "reduced mass accuracy" if tol > p.tol_min else "good"


def _legacy_process_spectrum(path, params: Optional[PipelineParams] = None, blank_formulas: Optional[set] = None,
                             reference: Optional[Tuple[np.ndarray, Callable]] = None, name: Optional[str] = None
                             ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Обработка одного профильного mzML.

    Parameters
    ----------
    path: str | Path
        Профильный mzML
    params: PipelineParams
        Optional. Параметры; None — по умолчанию
    blank_formulas: set
        Optional. Формулы бланка растворителя (process_blank) — помечаются in_blank
    reference: (сырые m/z пиков, модель ошибки)
        Optional. Калибровка по другой пробе + сдвиг (для бланка, где своих калибрантов нет)

    Return
    ------
    (peaks, formulas, qc)
    peaks — все пики S/N >= sn: mz (сырой центроид), mz_cal, calib_ppm, intensity, noise, SN, формула и элементы,
            theo_mz, err_ppm, n_candidates, isotope (13C/34S), parent, S34_check, duplicate_formula, contaminant,
            polyether_series, in_blank, passes_filters, final;
    formulas — итоговые формулы (final) с formula_metrics и rel_intensity;
    qc — калибровка, точность, окно, счётчики удалённого, quality, descriptors (sample_descriptors).
    """
    p = params or PipelineParams()
    name = name or Path(path).stem
    mz, I, n_scans = read_profile(path)
    if looks_centroided(mz):
        raise ValueError(f"{path}: спектр центроидный — нужен профильный mzML (msconvert без peakPicking)")
    noise, ncen, nval = local_noise(mz, I, p.noise_window)
    peaks = pick_peaks(mz, I, noise, sn=p.sn)
    lib = formula_library(p.elements, p.sign)
    cho = cho_subset(lib)
    if reference is None:
        model, report = calibrate_peaks(peaks, cho, calib_sn=p.calib_sn, max_shift_ppm=p.max_shift_ppm,
                                        max_slope=p.max_slope, periodic=p.periodic)
    else:
        model, report = offset_calibration(peaks, reference[0], reference[1])
    peaks["calib_ppm"] = model(peaks["mz"].to_numpy())
    peaks["mz_cal"] = peaks["mz"] / (1 + peaks["calib_ppm"] * 1e-6)
    sigma, n_sig = mass_accuracy(peaks, peaks["mz_cal"].to_numpy(), cho) if reference is None else (np.nan, 0)
    tol = asg.adaptive_tolerance(sigma, p.tol_sigma, p.tol_min, p.tol_max)
    A = asg.assign_nearest(peaks["mz_cal"].to_numpy(), lib, tol)
    T = pd.concat([peaks.reset_index(drop=True), A], axis=1)
    T = asg.label_isotopes(T)
    T["duplicate_formula"] = asg.mark_duplicates(T)
    cont = esi_negative_contaminants(p.fatty_acids)
    T["contaminant"] = T["formula"].map(cont).fillna("") if p.remove_contaminants else ""
    T["polyether_series"] = False
    pool = T[T["assigned"] & ~T["duplicate_formula"]]
    if p.remove_polyether and len(pool):
        T.loc[pool.index, "polyether_series"] = polyether_series(pool)
    T["in_blank"] = T["formula"].isin(blank_formulas) if (blank_formulas is not None and p.remove_blank) else False
    C = T["C"].replace(0, np.nan)
    hc, oc = T["H"] / C, T["O"] / C
    T["passes_filters"] = (T["assigned"] & (hc >= p.hc_range[0]) & (hc <= p.hc_range[1]) & (oc < p.oc_max)
                           & (T["O"] >= p.o_min)).fillna(False).astype(bool)
    T["final"] = (T["passes_filters"] & ~T["duplicate_formula"] & (T["contaminant"] == "")
                  & ~T["polyether_series"] & ~T["in_blank"])
    T = T.rename(columns={"mz": "mz_raw"})
    F = formula_metrics(T[T["final"]].copy())
    F["rel_intensity"] = F["intensity"] / F["intensity"].sum() if len(F) else []
    cols = ["formula", "C", "H", "O", "N", "S", "theo_mz", "mz_cal", "err_ppm", "n_candidates", "intensity", "rel_intensity",
            "SN", "S34_check", "elemental_class", "H/C", "O/C", "DBE", "DBE-O", "DBE-OC", "AI", "AI_mod", "NOSC", "CRAM",
            "class_laszakovits", "square"]
    F = F[cols].reset_index(drop=True)
    a = T[T["assigned"]]
    vis = F if len(F) == 0 else T[T["final"]]
    kids13 = set(T.loc[T["isotope"] == "13C", "parent"])
    visible = vis[0.0107 * vis["C"] * vis["intensity"] >= 8 * vis["noise"]] if len(vis) else vis
    qc = dict(sample=name, file=str(path), scans=n_scans, points=int(len(I)), peaks=int(len(T)),
              noise_ratio_max_min=float(nval.max() / nval.min()),
              calibration=report, sigma_strong_ppm=None if not np.isfinite(sigma) else float(sigma), n_strong=n_sig,
              assign_tol_ppm=tol, assigned=int(T["assigned"].sum()), iso13C=int((T["isotope"] == "13C").sum()),
              iso34S=int((T["isotope"] == "34S").sum()), duplicate=int(T["duplicate_formula"].sum()),
              removed_filters=int((a["assigned"] & ~a["passes_filters"]).sum()),
              removed_blank=int((a["passes_filters"] & a["in_blank"]).sum()),
              removed_list=int((a["passes_filters"] & (a["contaminant"] != "")).sum()),
              removed_polyether=int((a["passes_filters"] & a["polyether_series"]).sum()),
              final=int(len(F)),
              final_err_rms_ppm=float(np.sqrt(np.mean(F["err_ppm"] ** 2))) if len(F) else None,
              final_13C_confirmed_pct=float(100 * np.mean([i in kids13 for i in visible.index])) if len(visible) else None,
              quality=_quality(report, sigma if reference is None else np.nan, tol, p) if reference is None else "blank",
              descriptors=sample_descriptors(F), params=asdict(p))
    return T, F, qc


_REGISTRY = None


def _default_registry():
    global _REGISTRY
    if _REGISTRY is None:
        from .core.registry import Registry
        from .stages import load_catalog
        from .stages.runners import load_runners
        reg = Registry()
        load_catalog(reg)
        load_runners(reg)
        _REGISTRY = reg
    return _REGISTRY


def _config_from_params(p: PipelineParams):
    from .core.config import RunConfig, resolve_config
    from .recipes import CLASSIC_2026
    overrides = {
        "peaks": {"sn": p.sn},
        "noise": {"window": p.noise_window},
        "library": {"elements": p.elements, "sign": p.sign},
        "calibrate": {"calib_sn": p.calib_sn, "max_shift_ppm": p.max_shift_ppm,
                      "max_slope_ppm_per_100da": p.max_slope, "periodic": p.periodic},
        "assign": {"sigma_k": p.tol_sigma, "tol_min": p.tol_min, "tol_max": p.tol_max},
        "cleanup": {"fatty_acids": p.fatty_acids, "hc_range": p.hc_range,
                    "oc_max": p.oc_max, "o_min": p.o_min},
        "cleanup.blank": {"remove_blank": p.remove_blank},
        "cleanup.contaminants": {"remove_contaminants": p.remove_contaminants},
        "cleanup.polyether": {"remove_polyether": p.remove_polyether},
    }
    cfg = RunConfig(recipe=CLASSIC_2026.recipe, steps=CLASSIC_2026.steps, overrides=overrides)
    return resolve_config(cfg, _default_registry())


def process_spectrum(path, params: Optional[PipelineParams] = None, blank_formulas: Optional[set] = None,
                     reference: Optional[Tuple[np.ndarray, Callable]] = None, name: Optional[str] = None,
                     db=None, run_id: Optional[str] = None, return_recorder: bool = False,
                     tic_per_scan: Optional[float] = None, load_model: Optional[dict] = None,
                     use_baf_tic: bool = False,
                     project_id: Optional[str] = None, experiment_id: Optional[str] = None,
                     sample_id: Optional[str] = None):
    """Новый пайплайн (classic_2026) с провенансом; reference — legacy-путь бланка."""
    p = params or PipelineParams()
    if reference is not None:
        return _legacy_process_spectrum(path, p, blank_formulas, reference, name)
    from .pipeline import run_spectrum
    cfg = _config_from_params(p)
    return run_spectrum(str(path), cfg, _default_registry(), db=db, name=name,
                        blank_formulas=blank_formulas, run_id=run_id,
                        params_override=asdict(p), poor_sigma=p.poor_sigma_ppm,
                        return_recorder=return_recorder, tic_per_scan=tic_per_scan,
                        use_baf_tic=use_baf_tic, load_model=load_model,
                        project_id=project_id,
                        experiment_id=experiment_id, sample_id=sample_id)


def process_blank(blank_path, reference_path, params: Optional[PipelineParams] = None):
    """
    Бланк растворителя: калибровка по пробе того же дня (reference_path) + сдвиг по общим пикам,
    затем то же приписывание. Return (peaks, set формул бланка, qc).
    """
    p = params or PipelineParams()
    mz, I, _ = read_profile(reference_path)
    noise, _, _ = local_noise(mz, I, p.noise_window)
    rpk = pick_peaks(mz, I, noise, sn=p.sn)
    rmodel, rrep = calibrate_peaks(rpk, cho_subset(formula_library(p.elements, p.sign)), calib_sn=p.calib_sn,
                                   max_shift_ppm=p.max_shift_ppm, max_slope=p.max_slope, periodic=p.periodic)
    bp = PipelineParams(**{**asdict(p), "remove_blank": False, "remove_contaminants": False, "remove_polyether": False})
    T, _, qc = _legacy_process_spectrum(blank_path, bp, reference=(rpk["mz"].to_numpy(), rmodel))
    qc.update(reference_sample=str(reference_path), reference_calibration=rrep)
    formulas = set(T.loc[T["assigned"] & ~T["duplicate_formula"], "formula"])
    return T, formulas, qc


def _group_of(name: str, groups) -> str:
    if groups is None:
        return ""
    if isinstance(groups, dict):
        for g, rx in groups.items():
            if re.search(rx, name):
                return g
        return ""
    return groups(name)


def _resolve(path, raw_dir: Path, exe: str) -> Path:
    path = Path(path)
    if path.suffix.lower() == ".mzml":
        return path
    if path.suffix.lower() in RAW_SUFFIXES:
        return convert_to_mzml(path, raw_dir, exe=exe)
    cands = sorted(path.rglob("*.mzML")) if path.is_dir() else []
    if cands:
        return cands[0]
    raise FileNotFoundError(path)


def _job(args):
    path, name, params, blank_set = args
    return process_spectrum(path, params, blank_set, name=name, return_recorder=True)


def run_batch(inputs, out_dir, params: Optional[PipelineParams] = None, blank=None, blank_reference=None,
              groups: Union[None, Dict[str, str], Callable[[str], str]] = None, exclude: Iterable[str] = (),
              msconvert: str = "msconvert", jobs: int = 1, overwrite: bool = False,
              provenance: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Обработка серии и сводные таблицы.

    Parameters
    ----------
    inputs: str | Path | list
        Папка (ищутся .d/.raw и .mzML во всех подпапках; папки SN_* пропускаются) или список файлов
    out_dir: str | Path
        Папка результатов: peaks/, formulas/, qc/, mzml/ (конвертированные .d), all_formulas.csv,
        summary_descriptors.csv, summary_qc.csv, blank_formulas.csv, statistics.csv
    blank: путь
        Optional. Бланк растворителя (файл прибора или mzML); его формулы удаляются из проб
    blank_reference: путь | имя пробы
        Optional. Проба для калибровки бланка; по умолчанию — первая проба из той же папки, что и бланк
    groups: dict {группа: регулярное выражение по имени пробы} | callable
        Optional. Группы для статистики (ровно две — для compare_groups)
    exclude: имена проб, которые не обрабатываются
    jobs: int
        Optional. Число параллельных процессов

    Return
    ------
    dict: descriptors, qc, statistics (если две группы)
    """
    p = params or PipelineParams()
    out = Path(out_dir)
    for d in ("peaks", "formulas", "qc", "mzml"):
        (out / d).mkdir(parents=True, exist_ok=True)
    prov = None
    if provenance:
        from .db import ProvenanceDB
        prov = ProvenanceDB(str(out / "provenance.sqlite"))
    paths = find_inputs(inputs) if not isinstance(inputs, (list, tuple)) else [Path(x) for x in inputs]
    blank_path = Path(blank) if blank is not None else None
    exclude = set(exclude)
    names, items = {}, []
    for x in paths:
        if blank_path is not None and x.stem == blank_path.stem:
            continue
        stem = x.stem
        if stem in exclude:
            continue
        nm = stem if stem not in names else f"{stem}__{x.parent.parent.name or x.parent.name}"
        if stem in names:
            warnings.warn(f"{stem}: несколько файлов, второй назван {nm}")
        names[nm] = x
    resolved = {nm: _resolve(x, out / "mzml", msconvert) for nm, x in names.items()}

    blank_set = None
    if blank_path is not None:
        bmz = _resolve(blank_path, out / "mzml", msconvert)
        if blank_reference is None:
            same = [v for k, v in sorted(resolved.items()) if Path(names[k]).parent.parent == blank_path.parent.parent
                    or Path(names[k]).parent == blank_path.parent]
            blank_reference = same[0] if same else next(iter(sorted(resolved.values())))
        elif blank_reference in resolved:
            blank_reference = resolved[blank_reference]
        bT, blank_set, bqc = process_blank(bmz, blank_reference, p)
        bT.to_csv(out / "peaks" / "BLANK.csv", index=False)
        pd.DataFrame({"formula": sorted(blank_set)}).to_csv(out / "blank_formulas.csv", index=False)
        (out / "qc" / "BLANK.json").write_text(json.dumps(bqc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    todo = [(path, nm, p, blank_set) for nm, path in sorted(resolved.items())
            if overwrite or not (out / "qc" / f"{nm}.json").exists()]
    if jobs > 1 and len(todo) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        # spawn, а не fork: fork после загрузки numpy/pyopenms с потоками может зависнуть
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_job, todo))
    else:
        results = [_job(t) for t in todo]
    for (path, nm, _, _), (T, F, qc, rec) in zip(todo, results):
        if prov is not None:
            prov.record(rec)
            prov.finish_run(rec.run.run_id, "ok")
            qc["provenance"] = rec.provenance_block()
        T.insert(0, "sample", nm)
        T.to_csv(out / "peaks" / f"{nm}.csv", index=False)
        F.to_csv(out / "formulas" / f"{nm}.csv", index=False)
        (out / "qc" / f"{nm}.json").write_text(json.dumps(qc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if prov is not None:
        prov.close()
    return summarize(out, groups, names=list(resolved))


def summarize(out_dir, groups=None, names: Optional[Sequence[str]] = None) -> Dict[str, pd.DataFrame]:
    """Сводные таблицы по qc/*.json и formulas/*.csv папки результатов (только пробы из names, если заданы)."""
    out = Path(out_dir)
    qcs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "qc").glob("*.json")) if f.stem != "BLANK"]
    if names is not None:
        qcs = [q for q in qcs if q["sample"] in set(names)]
    desc, qrows, longs = [], [], []
    for q in qcs:
        g = _group_of(q["sample"], groups)
        d = {"sample": q["sample"], "group": g, "quality": q["quality"]}
        d.update(q["descriptors"])
        desc.append(d)
        c = q.get("calibration") or {}
        qrows.append({"sample": q["sample"], "group": g, "quality": q["quality"], "peaks": q["peaks"], "assigned": q["assigned"],
                      "final_formulas": q["final"], "iso13C": q["iso13C"], "iso34S": q["iso34S"], "duplicate": q["duplicate"],
                      "removed_filters": q["removed_filters"], "removed_blank": q["removed_blank"],
                      "removed_list": q["removed_list"], "removed_polyether": q["removed_polyether"],
                      "calib_n": c.get("n"), "calib_mz_min": c.get("mz_min"), "calib_mz_max": c.get("mz_max"),
                      "calib_rms_ppm": c.get("rms"), "calib_periodic": bool(c.get("period")),
                      "calib_corr_median_ppm": c.get("corr_median"), "sigma_strong_ppm": q.get("sigma_strong_ppm"),
                      "assign_tol_ppm": q["assign_tol_ppm"], "final_err_rms_ppm": q.get("final_err_rms_ppm"),
                      "final_13C_confirmed_pct": q.get("final_13C_confirmed_pct")})
        F = pd.read_csv(out / "formulas" / f"{q['sample']}.csv")
        F.insert(0, "group", g)
        F.insert(0, "sample", q["sample"])
        longs.append(F)
    D, Q = pd.DataFrame(desc), pd.DataFrame(qrows)
    D.to_csv(out / "summary_descriptors.csv", index=False, encoding="utf-8-sig")
    Q.to_csv(out / "summary_qc.csv", index=False, encoding="utf-8-sig")
    if longs:
        pd.concat(longs).to_csv(out / "all_formulas.csv", index=False, encoding="utf-8-sig")
    res = {"descriptors": D, "qc": Q}
    gs = [g for g in pd.unique(D["group"]) if g] if len(D) else []
    if len(gs) == 2:
        cols = [c for c in D.select_dtypes("number").columns]
        S = compare_groups(D[D["group"] != ""], "group", gs, cols)
        S.to_csv(out / "statistics.csv", index=False, encoding="utf-8-sig")
        good = D[(D["group"] != "") & (D["quality"] != "poor")]
        if len(good) < len(D[D["group"] != ""]):
            S2 = compare_groups(good, "group", gs, cols)
            S2.to_csv(out / "statistics_without_poor.csv", index=False, encoding="utf-8-sig")
            res["statistics_without_poor"] = S2
        res["statistics"] = S
    return res
