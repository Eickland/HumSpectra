"""Фасад обработки FT-ICR MS: одиночный спектр, серия, сводные таблицы.

Новый путь — `process_spectrum` → `pipeline.run_spectrum` (стадии + провенанс).
Legacy-путь (`reference`, бланк) вынесен в `pipeline.legacy`.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple, Union

import pandas as pd

from .convert import RAW_SUFFIXES, convert_to_mzml, find_inputs
from .library import DEFAULT_ELEMENTS, cho_subset, formula_library
from .noise import local_noise
from .peak_calibration import calibrate_peaks
from .peaks import pick_peaks, read_profile
from .statistics import compare_groups


@dataclass
class PipelineParams:
    """Параметры обработки (совместимый публичный API)."""
    sn: float = 6.0
    noise_window: float = 50.0
    sign: str = "-"
    elements: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_ELEMENTS))
    calib_sn: float = 10.0
    max_shift_ppm: float = 5.0
    max_slope: float = 2.0
    periodic: bool = True
    tol_sigma: float = 3.0
    tol_min: float = 0.5
    tol_max: float = 1.0
    charge_max: int = 1
    hc_range: Tuple[float, float] = (0.3, 2.0)
    oc_max: float = 1.0
    o_min: int = 1
    fatty_acids: Tuple[int, int] = (12, 18)
    remove_blank: bool = True
    remove_contaminants: bool = True
    remove_polyether: bool = True
    poor_sigma_ppm: float = 0.5
    ref_window_ppm: float = 5.0
    ref_bin_ppm: float = 0.1
    ref_select_ppm: float = 0.5
    ref_min_common: int = 10

_REGISTRY = None


def _params_for_qc(p: PipelineParams) -> dict:
    """Параметры для qc без reference-полей, чтобы не менять старый контракт."""
    d = asdict(p)
    return {k: v for k, v in d.items() if not k.startswith("ref_")}


def _step_value(step, name: str, default=None):
    """Поле шага: StepConfig/ResolvedStep или обычный dict."""
    if isinstance(step, dict):
        return step.get(name, default)
    return getattr(step, name, default)


def _blank_params_from_steps(steps: Optional[Sequence], base: Optional[PipelineParams] = None
                             ) -> PipelineParams:
    """Параметры эталонной калибровки бланка из шагов своего pipeline.

    Бланк калибруется по пробе того же дня вне стадий (``process_blank``), поэтому
    SN пиков, порог калибровки, максимальный сдвиг и окно шума берутся из шагов
    ``peaks``/``noise``/``calibrate``, а не из пресета боковой панели.
    """
    p = base or PipelineParams()
    values: Dict[str, Any] = {}
    for step in steps or ():
        stage = _step_value(step, "stage")
        params = _step_value(step, "params") or {}
        algorithm = _step_value(step, "algorithm")
        if stage == "peaks" and "sn" in params:
            values["sn"] = params["sn"]
        elif stage == "noise" and "window" in params:
            values["noise_window"] = params["window"]
        elif stage == "calibrate":
            sub = params
            if algorithm == "composite":
                sub = params.get("hough") or {}
            for src, dst in (("calib_sn", "calib_sn"),
                             ("max_shift_ppm", "max_shift_ppm"),
                             ("max_slope_ppm_per_100da", "max_slope"),
                             ("periodic", "periodic")):
                if src in sub:
                    values[dst] = sub[src]
    return replace(p, **values) if values else p


def _default_registry():
    global _REGISTRY
    if _REGISTRY is None:
        from .core.registry import Registry
        from .stages import load_catalog
        from .stages.nom_catalog import load_nom_catalog
        from .stages.nom_runners import load_nom_runners
        from .stages.runners import load_runners
        reg = Registry()
        load_catalog(reg)
        load_runners(reg)
        load_nom_catalog(reg)
        load_nom_runners(reg)
        _REGISTRY = reg
    return _REGISTRY


def _config_from_params(p: PipelineParams, reference: bool = False,
                        recipe: str = "classic_2026"):
    from .core.config import RunConfig, StepConfig, resolve_config
    from .recipes import (
        CLASSIC_2026, CLASSIC_NOMCAL_2026, CLASSIC_TMDS_2026, CLASSIC_TMDS_AUTO_2026,
        PEAKS_TABLE_2026, PEAKS_TABLE_NOMCAL_2026, PEAKS_TABLE_NOM_2026,
        PEAKS_TABLE_TMDS_2026, PEAKS_TABLE_TMDS_AUTO_2026, RECOMMENDED_2026,
    )
    _TMDS_RECIPES = {
        "classic_tmds_2026": CLASSIC_TMDS_2026,
        "classic_tmds_auto_2026": CLASSIC_TMDS_AUTO_2026,
        "peaks_table_tmds_2026": PEAKS_TABLE_TMDS_2026,
        "peaks_table_tmds_auto_2026": PEAKS_TABLE_TMDS_AUTO_2026,
    }
    if recipe in _TMDS_RECIPES:
        # у TMDS-рецептов своя структура assign/параметров; пресет не применяем
        return resolve_config(_TMDS_RECIPES[recipe], _default_registry())
    _TABLE_RECIPES = ("peaks_table_2026", "peaks_table_nom_2026", "peaks_table_nomcal_2026")
    if recipe in _TABLE_RECIPES or recipe == "classic_nomcal_2026":
        if reference:
            raise ValueError(f"reference-калибровка не поддерживается для {recipe}")
        overrides = {
            "library": {"elements": p.elements, "sign": p.sign},
            "assign": {"sigma_k": p.tol_sigma, "tol_min": p.tol_min, "tol_max": p.tol_max,
                       "charge_max": p.charge_max},
            "cleanup": {"fatty_acids": p.fatty_acids, "hc_range": p.hc_range,
                        "oc_max": p.oc_max, "o_min": p.o_min},
            "cleanup.blank": {"remove_blank": p.remove_blank},
            "cleanup.contaminants": {"remove_contaminants": p.remove_contaminants},
            "cleanup.polyether": {"remove_polyether": p.remove_polyether},
        }
        if recipe == "classic_nomcal_2026":
            base = CLASSIC_NOMCAL_2026
            overrides.update({"peaks": {"sn": p.sn, "noise_window": p.noise_window},
                              "noise": {"window": p.noise_window}})
        elif recipe == "peaks_table_nomcal_2026":
            base = PEAKS_TABLE_NOMCAL_2026
        else:
            # у NOM-калибровки свои параметры (method/ppm/...), PipelineParams к ней не применяем
            overrides["calibrate"] = {
                "calib_sn": p.calib_sn, "max_shift_ppm": p.max_shift_ppm,
                "max_slope_ppm_per_100da": p.max_slope, "periodic": p.periodic}
            base = PEAKS_TABLE_NOM_2026 if recipe == "peaks_table_nom_2026" else PEAKS_TABLE_2026
        cfg = RunConfig(recipe=recipe, steps=base.steps, overrides=overrides)
        return resolve_config(cfg, _default_registry())
    base = RECOMMENDED_2026 if recipe == "recommended_2026" else CLASSIC_2026
    overrides = {
        "peaks": {"sn": p.sn},
        "noise": {"window": p.noise_window},
        "library": {"elements": p.elements, "sign": p.sign},
        "assign": {"sigma_k": p.tol_sigma, "tol_min": p.tol_min, "tol_max": p.tol_max,
                   "charge_max": p.charge_max},
        "cleanup": {"fatty_acids": p.fatty_acids, "hc_range": p.hc_range,
                    "oc_max": p.oc_max, "o_min": p.o_min},
        "cleanup.blank": {"remove_blank": p.remove_blank},
        "cleanup.contaminants": {"remove_contaminants": p.remove_contaminants},
        "cleanup.polyether": {"remove_polyether": p.remove_polyether},
    }
    steps = base.steps
    if reference:
        steps = tuple(
            StepConfig(stage="calibrate", algorithm="reference_offset", params={
                "window_ppm": p.ref_window_ppm, "bin_ppm": p.ref_bin_ppm,
                "select_ppm": p.ref_select_ppm, "min_common": p.ref_min_common})
            if s.stage == "calibrate" else s for s in steps)
    elif recipe == "recommended_2026":
        # У composite калибровочные параметры вложены в hough: без этого
        # пресет SN/сдвига молча не действовал бы для recommended_2026.
        overrides["calibrate"] = {"hough": {
            "calib_sn": p.calib_sn, "max_shift_ppm": p.max_shift_ppm,
            "max_slope_ppm_per_100da": p.max_slope, "periodic": p.periodic}}
    else:
        overrides["calibrate"] = {
            "calib_sn": p.calib_sn, "max_shift_ppm": p.max_shift_ppm,
            "max_slope_ppm_per_100da": p.max_slope, "periodic": p.periodic}
    cfg = RunConfig(recipe=base.recipe, steps=steps, overrides=overrides)
    return resolve_config(cfg, _default_registry())


def _config_from_steps(steps: Sequence, params: PipelineParams, reference: bool = False):
    """Собрать конфиг из явного списка шагов (пользовательский pipeline)."""
    from .core.config import RunConfig, StepConfig, resolve_config
    chosen = tuple(steps)
    if reference:
        chosen = tuple(
            StepConfig(stage="calibrate", algorithm="reference_offset", params={
                "window_ppm": params.ref_window_ppm, "bin_ppm": params.ref_bin_ppm,
                "select_ppm": params.ref_select_ppm, "min_common": params.ref_min_common})
            if step.stage == "calibrate" else step for step in chosen)
    return resolve_config(RunConfig(recipe="custom", steps=chosen), _default_registry())


def process_spectrum(path, params: Optional[PipelineParams] = None, blank_formulas: Optional[set] = None,
                     reference: Optional[Tuple] = None, name: Optional[str] = None,
                     db=None, run_id: Optional[str] = None, return_recorder: bool = False,
                     tic_per_scan: Optional[float] = None, load_model: Optional[dict] = None,
                     use_baf_tic: bool = False,
                     project_id: Optional[str] = None, experiment_id: Optional[str] = None,
                     sample_id: Optional[str] = None, recipe: str = "classic_2026",
                     steps: Optional[Sequence] = None):
    """Новый пайплайн; `reference` — калибровка по эталонной пробе.

    steps — явный список шагов StepConfig (пользовательский pipeline); если задан,
    параметры PipelineParams для выбора алгоритмов не используются.
    """
    p = params or PipelineParams()
    from .pipeline import run_spectrum
    if steps is not None:
        cfg = _config_from_steps(steps, p, reference=reference is not None)
    else:
        cfg = _config_from_params(p, reference=reference is not None, recipe=recipe)
    out = run_spectrum(
        str(path), cfg, _default_registry(), db=db, name=name,
        blank_formulas=blank_formulas, run_id=run_id,
        params_override=_params_for_qc(p) if steps is None else None, poor_sigma=p.poor_sigma_ppm,
        return_recorder=return_recorder, tic_per_scan=tic_per_scan,
        use_baf_tic=use_baf_tic, load_model=load_model,
        reference_mz=None if reference is None else reference[0],
        reference_model=None if reference is None else reference[1],
        project_id=project_id, experiment_id=experiment_id, sample_id=sample_id)
    if return_recorder:
        T, F, qc, rec = out
    else:
        T, F, qc = out
    if reference is not None:
        qc["quality"] = "blank"
    return (T, F, qc, rec) if return_recorder else (T, F, qc)


def process_blank(blank_path, reference_path, params: Optional[PipelineParams] = None,
                  steps: Optional[Sequence] = None):
    """Бланк: калибровка по эталонной пробе того же дня + сдвиг по общим пикам."""
    p = params or PipelineParams()
    if steps:
        p = _blank_params_from_steps(steps, p)
    mz, I, _ = read_profile(reference_path)
    noise, _, _ = local_noise(mz, I, p.noise_window)
    rpk = pick_peaks(mz, I, noise, sn=p.sn)
    rmodel, rrep = calibrate_peaks(
        rpk, cho_subset(formula_library(p.elements, p.sign)),
        calib_sn=p.calib_sn, max_shift_ppm=p.max_shift_ppm,
        max_slope=p.max_slope, periodic=p.periodic)
    bp = PipelineParams(**{**asdict(p), "remove_blank": False,
                           "remove_contaminants": False, "remove_polyether": False})
    T, _, qc = process_spectrum(blank_path, bp,
                                reference=(rpk["mz"].to_numpy(), rmodel), steps=steps)
    qc.update(reference_sample=str(reference_path), reference_calibration=rrep)
    qc["quality"] = "blank"
    formulas = set(T.loc[T["assigned"] & ~T["duplicate_formula"], "formula"])
    return T, formulas, qc


def _table_config(params: Optional[PipelineParams] = None, steps=None, config=None,
                  recipe: str = "peaks_table_2026"):
    """Конфиг для пайплайна «таблица пиков»: явный config / steps / recipe."""
    from .core.config import RunConfig, resolve_config
    if config is not None:
        return config
    if steps is not None:
        return resolve_config(RunConfig(recipe="custom", steps=tuple(steps)),
                              _default_registry())
    return _config_from_params(params or PipelineParams(), recipe=recipe)


def process_table_blank(blank_path, params: Optional[PipelineParams] = None, steps=None,
                        config=None, recipe: str = "peaks_table_2026"):
    """Бланк для табличного входа: те же стадии, формулы бланка для cleanup.blank."""
    from .pipeline import run_spectrum
    cfg = _table_config(params, steps, config, recipe)
    T, _, qc = run_spectrum(str(blank_path), cfg, _default_registry(),
                            name=Path(blank_path).stem, quality_override="blank")
    mask = (T["assigned"] if "assigned" in T
            else pd.Series(True, index=T.index))
    if "duplicate_formula" in T.columns:
        mask = mask & ~T["duplicate_formula"]
    formulas = set(T.loc[mask.fillna(False), "formula"])
    qc["quality"] = "blank"
    return T, formulas, qc


def run_table_batch(inputs, out_dir, params: Optional[PipelineParams] = None, blank=None,
                    groups=None, provenance: bool = True, steps=None, config=None,
                    overwrite: bool = False, recipe: str = "peaks_table_2026",
                    registry=None) -> Dict[str, pd.DataFrame]:
    """Серия табличных спектров (CSV/TXT/TSV/XLSX/XLS) без convert/read/peaks.

    Аналог :func:`run_batch` для табличных рецептов (``peaks_table_2026``,
    ``peaks_table_nom_2026``, ``peaks_table_nomcal_2026``): пишет ``peaks/``,
    ``formulas/``, ``qc/``, ``blank_formulas.csv`` и сводки ``summarize``.
    ``config``/``steps`` позволяют передать свой pipeline.
    """
    from .db import ProvenanceDB
    from .pipeline import run_spectrum
    from .tables import TABLE_SUFFIXES, is_table

    p = params or PipelineParams()
    cfg = _table_config(p, steps, config, recipe)
    reg = registry or _default_registry()
    out = Path(out_dir)
    for d in ("peaks", "formulas", "qc"):
        (out / d).mkdir(parents=True, exist_ok=True)

    if isinstance(inputs, (list, tuple)):
        files = [Path(x) for x in inputs]
    else:
        files = [Path(x) for x in find_inputs(inputs, include_tables=True)]
    if not files:
        raise FileNotFoundError(f"нет табличных спектров: {inputs}")
    bad = [x for x in files if not is_table(x)]
    if bad:
        raise ValueError(f"{bad[0]}: ожидается таблица {', '.join(TABLE_SUFFIXES)}; "
                         f"mzML/.d обрабатывайте classic_2026")

    prov = ProvenanceDB(str(out / "provenance.sqlite")) if provenance else None
    blank_path = Path(blank) if blank is not None else None

    names: Dict[str, Path] = {}
    for x in files:
        if blank_path is not None and x.stem == blank_path.stem:
            continue
        nm = x.stem
        if nm in names:
            nm = f"{x.stem}__{x.parent.name}"
        names[nm] = x

    blank_set = None
    if blank_path is not None:
        bT, blank_set, bqc = process_table_blank(blank_path, p, steps=steps, config=cfg,
                                                 recipe=recipe)
        bT.to_csv(out / "peaks" / "BLANK.csv", index=False)
        pd.DataFrame({"formula": sorted(blank_set)}).to_csv(out / "blank_formulas.csv",
                                                            index=False)
        (out / "qc" / "BLANK.json").write_text(
            json.dumps(bqc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    todo = [(nm, x) for nm, x in sorted(names.items())
            if overwrite or not (out / "qc" / f"{nm}.json").exists()]
    for nm, x in todo:
        T, F, qc, rec = run_spectrum(str(x), cfg, reg, blank_formulas=blank_set,
                                     name=nm, return_recorder=True)
        if prov is not None:
            prov.record(rec)
            prov.finish_run(rec.run.run_id, "ok")
            qc["provenance"] = rec.provenance_block()
        T.insert(0, "sample", nm)
        T.to_csv(out / "peaks" / f"{nm}.csv", index=False)
        F.to_csv(out / "formulas" / f"{nm}.csv", index=False)
        (out / "qc" / f"{nm}.json").write_text(
            json.dumps(qc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if prov is not None:
        prov.close()
    return summarize(out, groups, names=list(names))


def _group_of(name: str, groups) -> str:
    if groups is None:
        return ""
    if isinstance(groups, dict):
        for g, rx in groups.items():
            if re.search(rx, name):
                return g
        return ""
    return groups(name)


def _resolve(path, raw_dir: Path, exe: Optional[str], **convert_kwargs) -> Path:
    from .tables import TABLE_SUFFIXES

    path = Path(path)
    if path.suffix.lower() in TABLE_SUFFIXES:
        raise ValueError(
            f"{path}: это табличный спектр (уже извлечённые пики). Классический "
            f"run_batch работает с mzML/.d; используйте "
            f"run_nom_spectrum/run_nom_batch (pipeline.nomspectra.run).")
    if path.suffix.lower() == ".mzml":
        return path
    if path.suffix.lower() in RAW_SUFFIXES:
        return convert_to_mzml(path, raw_dir, exe=exe, **convert_kwargs)
    cands = sorted(path.rglob("*.mzML")) if path.is_dir() else []
    if cands:
        return cands[0]
    raise FileNotFoundError(path)


def _msconvert_info(paths: Iterable[Path], exe: Optional[str]) -> Optional[dict]:
    """Имя и версия msconvert для qc, если в серии есть файлы прибора."""
    if not any(Path(p).suffix.lower() in RAW_SUFFIXES for p in paths):
        return None
    from .tools import msconvert_version, resolve_msconvert
    try:
        path = resolve_msconvert(exe)
    except Exception:  # noqa: BLE001 — конвертация уже упала бы раньше
        return None
    return {"exe": path.name, "version": msconvert_version(path)}


def _job(args):
    path, name, params, blank_set, recipe, steps = args
    return process_spectrum(path, params, blank_set, name=name,
                            return_recorder=True, recipe=recipe, steps=steps)


def run_batch(inputs, out_dir, params: Optional[PipelineParams] = None, blank=None,
              blank_reference=None,
              groups: Union[None, Dict[str, str], Callable[[str], str]] = None,
              exclude: Iterable[str] = (), msconvert: Optional[str] = None, jobs: int = 1,
              overwrite: bool = False, provenance: bool = True,
              recipe: str = "classic_2026", steps: Optional[Sequence] = None) -> Dict[str, pd.DataFrame]:
    """Обработка серии и сводные таблицы (peaks/, formulas/, qc/, provenance.sqlite).

    msconvert=None — автопоиск программы (pipeline.tools.resolve_msconvert); явный путь
    используется как есть и должен существовать. steps — явный список шагов StepConfig
    (пользовательский pipeline); None — recipe + PipelineParams.
    """
    p = params or PipelineParams()
    steps = tuple(steps) if steps is not None else None
    convert_kwargs: Dict[str, object] = {}
    if steps:
        convert_step = next((step for step in steps if step.stage == "convert"), None)
        if convert_step is not None:
            convert_params = dict(convert_step.params)
            exe_from_step = convert_params.pop("exe", None)
            if not msconvert and exe_from_step:
                msconvert = str(exe_from_step)
            if "timeout_s" in convert_params:
                convert_params["timeout"] = convert_params.pop("timeout_s")
            convert_kwargs = convert_params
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
    resolved = {nm: _resolve(x, out / "mzml", msconvert, **convert_kwargs)
                for nm, x in names.items()}
    convert_info = _msconvert_info(names.values(), msconvert)

    blank_set = None
    if blank_path is not None:
        bmz = _resolve(blank_path, out / "mzml", msconvert, **convert_kwargs)
        if blank_reference is None:
            same = [v for k, v in sorted(resolved.items())
                    if Path(names[k]).parent.parent == blank_path.parent.parent
                    or Path(names[k]).parent == blank_path.parent]
            blank_reference = same[0] if same else next(iter(sorted(resolved.values())))
        elif blank_reference in resolved:
            blank_reference = resolved[blank_reference]
        bT, blank_set, bqc = process_blank(bmz, blank_reference, p, steps=steps)
        if convert_info:
            bqc["msconvert"] = convert_info
        bT.to_csv(out / "peaks" / "BLANK.csv", index=False)
        pd.DataFrame({"formula": sorted(blank_set)}).to_csv(out / "blank_formulas.csv", index=False)
        (out / "qc" / "BLANK.json").write_text(
            json.dumps(bqc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    todo = [(path, nm, p, blank_set, recipe, steps) for nm, path in sorted(resolved.items())
            if overwrite or not (out / "qc" / f"{nm}.json").exists()]
    if jobs > 1 and len(todo) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        # spawn: fork после numpy/pyopenms с потоками может зависнуть
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_job, todo))
    else:
        results = [_job(t) for t in todo]
    for (path, nm, _, _, _, _), (T, F, qc, rec) in zip(todo, results):
        if prov is not None:
            prov.record(rec)
            prov.finish_run(rec.run.run_id, "ok")
            qc["provenance"] = rec.provenance_block()
        if convert_info:
            qc["msconvert"] = convert_info
        T.insert(0, "sample", nm)
        T.to_csv(out / "peaks" / f"{nm}.csv", index=False)
        F.to_csv(out / "formulas" / f"{nm}.csv", index=False)
        (out / "qc" / f"{nm}.json").write_text(
            json.dumps(qc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if prov is not None:
        prov.close()
    return summarize(out, groups, names=list(resolved))


def summarize(out_dir, groups=None, names: Optional[Sequence[str]] = None) -> Dict[str, pd.DataFrame]:
    """Сводные таблицы по qc/*.json и formulas/*.csv (только names, если заданы)."""
    out = Path(out_dir)
    qcs = [json.loads(f.read_text(encoding="utf-8"))
           for f in sorted((out / "qc").glob("*.json")) if f.stem != "BLANK"]
    if names is not None:
        qcs = [q for q in qcs if q["sample"] in set(names)]
    desc, qrows, longs = [], [], []
    for q in qcs:
        g = _group_of(q["sample"], groups)
        d = {"sample": q["sample"], "group": g, "quality": q["quality"]}
        d.update(q["descriptors"])
        desc.append(d)
        c = q.get("calibration") or {}
        qrows.append({"sample": q["sample"], "group": g, "quality": q["quality"],
                      "peaks": q["peaks"], "assigned": q["assigned"],
                      "final_formulas": q["final"], "iso13C": q["iso13C"],
                      "iso34S": q["iso34S"], "duplicate": q["duplicate"],
                      "removed_filters": q["removed_filters"],
                      "removed_blank": q["removed_blank"],
                      "removed_list": q["removed_list"],
                      "removed_polyether": q["removed_polyether"],
                      "calib_n": c.get("n"), "calib_mz_min": c.get("mz_min"),
                      "calib_mz_max": c.get("mz_max"), "calib_rms_ppm": c.get("rms"),
                      "calib_periodic": bool(c.get("period")),
                      "calib_corr_median_ppm": c.get("corr_median"),
                      "sigma_strong_ppm": q.get("sigma_strong_ppm"),
                      "assign_tol_ppm": q["assign_tol_ppm"],
                      "final_err_rms_ppm": q.get("final_err_rms_ppm"),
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
