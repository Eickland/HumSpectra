"""Зависимости стадий: кто какие поля контекста читает и создаёт.

[STAGE-DEPS] Движок стадий HumSpectra не навязывает порядок: каждая стадия
берёт входы через ``ctx.require(...)`` и падает только в момент выполнения.
Этот модуль объявляет ``requires``/``provides`` для каждого алгоритма и
проверяет рецепт **до** запуска, поэтому:

* пропущенная (или выключенная) стадия даёт понятную ошибку с указанием, чего
  не хватает и какие шаги уже есть;
* видно, какие стадии можно безопасно пропустить: шаг не нужен, если его выход
  не читает ни один последующий шаг и он не входит в финальный контракт;
* порядок шагов проверяется по фактическим зависимостям, а не по «магическому»
  списку стадий.

Финальные контракты:

* ``classic`` — ``run_spectrum`` возвращает ``ctx.table`` и ``ctx.formulas``,
  а ``build_qc`` требует ``ctx.spectrum`` → нужны все три;
* ``nom`` — ``run_nom_spectrum`` возвращает ``ctx.nom``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Tuple

from ..core.config import ResolvedConfig


class DependencyError(Exception):
    """Не хватает стадии-производителя для входа шага или финального артефакта."""


@dataclass(frozen=True)
class StepIO:
    """Входы/выходы шага в терминах полей ``SpectrumContext`` и ключей ``ctx.meta``."""
    requires: FrozenSet[str] = frozenset()
    provides: FrozenSet[str] = frozenset()


def _io(requires: Iterable[str] = (), provides: Iterable[str] = ()) -> StepIO:
    return StepIO(frozenset(requires), frozenset(provides))


#: Ресурсы: spectrum/noise/peaks/library/cho/calibration/table/formulas — классический
#: профильный пайплайн; nom — таблица NOMspectra; nom_tmds — спектр разностей масс.
ALGORITHM_IO: Dict[Tuple[str, str], StepIO] = {
    # ---------------------------------------------------------- classic_2026
    ("convert", "msconvert_profile"): _io(provides=("mzml",)),
    ("read", "mzml_profile"): _io(provides=("spectrum",)),
    ("noise", "local_robust"): _io(("spectrum",), ("noise",)),
    ("baseline", "lower_envelope"): _io(("spectrum",), ("spectrum",)),
    ("baseline", "rolling"): _io(("spectrum",), ("spectrum",)),
    ("baseline", "asls"): _io(("spectrum",), ("spectrum",)),
    ("baseline", "snip"): _io(("spectrum",), ("spectrum",)),
    ("baseline", "polyfit"): _io(("spectrum",), ("spectrum",)),
    ("peaks", "local_max_parabola"): _io(("spectrum",), ("peaks",)),
    ("peaks", "wavelet"): _io(("spectrum", "noise"), ("peaks",)),
    ("library", "brutto_rules"): _io(provides=("library", "cho")),
    ("calibrate", "hough_lowess"): _io(("peaks", "cho"), ("calibration",)),
    ("calibrate", "mass_diff"): _io(("peaks",), ("calibration",)),
    ("calibrate", "composite"): _io(("peaks", "cho"), ("calibration",)),
    ("calibrate", "auto"): _io(("peaks", "cho"), ("calibration",)),
    ("calibrate", "reference_offset"): _io(("peaks",), ("calibration",)),
    ("calibrate", "nomspectra_error"): _io(("peaks",), ("calibration",)),
    ("assign", "nearest"): _io(("peaks", "library", "cho"), ("table",)),
    ("assign", "chofit"): _io(("peaks",), ("table",)),
    ("assign", "tmds"): _io(("table",), ("table",)),
    ("assign", "tmds_auto"): _io(("peaks", "library", "cho"), ("table",)),
    ("isotopes", "delta_mass"): _io(("table",)),
    ("cleanup", "contaminants"): _io(("table",)),
    ("cleanup", "polyether"): _io(("table",)),
    ("cleanup", "blank"): _io(("table",)),
    ("cleanup", "filters"): _io(("table",)),
    ("descriptors", "formula_metrics"): _io(("table",), ("formulas",)),
    ("descriptors", "nomspectra_metrics"): _io(("table",), ("formulas",)),
    # ------------------------------------------------------------- table input
    ("load", "peak_table"): _io(provides=("spectrum", "peaks", "noise")),
    # ------------------------------------------------------------- NOMspectra
    ("load", "nom_table"): _io(provides=("nom",)),
    ("export", "nom_table"): _io(("nom",)),
    ("noise", "nom_noise_filter"): _io(("nom",), ("nom",)),
    ("assign", "nom_assign"): _io(("nom",), ("nom",)),
    ("cleanup", "nom_drop_unassigned"): _io(("nom",), ("nom",)),
    ("merge", "nom_merge_duplicates"): _io(("nom",), ("nom",)),
    ("isotopes", "nom_filter_by_c13"): _io(("nom",), ("nom",)),
    ("normalize", "nom_normalize"): _io(("nom",), ("nom",)),
    ("elements", "nom_merge_isotopes"): _io(("nom",), ("nom",)),
    ("calc", "nom_calc_mass"): _io(("nom",), ("nom",)),
    ("calc", "nom_calc_error"): _io(("nom",), ("nom",)),
    ("calibrate", "nom_error_table"): _io(("nom",), ("nom_error_table",)),
    ("calibrate", "nom_recalibrate"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_calc_all"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_dbe"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_dbe_o"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_dbe_oc"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_dbe_ai"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_cai"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_ai"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_cram"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_hc_oc"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_kendrick"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_nosc"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_brutto"): _io(("nom",), ("nom",)),
    ("descriptors", "nom_mol_class"): _io(("nom",), ("nom",)),
    ("metrics", "nom_mol_metrics"): _io(("nom",)),
    ("metrics", "nom_mol_density"): _io(("nom",)),
    ("metrics", "nom_vk_squares"): _io(("nom",)),
    ("metrics", "nom_dbe_vs_o"): _io(("nom",)),
    ("tmds", "nom_tmds_calc"): _io(("nom",), ("nom_tmds",)),
    ("tmds", "nom_tmds_assign"): _io(("nom", "nom_tmds"), ("nom_tmds",)),
    ("tmds", "nom_tmds_brutto"): _io(("nom", "nom_tmds"), ("nom_tmds",)),
    ("tmds", "nom_assign_by_tmds"): _io(("nom",), ("nom",)),
    ("compare", "nom_set_op"): _io(("nom",), ("nom",)),
    ("compare", "nom_similarity"): _io(("nom",)),
    ("plot", "nom_figures"): _io(("nom",)),
}

#: Что обязательно должно существовать к концу пайплайна.
FINAL_REQUIREMENTS: Dict[str, FrozenSet[str]] = {
    "classic": frozenset({"spectrum", "table", "formulas"}),
    "table": frozenset({"spectrum", "table", "formulas"}),
    "nom": frozenset({"nom"}),
}

_HINTS = {
    "spectrum": "добавьте read/mzml_profile (чтение mzML)",
    "peaks": "добавьте peaks/local_max_parabola",
    "cho": "добавьте library/brutto_rules (создаёт library и cho)",
    "library": "добавьте library/brutto_rules",
    "table": "добавьте assign/nearest",
    "formulas": "добавьте descriptors/formula_metrics",
    "nom": "добавьте load/nom_table (или мост из ctx.peaks)",
    "nom_tmds": "добавьте tmds/nom_tmds_calc (или nom_tmds_brutto)",
    "nom_error_table": "добавьте calibrate/nom_error_table",
}


def _steps_of(config_or_steps) -> List[object]:
    if isinstance(config_or_steps, ResolvedConfig):
        return list(config_or_steps.enabled_steps())
    if isinstance(config_or_steps, (list, tuple)):
        return [s for s in config_or_steps if getattr(s, "enabled", True)]
    raise TypeError("expected ResolvedConfig or sequence of steps")


def check_pipeline(steps, kind: str = "classic", source=None) -> None:
    """Проверить зависимости и финальные артефакты рецепта; бросить ``DependencyError``.

    Parameters
    ----------
    steps: ResolvedConfig | Sequence[StepConfig | ResolvedStep]
        Шаги в порядке выполнения (выключенные игнорируются).
    kind: ``classic`` | ``nom``
        Какой вход/выход требует раннер (``run_spectrum`` / ``run_nom_spectrum``).
    source: str | Path | None
        Источник: если это файл прибора (``.d``/``.raw``/…), для classic
        дополнительно требуется шаг ``convert``.
    """
    if kind not in FINAL_REQUIREMENTS:
        raise ValueError(f"unknown pipeline kind: {kind!r}")
    items = _steps_of(steps)
    provided: set[str] = set()
    for index, step in enumerate(items):
        io = ALGORITHM_IO.get((step.stage, step.algorithm), StepIO())
        missing = io.requires - provided
        if missing:
            done = ", ".join(f"{s.stage}.{s.algorithm}" for s in items[:index]) or "—"
            hints = "; ".join(_HINTS.get(m, f"добавьте стадию-производитель {m}") for m in sorted(missing))
            raise DependencyError(
                f"pipeline: шаг {step.stage}.{step.algorithm} требует {sorted(missing)}, "
                f"но этого не создаёт ни один предыдущий шаг. Уже есть: {done}. "
                f"Подсказка: {hints}.")
        provided |= io.provides

    missing_final = FINAL_REQUIREMENTS[kind] - provided
    if missing_final:
        hints = "; ".join(_HINTS.get(m, f"добавьте стадию для {m}") for m in sorted(missing_final))
        raise DependencyError(
            f"pipeline: {kind}-пайплайн не создаёт обязательные выходы "
            f"{sorted(missing_final)}. Подсказка: {hints}.")

    if kind in ("classic", "table") and source is not None:
        from ..convert import RAW_SUFFIXES
        from ..tables import TABLE_SUFFIXES
        suffix = Path(str(source)).suffix.lower()
        if kind == "table" and suffix not in TABLE_SUFFIXES:
            raise DependencyError(
                f"pipeline: table-пайплайн начинается с load/peak_table и ждёт "
                f"CSV/TXT/TSV/XLSX/XLS, а не {source} ({suffix or 'без расширения'}).")
        if kind == "classic" and suffix in RAW_SUFFIXES and "mzml" not in provided:
            raise DependencyError(
                f"pipeline: вход {source} — файл прибора ({suffix}), нужен шаг "
                f"convert/msconvert_profile или готовый .mzML.")


def pipeline_summary(steps) -> Dict[str, object]:
    """Краткая сводка зависимостей рецепта (для docs/тестов/диагностики)."""
    items = _steps_of(steps)
    provided: set[str] = set()
    out = []
    for step in items:
        io = ALGORITHM_IO.get((step.stage, step.algorithm), StepIO())
        out.append({"step": f"{step.stage}.{step.algorithm}",
                    "requires": sorted(io.requires),
                    "provides": sorted(io.provides),
                    "skipped": sorted(io.requires - provided)})
        provided |= io.provides
    return {"steps": out, "provided": sorted(provided)}
