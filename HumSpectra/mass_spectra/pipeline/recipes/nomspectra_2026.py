"""Рецепт ``nomspectra_2026``: полный pipeline NOMspectra для таблицы пиков.

Повторяет рабочий процесс из ``docs/examples/load_and_calculate`` NOMspectra:
чтение → фильтр шума → приписывание → удаление неприписанных → нормировка →
все дескрипторы → метрики/классы/квадраты → рисунки → сохранение.

Отличия от ``classic_2026``: нет convert/read mzML-профиля и библиотеки
``brutto_rules`` — формулы ищутся напрямую по массе (``assign/nom_assign``),
как в NOMspectra. Шаги ``metrics`` и ``plot`` не влияют на таблицу формул.
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig

STEPS = (
    StepConfig(stage="load", algorithm="nom_table", params={
        "sep": None, "sheet": 0, "engine": None, "auto_mapper": True,
        "mapper": {}, "take_columns": [], "ignore_columns": [],
        "take_only_mz": True, "intens_min": None, "intens_max": None,
        "mass_min": None, "mass_max": None, "assign_mark": False, "name": None}),
    StepConfig(stage="noise", algorithm="nom_noise_filter", params={
        "force": 1.5, "intensity": None, "quantile": None}),
    StepConfig(stage="assign", algorithm="nom_assign", params={
        "brutto_dict": None, "rel_error": 0.5, "abs_error": None, "sign": "-",
        "mass_min": None, "mass_max": None, "intensity_min": None,
        "intensity_max": None, "charge_max": 1}),
    StepConfig(stage="cleanup", algorithm="nom_drop_unassigned", params={}),
    StepConfig(stage="normalize", algorithm="nom_normalize", params={"how": "sum"}),
    StepConfig(stage="descriptors", algorithm="nom_calc_all", params={}),
    StepConfig(stage="metrics", algorithm="nom_mol_metrics", params={
        "metrics": [], "func": "weight"}),
    StepConfig(stage="metrics", algorithm="nom_mol_density", params={
        "how_average": "weight", "how": None}),
    StepConfig(stage="metrics", algorithm="nom_vk_squares", params={
        "how_average": "weight"}),
    StepConfig(stage="metrics", algorithm="nom_dbe_vs_o", params={"olim": None}),
    StepConfig(stage="plot", algorithm="nom_figures", params={
        "figures": ["spectrum", "vk", "error"], "out_dir": None, "dpi": 100,
        "x": None, "y": None}),
    StepConfig(stage="export", algorithm="nom_table", params={
        "out_dir": None, "write_csv": True, "write_json": True,
        "write_assigned_csv": True, "basename": None}),
)

CONFIG = RunConfig(recipe="nomspectra_2026", steps=STEPS)
