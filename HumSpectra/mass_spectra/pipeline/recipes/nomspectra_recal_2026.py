"""Рецепт ``nomspectra_recal_2026``: NOMspectra с докорректировкой шкалы масс.

Вместо ``assign`` сразу выполняется ``calibrate/nom_recalibrate``: карта ошибок
по ошибкам приписывания (``ErrorTable.assign_error``) применяется к массам,
после чего формулы приписываются заново параметрами ``assign_params``.
Затем — удаление неприписанных, нормировка, дескрипторы, метрики, рисунки.

Повторяет ``docs/examples/recallibration`` NOMspectra (вариант ``how='assign'``;
``method='mdm'`` и ``method='etalon'`` доступны через override).
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .nomspectra_2026 import STEPS as NOM_STEPS

_ASSIGN = next(s for s in NOM_STEPS if s.stage == "assign")
_AFTER = tuple(s for s in NOM_STEPS if s.stage not in ("assign", "noise", "load"))

STEPS = (
    StepConfig(stage="load", algorithm="nom_table", params={
        "sep": None, "sheet": 0, "engine": None, "auto_mapper": True,
        "mapper": {}, "take_columns": [], "ignore_columns": [],
        "take_only_mz": True, "intens_min": None, "intens_max": None,
        "mass_min": None, "mass_max": None, "assign_mark": False, "name": None}),
    StepConfig(stage="noise", algorithm="nom_noise_filter", params={
        "force": 1.5, "intensity": None, "quantile": None}),
    StepConfig(stage="calibrate", algorithm="nom_recalibrate", params={
        "method": "assign", "ppm": 3.0, "brutto_dict": None, "mode": "-",
        "quart": 0.9, "etalon": None, "reassign": True,
        "assign_params": dict(_ASSIGN.params)}),
) + _AFTER

CONFIG = RunConfig(recipe="nomspectra_recal_2026", steps=STEPS)
