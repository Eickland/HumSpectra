"""Рецепт ``peaks_table_nom_2026``: таблица пиков + единый NOM-набор дескрипторов.

Отличие от ``peaks_table_2026`` — только последняя стадия: вместо
``descriptors/formula_metrics`` используется ``descriptors/nomspectra_metrics``,
который считает базовые дескрипторы HumSpectra и добавляет NOMspectra-колонки
(``AI_nom``, ``CRAM_nom``, ``DBE_AI``, ``CAI``, ``Ke``, ``KMD``,
``class_nom``, ``brutto``) без отдельного NOM-пайплайна.
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .peaks_table_2026 import STEPS as TABLE_STEPS

STEPS = tuple(
    StepConfig(stage="descriptors", algorithm="nomspectra_metrics", params={
        "mol_class": None, "add_ai": True, "add_cram": True,
        "add_kendrick": True, "add_class": True, "add_brutto": True})
    if s.stage == "descriptors" else s
    for s in TABLE_STEPS
)

CONFIG = RunConfig(recipe="peaks_table_nom_2026", steps=STEPS)
