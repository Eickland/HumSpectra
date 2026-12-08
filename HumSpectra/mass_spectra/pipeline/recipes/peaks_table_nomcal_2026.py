"""Рецепт ``peaks_table_nomcal_2026``: таблица пиков + калибровка NOMspectra.

Как ``peaks_table_2026``, но стадия ``calibrate`` — ``nomspectra_error``:
калибровка NOMspectra по сырым пикам **до** ``assign`` (методы assign/MDM/etalon).
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .peaks_table_2026 import STEPS as TABLE_STEPS
from .classic_nomcal_2026 import _NOM_CALIB

STEPS = tuple(
    StepConfig(stage="calibrate", algorithm="nomspectra_error", params=_NOM_CALIB)
    if s.stage == "calibrate" else s
    for s in TABLE_STEPS
)

CONFIG = RunConfig(recipe="peaks_table_nomcal_2026", steps=STEPS)
