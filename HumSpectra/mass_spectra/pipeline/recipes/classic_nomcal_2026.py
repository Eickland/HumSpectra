"""Рецепт ``classic_nomcal_2026``: mzML/`.d` + калибровка NOMspectra до assign.

Отличие от ``classic_2026`` — только алгоритм стадии ``calibrate``:
``nomspectra_error`` строит карту ошибок NOMspectra (``assign``/``mdm``/``etalon``)
по сырым пикам и переводит её в обычную ``CalibrationModel``; дальше идёт
стандартное приписывание по ``mz_cal``.
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .classic_2026 import STEPS as CLASSIC_STEPS

_NOM_CALIB = {
    "method": "assign", "ppm": 3.0, "brutto_dict": None, "mode": None,
    "quart": 0.9, "etalon": None, "calib_sn": 0.0, "min_points": 30,
    "min_bins": 20, "fallback": "median", "extrapolate": "clip",
}

STEPS = tuple(
    StepConfig(stage="calibrate", algorithm="nomspectra_error", params=_NOM_CALIB)
    if s.stage == "calibrate" else s
    for s in CLASSIC_STEPS
)

CONFIG = RunConfig(recipe="classic_nomcal_2026", steps=STEPS)
