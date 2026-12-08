"""Рецепты с нативным TMDS: обогащение и композит nearest+TMDS.

- ``classic_tmds_2026`` / ``peaks_table_tmds_2026`` — два шага assign:
  ``nearest`` → ``tmds`` (обогащение уже приписанной таблицы);
- ``classic_tmds_auto_2026`` / ``peaks_table_tmds_auto_2026`` — один шаг
  ``assign/tmds_auto`` (nearest + TMDS внутри).
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .classic_2026 import STEPS as CLASSIC_STEPS
from .peaks_table_2026 import STEPS as TABLE_STEPS

TMDS_PARAMS = {
    "p": 0.2, "wide": 10, "max_delta": 300.0,
    "c13_filter": True, "c13_ppm": 0.5,
    "tmds_error": 0.001, "tmds_brutto_dict": None, "tmds_max_num": None,
    "rel_error": 3.0, "charge_max": None, "max_anchors": 2000,
    "formula_check": "basic", "fallback": "assign",
}


def _with_tmds(steps, auto: bool):
    out = []
    for step in steps:
        if step.stage != "assign":
            out.append(step)
            continue
        if auto:
            out.append(StepConfig(stage="assign", algorithm="tmds_auto", params={
                "assign": dict(step.params), "tmds": dict(TMDS_PARAMS)}))
        else:
            out.append(StepConfig(stage="assign", algorithm="nearest",
                                  params=dict(step.params)))
            out.append(StepConfig(stage="assign", algorithm="tmds",
                                  params=dict(TMDS_PARAMS)))
    return tuple(out)


CLASSIC_TMDS_2026 = RunConfig(recipe="classic_tmds_2026",
                              steps=_with_tmds(CLASSIC_STEPS, auto=False))
PEAKS_TABLE_TMDS_2026 = RunConfig(recipe="peaks_table_tmds_2026",
                                  steps=_with_tmds(TABLE_STEPS, auto=False))
CLASSIC_TMDS_AUTO_2026 = RunConfig(recipe="classic_tmds_auto_2026",
                                   steps=_with_tmds(CLASSIC_STEPS, auto=True))
PEAKS_TABLE_TMDS_AUTO_2026 = RunConfig(recipe="peaks_table_tmds_auto_2026",
                                       steps=_with_tmds(TABLE_STEPS, auto=True))
