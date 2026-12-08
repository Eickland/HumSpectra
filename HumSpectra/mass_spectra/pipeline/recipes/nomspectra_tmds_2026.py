"""Рецепт ``nomspectra_tmds_2026``: NOMspectra + TMDS.

Порядок повторяет ``docs/examples/tmds`` NOMspectra: чтение → приписывание →
``Tmds.calc`` (внутри сам фильтрует пики с ¹³C) → ``Tmds.assign``/``calc_mass``
→ ``assign_by_tmds`` → и только затем удаление неприписанных и дескрипторы.

Важно: фильтр шума и ``drop_unassigned`` **нельзя** ставить до TMDS —
``C13_filter`` ищет сателлит +1.003355 Да, а слабые изотопные пики (≈1 %
интенсивности) отсекаются фильтром шума и пропадают из уже очищенной таблицы.
"""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .nomspectra_2026 import STEPS as NOM_STEPS

_BEFORE_TMDS = tuple(s for s in NOM_STEPS if s.stage in ("load", "assign"))
_AFTER_TMDS = tuple(s for s in NOM_STEPS if s.stage not in ("load", "noise", "assign"))

_TMDS = (
    StepConfig(stage="tmds", algorithm="nom_tmds_calc", params={
        "p": 0.2, "wide": 10, "c13_filter": True, "other": None}),
    StepConfig(stage="tmds", algorithm="nom_tmds_assign", params={
        "error": 0.001, "brutto_dict": None, "max_num": None}),
    StepConfig(stage="tmds", algorithm="nom_assign_by_tmds", params={
        "rel_error": 3.0, "p": 0.2, "max_num": None, "c13_filter": True,
        "tmds_brutto_dict": None, "reuse_tmds": True}),
)

STEPS = _BEFORE_TMDS + _TMDS + _AFTER_TMDS
CONFIG = RunConfig(recipe="nomspectra_tmds_2026", steps=STEPS)
