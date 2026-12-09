"""Recipe chofit_2026: classic_2026 с fused assign.chofit вместо nearest."""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .classic_2026 import STEPS as CLASSIC_STEPS

STEPS = tuple(
    StepConfig(stage="assign", algorithm="chofit",
               params={"tol_ppm": 0.5, "charge_max": 1})
    if s.stage == "assign" else s
    for s in CLASSIC_STEPS
)
CONFIG = RunConfig(recipe="chofit_2026", steps=STEPS)
