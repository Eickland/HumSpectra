"""Recipe wavelet_2026: baseline -> noise -> wavelet peaks (экспериментальный)."""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .classic_2026 import STEPS as CLASSIC_STEPS

STEPS = []
for s in CLASSIC_STEPS:
    if s.stage == "read":
        STEPS.append(s)
        STEPS.append(StepConfig(stage="baseline", algorithm="lower_envelope",
                                params={"method": "rolling", "window_da": 50.0,
                                        "quantile": 0.05}))
    elif s.stage == "peaks":
        STEPS.append(StepConfig(stage="peaks", algorithm="wavelet",
                                params={"sn": 6.0, "max_scale": 8,
                                        "merge_points": 3}))
    else:
        STEPS.append(s)

CONFIG = RunConfig(recipe="wavelet_2026", steps=tuple(STEPS))
