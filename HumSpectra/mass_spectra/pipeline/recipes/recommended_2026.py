"""Recipe recommended_2026: classic + composite (load + hough + sigma(m))."""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from .classic_2026 import STEPS as CLASSIC_STEPS

STEPS = tuple(
    StepConfig(stage="calibrate", algorithm="composite",
               params={"load_ppm": 0.0, "sigma_bins": 6, "use_sigma_curve": True})
    if s.stage == "calibrate" else s
    for s in CLASSIC_STEPS
)

CONFIG = RunConfig(recipe="recommended_2026", steps=STEPS)
