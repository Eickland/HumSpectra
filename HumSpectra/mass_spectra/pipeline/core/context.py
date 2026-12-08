"""Контекст одного спектра: промежуточные объекты между стадиями."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set

import numpy as np
import pandas as pd

from .data import CalibrationModel, Spectrum


@dataclass
class SpectrumContext:
    source: str
    name: str
    spectrum: Optional[Spectrum] = None
    noise: Optional[np.ndarray] = None
    peaks: Optional[pd.DataFrame] = None
    library: Optional[pd.DataFrame] = None
    cho: Optional[pd.DataFrame] = None
    calibration: Optional[CalibrationModel] = None
    table: Optional[pd.DataFrame] = None
    formulas: Optional[pd.DataFrame] = None
    blank_formulas: Optional[Set[str]] = None
    nom: Optional[Any] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def require(self, attr: str):
        value = getattr(self, attr)
        if value is None:
            raise RuntimeError(f"context.{attr} is not set; run the producing stage first")
        return value
