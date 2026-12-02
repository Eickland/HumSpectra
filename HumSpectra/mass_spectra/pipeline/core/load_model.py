"""Load-модель: scale(ppm) = a + b·log10(TIC/NS / ref) (этап 2.3)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LoadModel(BaseModel):
    """Коэффициенты load-модели для метода/серии."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    a: float
    b: float
    ref: float = Field(gt=0)
    n: int = Field(ge=0)
    rms: Optional[float] = None
    load_min: Optional[float] = None
    load_max: Optional[float] = None
    updated_at: str = Field(default_factory=_utcnow)
    source: str = "fit"

    def predict(self, tic_per_scan: float) -> float:
        if tic_per_scan <= 0:
            raise ValueError("tic_per_scan must be > 0")
        return float(self.a + self.b * np.log10(float(tic_per_scan) / self.ref))


def fit_load_model(loads: Iterable[float], scales: Iterable[float], method: str,
                   ref: Optional[float] = None, iters: int = 20) -> LoadModel:
    """Робастная линейная подгонка scale ~ log10(load/ref)."""
    x = np.asarray(list(loads), dtype=float)
    y = np.asarray(list(scales), dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        raise ValueError("need at least 3 finite positive load points")
    if ref is None:
        ref = float(np.median(x))
    if ref <= 0:
        raise ValueError("ref must be > 0")
    u = np.log10(x / ref)
    A = np.c_[np.ones_like(u), u]
    w = np.ones_like(u)
    beta = np.zeros(2)
    for _ in range(iters):
        beta, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        r = y - A @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = 1.0 / np.sqrt(1.0 + (r / (1.5 * s)) ** 2)
    r = y - A @ beta
    rms = float(np.sqrt(np.mean(r ** 2)))
    return LoadModel(method=method, a=float(beta[0]), b=float(beta[1]), ref=float(ref),
                     n=int(len(x)), rms=rms, load_min=float(x.min()), load_max=float(x.max()))
