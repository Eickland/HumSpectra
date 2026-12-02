"""Многомерный предиктор загрузки: TIC/NS, Max/NS, число пиков, TIC/Max.

Модель: load = a_date + Σ b_j·z_j, где z_j — стандартизованные log-признаки.
Подгонка робастная (Huber IRLS), дата входит категориальным свободным членом.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_FEATURES = ["log_tic_per_scan", "log_max_per_scan", "log_n_peaks", "log_tic_max"]


def _log(x) -> np.ndarray:
    v = np.asarray(x, float)
    v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
    return np.log10(v)


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить log-признаки; ожидает tic, max_intensity, ns, n_peaks, sum_intensity."""
    out = df.copy()
    tic = pd.to_numeric(out.get("tic"), errors="coerce")
    mx = pd.to_numeric(out.get("max_intensity"), errors="coerce")
    ns = pd.to_numeric(out.get("ns"), errors="coerce").replace(0, np.nan)
    out["tic_per_scan"] = tic / ns
    out["max_per_scan"] = mx / ns
    out["tic_max"] = tic / mx.replace(0, np.nan)
    out["log_tic_per_scan"] = _log(out["tic_per_scan"])
    out["log_max_per_scan"] = _log(out["max_per_scan"])
    out["log_n_peaks"] = _log(out.get("n_peaks"))
    out["log_tic_max"] = _log(out["tic_max"])
    out["sum_per_scan"] = pd.to_numeric(out.get("sum_intensity"), errors="coerce") / ns
    out["log_sum_per_scan"] = _log(out["sum_per_scan"])
    out["log_sum_intensity"] = _log(out.get("sum_intensity"))
    return out


@dataclass
class LoadPredictor:
    features: List[str]
    mean: Dict[str, float]
    scale: Dict[str, float]
    dates: List[str]
    coef: List[float]          # [intercept, date effects..., feature coefs...]
    rms: Optional[float] = None
    n: int = 0

    def predict(self, row: Dict[str, float], date: str) -> float:
        a = self.coef[0]
        if date in self.dates:
            a += self.coef[1 + self.dates.index(date)]
        z = []
        for f in self.features:
            v = row.get(f, np.nan)
            if not np.isfinite(v):
                v = self.mean[f]
            z.append((v - self.mean[f]) / self.scale[f])
        return float(a + np.dot(self.coef[1 + len(self.dates):], z))


def _design(df: pd.DataFrame, features: Sequence[str], dates: Sequence[str],
            mean: Dict[str, float], scale: Dict[str, float]) -> np.ndarray:
    cols = [np.ones(len(df))]
    for d in dates:
        cols.append((df["date"].astype(str) == d).to_numpy(float))
    for f in features:
        v = pd.to_numeric(df[f], errors="coerce").fillna(mean[f]).to_numpy(float)
        cols.append((v - mean[f]) / scale[f])
    return np.column_stack(cols)


def _fit_once(A: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float) -> np.ndarray:
    Aw = A * w[:, None]
    yw = y * w
    if ridge > 0:
        R = np.sqrt(ridge) * np.eye(A.shape[1])
        R[0, 0] = 0.0
        Aw = np.vstack([Aw, R])
        yw = np.concatenate([yw, np.zeros(A.shape[1])])
    beta, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    return beta


def fit_load_predictor(df: pd.DataFrame, target: str = "corr_median",
                       features: Sequence[str] = DEFAULT_FEATURES,
                       date_col: str = "date", ridge: float = 1e-3,
                       iters: int = 12) -> LoadPredictor:
    d = df.dropna(subset=[target]).copy()
    d = feature_frame(d)
    d["date"] = d[date_col].astype(str)
    dates = sorted(d["date"].unique())
    mean = {f: float(np.nanmedian(d[f])) for f in features}
    scale = {}
    for f in features:
        v = pd.to_numeric(d[f], errors="coerce").fillna(mean[f]).to_numpy(float)
        s = float(np.nanstd(v))
        scale[f] = s if s > 1e-12 else 1.0
    A = _design(d, features, dates, mean, scale)
    y = d[target].to_numpy(float)
    w = np.ones_like(y)
    beta = np.zeros(A.shape[1])
    for _ in range(iters):
        beta = _fit_once(A, y, w, ridge)
        r = y - A @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = 1.0 / np.sqrt(1.0 + (r / (1.5 * s)) ** 2)
    r = y - A @ beta
    return LoadPredictor(features=list(features), mean=mean, scale=scale,
                         dates=dates, coef=beta.tolist(),
                         rms=float(np.sqrt(np.mean(r ** 2))), n=len(d))


def loo_predict(df: pd.DataFrame, target: str = "corr_median",
                features: Sequence[str] = DEFAULT_FEATURES) -> pd.Series:
    """LOO-прогноз по каждому спектру (модель обучается без него)."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for idx in df.index:
        train = df.drop(index=idx)
        try:
            m = fit_load_predictor(train, target=target, features=features)
            out.loc[idx] = m.predict(feature_frame(df.loc[[idx]]).iloc[0].to_dict(),
                                     str(df.loc[idx, "date"]))
        except Exception:
            continue
    return out
