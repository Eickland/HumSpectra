"""Контракты данных: спектр, таблицы, модель калибровки, результат шага."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..contracts import CONTRACTS_VERSION, validate_formulas, validate_peaks
from .hashing import hash_arrays, hash_frame, hash_json


@dataclass
class Spectrum:
    """Профильный или центроидный спектр: mz (возрастает), intensity, метаданные."""
    mz: np.ndarray
    intensity: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.mz = np.asarray(self.mz, dtype=np.float64)
        self.intensity = np.asarray(self.intensity, dtype=np.float64)
        if self.mz.ndim != 1 or self.intensity.ndim != 1:
            raise ValueError("Spectrum: mz and intensity must be 1-D")
        if self.mz.shape != self.intensity.shape:
            raise ValueError("Spectrum: mz and intensity must have the same length")
        if len(self.mz) == 0:
            raise ValueError("Spectrum: empty")
        if not np.all(np.isfinite(self.mz)):
            raise ValueError("Spectrum: mz must be finite")
        if not np.all(np.isfinite(self.intensity)):
            raise ValueError("Spectrum: intensity must be finite")
        if np.any(self.intensity < 0):
            raise ValueError("Spectrum: intensity must be >= 0")
        if np.any(np.diff(self.mz) < 0):
            raise ValueError("Spectrum: mz must be non-decreasing")
        if not isinstance(self.meta, dict):
            raise TypeError("Spectrum: meta must be a dict")

    def __len__(self) -> int:
        return int(len(self.mz))

    @property
    def n_points(self) -> int:
        return int(len(self.mz))

    def content_hash(self) -> str:
        """Хэш только массивов (mz + intensity)."""
        return hash_arrays(self.mz, self.intensity)

    def sha256(self) -> str:
        """Хэш массивов и метаданных (если meta сериализуема)."""
        try:
            meta_hash = hash_json(self.meta)
        except TypeError:
            meta_hash = hash_json({k: repr(v) for k, v in sorted(self.meta.items())})
        return hash_arrays(self.mz, self.intensity, np.frombuffer(meta_hash.encode(), dtype=np.uint8))


@dataclass
class PeakTable:
    """Таблица пиков; контракт peaks проверяется при создании."""
    frame: pd.DataFrame
    schema_version: str = CONTRACTS_VERSION

    def __post_init__(self):
        validate_peaks(self.frame)
        if self.schema_version != CONTRACTS_VERSION:
            raise ValueError(f"PeakTable: schema_version {self.schema_version} != {CONTRACTS_VERSION}")

    def sha256(self, sort_rows: bool = True) -> str:
        return hash_frame(self.frame, sort_rows=sort_rows)


@dataclass
class FormulaTable:
    """Таблица итоговых формул; контракт formulas проверяется при создании."""
    frame: pd.DataFrame
    schema_version: str = CONTRACTS_VERSION

    def __post_init__(self):
        validate_formulas(self.frame)
        if self.schema_version != CONTRACTS_VERSION:
            raise ValueError(f"FormulaTable: schema_version {self.schema_version} != {CONTRACTS_VERSION}")

    def sha256(self, sort_rows: bool = True) -> str:
        return hash_frame(self.frame, sort_rows=sort_rows)


@dataclass
class CalibrationModel:
    """Модель ошибки масс: ppm(m) и отчёт. Хэшируется по kind+params (не по callable)."""
    kind: str
    params: Dict[str, Any]
    predict: Callable[[np.ndarray], np.ndarray]
    report: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not callable(self.predict):
            raise TypeError("CalibrationModel: predict must be callable")
        if not isinstance(self.params, dict):
            raise TypeError("CalibrationModel: params must be a dict")

    def __call__(self, mz) -> np.ndarray:
        mz = np.asarray(mz, dtype=np.float64)
        out = np.asarray(self.predict(mz), dtype=np.float64)
        if out.shape != mz.shape:
            out = np.broadcast_to(out, mz.shape).astype(np.float64)
        return out

    def sha256(self) -> str:
        return hash_json({"kind": self.kind, "params": self.params})

    def corrected(self, mz) -> np.ndarray:
        mz = np.asarray(mz, dtype=np.float64)
        return mz / (1.0 + self(mz) * 1e-6)


@dataclass(frozen=True)
class Artifact:
    """Файл/объект, произведённый шагом."""
    kind: str
    path: str
    sha256: str
    rows: Optional[int] = None
    schema_version: Optional[str] = None

    def __post_init__(self):
        if not self.kind:
            raise ValueError("Artifact: kind must not be empty")
        if not self.path:
            raise ValueError("Artifact: path must not be empty")


@dataclass
class StepResult:
    """Результат одного шага: выход, метрики, артефакты."""
    output: Any
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[Artifact] = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.metrics, dict):
            raise TypeError("StepResult: metrics must be a dict")
        if not isinstance(self.artifacts, list):
            raise TypeError("StepResult: artifacts must be a list")
        if not all(isinstance(a, Artifact) for a in self.artifacts):
            raise TypeError("StepResult: artifacts must contain Artifact")
