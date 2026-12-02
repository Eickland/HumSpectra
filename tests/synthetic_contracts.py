"""Контракты генератора синтетических FT-ICR спектров (pydantic v2).

Сценарий полностью определяет вход; truth-таблица — истину; манифест golden —
что именно заморожено.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ErrorModel(BaseModel):
    """Ошибка шкалы масс: ppm = offset + slope·(m−400)/100 + periodic·sin(2π/(m·period))."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    offset_ppm: float = 0.0
    slope_ppm_per_100da: float = 0.0
    periodic_ppm: float = 0.0
    period: Optional[float] = 1.44e-5
    jitter_ppm: float = 0.0

    @field_validator("period")
    @classmethod
    def _period_positive(cls, v):
        if v is not None and v <= 0:
            raise ValueError("period must be > 0")
        return v


class NoiseModel(BaseModel):
    """Шум профиля: медиана при mz_min и линейный рост к mz_max."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["rayleigh", "gaussian"] = "rayleigh"
    level_200: float = Field(default=1000.0, gt=0)
    growth: float = Field(default=2.0, gt=0)


class Scenario(BaseModel):
    """Полное описание синтетического спектра."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    seed: int = 0
    generator_version: str = "1.0.0"

    mz_range: Tuple[float, float] = (200.0, 700.0)
    grid_step_rel: float = Field(default=1.1e-6, gt=0)
    resolution: float = Field(default=450_000.0, gt=0)
    sign: Literal["-", "+", "0"] = "-"

    n_formulas: int = Field(default=300, gt=0)
    composition: Dict[str, Tuple[int, int]] = Field(
        default_factory=lambda: {"C": (4, 51), "H": (4, 101), "O": (0, 26), "N": (0, 1), "S": (0, 1)})
    hc_range: Tuple[float, float] = (0.8, 1.7)
    oc_range: Tuple[float, float] = (0.2, 0.7)
    min_separation_ppm: float = Field(default=15.0, ge=0)
    series_length: int = Field(default=0, ge=0, le=50)
    series_step: Literal["CH2", "O"] = "CH2"

    sn_range: Tuple[float, float] = (12.0, 600.0)
    intensity_distribution: Literal["loguniform", "lognormal", "power"] = "loguniform"

    isotopes: List[Literal["13C", "34S"]] = Field(default_factory=lambda: ["13C"])
    charge_states: List[int] = Field(default_factory=lambda: [1])

    peak_shape: Literal["gaussian", "lorentzian"] = "gaussian"
    noise: NoiseModel = Field(default_factory=NoiseModel)
    error: ErrorModel = Field(default_factory=ErrorModel)

    contaminants: bool = False
    blank: bool = False

    @field_validator("mz_range")
    @classmethod
    def _mz_order(cls, v):
        if v[0] <= 0 or v[1] <= v[0]:
            raise ValueError("mz_range must be (min, max) with 0 < min < max")
        return v

    @field_validator("composition")
    @classmethod
    def _composition_nonempty(cls, v):
        if not v or "C" not in v:
            raise ValueError("composition must contain C")
        return v

    @field_validator("sn_range")
    @classmethod
    def _sn_order(cls, v):
        if v[0] <= 0 or v[1] <= v[0]:
            raise ValueError("sn_range must be (min, max) with 0 < min < max")
        return v

    @field_validator("hc_range", "oc_range")
    @classmethod
    def _range_order(cls, v):
        if v[0] >= v[1]:
            raise ValueError("range must be (min, max) with min < max")
        return v


class TruthSchema(BaseModel):
    """Колонки truth-таблицы (проверяются по именам и смыслу)."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    columns: Tuple[str, ...] = (
        "formula", "C", "H", "O", "N", "S", "charge",
        "theo_mz", "meas_mz", "intensity", "sn", "isotope", "parent", "role",
    )


class ArtifactHash(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    sha256: str
    rows: Optional[int] = None


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: str
    seed: int
    input_sha256: str
    outputs: List[ArtifactHash]


class GoldenManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    golden_version: str = "1"
    contract_version: str = "1"
    created: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    env: Dict[str, str] = Field(default_factory=dict)
    pipeline_params: Dict[str, object] = Field(default_factory=dict)
    cases: List[GoldenCase] = Field(default_factory=list)
