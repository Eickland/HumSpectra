"""Pydantic-модели параметров алгоритмов (этап 1.2).

Каждая модель — контракт параметров одного шага: extra="forbid", frozen=True,
валидация диапазонов. Значения по умолчанию соответствуют classic_2026.
"""
from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..library import DEFAULT_ELEMENTS


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConvertParams(_Frozen):
    exe: Optional[str] = None
    ms_levels: str = "1-"
    extra_filters: Tuple[str, ...] = ()
    timeout_s: float = Field(default=1800.0, gt=0)
    overwrite: bool = False


class ReadParams(_Frozen):
    ms_level: int = Field(default=1, ge=1)
    use_pyopenms: Optional[bool] = None


class NoiseParams(_Frozen):
    window: float = Field(default=50.0, gt=0)
    min_points: int = Field(default=2000, ge=1)


class PeaksParams(_Frozen):
    sn: float = Field(default=6.0, gt=0)
    noise_window: float = Field(default=50.0, gt=0)


class CalibrationParams(_Frozen):
    calib_sn: float = Field(default=10.0, gt=0)
    n_strong: int = Field(default=1500, ge=1)
    max_shift_ppm: float = Field(default=5.0, gt=0)
    max_slope_ppm_per_100da: float = Field(default=2.0, ge=0)
    periodic: bool = True
    period_range: Tuple[float, float] = (1.40e-5, 1.48e-5)
    tolerances: Tuple[float, ...] = (2.0, 1.2, 0.8, 0.6)
    min_calibrants: int = Field(default=30, ge=2)

    @field_validator("period_range")
    @classmethod
    def _period_range(cls, v):
        if v[0] <= 0 or v[1] <= v[0]:
            raise ValueError("period_range must be (min, max) with 0 < min < max")
        return v

    @field_validator("tolerances")
    @classmethod
    def _tolerances(cls, v):
        if not v or any(x <= 0 for x in v):
            raise ValueError("tolerances must be non-empty and positive")
        return v


class LibraryParams(_Frozen):
    elements: Dict[str, Tuple[int, int]] = Field(
        default_factory=lambda: dict(DEFAULT_ELEMENTS))
    sign: Literal["-", "+", "0"] = "-"

    @field_validator("elements")
    @classmethod
    def _elements(cls, v):
        if "C" not in v:
            raise ValueError("elements must contain C")
        for el, (lo, hi) in v.items():
            if lo < 0 or hi <= lo:
                raise ValueError(f"elements[{el}] must be (lo, hi) with 0 <= lo < hi")
        return v


class AssignmentParams(_Frozen):
    sigma_k: float = Field(default=3.0, gt=0)
    tol_min: float = Field(default=0.5, gt=0)
    tol_max: float = Field(default=1.0, gt=0)
    tol_ppm: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _tol_order(self):
        if self.tol_min > self.tol_max:
            raise ValueError("tol_min must be <= tol_max")
        return self


class MassDiffParams(_Frozen):
    """Масс-разностная калибровка: пары пиков, повторяющиеся разности, робастная подгонка."""
    max_delta_da: float = Field(default=50.0, gt=0)
    max_neighbors: int = Field(default=250, ge=1)
    strong_sn: float = Field(default=50.0, gt=0)
    tol_mda: float = Field(default=2.0, gt=0)
    tol_rel: float = Field(default=3e-6, gt=0)
    bin_width_da: float = Field(default=25.0, gt=0)
    min_pairs: int = Field(default=200, ge=1)
    min_bin_pairs: int = Field(default=30, ge=1)
    min_recurrence: int = Field(default=3, ge=1)
    fit: Literal["linear", "quadratic"] = "linear"
    fragment_set: Literal["dom", "dom_ns", "lignosulfonate", "custom", "file"] = "dom"
    custom_diffs: Dict[str, float] = Field(default_factory=dict)
    fragments_file: Optional[str] = None

    @model_validator(mode="after")
    def _fragments(self):
        if self.fragment_set == "custom":
            if len(self.custom_diffs) < 2:
                raise ValueError("custom_diffs must contain at least 2 fragments")
            if any((not k) or (v <= 0) for k, v in self.custom_diffs.items()):
                raise ValueError("custom_diffs must be non-empty names with positive masses")
            if self.fragments_file:
                raise ValueError("fragments_file is only for fragment_set='file'")
        elif self.fragment_set == "file":
            if not self.fragments_file:
                raise ValueError("fragments_file is required for fragment_set='file'")
            if self.custom_diffs:
                raise ValueError("custom_diffs only allowed with fragment_set='custom'")
        else:
            if self.custom_diffs or self.fragments_file:
                raise ValueError("custom_diffs/fragments_file require custom/file fragment_set")
        return self


class ReferenceOffsetParams(_Frozen):
    """Калибровка бланка/пробы по эталонной пробе: мода сдвига по общим пикам."""
    window_ppm: float = Field(default=5.0, gt=0)
    bin_ppm: float = Field(default=0.1, gt=0)
    select_ppm: float = Field(default=0.5, gt=0)
    min_common: int = Field(default=10, ge=1)


class CompositeParams(_Frozen):
    """Load-поправка + CHO/Hough + sigma(m)."""
    load_a: float = 0.0
    load_b: float = 0.0
    load_ref: float = Field(default=1e9, gt=0)
    load_ppm: Optional[float] = None
    sigma_bins: int = Field(default=6, ge=2)
    use_sigma_curve: bool = True
    hough: CalibrationParams = Field(default_factory=CalibrationParams)


class AutoParams(_Frozen):
    """Явная цепочка: composite -> mass_diff -> none, с fallback_from."""
    composite: CompositeParams = Field(default_factory=CompositeParams)
    mass_diff: MassDiffParams = Field(default_factory=MassDiffParams)
    cho_min: int = Field(default=30, ge=0)


class IsotopeParams(_Frozen):
    ppm: float = Field(default=1.0, gt=0)
    ratio_min: float = Field(default=0.33, gt=0)
    ratio_max: float = Field(default=3.0, gt=0)
    visible_sn: float = Field(default=8.0, gt=0)

    @model_validator(mode="after")
    def _ratio_order(self):
        if self.ratio_min >= self.ratio_max:
            raise ValueError("ratio_min must be < ratio_max")
        return self


class CleanupParams(_Frozen):
    fatty_acids: Tuple[int, int] = (12, 18)
    remove_blank: bool = True
    remove_contaminants: bool = True
    remove_polyether: bool = True
    hc_range: Tuple[float, float] = (0.3, 2.0)
    oc_max: float = Field(default=1.0, gt=0)
    o_min: int = Field(default=1, ge=0)

    @field_validator("fatty_acids")
    @classmethod
    def _fatty(cls, v):
        if v[0] <= 0 or v[1] < v[0]:
            raise ValueError("fatty_acids must be (min, max) with 0 < min <= max")
        return v

    @field_validator("hc_range")
    @classmethod
    def _hc(cls, v):
        if v[0] >= v[1]:
            raise ValueError("hc_range must be (min, max) with min < max")
        return v


class DescriptorParams(_Frozen):
    """Дескрипторы формул сейчас без параметров."""
    pass
