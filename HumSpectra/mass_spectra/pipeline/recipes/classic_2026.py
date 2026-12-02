"""Recipe classic_2026: явные значения параметров, чтобы смена defaults не меняла эталон."""
from __future__ import annotations

from ..core.config import RunConfig, StepConfig
from ..library import DEFAULT_ELEMENTS

_ELEMENTS = {k: list(v) for k, v in DEFAULT_ELEMENTS.items()}

STEPS = (
    StepConfig(stage="convert", algorithm="msconvert_profile", params={
        "exe": "msconvert", "ms_levels": "1-", "extra_filters": [],
        "timeout_s": 1800.0, "overwrite": False}),
    StepConfig(stage="read", algorithm="mzml_profile", params={
        "ms_level": 1, "use_pyopenms": None}),
    StepConfig(stage="noise", algorithm="local_robust", params={
        "window": 50.0, "min_points": 2000}),
    StepConfig(stage="peaks", algorithm="local_max_parabola", params={
        "sn": 6.0, "noise_window": 50.0}),
    StepConfig(stage="library", algorithm="brutto_rules", params={
        "elements": _ELEMENTS, "sign": "-"}),
    StepConfig(stage="calibrate", algorithm="hough_lowess", params={
        "calib_sn": 10.0, "n_strong": 1500, "max_shift_ppm": 5.0,
        "max_slope_ppm_per_100da": 2.0, "periodic": True,
        "period_range": [1.40e-5, 1.48e-5], "tolerances": [2.0, 1.2, 0.8, 0.6],
        "min_calibrants": 30}),
    StepConfig(stage="assign", algorithm="nearest", params={
        "sigma_k": 3.0, "tol_min": 0.5, "tol_max": 1.0, "tol_ppm": None}),
    StepConfig(stage="isotopes", algorithm="delta_mass", params={
        "ppm": 1.0, "ratio_min": 0.33, "ratio_max": 3.0, "visible_sn": 8.0}),
    StepConfig(stage="cleanup", algorithm="contaminants", params={
        "remove_blank": False, "remove_contaminants": True, "remove_polyether": False,
        "fatty_acids": [12, 18], "hc_range": [0.3, 2.0], "oc_max": 1.0, "o_min": 1}),
    StepConfig(stage="cleanup", algorithm="polyether", params={
        "remove_blank": False, "remove_contaminants": False, "remove_polyether": True,
        "fatty_acids": [12, 18], "hc_range": [0.3, 2.0], "oc_max": 1.0, "o_min": 1}),
    StepConfig(stage="cleanup", algorithm="blank", params={
        "remove_blank": True, "remove_contaminants": False, "remove_polyether": False,
        "fatty_acids": [12, 18], "hc_range": [0.3, 2.0], "oc_max": 1.0, "o_min": 1}),
    StepConfig(stage="cleanup", algorithm="filters", params={
        "remove_blank": False, "remove_contaminants": False, "remove_polyether": False,
        "fatty_acids": [12, 18], "hc_range": [0.3, 2.0], "oc_max": 1.0, "o_min": 1}),
    StepConfig(stage="descriptors", algorithm="formula_metrics", params={}),
)

CONFIG = RunConfig(recipe="classic_2026", steps=STEPS)
