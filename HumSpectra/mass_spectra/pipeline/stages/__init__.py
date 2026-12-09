"""Стадии и их параметры.

``classic_2026`` — catalog.py/params.py/runners.py.
NOMspectra — nom_catalog.py/nom_params.py/nom_runners.py (см.
``docs/nomspectra_port_2026-12-07.md``).
"""
from .catalog import CARDS, load_catalog
from .nom_catalog import NOM_CARDS, load_nom_catalog
from .nom_params import (
    NomAssignByTmdsParams, NomAssignParams, NomBasicParams, NomCalcErrorParams,
    NomC13Params, NomDbeVsOParams, NomDensityParams, NomDescriptorsParams,
    NomExportParams, NomLoadParams, NomMetricsParams, NomMolClassParams,
    NomNoiseFilterParams, NomNormalizeParams, NomPlotParams, NomRecalParams,
    NomSetOpParams, NomSimilarityParams, NomSquaresParams, NomTmdsAssignParams,
    NomTmdsBruttoParams, NomTmdsCalcParams,
)
from .params import (
    ALSBaselineParams, AssignmentParams, AutoParams, BaselineParams, CalibrationParams,
    ChofitParams, CleanupParams, CompositeParams, ConvertParams, DescriptorParams,
    IsotopeParams, LibraryParams, MassDiffParams, NoiseParams, NomCalibrationParams,
    NomspectraDescriptorParams, PeakTableParams, PeaksParams, PolyfitParams, ReadParams,
    ReferenceOffsetParams, RollingBaselineParams, SNIPParams, TmdsAutoParams,
    TmdsParams, WaveletParams,
)

__all__ = [
    "CARDS", "load_catalog", "NOM_CARDS", "load_nom_catalog",
    "AssignmentParams", "AutoParams", "CalibrationParams", "CleanupParams",
    "ChofitParams", "CompositeParams", "ConvertParams", "DescriptorParams",
    "IsotopeParams",
    "LibraryParams", "MassDiffParams", "NoiseParams", "NomCalibrationParams",
    "NomspectraDescriptorParams", "PeakTableParams", "PeaksParams", "ReadParams",
    "ReferenceOffsetParams", "TmdsAutoParams", "TmdsParams", "BaselineParams",
    "RollingBaselineParams", "ALSBaselineParams", "SNIPParams", "PolyfitParams",
    "WaveletParams",
    "NomAssignByTmdsParams", "NomAssignParams", "NomBasicParams", "NomCalcErrorParams",
    "NomC13Params", "NomDbeVsOParams", "NomDensityParams", "NomDescriptorsParams",
    "NomExportParams", "NomLoadParams", "NomMetricsParams", "NomMolClassParams",
    "NomNoiseFilterParams", "NomNormalizeParams", "NomPlotParams", "NomRecalParams",
    "NomSetOpParams", "NomSimilarityParams", "NomSquaresParams", "NomTmdsAssignParams",
    "NomTmdsBruttoParams", "NomTmdsCalcParams",
]
