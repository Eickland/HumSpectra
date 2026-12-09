"""Каталог алгоритмов classic_2026: метаданные и параметры (без runner до этапа 1.5)."""
from __future__ import annotations

from typing import Tuple

from ..core.registry import AlgorithmCard
from .params import (
    ALSBaselineParams, AssignmentParams, AutoParams, BaselineParams, CalibrationParams,
    ChofitParams, CleanupParams, CompositeParams, ConvertParams, DescriptorParams,
    IsotopeParams, LibraryParams, MassDiffParams, NoiseParams, NomCalibrationParams,
    NomspectraDescriptorParams, PeakTableParams, PeaksParams, PolyfitParams, ReadParams,
    ReferenceOffsetParams, RollingBaselineParams, SNIPParams, TmdsAutoParams,
    TmdsParams, WaveletParams,
)

CARDS: Tuple[AlgorithmCard, ...] = (
    AlgorithmCard("convert", "msconvert_profile", "1.0.0", ConvertParams,
                  description="Bruker .d/.raw -> profile mzML via msconvert"),
    AlgorithmCard("read", "mzml_profile", "1.0.0", ReadParams,
                  description="Profile MS1 spectrum from mzML (pyopenms or builtin)"),
    AlgorithmCard("baseline", "lower_envelope", "1.0.0", BaselineParams,
                  description="Baseline removal: rolling lower envelope or ALS"),
    AlgorithmCard("baseline", "rolling", "1.0.0", RollingBaselineParams,
                  description="Rolling lower-envelope baseline"),
    AlgorithmCard("baseline", "asls", "1.0.0", ALSBaselineParams,
                  description="Asymmetric least squares baseline"),
    AlgorithmCard("baseline", "snip", "1.0.0", SNIPParams,
                  description="SNIP iterative peak-clipping baseline"),
    AlgorithmCard("baseline", "polyfit", "1.0.0", PolyfitParams,
                  description="Polynomial baseline through lower envelope"),
    AlgorithmCard("load", "peak_table", "1.0.0", PeakTableParams,
                  description="[TABLE-IN] CSV/TXT/TSV/XLSX peak list -> spectrum+peaks "
                              "(replaces convert/read/noise/peaks)"),
    AlgorithmCard("noise", "local_robust", "1.0.0", NoiseParams,
                  description="Local robust noise in 50-Da windows"),
    AlgorithmCard("peaks", "local_max_parabola", "1.0.0", PeaksParams,
                  description="Local maxima above S/N; parabolic log centroid"),
    AlgorithmCard("peaks", "wavelet", "1.0.0", WaveletParams,
                  description="Ricker CWT peak picking (shoulders/overlaps)"),
    AlgorithmCard("calibrate", "hough_lowess", "1.0.0", CalibrationParams,
                  description="Hough coarse shift + LOWESS/periodic error model"),
    AlgorithmCard("calibrate", "mass_diff", "1.0.0", MassDiffParams,
                  description="Mass-difference scale calibration (CH2/O/... pairs)"),
    AlgorithmCard("calibrate", "composite", "1.0.0", CompositeParams,
                  description="Load correction + Hough/LOWESS + sigma(m)"),
    AlgorithmCard("calibrate", "auto", "1.0.0", AutoParams,
                  description="Explicit chain composite -> mass_diff -> none"),
    AlgorithmCard("calibrate", "reference_offset", "1.0.0", ReferenceOffsetParams,
                  description="Offset to a reference sample (same-day blank)"),
    AlgorithmCard("calibrate", "nomspectra_error", "1.0.0", NomCalibrationParams,
                  description="[NOM-EXT] NOMspectra ErrorTable calibration "
                              "(assign/MDM/etalon) on raw peaks, before assign"),
    AlgorithmCard("library", "brutto_rules", "1.0.0", LibraryParams,
                  description="CHONS formula library via brutto_gen rules"),
    AlgorithmCard("assign", "nearest", "1.0.0", AssignmentParams,
                  description="Nearest formula within adaptive tolerance"),
    AlgorithmCard("assign", "chofit", "1.0.0", ChofitParams,
                  description="Fused CHOFIT-style mass-balance assignment"),
    AlgorithmCard("assign", "tmds", "1.0.0", TmdsParams,
                  description="[NOM-EXT] Native TMDS enrichment in neutral mass "
                              "(charge-aware, C13 by mass, max_anchors)"),
    AlgorithmCard("assign", "tmds_auto", "1.0.0", TmdsAutoParams,
                  description="[NOM-EXT] nearest assign + native TMDS in one assign stage"),
    AlgorithmCard("isotopes", "delta_mass", "1.0.0", IsotopeParams,
                  description="13C/34S isotopologues by mass difference"),
    AlgorithmCard("cleanup", "blank", "1.0.0", CleanupParams,
                  description="Remove formulas present in solvent blank"),
    AlgorithmCard("cleanup", "contaminants", "1.0.0", CleanupParams,
                  description="Remove ESI(-) contaminants (fatty acids, LAS, ...)"),
    AlgorithmCard("cleanup", "polyether", "1.0.0", CleanupParams,
                  description="Remove polyether-like homologous series"),
    AlgorithmCard("cleanup", "filters", "1.0.0", CleanupParams,
                  description="Final H/C, O/C, O filters"),
    AlgorithmCard("descriptors", "formula_metrics", "1.0.0", DescriptorParams,
                  description="Formula descriptors (DBE, AI, NOSC, CRAM, ...)"),
    AlgorithmCard("descriptors", "nomspectra_metrics", "1.0.0", NomspectraDescriptorParams,
                  description="[NOM-EXT] formula_metrics + NOMspectra descriptors "
                              "(AI_nom, CRAM_nom, DBE_AI, CAI, Ke, KMD, class_nom, brutto)"),
)


def load_catalog(registry, replace: bool = False) -> int:
    """Зарегистрировать CARDS в реестре. Возвращает число добавленных карточек."""
    if replace:
        for card in CARDS:
            registry.remove(card.key)
    n = 0
    for card in CARDS:
        if card.key in registry:
            continue
        registry.add(card)
        n += 1
    return n
