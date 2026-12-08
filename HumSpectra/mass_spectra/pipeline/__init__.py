"""
Конвейер обработки FT-ICR MS от файлов прибора до дескрипторов и статистики.

Шаги (модули):
    convert        .d/.raw → профильный mzML (msconvert)
    noise          шум (локальный, по пустым зонам дефекта масс), перцентиль ↔ S/N
    peaks          чтение профиля, пики с порогом по локальному S/N, центроиды
    peak_calibration  калибровка по внутренним калибрантам CHO с подтверждением 13C (+ периодика по 1/m)
    library        библиотека формул (brutto_gen с правилами)
    assignment     приписывание (одна формула на пик, окно по точности спектра), изотопологи 13C/34S
    contaminants   загрязнители ESI(−), полиэфирные ряды
    descriptors    дескрипторы формул и проб
    statistics     сравнение групп (Манн–Уитни, δ Клиффа, Бенджамини–Хохберг)
    run            process_spectrum, process_blank, run_batch, summarize
"""
from .noise import robust_noise, local_noise, mass_defect_gap_mask, gap_noise, percentile_to_sn, sn_to_percentile
from .peaks import read_profile, pick_peaks, looks_centroided
from .library import formula_library, cho_subset, DEFAULT_ELEMENTS
from .nomspectra import NomSpectrum, NomSpectrumList
from .nomspectra.run import build_nom_qc, run_nom_batch, run_nom_spectrum
from .tables import TABLE_SUFFIXES, is_table, read_peak_table
from .stages.dependencies import DependencyError, check_pipeline
from .peak_calibration import calibrate_peaks, mass_accuracy, offset_calibration, isotope13_consistent
from .assignment import assign_nearest, label_isotopes, mark_duplicates, adaptive_tolerance
from .contaminants import esi_negative_contaminants, polyether_series
from .descriptors import formula_metrics, sample_descriptors
from .statistics import compare_groups, cliffs_delta, benjamini_hochberg
from .convert import convert_to_mzml, msconvert_args, find_inputs
from .tools import MsconvertNotFound, msconvert_version, resolve_msconvert
from .run import PipelineParams, process_blank, process_spectrum, run_batch, run_table_batch, summarize
