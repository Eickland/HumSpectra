"""Рецепты запуска.

``classic_2026`` / ``recommended_2026`` — mzML-профиль FT-ICR MS.
``wavelet_2026`` — baseline + wavelet peaks (экспериментальный).
``nomspectra_*`` — перенос NOMspectra (таблица пиков → формулы → дескрипторы).
"""
from .classic_2026 import CONFIG as CLASSIC_2026
from .chofit_2026 import CONFIG as CHOFIT_2026
from .classic_nomcal_2026 import CONFIG as CLASSIC_NOMCAL_2026
from .nomspectra_2026 import CONFIG as NOMSPECTRA_2026
from .nomspectra_recal_2026 import CONFIG as NOMSPECTRA_RECAL_2026
from .nomspectra_tmds_2026 import CONFIG as NOMSPECTRA_TMDS_2026
from .peaks_table_2026 import CONFIG as PEAKS_TABLE_2026
from .peaks_table_nom_2026 import CONFIG as PEAKS_TABLE_NOM_2026
from .peaks_table_nomcal_2026 import CONFIG as PEAKS_TABLE_NOMCAL_2026
from .recommended_2026 import CONFIG as RECOMMENDED_2026
from .tmds_2026 import (
    CLASSIC_TMDS_2026, CLASSIC_TMDS_AUTO_2026,
    PEAKS_TABLE_TMDS_2026, PEAKS_TABLE_TMDS_AUTO_2026,
)
from .wavelet_2026 import CONFIG as WAVELET_2026

__all__ = [
    "CLASSIC_2026", "CHOFIT_2026", "RECOMMENDED_2026", "WAVELET_2026",
    "PEAKS_TABLE_2026", "PEAKS_TABLE_NOM_2026",
    "CLASSIC_NOMCAL_2026", "PEAKS_TABLE_NOMCAL_2026",
    "CLASSIC_TMDS_2026", "CLASSIC_TMDS_AUTO_2026",
    "PEAKS_TABLE_TMDS_2026", "PEAKS_TABLE_TMDS_AUTO_2026",
    "NOMSPECTRA_2026", "NOMSPECTRA_TMDS_2026", "NOMSPECTRA_RECAL_2026",
]
