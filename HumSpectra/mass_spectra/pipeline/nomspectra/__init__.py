"""Пакет переноса NOMspectra 1.0.0 в HumSpectra.

[NOM-PORT] Модули повторяют структуру оригинала:

======================  ===========================================
NOMspectra              HumSpectra (этот пакет)
======================  ===========================================
``brutto.py``           :mod:`.brutto`     — brutto_gen, правила, массы
``metadata.py``         :mod:`.metadata`   — MetaData
``spectrum.py``         :mod:`.spectrum`   — NomSpectrum и все методы
``recal.py``            :mod:`.recal`      — ErrorTable, recallibrate
``diff.py``             :mod:`.diff`       — Tmds, assign_by_tmds
``spectra.py``          :mod:`.spectra`    — NomSpectrumList
``draw.py``             :mod:`.draw`       — визуализация
======================  ===========================================

Единый pipeline: :func:`HumSpectra.mass_spectra.pipeline.nomspectra.run.run_nom_spectrum`
(рецепты ``nomspectra_2026``, ``nomspectra_tmds_2026``, ``nomspectra_recal_2026``).
Карта переноса: ``docs/nomspectra_port_2026-12-07.md``.

Лицензия: исходный NOMspectra распространяется под GPLv3 (см. ``LICENSE.txt``
в репозитории NOMspectra). Этот пакет — производная работа (построчный перенос),
поэтому наследует GPLv3; при распространении HumSpectra с этим пакетом
действуют требования GPLv3. Подробности — в разделе «Лицензия» документа
переноса.
"""
from __future__ import annotations

from .brutto import DEFAULT_ELEMENTS, brutto_gen, elements_table, gen_from_brutto, get_elements_masses
from .bridge import EXTRA_COLUMNS, error_table_to_model, formulas_from_nom, nom_descriptors_from_formulas
from .diff import Tmds, assign_by_tmds, mass_diff_histogram
from .metadata import MetaData
from .recal import ErrorTable, recallibrate
from .spectra import NomSpectrumList
from .spectrum import NomSpectrum

__all__ = [
    "DEFAULT_ELEMENTS", "brutto_gen", "elements_table", "gen_from_brutto",
    "get_elements_masses", "MetaData", "NomSpectrum", "NomSpectrumList",
    "ErrorTable", "recallibrate", "Tmds", "assign_by_tmds", "mass_diff_histogram",
    "EXTRA_COLUMNS", "nom_descriptors_from_formulas", "formulas_from_nom",
    "error_table_to_model",
]
