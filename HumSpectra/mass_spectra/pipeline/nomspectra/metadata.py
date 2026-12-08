"""Порт ``nomspectra/metadata.py`` → HumSpectra.

[NOM-PORT] Пакет ``HumSpectra.mass_spectra.pipeline.nomspectra`` — построчный
технический перенос алгоритмов NOMspectra 1.0.0 (GPLv3, A. Volikov, G. Rukhovich)
в платформу стадий HumSpectra. Маркеры трассировки:

* ``[NOM-SRC: <файл>:<строки> <символ>]`` — откуда перенесён код;
* ``[NOM-STAGE: <стадия>/<алгоритм>]`` — стадия HumSpectra, вызывающая код;
* ``[NOM-DEAD]`` — код оригинала, не влияющий на результат (не переносился).

Карта переноса и ссылки: ``docs/nomspectra_port_2026-12-07.md``.
"""
from __future__ import annotations

from collections import UserDict
from typing import Dict, Mapping, Optional


class MetaData(UserDict):
    """[NOM-SRC: metadata.py:22-85 MetaData] Метаданные спектра (UserDict).

    Ключи приводятся к нижнему регистру, пробелы заменяются на ``_``.
    """

    def __init__(self, metadata: Optional[Dict] = None):
        if metadata is None:
            metadata = {}
        elif isinstance(metadata, Mapping) is False:
            raise Exception("Metadata must be dictionary, or None")

        metadata = self._make_uniform(metadata)
        super().__init__(metadata)

    def _make_uniform(self, metadata: Dict) -> Dict:
        """[NOM-SRC: metadata.py:44-66 MetaData._make_uniform]"""
        uniform_metadata = {}
        for key in metadata.keys():
            if isinstance(key, str) is False:
                raise Exception(f"Key in metadata must be string, not {type(key)}")
            new_key = key.lower().replace(" ", "_")
            uniform_metadata[new_key] = metadata[key]
        return uniform_metadata

    def add(self, metadata: Mapping) -> None:
        """[NOM-SRC: metadata.py:68-85 MetaData.add]"""
        if isinstance(metadata, Mapping) is False:
            raise Exception("Metadata must be dictionary, or None")

        if metadata is not None:
            metadata = self._make_uniform(metadata)

        for key in metadata.keys():
            self[key] = metadata[key]

    @staticmethod
    def combine_two_name(spec1, spec2) -> str:
        """[NOM-SRC: metadata.py:87-110 MetaData.combine_two_name]"""
        name1 = name2 = "_"
        if "name" in spec1.metadata:
            name1 = spec1.metadata["name"]
        if "name" in spec2.metadata:
            name2 = spec2.metadata["name"]
        return f"{name1}_{name2}"


def to_plain(metadata: Mapping) -> Dict[str, object]:
    """[NOM-EXT] Плоская копия метаданных для JSON/провенанса."""
    return dict(metadata)
