"""Чтение табличных спектров (пик-листов) из CSV/TXT/TSV/Excel.

[NOM-EXT] Платформенный слой ввода для спектров, уже извлечённых из ``.d``/
``.mzML``/FID: не только для NOMspectra-стадий, но и для любого кода, которому
нужна таблица ``mass``/``intensity``.

Форматы: ``.csv``, ``.txt``, ``.tsv`` (разделитель определяется автоматически),
``.xlsx``/``.xls`` (нужен ``openpyxl``; для ``.xls`` — ``xlrd``).

Колонки распознаются по псевдонимам (``m/z``, ``mz``, ``I``, ``abundance``, …)
и приводятся к ``mass``/``intensity``; явный ``mapper`` вызывающего кода имеет
приоритет над автоопределением.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

TABLE_SUFFIXES = (".csv", ".txt", ".tsv", ".xlsx", ".xls")
EXCEL_SUFFIXES = (".xlsx", ".xls")

COLUMN_ALIASES: Dict[str, str] = {
    "m/z": "mass", "mz": "mass", "mass": "mass", "m/z (da)": "mass",
    "mass (da)": "mass", "da": "mass", "m": "mass",
    "i": "intensity", "int": "intensity", "intensity": "intensity",
    "abundance": "intensity", "signal": "intensity", "height": "intensity",
    "rel_intensity": "intensity",
}


def is_table(path: Union[str, Path]) -> bool:
    """Является ли путь табличным спектром (csv/txt/tsv/xlsx/xls)."""
    return Path(path).suffix.lower() in TABLE_SUFFIXES


def _auto_rename(frame: pd.DataFrame) -> pd.DataFrame:
    """Переименовать ``m/z``/``I``/… в ``mass``/``intensity``, не создавая дублей."""
    renamed: Dict[Any, str] = {}
    taken = {str(c).strip().lower() for c in frame.columns}
    for col in frame.columns:
        key = str(col).strip().lower()
        target = COLUMN_ALIASES.get(key)
        if not target or target in taken or target in renamed.values():
            continue
        # «mass» уже есть под другим именем — не переименовываем
        renamed[col] = target
        taken.add(target)
    if renamed:
        frame = frame.rename(columns=renamed)
    return frame


def read_peak_table(path: Union[str, Path],
                    sep: Optional[str] = None,
                    sheet: Union[int, str] = 0,
                    engine: Optional[str] = None,
                    auto_mapper: bool = True,
                    **read_kwargs: Any) -> pd.DataFrame:
    """Прочитать таблицу спектра без фильтров и сортировки.

    Parameters
    ----------
    path: str | Path
        ``.csv``/``.txt``/``.tsv`` — текст с любым из разделителей ``,``, ``;``,
        табуляция (при ``sep=None`` определяется автоматически);
        ``.xlsx``/``.xls`` — книга Excel, лист ``sheet``.
    sep: str | None
        Явный разделитель для текстовых файлов; None — автоопределение.
    sheet: int | str
        Лист Excel (по умолчанию первый).
    engine: str | None
        Движок pandas (``openpyxl``/``xlrd`` для Excel, ``python`` для csv).
    auto_mapper: bool
        Приводить ``m/z``/``I``/… к ``mass``/``intensity``.

    Return
    ------
    pandas.DataFrame
        Таблица «как в файле» (с переименованными колонками при ``auto_mapper``).
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if not p.exists():
        raise FileNotFoundError(str(p))

    if suffix in EXCEL_SUFFIXES:
        frame = pd.read_excel(p, sheet_name=sheet, engine=engine, **read_kwargs)
    elif suffix in (".csv", ".txt", ".tsv"):
        if sep is None:
            frame = pd.read_csv(p, sep=None, engine=engine or "python", **read_kwargs)
        else:
            frame = pd.read_csv(p, sep=sep, engine=engine, **read_kwargs)
    else:
        raise ValueError(f"{p}: неподдерживаемый формат таблицы; ожидается "
                         f"{', '.join(TABLE_SUFFIXES)}")

    frame.columns = [str(c).strip() for c in frame.columns]
    if auto_mapper:
        frame = _auto_rename(frame)
    return frame


def ensure_mass_intensity(frame: pd.DataFrame, path: Union[str, Path]) -> pd.DataFrame:
    """Проверить обязательные колонки и дать понятную ошибку с подсказкой."""
    missing = [c for c in ("mass", "intensity") if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{path}: нет колонок {missing}. Есть: {list(frame.columns)}. "
            f"Переименуйте их через mapper ({{'m/z': 'mass', 'I': 'intensity'}}) "
            f"или включите auto_mapper.")
    return frame
