"""Чтение и форматирование УФ-спектров."""

from __future__ import annotations

import re
from typing import List, Optional, Union

import pandas as pd
from pandas import DataFrame

from HumSpectra import utilits as ut
from .baseline import apply_baseline

_REFLECTION_NAME_RE = re.compile(r"(?:^|[ _-])R(?:$|[ _-])|reflection", re.IGNORECASE)

def read_csv_uv(path: str,
            sep: str = "",
            index_col: int = 0,
            ignore_name: bool = False,
            baseline: bool = False,
            spectra_type: str|None = None,
            baseline_method: str = "legacy") -> DataFrame|None:
    """
    :param path: путь к файлу в строчном виде,
            (example: "C:/Users/mnbv2/Desktop/lab/KNP work directory/Флуоресценция/ADOM-SL2-1.csv").
    :param sep: разделитель в строчном виде (example: ",").
    :param index_col: номер столбца, который считается индексом таблицы.
    :param ignore_name: параметр, при включении которого игнорируются встроенные классы и подклассы
    :param baseline: параметр, при включении которого производится базовая рекалибровка
    :param spectra_type: ожидаемый тип спектра (``absorption``/``reflection``); при несовпадении вернётся ``None``
    :param baseline_method: способ коррекции: ``legacy`` (сдвиг на abs(min)),
            ``null_point`` (вычитание A(700)), ``als``, ``als+null_point``
    :return: DataFrame: Таблица, в котором индексами строк являются длины волн.
    """
    file_type = ut.check_file_type(path)

    if sep == "" and file_type == "csv_type" :
        sep = ut.check_sep(path)

    try:
        data = pd.read_csv(path, sep=sep, index_col=index_col)

    except FileNotFoundError:
        raise FileNotFoundError(f"Файл не найден: {path}")
    except pd.errors.EmptyDataError:
        raise pd.errors.EmptyDataError(f"Файл пуст: {path}")
    except Exception as e:
        raise Exception(f"Ошибка при чтении файла: {e}")

    data = standart_uv_formatting(data)
    data.sort_index(inplace=True)
    
    if spectra_type:
        if check_uv_spectra_type_by_path(path) != spectra_type:
            
            return None
    
    else:
        spectra_type = check_uv_spectra_type_by_path(path)
            
    data.attrs['spectra_type'] = spectra_type
    data.rename(columns={data.columns[0]: spectra_type}, inplace=True)

    name = ut.extract_name_from_path(path)
    data = ut.attributting_order(data, ignore_name=ignore_name, name=name)

    if 'recall' not in data.attrs:
    
        if baseline and (data.attrs['spectra_type'] == "absorption"):
            data = apply_baseline(data, baseline_method)
    
    data.attrs['path'] = path
    
    return data
    
def read_excel_uv(path: str,
        index_col: int = 0,
        ignore_name: bool = False,
        baseline: bool = True,
        spectra_type: str|None = None,
        debug:bool = False,
        baseline_method: str = "legacy") -> DataFrame | List[DataFrame]:
    """
    :param path: путь к файлу в строчном виде,
            (example: "C:/Users/mnbv2/Desktop/lab/KNP work directory/Флуоресценция/ADOM-SL2-1.xlsx").
    :param index_col: номер столбца, который считается индексом таблицы.
    :param ignore_name: параметр, при включении которого игнорируются встроенные классы и подклассы
    :param baseline: параметр, при включении которого производится базовая рекалибровка
    :param spectra_type: ожидаемый тип спектра (``absorption``/``reflection``)
    :param debug: печатать отладочную информацию
    :param baseline_method: способ коррекции: ``legacy`` (сдвиг на abs(min)),
            ``null_point`` (вычитание A(700)), ``als``, ``als+null_point``
    :return: DataFrame: Таблица, в котором индексами строк являются длины волн.
    """
    
    file_type = ut.check_file_type(path)
    
    if debug:
        print(file_type)

    try:
        raw_data = pd.read_excel(path, index_col=index_col, sheet_name=None)

    except FileNotFoundError:
        raise FileNotFoundError(f"Файл не найден: {path}")
    except pd.errors.EmptyDataError:
        raise pd.errors.EmptyDataError(f"Файл пуст: {path}")
    except Exception as e:
        raise Exception(f"Ошибка при чтении файла: {e}")

    if file_type == "excel_single":

        data = pd.read_excel(path, index_col= index_col)

        data = standart_uv_formatting(data, debug=debug)
        data.sort_index(inplace=True)
        
        if spectra_type:
            if check_uv_spectra_type_by_path(path) != spectra_type:
            
                raise KeyError(f"Ошибка приписывания класса для образца{data.attrs['name']}") 
        else:
            spectra_type = check_uv_spectra_type_by_path(path)
            
        data.attrs['spectra_type'] = spectra_type
        data.rename(columns={data.columns[0]: spectra_type}, inplace=True)

        name = ut.extract_name_from_path(path)

        data = ut.attributting_order(data, ignore_name=ignore_name, name=name)

        if baseline and (data.attrs['spectra_type'] == "absorption"):
            data = apply_baseline(data, baseline_method)
            
        data.attrs['path'] = path

        return data
    
    elif file_type == "excel_many":
 
        data_list = []

        xlsx = pd.ExcelFile(path)
        list_sheet_names = xlsx.sheet_names
        i = 0

        for name, data in raw_data.items():
            
            data = standart_uv_formatting(data, debug=debug)
            data.sort_index(inplace=True)
            
            if spectra_type:
                if check_uv_spectra_type_by_path(path) != spectra_type:
                
                    raise KeyError(f"Ошибка приписывания класса для образца{data.attrs['name']}")
            else:
                spectra_type = check_uv_spectra_type_by_path(path)

            sample_name = str(list_sheet_names[i])

            if debug:
                print(sample_name)

            data = ut.attributting_order(data, ignore_name=ignore_name, name=sample_name)
            
            data.attrs['spectra_type'] = spectra_type
            data.rename(columns={data.columns[0]: spectra_type}, inplace=True)
            
            if baseline and (data.attrs['spectra_type'] == "absorption"):
                data = apply_baseline(data, baseline_method)

            data.attrs['path'] = path
            
            data_list.append(data)

            i += 1
        
        data_list:List[DataFrame]

        return data_list
    
    else:
        raise KeyboardInterrupt("Нет доступного типа!")

def standart_uv_formatting(data: DataFrame, debug=False) -> DataFrame:
    """
    :param data: DataFrame, сырой уф спектр
    :return: Отформатированный уф спектр
    Функция заменяет строковые данные на числовые в уф спектре
    """
    data_copy = data.copy()
    
    # Удаляем пробелы в строковых столбцах
    for col in data_copy.select_dtypes(include=['object']).columns:
        data_copy[col] = data_copy[col].str.strip()
    
    # Для каждого строкового столбца заменяем запятые на точки и удаляем пробелы
    for col in data_copy.select_dtypes(include=['object']).columns:
        # Заменяем запятые на точки и удаляем все пробелы
        data_copy[col] = data_copy[col].str.replace(',', '.', regex=False)
        data_copy[col] = data_copy[col].str.replace(' ', '', regex=False)
        
        if debug:
            print(f'Замена запятых произведена в столбце {col}')
    
    # Работа с индексом, если он строковый
    if data_copy.index.dtype == 'object':
        data_copy.index = data_copy.index.str.replace(',', '.', regex=False)
        data_copy.index = data_copy.index.str.replace(' ', '', regex=False)
        if debug:
            print('Замена запятых в индексе произведена')
    
    if debug:
        print(data_copy.head())
        print("\nТипы данных после замены:")
        print(data_copy.dtypes)
    
    # Конвертация в float
    try:
        data_copy = data_copy.astype(float)
        data_copy.index = data_copy.index.astype(float)
    except ValueError as e:
        print(f"Ошибка конвертации: {e}")
        print("Проблемные значения:")
        for col in data_copy.columns:
            problematic = data_copy[col][~data_copy[col].str.match(r'^[0-9\.\-]+$', na=False)]
            if len(problematic) > 0:
                print(f"Столбец {col}: {problematic.unique()}")
        raise
    
    return data_copy

def check_uv_spectra_type_by_path(path: str) -> str:
    """Определяет тип УФ-спектра по имени файла.

    Отражение распознаётся только по отдельному токену ``R`` (например,
    ``SLB-R-1``, ``sample_R``) или слову ``reflection``. Раньше функция искала
    любую букву ``R`` в имени, из-за чего ``SRFA.csv`` ошибочно считался
    спектром отражения.

    :param path: путь к файлу
    :return: ``"reflection"`` или ``"absorption"``
    """
    name = ut.extract_name_from_path(path)

    if _REFLECTION_NAME_RE.search(name):
        return "reflection"

    return "absorption"


def add_toc_to_spectra(spectra: List[pd.DataFrame], 
                            toc_table: pd.DataFrame, 
                            name_col: str = 'Sample', 
                            toc_col: str = 'C_org',
                            verbose: bool = True) -> List[pd.DataFrame]:
    """
    Добавляет параметр 'TOC' в attrs каждого спектра и удаляет спектры без TOC
    
    Args:
        spectra: Список DataFrame спектров
        toc_table: DataFrame с таблицей соответствия имен и значений TOC
        name_col: Название столбца с именами в toc_table (по умолчанию 'Sample')
        toc_col: Название столбца со значениями TOC в toc_table (по умолчанию 'C_org')
        verbose: Выводить ли информацию об удаленных спектрах
        
    Returns:
        List[pd.DataFrame]: Список спектров с добавленным параметром 'TOC' в attrs
                            (спектры без TOC удалены)
    """
    
            # Создаем словарь для быстрого поиска TOC по имени
    toc_dict = dict(zip(toc_table[name_col], toc_table[toc_col]))
    
    updated_spectra = []
    removed_count = 0
    
    for spectrum in spectra:
        # Создаем копию DataFrame
        spectrum_copy = spectrum.copy()
        
        # Проверяем наличие атрибута 'name'
        if hasattr(spectrum, 'attrs') and 'name' in spectrum.attrs:
            spectrum_name = spectrum.attrs['name']
            
            # Ищем соответствие в таблице TOC
            if spectrum_name in toc_dict:
                # Создаем копию attrs и добавляем TOC
                new_attrs = spectrum.attrs.copy()
                new_attrs['TOC'] = toc_dict[spectrum_name]
                spectrum_copy.attrs = new_attrs
                updated_spectra.append(spectrum_copy)
            else:
                removed_count += 1
                if verbose:
                    print(f"Удален спектр: '{spectrum_name}' - TOC не найден")
        else:
            removed_count += 1
            if verbose:
                print(f"Удален спектр: отсутствует атрибут 'name'")
    
    if verbose:
        print(f"Обработка завершена. Удалено спектров: {removed_count}, осталось: {len(updated_spectra)}")
    
    return updated_spectra

