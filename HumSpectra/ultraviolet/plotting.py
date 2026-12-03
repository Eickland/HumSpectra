"""Построение УФ-спектров."""

from __future__ import annotations

from typing import Optional, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from pandas import DataFrame

def plot_uv(data: DataFrame,
            xlabel: bool = True,
            ylabel: bool = True,
            title: bool = True,
            ylim: Optional[float] = None,
            norm_by_TOC: bool = False,
            ax: Union[Axes, None] = None,
            name: Optional[str] = None) -> Axes:
    """
    Функция для построения УФ спектров.
    
    :param data: DataFrame, уф спектр
    :param xlabel: показывать подпись оси X
    :param ylabel: показывать подпись оси Y
    :param title: показывать заголовок
    :param norm_by_TOC: нормализовать по TOC
    :param ax: ось для построения (если None, создается новая)
    :param name: название спектра
    :return: ax: Axes, ось графика matplotlib.pyplot
    """
    
    data_copy = data.copy()

    # Определяем имя спектра
    if name is None:
        
        if "name" in data_copy.attrs:
            name = data_copy.attrs["name"]
            
        else:
            name = "uv_spectra"

    # Нормализация по TOC
    if norm_by_TOC:
        
        if "TOC" not in data_copy.attrs:
            raise KeyError("В метаданных спектра должно быть значения содержания органического углерода")
        
        data_copy = data_copy / data_copy.attrs['TOC']

    # Создаем ось если не передана
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Проверяем, что в данных есть столбцы
    if len(data_copy.columns) == 0:
        raise ValueError("DataFrame не содержит столбцов с данными")
    
    # Строим график - используем первый столбец данных
    column_name = data_copy.columns[0]
    ax.plot(data_copy.index, data_copy[column_name], label=name)

    # Добавляем подписи
    if title:
        ax.set_title(str(name))
        
    if ylim:
        ax.set_ylim((0,ylim))
        
    if xlabel:
        ax.set_xlabel("λ поглощения, нм")
        
    if ylabel:
        
        if norm_by_TOC:
            ax.set_ylabel("SUVA, $см^{-1}*мг^{-1}*л$")
            
        else:
            
            ax.set_ylabel("Оптическая плотность")

    return ax

