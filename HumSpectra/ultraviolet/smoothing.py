"""Сглаживание УФ-спектров (legacy)."""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

def smooth_uv_spectrum(df, window_size=5, threshold_factor=2.0, min_peak_height=0.0001):
    """
    Находит и сглаживает участки с резкими перепадами интенсивности в УФ спектре
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame с колонками 'nm' (длина волны) и 'absorption' (интенсивность)
    window_size : int
        Размер окна для скользящего среднего (по умолчанию 5)
    threshold_factor : float
        Коэффициент для определения порога перепадов (по умолчанию 2.0)
    min_peak_height : float
        Минимальная высота пика для обнаружения (по умолчанию 0.01)
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame с исходными данными и дополнительной колонкой 'absorption_smooth'
        содержащей сглаженный спектр
    """
    
    # Создаем копию DataFrame чтобы не изменять исходные данные
    result_df = df.copy()
    intensity = df[df.columns[0]].values
    
    # 1. Вычисляем первую производную (градиент) для обнаружения резких изменений
    gradient = np.gradient(intensity)
    
    # 2. Находим точки с резкими изменениями интенсивности
    threshold = threshold_factor * np.std(gradient)
    
    # Находим индексы где производная превышает порог (резкие изменения)
    sharp_changes = np.where(np.abs(gradient) > threshold)[0]
    
    # 3. Обнаруживаем пики в исходном сигнале для идентификации проблемных зон
    peaks, _ = signal.find_peaks(intensity, height=min_peak_height, distance=10)
    valleys, _ = signal.find_peaks(-intensity, height=-max(intensity), distance=10)
    
    # Объединяем все проблемные точки
    problematic_indices = np.unique(np.concatenate([sharp_changes, peaks, valleys]))
    
    # 4. Создаем маску для участков с перепадами
    mask = np.zeros(len(intensity), dtype=bool)
    if len(problematic_indices) > 0:
        # Расширяем область вокруг проблемных точек
        for idx in problematic_indices:
            start = max(0, idx - window_size)
            end = min(len(intensity), idx + window_size + 1)
            mask[start:end] = True
    
    # 5. Применяем сглаживание только к проблемным участкам
    smoothed = intensity.copy()
    
    if np.any(mask):
        # Для проблемных участков применяем сглаживание
        smoothed_mask = uniform_filter1d(intensity, size=window_size)
        smoothed[mask] = smoothed_mask[mask]
        
        # Дополнительное сглаживание для очень резких перепадов
        extreme_changes = np.where(np.abs(gradient) > 2 * threshold)[0]
        if len(extreme_changes) > 0:
            for idx in extreme_changes:
                start = max(0, idx - window_size * 2)
                end = min(len(intensity), idx + window_size * 2 + 1)
                # Используем более сильное сглаживание для экстремальных перепадов
                extreme_smooth = uniform_filter1d(intensity[start:end], size=window_size * 2)
                smoothed[start:end] = extreme_smooth
    
    # 6. Добавляем сглаженные данные в DataFrame
    result_df[result_df.columns[0]] = smoothed
    
    return result_df