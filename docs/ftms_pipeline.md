# Конвейер обработки FT-ICR MS: от файла прибора до статистики

Подпакет `HumSpectra.mass_spectra.pipeline`, скрипт `scripts/ftms_pipeline.py`, тесты `tests/test_ftms_pipeline.py`.
Применён к серии Солзан/Байкал (ноябрь 2026, 63 пробы); параметры по умолчанию — те же.

## Запуск

```bash
python scripts/ftms_pipeline.py <папка со спектрами> <папка результатов> \
    --blank <бланк растворителя> --group Baikal=SLB --group "Solzan=SL\d" \
    --exclude ADOM-SLB-BO-3_000001 ADOM-SLB-B3-2_000001 --jobs 2
```

Из Python:

```python
from HumSpectra.mass_spectra.pipeline import PipelineParams, run_batch, process_spectrum
res = run_batch("monitoring", "final_spectra", PipelineParams(sn=6),
                blank="monitoring/2026_01_28/MeOH_000001", groups={"Baikal": "SLB", "Solzan": r"SL\d"})
peaks, formulas, qc = process_spectrum("sample.mzML")          # один спектр
```

Во входной папке ищутся файлы прибора (`.d`, `.raw`) и `.mzML` во всех подпапках; папки `SN_*` (результаты
`apply_snr.py`) пропускаются. Файлы прибора конвертируются `msconvert` (`--msconvert` — путь к программе или обёртке
Docker/Wine) в профильный mzML с фильтром `zeroSamples removeExtra`, без `peakPicking`.

Если `--msconvert` не задан, программа ищется автоматически: `HUMSPECTRA_MSCONVERT` → сохранённая настройка
(`%APPDATA%\HumSpectra\settings.json`) → `PATH` → стандартные каталоги ProteoWizard. Проверить и сохранить путь:

```bash
humspectra-ms doctor
humspectra-ms doctor --set-msconvert "<путь>\msconvert.exe"
```

## Шаги

| Шаг | Модуль | Что делается |
| --- | --- | --- |
| 1. Конвертация | `convert` | `.d` → профильный mzML (msconvert); центроидные mzML отклоняются |
| 2. Шум | `noise` | медиана точек после 3σ-клиппинга в окнах 50 Да, интерполяция по m/z (шум растёт ~2× от m/z 200 к 1000) |
| 3. Пики | `peaks` | локальные максимумы с вершиной ≥ 6 × локальный шум; центроид — парабола по log-интенсивностям трёх точек; верхнего среза нет |
| 4. Калибровка | `peak_calibration` | Хаф по сильным пикам и формулам CHO (сдвиг ≤ 5 ppm, наклон ≤ 2 ppm/100 Да); калибранты с подтверждённым ¹³C; модель `calibration._fit_error_model` (LOWESS + периодика по 1/m, выбор по перекрёстной проверке); без экстраполяции |
| 5. Формулы | `library`, `assignment` | `brutto_gen` с правилами, C 4–50, H 4–100, O 0–25, N 0–1, S 0–1; ближайшая формула; окно 3σ точности спектра, 0,5–1,0 ppm; одна формула — один пик |
| 6. Изотопы | `assignment.label_isotopes` | пики ¹³C (+1,00336 Да) и ³⁴S (+1,99580 Да) с правдоподобной интенсивностью — изотопологи без своих формул; `S34_check` для формул с S |
| 7. Загрязнения | `contaminants`, `run` | формулы бланка растворителя; список ESI(−): жирные кислоты C12–C18, LAS, алкил(этокси)сульфаты, алкилсульфонаты, докузат, ПЭГ, ППГ; полиэфирные ряды C2H4O/C3H6O (DBE ≤ 2, H/C ≥ 1,7) |
| 8. Фильтры | `run` | итог: 0,3 ≤ H/C ≤ 2,0, O/C < 1, O ≥ 1 |
| 9. Дескрипторы | `descriptors` | классы CHO/CHON/CHOS/CHONS, CRAM, классы Ласаковича, квадраты D01–D20 (`get_squares_vk`, `standard`), средние без весов и взвешенные: H/C, O/C, DBE, DBE−O, AI, AI_mod, NOSC, масса |
| 10. Статистика | `statistics` | две группы: медианы, IQR, Манн–Уитни, δ Клиффа, q Бенджамини–Хохберга; отдельно без проб `quality = poor` |

Бланк калибруется по пробе того же дня (поправка пробы + сдвиг по общим пикам): своих калибрантов CHO в нём мало,
и самостоятельная калибровка находит ложную прямую.

## Результаты

| Файл | Содержимое |
| --- | --- |
| `formulas/<проба>.csv` | итоговые формулы: формула, элементы, theo_mz, mz_cal, err_ppm, n_candidates, intensity, rel_intensity, SN, S34_check, дескрипторы формулы |
| `peaks/<проба>.csv` | все пики: сырой и откалиброванный центроид, поправка, шум, S/N, формула, изотоп, пометки (duplicate_formula, contaminant, polyether_series, in_blank, passes_filters, final) |
| `qc/<проба>.json` | калибровка (n, диапазон, RMS, период), σ сильных пиков, окно, счётчики удалённого, quality, дескрипторы, параметры |
| `summary_descriptors.csv`, `summary_qc.csv`, `all_formulas.csv` | сводки по пробам |
| `blank_formulas.csv` | формулы бланка |
| `statistics.csv`, `statistics_without_poor.csv` | сравнение групп |

`quality`: `good` — окно ±0,5 ppm; `reduced mass accuracy` — окно шире (σ сильных пиков > 0,17 ppm);
`poor` — σ > 0,5 ppm или калибровка не удалась (такие пробы лучше исключить или переснять).

## Загрузка на сервер MassSpectrumWeb

```bash
python scripts/upload_results.py <папка результатов> --project "<проект>"
```

Передаются `formulas/*.csv` и `qc/*.json`; адрес и ключ — из `secret_uploader.json`. Сервер пересчитывает дескрипторы
и статистику этим же подпакетом (`descriptors.py`, `statistics.py`), строит графики и ведёт реестр проб и лабораторный журнал.

## Почему так

- **Порог по S/N, а не по перцентилю.** Перцентиль задаёт долю точек над порогом, а не уровень над шумом: один и тот же
  99,5-й перцентиль в разных пробах соответствовал S/N от 5 до 14. `scripts/percentile_vs_snr.py` пересчитывает
  перцентиль в S/N, `scripts/apply_snr.py` применяет единый S/N к mzML.
- **Локальный шум.** Шум растёт с m/z; глобальный порог на высоких массах оставляет шум (S/N около 2,7 при m/z 800), и шумовые
  пики получают формулы CHONS — при m/z 700–900 окна ±0,5 ppm покрывают 18–46 % шкалы масс.
- **Без верхнего среза.** 99,99-й перцентиль срезал вершины 150–330 самых сильных пиков; формулы приписывались центральным
  точкам, и сильнейшие компоненты пропадали.
- **Пики, а не точки профиля.** При приписывании точек ошибка точки отражает её положение на пике, а не точность прибора.
- **Калибранты с ¹³C и без экстраполяции.** `assign_error` при исходном сдвиге > 3 ppm находил ложный гребень (в серии
  2026_03_19 — ошибка около 1,3 ppm), а кубический сплайн за краями калибрантов давал поправки до 30 ppm.
- **Окно по точности спектра.** В спектрах с CHOS неразрешённые дублеты (C3 против SH4, 3,4 мДа) сдвигают центроиды;
  фиксированное окно ±0,5 ppm теряет в таких спектрах до половины настоящих формул.

## Описание для статьи (шаблон)

Raw spectra were converted to profile mzML with msconvert (ProteoWizard 3.0.21229). Noise was estimated as the median
intensity of profile data points after iterative 3σ clipping in 50-Da windows and interpolated along m/z. Peaks were local
maxima with apex intensity ≥ 6 × local noise; centroids were obtained by parabolic interpolation of log intensities of the
three apex points. Each spectrum was internally recalibrated with CHO formulae assigned to peaks with S/N ≥ 10 and confirmed
by a ¹³C isotopologue of plausible intensity; the m/z-dependent error was modelled by robust LOWESS with, where it reduced
the cross-validated error, a periodic term in 1/m, and was not extrapolated beyond the calibrant range. Each peak
was assigned the nearest formula (C4–50H4–100O0–25N0–1S0–1, [M−H]⁻; 0.25 < H/C < 2.2, O/C < 1, DBE − O ≤ 10, nitrogen rule)
within ±3σ of the spectrum's mass error (0.5–1.0 ppm; ±0.5 ppm for [n] of [N] spectra); ¹³C and ³⁴S isotopologue peaks
were excluded. Formulae detected in a methanol–water (1:1) solvent blank, common ESI(−) contaminants (C12–C18 fatty acids,
alkylbenzenesulfonates, alkyl (ethoxy)sulfates, docusate, PEG/PPG) and polyether-like homologous series were removed, and
formulae with 0.3 ≤ H/C ≤ 2.0, O/C < 1 and O ≥ 1 were retained. The RMS mass error of retained formulae was [x] ppm (median).
