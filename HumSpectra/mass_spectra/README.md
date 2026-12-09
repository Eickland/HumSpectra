# HumSpectra: обработка FT-ICR MS

Модуль `HumSpectra.mass_spectra.pipeline` — платформа обработки масс-спектров
FT-ICR MS: от файла прибора до формул, дескрипторов, проекта и материалов для статьи.

Основные принципы:

- каждый шаг обработки — отдельная **стадия** с явно выбранным **алгоритмом**;
- параметры алгоритма описаны pydantic-моделью и проверяются до запуска;
- каждый шаг пишется в журнал: алгоритм, версия, параметры, входные/выходные отпечатки,
  метрики, артефакты;
- обработку можно повторить и сравнить;
- рецепт (recipe) фиксирует порядок стадий и алгоритмы; глобального «дефолта» нет.

---

## 1. Установка

```bash
git clone https://github.com/Eickland/HumSpectra.git
cd HumSpectra
python -m pip install -e .
```

Зависимости: `numpy`, `pandas`, `scipy`, `pydantic>=2`, `matplotlib`, `pyopenms`
(для чтения mzML), `pyBaf2Sql` (опционально, для TIC/NS из Bruker BAF).

Проверка:

```bash
python -m pytest tests -q
humspectra-ms describe --stage calibrate
```

### msconvert (ProteoWizard)

Для `.d`/`.raw` нужен `msconvert`. Путь не обязательно прописывать в PATH: программа
ищется автоматически в порядке

1. явный аргумент (`--msconvert`, поле в web или параметр `run_batch`);
2. переменная окружения `HUMSPECTRA_MSCONVERT`;
3. сохранённая настройка в профиле пользователя
   (`%APPDATA%\HumSpectra\settings.json`; Linux — `~/.config/humspectra/settings.json`);
4. `PATH`;
5. стандартные каталоги ProteoWizard (`Program Files`, `%LOCALAPPDATA%\Apps\ProteoWizard*`).

Проверить и сохранить путь:

```bash
humspectra-ms doctor
humspectra-ms doctor --set-msconvert "C:\Program Files\ProteoWizard\ProteoWizard 3.0.21229\msconvert.exe"
```

`--set-msconvert ""` сбрасывает настройку. Для разового запуска путь передаётся
`humspectra-ms run ... --msconvert <путь>` или полем «msconvert только для этого запуска»
в web; общая настройка задаётся в панели «msconvert (ProteoWizard)» и хранится
в профиле пользователя.

Новое устройство можно подготовить одним скриптом (Windows):

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Скрипт ставит пакет (`pip install -e .`), проверяет msconvert и при необходимости
принимает путь (`-Msconvert`), каталог (`-PwizDir`) или zip-архив (`-PwizZip`).
ProteoWizard: <https://www.proteowizard.org/download.html>.

---

## 2. Быстрый старт

### Один спектр

```python
from HumSpectra.mass_spectra.pipeline import PipelineParams, process_spectrum

T, F, qc = process_spectrum("sample.mzML", PipelineParams(), name="sample")
```

`T` — таблица пиков, `F` — итоговые формулы, `qc` — калибровка, качество,
счётчики удалённого, дескрипторы.

### Уже извлечённые пики (CSV/TXT/TSV/XLSX/XLS)

```python
from HumSpectra.mass_spectra.pipeline import PipelineParams, process_spectrum, run_table_batch

T, F, qc = process_spectrum("peaks.xlsx", PipelineParams(), name="sample",
                            recipe="peaks_table_2026")      # без convert/read/peaks
res = run_table_batch("data/", "out/", blank="data/blank.csv",
                      groups={"A": "SLB", "B": r"SL\d"})
```

Или из командной строки:

```bash
humspectra-ms run-table data/ out/ --blank data/blank.csv
humspectra-ms run-table data/ out/ --recipe peaks_table_nomcal_2026
```

`load/peak_table` читает таблицу в `ctx.spectrum`/`ctx.peaks`; шум для `SN`
берётся из колонок `noise`/`SN` либо как квантиль интенсивностей.

### Таблица пиков по алгоритму NOMspectra

```python
from HumSpectra.mass_spectra.pipeline.core.config import resolve_config
from HumSpectra.mass_spectra.pipeline.recipes import NOMSPECTRA_2026
from HumSpectra.mass_spectra.pipeline.nomspectra.run import run_nom_spectrum
from HumSpectra.mass_spectra.pipeline.run import _default_registry

reg = _default_registry()
T, F, qc = run_nom_spectrum("sample.txt", resolve_config(NOMSPECTRA_2026, reg), reg,
                            name="sample", export_dir="out/")
```

Или из командной строки:

```bash
humspectra-ms nom-run sample.txt out/ --recipe nomspectra_2026
humspectra-ms nom-batch data/ out/ --similarity cosine
```

Порт NOMspectra (37 стадий, 3 рецепта, 51 проверка паритета) описан в
`docs/nomspectra_port_2026-12-07.md`.

### Серия

```bash
humspectra-ms run data/ out/ --blank data/MeOH.mzML --jobs 2
```

Группы для статистики задаются в Python (`run_batch(..., groups=...)`) или на
dataset-уровне (`humspectra-ms dataset --group ...`), потому что `run` CLI пока
не принимает `--group`.

Или из Python:

```python
from HumSpectra.mass_spectra.pipeline import run_batch

res = run_batch("data/", "out/", blank="data/MeOH.mzML",
                groups={"Baikal": r"SLB", "Solzan": r"SL\d"})
```

### Проект и статья

```bash
humspectra-ms dataset --results out/ --out out/dataset \
    --group "A=SLB" --group "B=SL\\d" \
    --db out/provenance.sqlite --project P1

humspectra-ms paper --dataset out/dataset --out out/paper \
    --title "Baikal DOM" --project P1 \
    --db out/provenance.sqlite --run <dataset_run_id>
```

### Локальный веб-интерфейс

```bash
humspectra-ms web --root "C:\Users\Kirill\Desktop\Lab" --port 8765
```

Открыть `http://127.0.0.1:8765`.

UI позволяет:

- выбрать папку кнопкой «Выбрать папку…» (встроенный обозреватель каталогов) или ввести путь вручную;
- просканировать папку и выбрать спектры/бланк: mzML/`.d`, а также таблицы
  пиков `CSV/TXT/TSV/XLSX/XLS` (в списке у них тип `table`);
- выбрать рецепт из трёх семейств:
  - `classic_2026`, `recommended_2026` — mzML/`.d`;
  - `peaks_table_2026` — готовые пики: стадии `convert/read/noise/peaks`
    пропущены, начинается с `load/peak_table`;
  - `peaks_table_nom_2026` — то же + единый NOM-набор дескрипторов
    (`descriptors/nomspectra_metrics`);
  - `classic_nomcal_2026`, `peaks_table_nomcal_2026` — NOM-калибровка до `assign`;
  - `classic_tmds_2026`, `classic_tmds_auto_2026`, `peaks_table_tmds_2026`,
    `peaks_table_tmds_auto_2026` — нативный TMDS;
  - `nomspectra_2026`, `nomspectra_tmds_2026`, `nomspectra_recal_2026` —
    отдельный NOMspectra-пайплайн;
- задать параметры пресета (SN, калибровка, окно assign): без своего pipeline они
  подставляются в рецепт, а для конструктора служат начальными значениями;
- отметить группы A и B регулярными выражениями по имени пробы: под полями
  показывается, сколько проб попало в каждую группу и будет ли построена
  `statistics.csv` (для nom-рецептов группы недоступны);
- собрать свой pipeline кнопкой «Конструктор pipeline…»: для каждого семейства
  показываются только совместимые алгоритмы (nom-шаги — в NOM-рецептах,
  classic/table — в соответствующих), у каждого параметра есть подсказка `?` с
  описанием; применённый pipeline сохраняется в `job.json`, поля пресета
  отключаются, а бланк калибруется по SN/сдвигу из шагов конструктора;
- увидеть, найден ли msconvert, и сохранить путь (панель «msconvert (ProteoWizard)»);
- запустить обработку и смотреть прогресс;
- вернуться к прошлым запускам: они восстанавливаются из `web_runs/*/out/job.json` после перезапуска сервера;
- посмотреть QC/статистику и скачать ZIP.

Сервис локальный: по умолчанию доступны только корни из `--root` (и
`HUMSPECTRA_WEB_ROOTS`); результаты пишутся в `web_runs/`. Для табличного входа
бланк в web не поддерживается (в Python API — `run_table_batch(..., blank=...)`),
для NOM — тоже (нет `blank`-стадии).

---

## 3. Стадии и алгоритмы

Порядок в `classic_2026`:

```
convert → read → noise → peaks → library → calibrate
        → assign → isotopes → cleanup ×4 → descriptors
```

| Стадия | Алгоритмы | Назначение |
|---|---|---|
| `convert` | `msconvert_profile` | `.d/.raw` → профильный mzML |
| `read` | `mzml_profile` | MS1-профиль из mzML |
| `baseline` | `rolling`, `asls`, `snip`, `polyfit`, `lower_envelope` | удаление базовой линии; `rolling` — нижний конверт, `asls` — asymmetric least squares, `snip` — peak-clipping, `polyfit` — полином по нижнему конверту |
| `load` | `peak_table` | таблица готовых пиков (CSV/TXT/TSV/XLSX/XLS) → `spectrum`+`peaks`; заменяет `convert/read/noise/peaks` |
| `noise` | `local_robust` | локальный шум, S/N |
| `peaks` | `local_max_parabola`, `wavelet` | пики + параболический центроид; `wavelet` — Ricker CWT (плечи/перекрытия) |
| `library` | `brutto_rules` | библиотека CHONS |
| `calibrate` | `hough_lowess`, `mass_diff`, `composite`, `auto`, `reference_offset`, `nomspectra_error` | шкала масс; `nomspectra_error` — калибровка NOMspectra до assign (см. §3.3) |
| `assign` | `nearest`, `chofit`, `tmds`, `tmds_auto` | формула на пик; `chofit` — fused CHOFIT-подобный mass-balance; `tmds` — нативное TMDS-обогащение, `tmds_auto` — nearest+TMDS одной стадией |
| `isotopes` | `delta_mass` | ¹³C/³⁴S, дубликаты |
| `cleanup` | `contaminants`, `polyether`, `blank`, `filters` | чистка |
| `descriptors` | `formula_metrics`, `nomspectra_metrics` | DBE, AI, NOSC, CRAM, классы; `nomspectra_metrics` добавляет NOM-дескрипторы (`AI_nom`, `CRAM_nom`, `DBE_AI`, `CAI`, `Ke`, `KMD`, `class_nom`, `brutto`) |

Рецепты:

- `classic_2026` — эталон mzML/`.d`, `calibrate.hough_lowess`;
- `recommended_2026` — mzML/`.d`, `calibrate.composite` (`load_ppm=0`, `sigma(m)`);
- `wavelet_2026` — mzML/`.d`, `baseline/rolling` + `peaks/wavelet` (экспериментальный);
- `chofit_2026` — classic с fused `assign/chofit` (экспериментальный);
- `classic_nomcal_2026` — mzML/`.d`, `calibrate/nomspectra_error` (NOM-калибровка
  до assign, см. §3.3);
- `classic_tmds_2026`, `classic_tmds_auto_2026` — mzML/`.d` + нативный TMDS
  (см. §3.4);
- `peaks_table_2026` — таблица пиков: `load/peak_table → library → calibrate →
  assign → isotopes → cleanup ×4 → descriptors` (нет `convert/read/noise/peaks`);
- `peaks_table_nom_2026` — то же, но `descriptors/nomspectra_metrics`
  (базовые дескрипторы + NOM-набор, см. §3.2);
- `peaks_table_nomcal_2026` — то же, но `calibrate/nomspectra_error` (NOM-калибровка
  до assign, см. §3.3);
- `peaks_table_tmds_2026`, `peaks_table_tmds_auto_2026` — таблица пиков +
  нативный TMDS (см. §3.4);
- `nomspectra_2026` — перенос NOMspectra для таблицы пиков (см. §3.1);
- `nomspectra_tmds_2026` — то же + TMDS (дозапись формул по разностям масс);
- `nomspectra_recal_2026` — то же + докорректировка шкалы масс (`ErrorTable`).

`mass_diff`, `composite`, `auto`, `reference_offset`, `nomspectra_error` —
альтернативы калибровки; `nomspectra_error` работает **до** `assign`. В
`descriptors` можно выбрать `nomspectra_metrics` вместо `formula_metrics` (или
добавить его вторым шагом) — это работает и в classic, и в табличных рецептах.

### 3.1. Перенос NOMspectra

Пакет `pipeline/nomspectra/` — построчный перенос NOMspectra 1.0.1 (GPLv3) с
маркерами `[NOM-SRC]`/`[NOM-STAGE]`, модуль-в-модуль: `brutto`, `metadata`,
`spectrum`, `recal`, `diff`, `spectra`, `draw`. Стадии:

| Стадия | Алгоритмы | Назначение |
|---|---|---|
| `load` | `nom_table` | таблица пиков CSV/TXT (`Spectrum.read_csv`) |
| `noise` | `nom_noise_filter` | отсечение шума (intensity/quantile/auto×force) |
| `assign` | `nom_assign` | ближайшая формула, заряд, ppm/Да |
| `cleanup` | `nom_drop_unassigned` | только приписанные пики |
| `merge` | `nom_merge_duplicates` | слияние по `calc_mass` |
| `isotopes` | `nom_filter_by_c13` | флаг пика +1.003355 Да |
| `normalize` | `nom_normalize` | sum/max/median/mean |
| `elements` | `nom_merge_isotopes` | `C_13` → `C` |
| `calc` | `nom_calc_mass`, `nom_calc_error` | точная масса и ppm-ошибка |
| `calibrate` | `nom_error_table`, `nom_recalibrate` | карта ошибок assign/MDM/etalon |
| `descriptors` | `nom_calc_all` + 12 | DBE, AI_nom, CRAM_nom, NOSC, классы, Ke/KMD |
| `metrics` | `nom_mol_metrics`, `nom_mol_density`, `nom_vk_squares`, `nom_dbe_vs_o` | средние, классы, квадраты |
| `tmds` | `nom_tmds_calc`, `nom_tmds_assign`, `nom_tmds_brutto`, `nom_assign_by_tmds` | TMDS |
| `compare` | `nom_set_op`, `nom_similarity` | `or/and/sub/xor/intens_sub`, cosine/tanimoto/jaccard |
| `plot` | `nom_figures` | PNG-артефакты |
| `export` | `nom_table` | CSV/JSON-таблицы |

Состояние — в `ctx.nom` (`NomSpectrum`), вспомогательные таблицы — в
`ctx.meta["nom_*"]`. Сквозной запуск — `run_nom_spectrum`/`run_nom_batch`
(`pipeline/nomspectra/run.py`), пакетные сводки — `similarity.csv`,
`mol_density.csv`, `vk_squares.csv`.

Паритет с оригиналом проверяется скриптом
`scripts/verify_nomspectra_port.py` (51 проверка, 0 расхождений) и тестами
`tests/test_nomspectra_port.py`, `tests/test_nomspectra_parity.py`. Полная карта,
ссылки на строки оригинала и список отличий — `docs/nomspectra_port_2026-12-07.md`.

### 3.2. Единый NOM-набор дескрипторов в общем конструкторе

Алгоритм `descriptors/nomspectra_metrics` (`NomspectraDescriptorParams`) считает
**базовые** дескрипторы HumSpectra и **дополнительно** NOMspectra-колонки, не
поднимая отдельный NOM-пайплайн и не заполняя `ctx.nom`:

- `AI_nom`, `DBE_AI`, `CAI` — aromaticity index NOMspectra (без клипа, может быть
  отрицательным);
- `CRAM_nom` — CRAM по Hertkorn (в дополнение к `CRAM` из `formula_metrics`);
- `Ke`, `KMD` — Kendrick mass/mass defect;
- `class_nom` — молекулярные классы NOMspectra (`mol_class`; параметр
  `mol_class`: `kellerman`/`perminova`/`laszakovits`);
- `brutto` — строка формулы в стиле NOMspectra.

Совпадающие по определению `DBE`, `DBE-O`, `DBE-OC`, `H/C`, `O/C`, `NOSC` не
дублируются. Флаги `add_ai`/`add_cram`/`add_kendrick`/`add_class`/`add_brutto`
отключают группы колонок. Значения сверены с `NomSpectrum.calc_all_metrics`
(тест `test_nom_descriptors.py`), а сводка попадает в `qc["nom_descriptors"]`
(средние `mean_AI_nom`/`mean_CRAM_nom`/… и распределение классов).
Алгоритм работает и как единственная стадия `descriptors`, и как дополнение
после `formula_metrics`; в web-конструкторе он — альтернатива в списке
дескрипторов для classic и табличных рецептов.

```python
T, F, qc = process_spectrum("peaks.csv", PipelineParams(), name="sample",
                            recipe="peaks_table_nom_2026")
```

### 3.3. Калибровка NOMspectra до `assign`

Алгоритм `calibrate/nomspectra_error` (`NomCalibrationParams`) ставится на место
`hough_lowess`/`mass_diff` — **до** приписывания — и работает по сырым пикам:

1. строит временный `NomSpectrum` из `ctx.peaks` (`mass = mz`, `intensity`);
2. считает карту ошибок NOMspectra: `ErrorTable.assign_error` (метод `assign`,
   со своей библиотекой брутто-формул), `massdiff_error` (`mdm`) или
   `etalon_error` (`etalon`, путь к эталонной таблице);
3. переводит карту в обычную `CalibrationModel`:
   `predict(mz) = -ppm_nom(mz)` (NOM хранит поправку к массе, а HumSpectra делит
   `mz_cal = mz/(1+ppm·1e-6)`);
4. пишет `peaks["calib_ppm"]`, `peaks["mz_cal"]`, `ctx.calibration` с отчётом
   `kind="nomspectra_error"`, `method`, `bins`, `rms`, `ppm_median`, `corr_median`.

Параметры: `method` (`assign`/`mdm`/`etalon`), `ppm` (допуск для карты),
`brutto_dict`, `mode` (None — из `library`-стадии), `quart`, `etalon`,
`calib_sn` (0 — все пики), `min_points`, `min_bins`, `fallback`
(`median` — постоянная поправка по медиане ошибки при `assign`, `none`, `error`),
`extrapolate` (`clip`/`linear`).

```python
T, F, qc = process_spectrum("peaks.csv", PipelineParams(), name="sample",
                            recipe="peaks_table_nomcal_2026")
# qc["calibration"]: kind=nomspectra_error, method=assign, n, bins, rms, ...
```

Доступно:
- в web-конструкторе — как альтернатива стадии `calibrate` для classic и
  табличных рецептов (в списке `nomspectra_error`);
- рецепты `classic_nomcal_2026` (mzML/`.d`) и `peaks_table_nomcal_2026`
  (таблица пиков);
- в Python — `run_table_batch(..., recipe="peaks_table_nomcal_2026")` или свой
  `steps`/`config`.

Ограничения: NOM `ErrorTable` строит KDE по ошибкам приписывания и вырождается
при нулевой дисперсии (постоянный сдвиг) — тогда срабатывает `fallback`;
`assign_error` использует **свою** библиотеку NOMspectra (`C 4–29, H 4–59,
O 0–19`), а не CHONS-библиотеку HumSpectra; `etalon` в web проверяется на
разрешённые корни; это калибровка **до** assign, без переприписывания (полный
NOM-сценарий `assign → recalibrate → assign` остаётся в `nomspectra_recal_2026`).
Бланк: `peaks_table_nomcal_2026` поддерживает `run_table_batch(..., blank=...)`,
а `classic_nomcal_2026` в web — нет (NOM-калибровка не использует
`reference_offset`).

---

### 3.4. Нативный TMDS (`assign/tmds`, `assign/tmds_auto`)

[`tmds.py`](pipeline/tmds.py) — переписанное TMDS-приписывание
HumSpectra, без импорта `nomspectra`. Принципы NOMspectra сохранены (гистограмма
разностей, `Tmds.assign`, `assign_by_tmds`), но расчёт идёт в **нейтральной массе**:

```text
M = (mz + shift) * z
theo_mz = M_formula / z - shift
```

- разности TMDS и ¹³C-фильтр не зависят от заряда; C13-фильтр — только по массе
  (`mz + 1.003355/z`), без проверки интенсивности;
- неприписанный пик проверяется для `z = 1…charge_max`; выбирается лучший ppm,
  при равенстве — меньший `z`;
- `max_anchors` ограничивает число якорей (сильнейшие по интенсивности) —
  защита от O(n²) на больших спектрах;
- результат пишется в контракт v2: `charge`, `formula`, `theo_mz`, `err_ppm`,
  `n_candidates`; `formulas` уникальны по паре `(formula, charge)`;
- `assign/tmds` — обогащение уже приписанной таблицы (`requires table`);
- `assign/tmds_auto` — `nearest` + TMDS в одной стадии для конструктора
  (`requires peaks/library/cho`).

Рецепты: `classic_tmds_2026`, `peaks_table_tmds_2026` (nearest→tmds) и
`classic_tmds_auto_2026`, `peaks_table_tmds_auto_2026` (одной стадией).
Параметры — `TmdsParams` (`p`, `wide`, `max_delta`, `c13_filter`, `c13_ppm`,
`tmds_error`, `tmds_brutto_dict`, `tmds_max_num`, `rel_error`, `charge_max`,
`max_anchors`, `formula_check`, `fallback`).

```python
T, F, qc = process_spectrum("peaks.csv", PipelineParams(), name="s",
                            recipe="peaks_table_tmds_auto_2026")
```

`qc["tmds"]`: `status`, `anchors_used`, `tmds`, `added`, `c13_filtered`,
`fallback`, распределение зарядов. Если ¹³C-якорей/разностей мало, TMDS
возвращает `fallback` (при `fallback="assign"` остаётся результат nearest).

---

## 4. Форматы и источники

- **mzML** — профильный MS1, основной вход.
- **Bruker `.d`** — через `msconvert` (профильный mzML). Прямое чтение FID Apex
  пока не включено.
- **BAF** — `analysis.baf` даёт `SumIntensity`/`MaxIntensity`; `NS` читается из
  `apexAcquisition.method`; `use_baf_tic=True` передаёт `TIC/NS` в контекст.
- **Таблицы пиков** — уже извлечённые из `.d`/`.mzML`/FID спектры: `CSV`, `TXT`,
  `TSV`, `XLSX`, `XLS` (см. `pipeline/tables.py`). Разделитель определяется
  автоматически, колонки `m/z`/`mz`/`I`/`abundance`/… приводятся к
  `mass`/`intensity` (`auto_mapper`), явный `mapper` имеет приоритет. Вход
  поддерживают `load/nom_table`, `NomSpectrum.read_table`, `run_nom_spectrum`,
  `run_nom_batch` и `find_inputs(include_tables=True)`; классический
  `run_batch` по-прежнему принимает только mzML/`.d`.
- **Формулы** — CHONS, отрицательная ионизация [M−H]⁻ по умолчанию.

Ограничения: центроидный mzML не принимается; `.d` требует msconvert; BAF не хранит
per-scan TIC; NOMspectra-стадии не принимают mzML напрямую (только таблицу пиков).

---

## 5. Провенанс и replay

Для каждого run:

- `run` — рецепт, конфиг, environment, project/experiment;
- `spectrum` — источник, sample, TIC, NS;
- `step` — стадия, алгоритм, версия, params + `params_hash`, input/output hash, метрики;
- `artifact` — файлы с sha256.

SQLite: `out/provenance.sqlite`. Схема — `pipeline/db/schema.sql` + миграции.

```bash
humspectra-ms provenance-export --db out/provenance.sqlite --out steps.csv
humspectra-ms replay --db out/provenance.sqlite --run <run_id>
humspectra-ms compare --db out/provenance.sqlite --run-a A --run-b B
```

`replay` запускает обработку по сохранённому конфигу и сравнивает хэши шагов.
Для рецептов `nomspectra_*` replay автоматически идёт через
`run_nom_spectrum` (таблицы пиков), для остальных — через `run_spectrum`.

---

## 6. Dataset-уровень

```bash
humspectra-ms dataset --results out/ --out out/dataset \
    --group "A=SLB" --group "B=SL\\d"
```

Шаги:

```
align → consolidate → error_flags → blank → statistics → export
```

- выравнивание ионов между пробами;
- согласованная формула (confidence + ¹³C);
- флаги ошибок m/z;
- удаление бланка;
- сравнение групп (Манн–Уитни, Cliff's delta, BH);
- `dataset_features.csv`, `dataset_long.csv`, `dataset_statistics.csv`,
  `dataset_manifest.json`, `methods.md`.

`export_paper` добавляет таблицы S1–S3, рисунки van Krevelen/error и checksums.

---

## 7. Как добавить новый алгоритм

### 7.1. Принцип

Алгоритм — это:

1. **параметры** (pydantic-модель);
2. **runner** с методом `run(ctx, params) -> StepResult`;
3. **карточка** в каталоге;
4. **запись** в mapping runner'ов;
5. **шаг** в рецепте.

Новый алгоритм не должен менять существующий рецепт. Если нужно изменить поведение —
создайте новый рецепт или явный override.

### 7.2. Параметры

Файл `pipeline/stages/params.py`:

```python
from pydantic import Field

class GlobalMedianParams(_Frozen):
    """Глобальный медианный шум."""
    min_points: int = Field(default=10, ge=1)
```

`_Frozen` — общая база: `frozen=True`, `extra="forbid"`. Это значит, что лишний
параметр — ошибка, а значения нельзя случайно изменить во время run.

Если параметры имеют зависимости, добавьте `@model_validator(mode="after")`.

### 7.3. Runner

Новый файл, например `pipeline/stages/noise_global.py`:

```python
import numpy as np

from ..core.context import SpectrumContext
from ..core.data import StepResult
from .params import GlobalMedianParams


class GlobalMedianRunner:
    def run(self, ctx: SpectrumContext, params: GlobalMedianParams) -> StepResult:
        spec = ctx.require("spectrum")
        noise_value = float(np.median(spec.intensity))
        ctx.noise = np.full_like(spec.intensity, noise_value)
        return StepResult(
            output=ctx.noise,
            metrics={"noise_ppm": noise_value},
        )
```

Правила:

- берите входы через `ctx.require("...")`, а не из глобальных переменных;
- пишите результат в соответствующее поле контекста (`ctx.noise`, `ctx.peaks`,
  `ctx.table`, `ctx.formulas`, `ctx.calibration`);
- возвращайте `StepResult(output=..., metrics=...)`;
- `output` — то, что попадёт в `output_hash`; не кладите туда случайные объекты;
- если алгоритм недетерминированный, укажите `deterministic=False` в карточке;
- артефакты добавляйте через `Artifact`.

Доступные поля контекста: `spectrum`, `noise`, `peaks`, `library`, `cho`, `table`,
`formulas`, `calibration`, `meta`, `blank_formulas`, `nom` (спектр NOMspectra,
`NomSpectrum`).

### 7.4. Карточка

`pipeline/stages/catalog.py`:

```python
AlgorithmCard(
    stage="noise",
    id="global_median",
    version="1.0.0",
    params_model=GlobalMedianParams,
    deterministic=True,
    description="Global median noise",
)
```

Версия — semver. Меняйте её, если меняется поведение/смысл параметров.

### 7.5. Mapping runner'ов

`pipeline/stages/runners.py`:

```python
from .noise_global import GlobalMedianRunner

RUNNERS = {
    ...
    ("noise", "global_median"): GlobalMedianRunner,
}
```

`load_runners(registry)` заменяет metadata-карточки на карточки с runner.
Без этой записи `resolve_config` скажет, что runner не зарегистрирован.

### 7.6. Экспорт параметров

`pipeline/stages/__init__.py`:

```python
from .params import ..., GlobalMedianParams

__all__ = [..., "GlobalMedianParams"]
```

Нужно, если параметры будут импортировать пользователи или тесты.

### 7.7. Рецепт

Новый рецепт `pipeline/recipes/<name>.py`:

```python
from ..core.config import RunConfig, StepConfig
from .classic_2026 import STEPS as CLASSIC_STEPS

STEPS = tuple(
    StepConfig(stage="noise", algorithm="global_median", params={"min_points": 20})
    if s.stage == "noise" else s
    for s in CLASSIC_STEPS
)
CONFIG = RunConfig(recipe="global_median_2026", steps=STEPS)
```

Зарегистрируйте в `recipes/__init__.py`.

Не меняйте `classic_2026`, если хотите сохранить golden. Для проверки нового
алгоритма используйте отдельный рецепт и `compare_runs`.

### 7.8. Проверка

```bash
humspectra-ms describe --stage noise
```

Должны появиться `global_median` и JSON Schema параметров.

Минимальные тесты:

```python
from HumSpectra.mass_spectra.pipeline.core import Registry
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners


def test_card():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    card = reg.get("noise", "global_median")
    assert card.params_model.__name__ == "GlobalMedianParams"
```

Сквозной тест: синтетический спектр, `run_spectrum` с новым рецептом, проверка
`peaks/formulas/qc` и `provenance` (шаг есть, `step_id` не None). Для калибровки —
сравнение с `classic_2026` через `compare_runs`.

### 7.9. Версии и контракты

- `AlgorithmCard.version` — версия алгоритма;
- `CONTRACTS_VERSION` (`pipeline/contracts.py`) — версия таблиц peaks/formulas/qc;
  текущая — **2**;
- при добавлении колонок в `F`/`T` обновите `PEAKS_COLUMNS`/`FORMULAS_COLUMNS`
  и golden-сценарии;
- additive-изменение — MINOR, несовместимое — MAJOR;
- `PeakTable`/`FormulaTable` принимают только текущую версию; после смены
  контракта golden пересобирается `python scripts/make_golden.py`.

#### Контракт v2: заряд пика

- `charge` есть в `PEAKS_COLUMNS` (после `assigned`) и в `FORMULAS_COLUMNS`
  (после `formula`); `0` — пик не приписан, `≥1` — заряд иона у приписанного
  пика/формулы;
- `AssignmentParams.charge_max` (и `PipelineParams.charge_max`, веб-поле
  «Макс. заряд ионов») задаёт перебор зарядов: для каждого z проверяется
  `theo_mz = mass/z − shift`, выбирается ближайший кандидат в ppm-окне, при
  равной ошибке — меньший z;
- изотопные сателлиты ищутся со сдвигом `Δ/z` (`13C`: `1.003355/z`,
  `34S`: `1.995796/z`), у сателлита `charge = 0`, заряд родителя — в `parent`;
- `qc` получает `n_multi_charge` и `charge_states` (распределение зарядов
  приписанных пиков);
- `formulas` уникальны по паре `(formula, charge)`: один нейтральный состав при
  z=1 и z=2 — разные ионы; `mark_duplicates` группирует по той же паре;
- `assign/tmds*` — нативное TMDS-приписывание в нейтральной массе (§3.4);
- ограничение: при `charge_max > 1` m/z многозарядного иона может совпасть с
  `[M−H]⁻` другой формулы; выбор идёт по минимальной ошибке m/z, поэтому для
  надёжного заряда нужны изотопные кластеры/априорная информация. Для DOM
  по-прежнему рекомендуется `charge_max = 1`.

### 7.10. Чек-лист

- [ ] параметры описаны pydantic-моделью;
- [ ] runner читает входы из `ctx`, пишет выход в `ctx`;
- [ ] карточка добавлена в `catalog.py`;
- [ ] runner добавлен в `RUNNERS`;
- [ ] параметры экспортированы в `stages/__init__.py`;
- [ ] рецепт/override добавлен;
- [ ] `describe` показывает алгоритм и схему;
- [ ] unit + synthetic end-to-end + provenance;
- [ ] golden не изменился (или обновлён осознанно);
- [ ] `pytest tests -q` зелёный.

### 7.11. Пропуск стадий и зависимости

Движок стадий выполняет ровно тот список шагов, который есть в рецепте; шаг можно
не включать или выключить (`StepConfig(enabled=False)`). Чтобы пропуск не
превращался в `KeyError` в середине прогона, зависимости объявлены явно в
`pipeline/stages/dependencies.py` (`ALGORITHM_IO`: `requires`/`provides` в
терминах полей `ctx` и ключей `ctx.meta`), а `check_pipeline` проверяет рецепт
**до** запуска:

```python
from HumSpectra.mass_spectra.pipeline.stages.dependencies import check_pipeline, pipeline_summary
check_pipeline(config, kind="classic", source="sample.mzML")  # DependencyError с подсказкой
pipeline_summary(config)                                     # какие входы у шагов, что пропущено
```

Проверка вызывается из `run_spectrum` (kind=`classic`), `run_nom_spectrum`
(kind=`nom`) и конструктора web (`_validated_pipeline`). Что можно пропускать:

- `convert` — если вход уже `.mzML`; для `.d/.raw` шаг обязателен (проверяется по
  расширению источника);
- `noise` — `peaks` сам считает локальный шум;
- `calibrate` — тогда `assign` работает по сырым `m/z`, `mz_cal` восстанавливается
  в `descriptors`, качество QC = `poor`;
- `isotopes` — счётчики `iso13C/iso34S/duplicate` в QC будут нулями, `S34_check`
  заполняется пустой строкой;
- `cleanup.*` — `descriptors` выводит `final` из `assigned`/`duplicate_formula`,
  счётчики удалённого в QC нулевые;
- в NOM-рецептах — всё, кроме `load` и `assign` (и `descriptors`/`metrics` там,
  где они нужны): `metrics`/`plot`/`export` не влияют на таблицу.

Нельзя пропускать производителя входа: `read` (создаёт `spectrum` для
`noise`/`peaks`), `peaks` (для `assign`), `library` (для `assign`),
`load/nom_table` (для NOM-стадий), а также финальные артефакты контракта:
`run_spectrum` возвращает `table`/`formulas`/`qc`, `run_nom_spectrum` — `nom`.
Ошибка выглядит так:

```
DependencyError: pipeline: шаг assign.nearest требует ['peaks'], но этого не создаёт
ни один предыдущий шаг. Уже есть: convert.msconvert_profile, read.mzml_profile.
Подсказка: добавьте peaks/local_max_parabola.
```

---

## 8. Как добавить новую стадию

1. Добавьте имя стадии в рецепт.
2. Создайте `params.py`-модель.
3. Создайте runner и поле в `SpectrumContext` (если нужно).
4. Добавьте карточку и mapping.
5. Обновите `pipeline.py`/`build_qc`, если стадия влияет на QC.
6. Обновите контракты и golden.

Стадия должна быть независимой: не читать файлы напрямую, если это можно сделать
через предыдущую стадию.

---

## 9. Тесты

```bash
python -m pytest tests -q
python -m pytest tests/test_golden.py -q
```

- `test_core_contracts.py` — контракты/hash;
- `test_registry.py` — реестр;
- `test_config.py` — разрешение конфига;
- `test_provenance.py` — SQLite;
- `test_pipeline.py` — parity/golden;
- `test_golden.py` — 4 синтетических сценария;
- `test_mass_diff.py`, `test_composite.py`, `test_auto_calibration.py` — калибровка;
- `test_dataset.py`, `test_paper.py` — dataset/paper;
- `test_reference.py` — reference_offset;
- `test_nomspectra_port.py` — стадии/рецепты/QC/провенанс/replay/batch NOMspectra;
- `test_nomspectra_parity.py` — паритет с пакетом `nomspectra` (пропускается, если
  оригинал не установлен);
- `test_input_tables.py` — чтение CSV/TXT/TSV/XLSX/XLS и NOM-пайплайн из них;
- `test_table_pipeline.py` — `load/peak_table` + `peaks_table_2026` + `run_table_batch`;
- `test_stage_dependencies.py` — пропуск стадий и `check_pipeline`;
- `test_web_table_nom.py` — web: табличные и NOM-рецепты, скан, конструктор, задания;
- `test_nom_descriptors.py` — `descriptors/nomspectra_metrics` и сверка с NOM;
- `test_nom_calibration.py` — `calibrate/nomspectra_error` (знак, fallback, web);
- `test_charge_contract.py` — контракт v2: `charge`, многозарядное assign, изотопы `Δ/z`;
- `test_tmds_native.py` — `assign/tmds*`: нейтральные массы, `(formula, charge)`,
  C13 по массе, `max_anchors`, рецепты.

Сейчас: **323 passed**.

---

## 10. Ограничения

- Прямое чтение FID Apex 7T не реализовано; нужен msconvert.
- `NS` читается из метода; BAF не хранит per-scan TIC.
- `composite`/`mass_diff` — альтернативы, не дефолты.
- Dataset align — жадная кластеризация по m/z.
- Postgres/MassSpectrumWeb пока не подключены.
- `legacy.py` удалён; старый API `PipelineParams` сохранён в `run.py`.
- NOMspectra-стадии работают с таблицей пиков (CSV/TXT/TSV/XLSX/XLS), не с mzML;
  в web доступны отдельными рецептами `nomspectra_*`, но не входят в **общий**
  конструктор — для смешивания нужен мост `ctx.peaks → ctx.nom` (см.
  `docs/nomspectra_port_2026-12-07.md`, §11).
- Порт NOMspectra — производная GPLv3 (см. `docs/nomspectra_port_2026-12-07.md`, §9).

---

## 11. Карта файлов

```
pipeline/
  core/          registry, config, context, data, hashing, provenance, load_model
  stages/        params, catalog, runners, calibrate_*,
                 nom_params, nom_catalog, nom_runners (37 стадий nom_*),
                 dependencies (requires/provides, check_pipeline)
  nomspectra/    порт NOMspectra: brutto, metadata, spectrum, recal, diff, spectra,
                 draw, bridge (NOM-дескрипторы из формул), run
  recipes/       classic_2026, recommended_2026, classic_nomcal_2026,
                 peaks_table_2026, peaks_table_nom_2026, peaks_table_nomcal_2026,
                 nomspectra_2026, nomspectra_tmds_2026, nomspectra_recal_2026
  db/            schema.sql, migrations/, repository.py
  tables.py      табличные входы CSV/TXT/TSV/XLSX/XLS (read_peak_table)
  pipeline.py    run_spectrum, execute_steps, build_qc
  run.py         process_spectrum, process_blank, run_batch, summarize
  replay.py      replay/compare (nomspectra_* → run_nom_spectrum)
  cli.py         humspectra-ms (вкл. nom-run/nom-batch)
  dataset.py     align/consolidate/flags/blank/stats/export
  dataset_run.py dataset provenance
  paper.py       methods/S1–S3/figures/checksums
  baf.py         TIC/NS
  apex_method.py NS/ML1–ML3
  baseline.py    rolling/asls/snip/polyfit baseline
  chofit.py      fused CHOFIT-подобный assign
  peaks_wavelet.py Ricker CWT peaks
  error_model.py LOWESS + периодика
  load_predictor.py многомерная load-модель
```

Документация: `docs/ftms_phase1_2026-11-25.md`, `docs/ftms_phase2_2026-11-25.md`,
`docs/ftms_phase3_2026-11-26.md`, `docs/ftms_formula_validation_2026-12-02.md`,
`docs/nomspectra_port_2026-12-07.md` (карта переноса NOMspectra, маркеры, паритет).

