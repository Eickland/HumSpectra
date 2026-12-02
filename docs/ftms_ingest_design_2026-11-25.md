# Точки входа и извлечение данных из Apex `.d` (проект)

Дата: 25.11.2026. Относится к плану `ftms_work_plan_2026-11-24.md`.

## 1. Что приходит от прибора

Одна папка `<sample>.d` (Bruker Apex 7T) содержит:

| Файл | Что это | Что даёт |
|---|---|---|
| `fid` | сырой транзиент, `<i4`, `TD` точек (у нас 4 194 304) | полный профиль после БПФ; контроль аподизации, фазы, обрезки |
| `*.m/apexAcquisition.method` | XML, ~736 параметров | `SW_h`, `TD`, `NS`, `Polarity`, `EXC_low/hi`, `ML1–ML3`, таблица `Calibration`, метод, дата |
| `analysis.baf` | обработанный спектр Bruker | центроиды/профиль, `SumIntensity` (TIC), `MaxIntensity`, m/z-диапазон |
| `analysis.baf_idx`, `_xtr` | индекс BAF | служебное |
| `analysis.sqlite` | кэш BAF (создаётся `baf2sql`) | таблицы `Spectra`, `Properties`, `AcquisitionKeys` |

Важно: `samplename` в методе и BAF часто устарел (`P_0_35-2`), идентифицировать пробу по имени папки и журналу.

## 2. Точки входа репозитория

Предлагается один вход `ingest(path)` и два независимых адаптера источника.

### 2.1 `SourceAdapter` (протокол)

```
probe(path) -> SourceInfo            # формат, наличие fid/baf/method, версия
read_metadata() -> dict              # метод + BAF Properties
read_reference() -> ReferenceData    # центроиды/профиль BAF, TIC
read_spectrum(mode) -> Spectrum      # fid→БПФ или BAF→centroid/profile
```

`ingest()` не делает БПФ и не пик-пикает: он только читает метаданные, считает хэши и
раскладывает поля. Тяжёлая обработка — отдельный шаг `build_spectrum`.

### 2.2 `ApexFidSource` (основной)

1. Прочитать `fid` как `<i4`, проверить длину = `TD`.
2. Вычесть DC (среднее), при необходимости убрать дрейф/выбросы.
3. Аподизация (Hann/Kaiser), zero-fill (`zf`), БПФ, модуль или absorption.
4. Частотная ось `f = k·2·SW/N`, пересчёт `m = f2m(f, ML1, ML2, ML3)`.
5. Обрезка по `EXC_low/hi`.

Плюсы: полный контроль, нет зависимости от Compass; минусы: фаза, окно, интерпретация шума.

### 2.3 `ApexBafSource` (референс и QC)

1. `pyBaf2Sql.BafData(path, api)` → таблицы `Spectra`, `Properties`, `AcquisitionKeys`.
2. `BafSpectrum(..., 'centroid' | 'profile')` → m/z, intensity.
3. Забрать `SumIntensity`, `MaxIntensity`, `Rt`, `MzAcqRange`, `AcquisitionDateTime`, `Polarity`.

Плюсы: TIC и «эталонный» пик-лист Bruker; минусы: зависит от обработки Compass, `analysis.sqlite`
пишется в `.d`, DLL Bruker.

### 2.4 `MethodSource`

Парсер `apexAcquisition.method`: словарь `param → value`, отдельно таблица `Calibration`
(формула, теоретическая масса, измеренная, калиброванная, ошибка, интенсивность).
Из неё считается масштаб частот `s` для диагностики.

### 2.5 `MzMLSource` (для не-Apex)

Существующий путь `convert` + `read_profile`; точка входа та же, чтобы пайплайн не различал
источники.

### 2.6 Схема выбора

```
.d ──► ingest ──► SourceBundle ──► build_spectrum ──► Spectrum (canonical)
         │                              ├── FID: полный профиль (primary)
         │                              └── BAF: центроиды/TIC (reference)
         └── method params, hashes, QC
```

Канонический спектр для обработки — из FID; BAF — независимый QC и источник TIC.
Для не-Apex канонический — mzML.

## 3. Что сохранять в базу на этапе ingest

### 3.1 Таблицы

```sql
source_file(source_id, spectrum_id, kind, path, sha256, size, mtime,
            parser, parser_version);

spectrum(spectrum_id, sample_id, source_id, instrument, method,
         acq_time, polarity, ms_level, ns, sw_hz, td,
         exc_low, exc_high, ml1, ml2, ml3,
         tic, max_intensity, centroid_count, profile_points,
         mz_min, mz_max, meta_json);

raw_metric(spectrum_id, key, value);      -- DC, RMS, max|fid|, клиппинг, спайки
method_param(spectrum_id, name, value);   -- ключевые параметры метода
artifact(artifact_id, spectrum_id, kind, path, sha256);
```

`meta_json` — остальные поля BAF/метода; `method_param` — только те, по которым будут запросы
(`NS`, `SW_h`, `TD`, `Polarity`, `EXC_low/hi`, `ML1–3`, `SaveScanSpectrum`).

### 3.2 Обязательные поля

- **Идентификация**: `sample_id`, путь `.d`, `sha256` для `fid`, `analysis.baf`, метода;
  размеры и mtime.
- **Метод**: имя, дата, `NS`, `SW_h`, `TD`, `Polarity`, `EXC_low/hi`, `ML1/ML2/ML3`,
  таблица `Calibration` (JSON), `SCAN_PER_GRID`, `SaveScanSpectrum`.
- **BAF**: `SumIntensity` (TIC), `MaxIntensity`, `centroid_count`, `profile_points`,
  `MzAcqRangeLower/Upper`, `AcquisitionDateTime`, `InstrumentName`, `AcquisitionSoftware`.
- **FID-статистика**: длина, DC, RMS, `max|fid|`, доля клиппинга (значения у границ int32),
  число нулевых прогонов, оценка времени затухания (fit envelope), число спайков.
- **Провенанс**: версия парсера, версия `pyBaf2Sql`/DLL, версия `fidlib`, параметры БПФ
  (окно, `zf`, режим), время выполнения, статус.

### 3.3 QC-флаги на ingest

`sample_name_mismatch` (метод/BAF vs папка), `time_shift` (метод vs BAF, у нас +7:30),
`ns_mismatch`, `missing_baf`, `missing_fid`, `saturation`, `dc_offset`,
`low_signal`, `polarity_mismatch`, `baf_cache_created`.

### 3.4 Что не хранить

- Сырые массивы `fid`/профиля и центроидный список — в БД не класть; хранить путь + `sha256`,
  при необходимости — parquet-артефакт.
- `analysis.sqlite` — кэш, не артефакт; хранить только путь/флаг создания.
- TIC в абсолютных единицах между проектами не сравнивать; хранить вместе с `NS`.

## 4. Удаление шума прямо в FID: что есть в литературе

Коротко: «настоящего» удаления шума в 1D FID для FT-ICR немного; большинство методов —
подавление артефактов и взвешивание, а не denoising.

| Опция | Что делает | Применимость к DOM | Ссылка |
|---|---|---|---|
| DC/дрейф-коррекция | убирает постоянную/медленную составляющую | обязательна, без искажений | — |
| Аподизация (Hann, Kaiser, асимметричная) | подавляет боковые лепестки, меняет S/N и форму пика | стандарт; подбирать β/окно | [Kilgour 2015, RCM](https://doi.org/10.1002/rcm.7190) |
| Обрезка транзиента / выбор времени | оптимизирует time-averaged S/N против разрешения | тестировать 0.5/0.75/1.0 | [Anal. Chem. теория S/N](https://pubs.acs.org/doi/10.1021/ac50047a029) |
| Cadzow / SVD (низкий ранг) | удаляет шум, приближая ганкелеву матрицу к низкоранговой | доказан для 2D (scintillation); для 1D — риск исказить широкие пики DOM | [van Agthoven 2011, RCM](https://pubmed.ncbi.nlm.nih.gov/21594936/) |
| FDM / matrix pencil / linear prediction | параметрическая оценка частот, устойчивее к шуму на коротких транзиентах | чувствительно к порядку модели; для широких DOM-пиков рискованно | [JASMS 2020](https://pubs.acs.org/doi/10.1021/jasms.0c00276) |
| Wavelet-порог по FID | подавление шумовых коэффициентов | показано для NMR/MRS, для FT-ICR — экспериментально | [IEEE 2006](https://ieeexplore.ieee.org/document/1614568) |
| Удаление спайков (median) | убирает одиночные выбросы | полезно, если есть глитчи | — |
| Absorption mode + фаза | не denoising, но даёт S/N и разрешение | перспективно; нужна фазовая коррекция | [Kilgour 2015](https://doi.org/10.1002/rcm.7190) |
| Power-function filter | подавляет FT-артефакты/боковые лепестки | полезно перед пик-пикингом | [Eur. PMC 2017](https://europepmc.org/article/MED/28703318) |

Практический вывод: для DOM в первую очередь — DC, окно, обрезка, zero-fill; Cadzow и wavelet
держать как экспериментальные ветки с обязательной проверкой на синтетике и SRFA (S/N, число
пиков, смещение масс, искажение интенсивностей). Coherent averaging уже сделан прибором (`NS`).

## 5. Рекомендуемый порядок внедрения

1. `ingest` + `ApexFidSource` + `MethodSource` + `ApexBafSource`; хэши и метаданные в SQLite.
2. `build_spectrum` с параметрами `window`, `zf`, `truncate`, `phase`, `magnitude/absorption`.
3. `fid_preprocess` как отдельная стадия с опциями `dc`, `spike`, `denoise=none|cadzow|wavelet`.
4. A/B на синтетике, SRFA и DOM: S/N, число пиков, RMS масс, число формул, искажение
   относительных интенсивностей.
5. Только после этого — выбор дефолта; всё, что выбрано, писать в провенанс.
