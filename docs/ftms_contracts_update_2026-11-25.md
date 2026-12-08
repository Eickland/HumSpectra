# Процедура обновления контрактов (peaks / formulas / qc / golden)

> Актуальная версия контракта — **2** (добавлен `charge` в peaks/formulas,
> многозарядное приписывание; `formulas` уникальны по паре `(formula, charge)`).
> Примеры версий ниже описывают процедуру, а не текущее состояние.

Дата: 25.11.2026. Относится к `contracts.py`, `tests/synthetic_contracts.py` и
`tests/golden/`.

## 1. Что считается контрактом

- **Артефакты пайплайна**: `peaks/<sample>.csv`, `formulas/<sample>.csv`, `qc/<sample>.json`
  (`HumSpectra/mass_spectra/pipeline/contracts.py`, `CONTRACTS_VERSION`).
- **Golden**: `tests/golden/<recipe>/manifest.json` (`golden_version`) и состав сценариев.
- **Генератор**: `Scenario`, `ErrorModel`, `NoiseModel`, `TruthSchema`
  (`tests/synthetic_contracts.py`, `generator_version`).

## 2. Классификация изменений

| Тип | Пример | Версия | Совместимость |
|---|---|---|---|
| Аддитивное | новая необязательная колонка `tic` в peaks | MINOR | старые читатели игнорируют |
| Ломающее | переименование `mz`→`mz_raw`, удаление колонки, смена типа | MAJOR | нужен переходный период |
| Семантическое | та же колонка, другой смысл (`err_ppm` теперь по модулю) | MAJOR | обязательна миграция/документация |
| Валидация | ужесточили проверку без смены полей | PATCH | без изменения схемы |
| Сценарий golden | другой seed/состав/шум | `generator_version` + `golden_version` | артефактный контракт не меняется |

Правило: **читатели принимают N и N−1, писатели пишут только N.** Сервер MassSpectrumWeb
поддерживает N и N−1 на время перехода.

## 3. Шаги

1. **Issue/RFC.** Описать изменение, причину, затронутые потребители: пайплайн, БД,
   MassSpectrumWeb, `scripts/upload_results.py`, ноутбуки, golden.
2. **Классифицировать** по таблице и поднять версию:
   - `CONTRACTS_VERSION = "1.1"` (minor) или `"2.0"` (major);
   - `golden_version` — при изменении состава/выходов golden;
   - `generator_version` — при изменении правил генерации.
3. **Код контракта.**
   - Добавить/изменить поля в `PEAKS_COLUMNS`/`FORMULAS_COLUMNS`/`QC_REQUIRED_KEYS`.
   - Обновить `validate_*`; для major — добавить `upgrade_v1_to_v2(df)` и чтение старых файлов.
   - Обновить `contract_schema()`; версия попадает в `qc["contract"]["version"]`.
4. **Тесты.**
   - Юнит: валидный/невалидный артефакт, старый файл читается, новый пишется.
   - Golden: `pytest tests/test_golden.py`; при изменении выходов — перегенерация.
   - Совместимость: сервер/ридер принимает N−1.
5. **Миграция данных.**
   - CSV: конвертер старых файлов или schema-on-read.
   - БД: Alembic-миграция; `artifact.schema_version`; бэкфилл скриптом; без destructive changes.
   - Golden: старый каталог сохраняется (`tests/golden/classic_2026/`), новый —
     `tests/golden/<recipe>_v2/`; манифест получает `contract_version`.
6. **Сервер.**
   - Сначала задеплоить поддержку N и N−1, потом клиент с N.
   - В payload загрузки передавать `contract_version`; сервер отвергает неизвестную версию
     с понятной ошибкой, а не молча пересчитывает.
7. **Документация.** Changelog, `docs/ftms_golden_*`, `docs/ftms_work_plan_*`, описание полей
   в `contracts.py`; для семантических изменений — раздел «что изменилось».
8. **Депрекация.** Для major: старый столбец/ключ остаётся на один минорный релиз,
   помечается `deprecated`, пишется warning; удаление — в следующем major.
9. **Релиз.** Версия пакета, тег, golden-манифест с новыми хэшами.

## 4. Чек-лист

- [ ] Есть issue/RFC и список затронутых потребителей.
- [ ] Определён тип изменения и версия (`CONTRACTS_VERSION`, `golden_version`, `generator_version`).
- [ ] Обновлены колонки/ключи и `validate_*`.
- [ ] Добавлен `upgrade_*` для старых файлов (если major).
- [ ] Обновлён `contract_schema()`; версия в `qc`.
- [ ] Пройдены юнит-тесты контрактов и golden.
- [ ] Перегенерирован golden (если менялись выходы); старый сохранён.
- [ ] Обновлён манифест (`contract_version`, хэши).
- [ ] Сервер поддерживает N и N−1; payload содержит версию.
- [ ] Обновлены docs/changelog.
- [ ] Для major — депрекация и окно перехода.

## 5. Примеры

### 5.1 Добавить `tic` в `peaks` (MINOR)

- `PEAKS_COLUMNS += ("tic",)`, но `validate_peaks` не требует колонку у старых файлов.
- `CONTRACTS_VERSION = "1.1"`.
- Golden перегенерируется (выходы изменились), `golden_version = "2"`.
- Сервер принимает 1.0 и 1.1; в 1.1 читает `tic`, в 1.0 — считает `NaN`.

### 5.2 Переименовать `mz` → `mz_raw` (MAJOR)

- `CONTRACTS_VERSION = "2.0"`.
- Валидатор принимает оба имени, `upgrade_v1_to_v2` переименовывает.
- Переходный период: пишем оба столбца (`mz_raw` и deprecated `mz`), читаем оба.
- Golden — новый каталог `classic_2026_v2`; старый остаётся для сравнения.
- Сервер поддерживает 1.x и 2.0; после миграции БД — только 2.0.

### 5.3 Изменить `quality` enum (MAJOR)

- Добавление значения — MINOR (читатели должны игнорировать неизвестное? нет, enum строгий —
  значит MAJOR, если сервер/БД валидируют).
- Удаление/переименование значения — MAJOR с миграцией старых qc.

### 5.4 Изменить сценарий golden (не контракт артефакта)

- `generator_version += 1`; `input_sha256` изменится.
- Перегенерировать golden, `golden_version += 1`.
- `CONTRACTS_VERSION` не меняется, если поля peaks/formulas/qc те же.

## 6. Где хранится версия

- `qc["contract"]["version"]` — в каждом qc.
- `GoldenManifest.contract_version` — в манифесте (добавить поле).
- `artifact.schema_version` — в БД (план).
- `contract_version` — в payload MassSpectrumWeb.
