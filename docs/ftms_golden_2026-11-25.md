# Golden outputs и контракты (Phase 0, 25.11.2026)

Что сделано в рамках этапа 0: зафиксированы эталонные выходы текущего пайплайна на
синтетических сценариях, реализован генератор и контракты артефактов.

## 1. Golden-набор

Каталог: `tests/golden/classic_2026/`. Внутри — `manifest.json` и по папке на сценарий:
`peaks.csv`, `formulas.csv`, `qc.json`.

| Сценарий | Формулы | Состав | S/N | Ошибка | Ожидаемое качество |
|---|---|---|---|---|---|
| `cho_easy` | 250 | CHO | 20–500 | +1.5 ppm, наклон 0.3 | good |
| `dom_like` | 500 | CHONS | 6–600 | +2 ppm, периодика 0.3 | poor (плотные перекрытия) |
| `low_signal` | 60 | CHO | 4–15 | +0.5 ppm | poor |
| `big_offset` | 250 | CHO | 20–400 | +6 ppm, наклон 1.0, периодика 0.5 | good |

Размер всего набора — около 620 КБ; прогон `pytest tests/test_golden.py` — ~7–12 с.
`dom_like` и `low_signal` намеренно дают `quality=poor`: они проверяют не «красивый»
результат, а ветки деградации (плотные перекрытия, слабый сигнал, широкое окно).

Манифест хранит:

- `golden_version`, дату, версии Python/numpy/pandas/pyopenms/HumSpectra;
- `pipeline_params` — точные параметры `PipelineParams()`;
- для каждого сценария: `seed`, `input_sha256` (хэш синтетического профиля), хэши и число
  строк выходных файлов.

`input_sha256` — важная защита: если изменить генератор или сценарий, тест упадёт на входе,
а не на выходе, и будет понятно, что нужно перегенерировать golden осознанно.

## 2. Генератор

Файлы:

- `tests/synthetic_contracts.py` — pydantic-модели `Scenario`, `ErrorModel`, `NoiseModel`,
  `GoldenManifest`, `GoldenCase`, `ArtifactHash`.
- `tests/synthetic_generator.py` — `generate(scenario) -> SyntheticSpectrum`, `write_mzml`,
  детерминированный `sha256`.
- `tests/synthetic_scenarios.py` — набор `SCENARIOS` и `GOLDEN_SCENARIOS`.

Правило генерации: сценарий (seed + параметры) → формулы из `formula_library` под ограничения
состава/H/C/O/C/разделения → лог-равномерные S/N → изотопологи ¹³C/³⁴S → заданная ошибка
`offset + slope + periodic` → гауссовы пики на профильной сетке → шум Rayleigh/Gaussian с
ростом по m/z → truth-таблица (`formula`, `C…S`, `charge`, `theo_mz`, `meas_mz`, `intensity`,
`sn`, `isotope`, `parent`, `role`).

Truth-таблица в golden не сохраняется: она восстанавливается из сценария, а её хэш косвенно
проверяется через `input_sha256`.

## 3. Контракты артефактов

Файл: `HumSpectra/mass_spectra/pipeline/contracts.py`, версия `2`.

- `PEAKS_COLUMNS` — 28 колонок, включая `sample` (на уровне batch), `mz_raw`, `mz_cal`,
  `calib_ppm`, `intensity`, `noise`, `SN`, `apex`, элементы, `theo_mz`, `err_ppm`, `assigned`,
  `charge`, `n_candidates`, `formula`, `isotope`, `parent`, `S34_check`, флаги.
- `FORMULAS_COLUMNS` — 27 колонок, включая `charge` и дескрипторы (H/C, O/C, DBE, AI, NOSC, CRAM и т.д.).
- `QC_REQUIRED_KEYS` — обязательные ключи qc; `quality` — enum.
- `validate_peaks`, `validate_formulas`, `validate_qc` — проверки при записи/чтении.
- `contract_schema()` — JSON-описание для manifest/БД; версия пишется в `qc["contract"]`.

`sample` в `peaks` не обязателен для `process_spectrum` (добавляется в `run_batch`);
для файлов golden он проверяется через `require_sample=True`.

## 4. Как пользоваться

```bash
# перегенерировать golden (осознанно, после изменения пайплайна)
python scripts/make_golden.py

# только часть сценариев
python scripts/make_golden.py --only cho_easy big_offset

# проверить
python -m pytest tests/test_golden.py -q
```

Правила:

- Golden не обновляется «молча»: сначала принимается изменение, потом перегенерируется
  манифест, в коммите указывается причина.
- При замене алгоритма на одной стадии golden по этой стадии сравнивается не на равенство,
  а по метрикам; для неизменных стадий остаются stage-level эталоны.
- `dom_like`/`low_signal` можно ужесточить или заменить, пока репозиторий не вышел на реальные
  проекты; `input_sha256` покажет, что сценарий изменился.

## 5. Ограничения и что дальше

- В golden пока только синтетика. Реальные `.d` (B-1-1, LS, SRFA) не включены: их 43 МБ,
  и они лежат вне репозитория. Перед реальными проектами добавить 2–3 ссылки на архив
  (путь + sha256) и отдельный stage-golden для `peaks`.
- `dom_like` даёт `quality=poor` из-за плотных перекрытий; это полезная ветка, но если нужен
  «реалистичный хороший» DOM — уменьшить перекрытия или поднять S/N.
- Не хватает сценария N/S-неоднозначности (`N6 ↔ S1`) и blank/contaminants — следующие
  кандидаты в набор.
- Контракты покрывают peaks/formulas/qc; для `summary_*`, `all_formulas`, `blank_formulas`
  контракты появятся на этапе dataset.
