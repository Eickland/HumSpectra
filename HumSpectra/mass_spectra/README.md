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
- просканировать папку и выбрать спектры/бланк;
- выбрать pipeline `classic_2026` или `recommended_2026`;
- задать общие параметры (SN, калибровка, окно assign);
- собрать свой pipeline кнопкой «Конструктор pipeline…»: параметры любого шага и алгоритм калибровки (`hough_lowess`, `composite`, `mass_diff`, `auto`); применённый pipeline сохраняется в `job.json`, а глобальные поля SN/калибровки отключаются;
- увидеть, найден ли msconvert, и сохранить путь (панель «msconvert (ProteoWizard)»);
- запустить обработку и смотреть прогресс;
- вернуться к прошлым запускам: они восстанавливаются из `web_runs/*/out/job.json` после перезапуска сервера;
- посмотреть QC/статистику и скачать ZIP.

Сервис локальный: по умолчанию доступны только корни из `--root` (и
`HUMSPECTRA_WEB_ROOTS`); результаты пишутся в `web_runs/`.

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
| `noise` | `local_robust` | локальный шум, S/N |
| `peaks` | `local_max_parabola` | пики + параболический центроид |
| `library` | `brutto_rules` | библиотека CHONS |
| `calibrate` | `hough_lowess`, `mass_diff`, `composite`, `auto`, `reference_offset` | шкала масс |
| `assign` | `nearest` | формула на пик |
| `isotopes` | `delta_mass` | ¹³C/³⁴S, дубликаты |
| `cleanup` | `contaminants`, `polyether`, `blank`, `filters` | чистка |
| `descriptors` | `formula_metrics` | DBE, AI, NOSC, CRAM, классы |

Рецепты:

- `classic_2026` — эталон, `calibrate.hough_lowess`;
- `recommended_2026` — `calibrate.composite` (`load_ppm=0`, `sigma(m)`).

`mass_diff`, `composite`, `auto`, `reference_offset` — альтернативы; они не меняют
`classic_2026`.

---

## 4. Форматы и источники

- **mzML** — профильный MS1, основной вход.
- **Bruker `.d`** — через `msconvert` (профильный mzML). Прямое чтение FID Apex
  пока не включено.
- **BAF** — `analysis.baf` даёт `SumIntensity`/`MaxIntensity`; `NS` читается из
  `apexAcquisition.method`; `use_baf_tic=True` передаёт `TIC/NS` в контекст.
- **Формулы** — CHONS, отрицательная ионизация [M−H]⁻ по умолчанию.

Ограничения: центроидный mzML не принимается; `.d` требует msconvert; BAF не хранит
per-scan TIC.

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
`formulas`, `calibration`, `meta`, `blank_formulas`.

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
- при добавлении колонок в `F`/`T` обновите `PEAKS_COLUMNS`/`FORMULAS_COLUMNS`
  и golden-сценарии;
- additive-изменение — MINOR, несовместимое — MAJOR;
- readers принимают N/N−1, writers пишут N.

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
- `test_reference.py` — reference_offset.

Сейчас: **107 passed**.

---

## 10. Ограничения

- Прямое чтение FID Apex 7T не реализовано; нужен msconvert.
- `NS` читается из метода; BAF не хранит per-scan TIC.
- `composite`/`mass_diff` — альтернативы, не дефолты.
- Dataset align — жадная кластеризация по m/z.
- Postgres/MassSpectrumWeb пока не подключены.
- `legacy.py` удалён; старый API `PipelineParams` сохранён в `run.py`.

---

## 11. Карта файлов

```
pipeline/
  core/          registry, config, context, data, hashing, provenance, load_model
  stages/        params, catalog, runners, calibrate_*
  recipes/       classic_2026, recommended_2026
  db/            schema.sql, migrations/, repository.py
  pipeline.py    run_spectrum, build_qc
  run.py         process_spectrum, process_blank, run_batch, summarize
  replay.py      replay/compare
  cli.py         humspectra-ms
  dataset.py     align/consolidate/flags/blank/stats/export
  dataset_run.py dataset provenance
  paper.py       methods/S1–S3/figures/checksums
  baf.py         TIC/NS
  apex_method.py NS/ML1–ML3
  error_model.py LOWESS + периодика
  load_predictor.py многомерная load-модель
```

Документация: `docs/ftms_phase1_2026-11-25.md`, `docs/ftms_phase2_2026-11-25.md`,
`docs/ftms_phase3_2026-11-26.md`, `docs/ftms_formula_validation_2026-12-02.md`.
