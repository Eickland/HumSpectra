# Перенос NOMspectra в HumSpectra: карта, маркеры, проверка паритета

Дата: 2026-12-07. Объект переноса: `NOMspectra` (репозиторий
`..\NOMspectra\NOMspectra`, git `cf92607`, `__version__ = 1.0.1`; в окружении
также установлена 1.0.0 — паритет проверен против обеих).

Цель: декомпозировать алгоритм NOMspectra на стадии платформы HumSpectra,
перенести все части по отдельности и собрать цельные pipeline-рецепты, сохранив
численную эквивалентность. Результат — пакет
[`HumSpectra/mass_spectra/pipeline/nomspectra/`](../HumSpectra/mass_spectra/pipeline/nomspectra/)
и три рецепта.

---

## 1. Коротко

| Что | Где |
|---|---|
| Порт алгоритмов NOMspectra (1:1) | [`nomspectra/`](../HumSpectra/mass_spectra/pipeline/nomspectra/) |
| 37 стадий в реестре HumSpectra | [`stages/nom_catalog.py`](../HumSpectra/mass_spectra/pipeline/stages/nom_catalog.py#L33) |
| Параметры стадий (pydantic) | [`stages/nom_params.py`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py) |
| Runners стадий | [`stages/nom_runners.py`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py) |
| Сквозные pipeline | [`run_nom_spectrum`](../HumSpectra/mass_spectra/pipeline/nomspectra/run.py#L153), [`run_nom_batch`](../HumSpectra/mass_spectra/pipeline/nomspectra/run.py#L231) |
| Рецепт «как в NOMspectra» | [`recipes/nomspectra_2026.py`](../HumSpectra/mass_spectra/pipeline/recipes/nomspectra_2026.py#L15) |
| Рецепт с TMDS | [`recipes/nomspectra_tmds_2026.py`](../HumSpectra/mass_spectra/pipeline/recipes/nomspectra_tmds_2026.py#L19) |
| Рецепт с докорректировкой масс | [`recipes/nomspectra_recal_2026.py`](../HumSpectra/mass_spectra/pipeline/recipes/nomspectra_recal_2026.py#L19) |
| Проверка паритета (51 проверка) | [`scripts/verify_nomspectra_port.py`](../scripts/verify_nomspectra_port.py) |
| Отчёт паритета (JSON) | [`docs/nomspectra_parity_report_2026-12-07.json`](nomspectra_parity_report_2026-12-07.json) |
| Табличные входы (CSV/TXT/TSV/XLSX/XLS) | [`pipeline/tables.py`](../HumSpectra/mass_spectra/pipeline/tables.py), [`NomSpectrum.read_table`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L126) |
| Зависимости стадий и пропуск шагов | [`stages/dependencies.py`](../HumSpectra/mass_spectra/pipeline/stages/dependencies.py) |
| Тесты переноса | [`tests/test_nomspectra_port.py`](../tests/test_nomspectra_port.py), [`tests/test_nomspectra_parity.py`](../tests/test_nomspectra_parity.py), [`tests/test_input_tables.py`](../tests/test_input_tables.py), [`tests/test_stage_dependencies.py`](../tests/test_stage_dependencies.py) |

Быстрый запуск:

```bash
humspectra-ms nom-run sample.txt out/                       # рецепт nomspectra_2026
humspectra-ms nom-run sample.txt out/ --recipe nomspectra_tmds_2026
humspectra-ms nom-batch data/ out/ --similarity cosine
python scripts/verify_nomspectra_port.py                    # 50/50 OK
```

```python
from HumSpectra.mass_spectra.pipeline.core.config import resolve_config
from HumSpectra.mass_spectra.pipeline.recipes import NOMSPECTRA_2026
from HumSpectra.mass_spectra.pipeline.nomspectra.run import run_nom_spectrum
from HumSpectra.mass_spectra.pipeline.run import _default_registry

reg = _default_registry()
T, F, qc = run_nom_spectrum("sample.txt", resolve_config(NOMSPECTRA_2026, reg), reg,
                            name="sample", export_dir="out/")
```

---

## 2. Маркеры трассировки

В коде используются greppable-маркеры:

| Маркер | Смысл | Пример |
|---|---|---|
| `[NOM-SRC: <файл>:<строки> <символ>]` | откуда перенесён код | `[NOM-SRC: spectrum.py:272-401 Spectrum.assign]` |
| `[NOM-STAGE: <стадия>/<алгоритм>]` | стадия HumSpectra, вызывающая код | `[NOM-STAGE: assign/nom_assign]` |
| `[NOM-EXT]` | платформенное расширение HumSpectra (нет в оригинале): суффикс `_nom`, `read_table`, провенанс | `[NOM-EXT] Колонка называется CRAM_nom` |
| `[NOM-DEAD]` | код оригинала, не влияющий на результат, не переносился | `[NOM-DEAD] diff.py:254-256` |
| `[STAGE-DEPS]` | зависимость/пропуск стадии в платформе | `[STAGE-DEPS] calibrate можно пропустить` |

Проверить разметку одной командой:

```powershell
rg "\[(NOM-(SRC|STAGE|EXT|DEAD)|STAGE-DEPS)" HumSpectra/mass_spectra/pipeline
```

Маркеры стоят: в docstring каждого модуля порта, в docstring каждого метода,
в описаниях карточек каталога и в докстрингах runners.

---

## 3. Архитектура переноса

```
NOMspectra (одно пространство имён)          HumSpectra (стадии + рецепты)
─────────────────────────────────────        ───────────────────────────────────────────
spectrum.py  Spectrum.read_csv         ───►  load/nom_table            (NomLoadRunner)
spectrum.py  Spectrum.assign           ───►  assign/nom_assign         (NomAssignRunner)
spectrum.py  Spectrum.noise_filter     ───►  noise/nom_noise_filter   (NomNoiseFilterRunner)
spectrum.py  drop_unassigned           ───►  cleanup/nom_drop_unassigned
spectrum.py  merge_duplicates          ───►  merge/nom_merge_duplicates
spectrum.py  filter_by_C13             ───►  isotopes/nom_filter_by_c13
spectrum.py  normalize                 ───►  normalize/nom_normalize
spectrum.py  merge_isotopes            ───►  elements/nom_merge_isotopes
spectrum.py  calc_mass                 ───►  calc/nom_calc_mass
spectrum.py  calc_error                ───►  calc/nom_calc_error
recal.py     ErrorTable                ───►  calibrate/nom_error_table
recal.py     recallibrate              ───►  calibrate/nom_recalibrate
spectrum.py  dbe, ai, cram, nosc, ...  ───►  descriptors/nom_* (12 алгоритмов)
spectrum.py  get_mol_metrics           ───►  metrics/nom_mol_metrics
spectrum.py  get_mol_class             ───►  metrics/nom_mol_density
spectrum.py  get_squares_vk            ───►  metrics/nom_vk_squares
spectrum.py  get_dbe_vs_o              ───►  metrics/nom_dbe_vs_o
diff.py      Tmds.calc                 ───►  tmds/nom_tmds_calc
diff.py      Tmds.assign               ───►  tmds/nom_tmds_assign
diff.py      Tmds.calc_by_brutto       ───►  tmds/nom_tmds_brutto
diff.py      assign_by_tmds            ───►  tmds/nom_assign_by_tmds
spectrum.py  | & - ^ intens_sub        ───►  compare/nom_set_op
spectrum.py  simmilarity               ───►  compare/nom_similarity
draw.py      все функции               ───►  plot/nom_figures
spectrum.py  to_csv/to_json            ───►  export/nom_table
spectra.py   SpectrumList              ───►  NomSpectrumList + run_nom_batch
brutto.py    brutto_gen/rules          ───►  nomspectra/brutto.py (общая база HumSpectra)
metadata.py  MetaData                  ───►  nomspectra/metadata.py
```

Состояние одного спектра живёт в новом поле контекста `ctx.nom`
([`core/context.py`](../HumSpectra/mass_spectra/pipeline/core/context.py#L26));
промежуточные таблицы (карта ошибок, метрики, классы, квадраты, TMDS) — в
`ctx.meta["nom_*"]`. Каждая стадия возвращает `StepResult(output=NomSpectrum)`,
поэтому `sha256()` таблицы и метаданных попадает в `output_hash` провенанса, а
`run_nom_spectrum` пишет `run/spectrum/step/artifact` в ту же SQLite-схему, что и
`run_spectrum`.

---

## 4. Таблица трассировки: функция → перенос → стадия

Ссылки на оригинал — от этого файла, на порт — от этого файла.

### 4.1. `brutto.py`

| NOMspectra | Порт | Стадия | Проверка |
|---|---|---|---|
| [`brutto_gen`](../../NOMspectra/NOMspectra/nomspectra/brutto.py#L37-L109) | [`brutto_gen`](../HumSpectra/mass_spectra/pipeline/nomspectra/brutto.py#L101) | `library`-аналог: используется `assign/nom_assign`, `tmds/nom_tmds_assign` | `brutto_gen(default)`, `brutto_gen(rules=False)` |
| [`_merge_isotopes`](../../NOMspectra/NOMspectra/nomspectra/brutto.py#L111-L128) | [`_merge_isotopes`](../HumSpectra/mass_spectra/pipeline/nomspectra/brutto.py#L48) | внутри `brutto_gen(rules=True)` | `brutto_gen(isotopes C_13)` |
| [`get_elements_masses`](../../NOMspectra/NOMspectra/nomspectra/brutto.py#L130-L155) | [`get_elements_masses`](../HumSpectra/mass_spectra/pipeline/nomspectra/brutto.py#L114) | `calc/nom_calc_mass` | `calc_all_metrics` |
| [`gen_from_brutto`](../../NOMspectra/NOMspectra/nomspectra/brutto.py#L157-L177) | [`gen_from_brutto`](../HumSpectra/mass_spectra/pipeline/nomspectra/brutto.py#L119) | `calibrate/nom_error_table` (MDM) | `ErrorTable.massdiff_error` |
| [`elements_table`](../../NOMspectra/NOMspectra/nomspectra/brutto.py#L179-L475) | [`elements_table`](../HumSpectra/mass_spectra/pipeline/nomspectra/brutto.py#L30) | `elements/nom_merge_isotopes`, `assign` | `elements_table` |

### 4.2. `metadata.py`

| NOMspectra | Порт | Стадия |
|---|---|---|
| [`MetaData`](../../NOMspectra/NOMspectra/nomspectra/metadata.py#L22-L85) | [`MetaData`](../HumSpectra/mass_spectra/pipeline/nomspectra/metadata.py#L19) | все стадии (`NomSpectrum.metadata`) |
| [`MetaData.add`](../../NOMspectra/NOMspectra/nomspectra/metadata.py#L68-L85) | [`MetaData.add`](../HumSpectra/mass_spectra/pipeline/nomspectra/metadata.py#L44) | все стадии (пишут след операции) |
| [`MetaData.combine_two_name`](../../NOMspectra/NOMspectra/nomspectra/metadata.py#L87-L110) | [`combine_two_name`](../HumSpectra/mass_spectra/pipeline/nomspectra/metadata.py#L56) | `compare/nom_set_op` |

### 4.3. `spectrum.py`

| NOMspectra | Порт | Стадия |
|---|---|---|
| [`read_csv`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L63-L166) | [`read_csv`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L62) | `load/nom_table` |
| [`to_csv`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L168-L186) / [`to_json`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L210-L223) | [`to_csv`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L106) / [`to_json`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L119) | `export/nom_table` |
| [`read_json`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L188-L208) | [`read_json`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L111) | `load/nom_table` (вход из JSON) |
| [`find_elements`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L225-L251) | [`find_elements`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L128) | `calc/nom_calc_mass`, `elements`, `tmds` |
| [`assign`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L272-L401) | [`assign`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L161) | `assign/nom_assign` |
| [`noise_filter`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L425-L484) | [`noise_filter`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L258) | `noise/nom_noise_filter` |
| [`drop_unassigned`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L486-L506) | [`drop_unassigned`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L292) | `cleanup/nom_drop_unassigned` |
| [`merge_duplicates`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L508-L522) | [`merge_duplicates`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L301) | `merge/nom_merge_duplicates` |
| [`filter_by_C13`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L524-L573) | [`filter_by_C13`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L310) | `isotopes/nom_filter_by_c13`, внутри `tmds/nom_tmds_calc` |
| [`normalize`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L575-L606) | [`normalize`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L337) | `normalize/nom_normalize` |
| [`merge_isotopes`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L608-L635) | [`merge_isotopes`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L353) | `elements/nom_merge_isotopes` |
| [`calc_mass`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L651-L676) | [`calc_mass`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L375) | `calc/nom_calc_mass` |
| [`_calc_sign`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L678-L701) | [`_calc_sign`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L390) | `calc/nom_calc_error` (при `sign=None`) |
| [`calc_error`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L703-L747) | [`calc_error`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L403) | `calc/nom_calc_error` |
| [`__or__`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L753-L785) | [`__or__`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L432) | `compare/nom_set_op` (`op=or`) |
| [`__xor__`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L787-L805) | [`__xor__`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L460) | `compare/nom_set_op` (`op=xor`) |
| [`__and__`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L807-L839) | [`__and__`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L470) | `compare/nom_set_op` (`op=and`) |
| [`__add__`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L841-L850) | [`__add__`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L497) | `compare/nom_set_op` |
| [`__sub__`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L852-L887) | [`__sub__`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L502) | `compare/nom_set_op` (`op=sub`) |
| [`intens_sub`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L889-L936) | [`intens_sub`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L530) | `compare/nom_set_op` (`op=intens_sub`) |
| [`simmilarity`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L938-L998) | [`simmilarity`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L558) | `compare/nom_similarity` |
| [`brutto`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1004-L1036) | [`brutto`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L609) | `descriptors/nom_brutto` |
| [`cram`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1038-L1074) | [`cram`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L633) | `descriptors/nom_cram` |
| [`ai`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1076-L1107) | [`ai`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L654) | `descriptors/nom_ai` |
| [`cai`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1109-L1132) | [`cai`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L670) | `descriptors/nom_cai` |
| [`dbe_ai`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1134-L1157) | [`dbe_ai`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L684) | `descriptors/nom_dbe_ai` |
| [`dbe`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1159-L1182) | [`dbe`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L699) | `descriptors/nom_dbe` |
| [`dbe_o`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1184-L1202) | [`dbe_o`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L713) | `descriptors/nom_dbe_o` |
| [`dbe_oc`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1204-L1222) | [`dbe_oc`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L722) | `descriptors/nom_dbe_oc` |
| [`hc_oc`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1224-L1243) | [`hc_oc`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L731) | `descriptors/nom_hc_oc` |
| [`kendrick`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1245-L1264) | [`kendrick`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L742) | `descriptors/nom_kendrick` |
| [`nosc`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1266-L1302) | [`nosc`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L753) | `descriptors/nom_nosc` |
| [`mol_class`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1304-L1414) | [`mol_class`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L768) | `descriptors/nom_mol_class`, внутри `metrics/nom_mol_density` |
| [`get_mol_class`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1416-L1487) | [`get_mol_class`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L859) | `metrics/nom_mol_density` |
| [`get_dbe_vs_o`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1489-L1562) | [`get_dbe_vs_o`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L889) | `metrics/nom_dbe_vs_o` |
| [`get_squares_vk`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1564-L1643) | [`get_squares_vk`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L935) | `metrics/nom_vk_squares` |
| [`get_mol_metrics`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1645-L1694) | [`get_mol_metrics`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L981) | `metrics/nom_mol_metrics` |
| [`calc_all_metrics`](../../NOMspectra/NOMspectra/nomspectra/spectrum.py#L1696-L1721) | [`calc_all_metrics`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L1021) | `descriptors/nom_calc_all` |
| `head/tail/__len__/__getitem__/__repr__` | [тот же класс](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L1041) | — (API) |

### 4.4. `recal.py`

| NOMspectra | Порт | Стадия | Проверка |
|---|---|---|---|
| [`recallibrate`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L30-L91) | [`recallibrate`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L24) | `calibrate/nom_recalibrate` | `recallibrate(assign)` |
| [`ErrorTable`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L94-L453) | [`ErrorTable`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L65) | `calibrate/nom_error_table` | — |
| [`md_error_map`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L114-L172) | [`md_error_map`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L72) | внутри `massdiff_error` | `ErrorTable.massdiff_error` |
| [`fit_kernel`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L174-L226) | [`fit_kernel`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L108) | внутри всех `*_error` | все три `*_error` |
| [`kernel_density_map`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L228-L268) | [`kernel_density_map`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L147) | то же | то же |
| [`assign_error`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L270-L314) | [`assign_error`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L169) | `calibrate/nom_error_table` (`method=assign`) | `ErrorTable.assign_error` |
| [`massdiff_error`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L316-L349) | [`massdiff_error`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L197) | `method=mdm` | `ErrorTable.massdiff_error` |
| [`etalon_error`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L351-L413) | [`etalon_error`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L212) | `method=etalon` | `etalon_error` (в verify) |
| [`extrapolate`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L415-L440) | [`extrapolate`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L244) | внутри `assign_error` | `ErrorTable.assign_error` |
| [`show_error`](../../NOMspectra/NOMspectra/nomspectra/recal.py#L442-L450) | [`show_error`](../HumSpectra/mass_spectra/pipeline/nomspectra/recal.py#L258) | `plot/nom_figures` (`figures=["error"]`) | смоук-тест |

### 4.5. `diff.py`

| NOMspectra | Порт | Стадия | Проверка |
|---|---|---|---|
| [`assign_by_tmds`](../../NOMspectra/NOMspectra/nomspectra/diff.py#L30-L144) | [`assign_by_tmds`](../HumSpectra/mass_spectra/pipeline/nomspectra/diff.py#L66) | `tmds/nom_assign_by_tmds` | `assign_by_tmds` |
| [`Tmds`](../../NOMspectra/NOMspectra/nomspectra/diff.py#L147-L349) | [`Tmds`](../HumSpectra/mass_spectra/pipeline/nomspectra/diff.py#L146) | — | — |
| [`Tmds.calc`](../../NOMspectra/NOMspectra/nomspectra/diff.py#L189-L271) | [`Tmds.calc`](../HumSpectra/mass_spectra/pipeline/nomspectra/diff.py#L169) | `tmds/nom_tmds_calc` | `Tmds.calc` |
| [`Tmds.calc_by_brutto`](../../NOMspectra/NOMspectra/nomspectra/diff.py#L273-L302) | [`Tmds.calc_by_brutto`](../HumSpectra/mass_spectra/pipeline/nomspectra/diff.py#L212) | `tmds/nom_tmds_brutto` | `Tmds.calc_by_brutto` (verify) |
| [`Tmds.assign`](../../NOMspectra/NOMspectra/nomspectra/diff.py#L304-L349) | [`Tmds.assign`](../HumSpectra/mass_spectra/pipeline/nomspectra/diff.py#L220) | `tmds/nom_tmds_assign` | `Tmds.assign+calc_mass` |
| двойной цикл разностей (строки 237–252) | [`mass_diff_histogram`](../HumSpectra/mass_spectra/pipeline/nomspectra/diff.py#L28) | внутри `Tmds.calc` | `test_mass_diff_histogram_matches_naive_loop` |

### 4.6. `spectra.py` и `draw.py`

| NOMspectra | Порт | Использование |
|---|---|---|
| [`SpectrumList`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L33-L56) | [`NomSpectrumList`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L24) | `run_nom_batch` |
| [`read_csv`/`to_csv` папки](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L102-L139) | [`read_csv`/`to_csv`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L56) | batch |
| [`get_simmilarity`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L152-L186) | [`get_simmilarity`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L75) | `run_nom_batch` → `similarity.csv` |
| [`get_mol_metrics`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L188-L220) | [`get_mol_metrics`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L92) | batch |
| [`get_square_vk`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L222-L250) | [`get_square_vk`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L110) | `vk_squares.csv` |
| [`get_mol_density`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L252-L283) | [`get_mol_density`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L122) | `mol_density.csv` |
| [`draw_mol_density`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L285-L321) | [`draw_mol_density`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L135) | API (не стадия) |
| [`draw_simmilarity`](../../NOMspectra/NOMspectra/nomspectra/spectra.py#L323-L361) | [`draw_simmilarity`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectra.py#L156) | API (не стадия) |
| [`spectrum`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L30-L103) | [`spectrum`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L19) | `plot/nom_figures` |
| [`scatter`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L105-L200) | [`scatter`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L70) | `plot` (`figures=["scatter"]`) |
| [`scatter_density`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L202-L284) | [`scatter_density`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L134) | API |
| [`density`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L286-L354) | [`density`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L181) | `plot` (`density`) |
| [`density_2D`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L356-L417) | [`density_2D`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L228) | `plot` (`density_2d`) |
| [`vk`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L419-L460) | [`vk`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L258) | `plot` (`vk`) |
| [`show_error`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L462-L478) | [`show_error`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L280) | `plot` (`error`) |
| [`venn`](../../NOMspectra/NOMspectra/nomspectra/draw.py#L480-L529) | [`venn`](../HumSpectra/mass_spectra/pipeline/nomspectra/draw.py#L293) | API (нужен `matplotlib-venn`) |

### 4.7. Стадии: параметры и runners

| Стадия | Алгоритм | Параметры (pydantic) | Runner | `[NOM-SRC]` |
|---|---|---|---|---|
| `load` | `nom_table` | [`NomLoadParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L31) | [`NomLoadRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L85) | `read_csv` |
| `export` | `nom_table` | [`NomExportParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L252) | [`NomExportRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L115) | `to_csv/to_json` |
| `noise` | `nom_noise_filter` | [`NomNoiseFilterParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L54) | [`NomNoiseFilterRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L151) | `noise_filter` |
| `assign` | `nom_assign` | [`NomAssignParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L67) | [`NomAssignRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L162) | `assign` |
| `cleanup` | `nom_drop_unassigned` | [`NomBasicParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L94) | [`NomDropUnassignedRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L189) | `drop_unassigned` |
| `merge` | `nom_merge_duplicates` | `NomBasicParams` | [`NomMergeDuplicatesRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L201) | `merge_duplicates` |
| `isotopes` | `nom_filter_by_c13` | [`NomC13Params`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L103) | [`NomFilterByC13Runner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L213) | `filter_by_C13` |
| `normalize` | `nom_normalize` | [`NomNormalizeParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L109) | [`NomNormalizeRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L226) | `normalize` |
| `elements` | `nom_merge_isotopes` | `NomBasicParams` | [`NomMergeIsotopesRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L236) | `merge_isotopes` |
| `calc` | `nom_calc_mass` | `NomBasicParams` | [`NomCalcMassRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L248) | `calc_mass` |
| `calc` | `nom_calc_error` | [`NomCalcErrorParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L98) | [`NomCalcErrorRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L258) | `calc_error` |
| `calibrate` | `nom_error_table` | [`NomRecalParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L151) | [`NomErrorTableRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L273) | `ErrorTable` |
| `calibrate` | `nom_recalibrate` | `NomRecalParams` | [`NomRecalibrateRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L292) | `recallibrate` |
| `descriptors` | `nom_calc_all` + 12 одиночных | [`NomDescriptorsParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L114), [`NomMolClassParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L118) | [`NomCalcAllRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L313), [`_NomDescriptorRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L323) | `dbe`, `ai`, … |
| `metrics` | `nom_mol_metrics` | [`NomMetricsParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L123) | [`NomMolMetricsRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L361) | `get_mol_metrics` |
| `metrics` | `nom_mol_density` | [`NomDensityParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L129) | [`NomMolDensityRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L374) | `get_mol_class` |
| `metrics` | `nom_vk_squares` | [`NomSquaresParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L135) | [`NomVkSquaresRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L384) | `get_squares_vk` |
| `metrics` | `nom_dbe_vs_o` | [`NomDbeVsOParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L140) | [`NomDbeVsORunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L394) | `get_dbe_vs_o` |
| `tmds` | `nom_tmds_calc` | [`NomTmdsCalcParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L171) | [`NomTmdsCalcRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L414) | `Tmds.calc` |
| `tmds` | `nom_tmds_assign` | [`NomTmdsAssignParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L179) | [`NomTmdsAssignRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L427) | `Tmds.assign` |
| `tmds` | `nom_tmds_brutto` | [`NomTmdsBruttoParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L208) | [`NomTmdsBruttoRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L441) | `Tmds.calc_by_brutto` |
| `tmds` | `nom_assign_by_tmds` | [`NomAssignByTmdsParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L192) | [`NomAssignByTmdsRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L450) | `assign_by_tmds` |
| `compare` | `nom_set_op` | [`NomSetOpParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L212) | [`NomSetOpRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L466) | `or/and/sub/xor/intens_sub` |
| `compare` | `nom_similarity` | [`NomSimilarityParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L224) | [`NomSimilarityRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L490) | `simmilarity` |
| `plot` | `nom_figures` | [`NomPlotParams`](../HumSpectra/mass_spectra/pipeline/stages/nom_params.py#L236) | [`NomFiguresRunner`](../HumSpectra/mass_spectra/pipeline/stages/nom_runners.py#L501) | `draw.py` |

### 4.8. Контракты данных: `ctx.spectrum` vs `ctx.nom`, `ctx.formulas` vs таблица NOMspectra

**`ctx.spectrum`** — [`Spectrum`](../HumSpectra/mass_spectra/pipeline/core/data.py#L14):
профиль или центроид MS1, только два массива `mz` (возрастает, finite) и
`intensity` (>= 0) + `meta`; инварианты проверяются в `__post_init__`. Создаёт
`read`, читают `noise` и `peaks`; формулы и присваивание здесь не хранятся.
Это «сырой» сигнал: точек может быть десятки тысяч на скан.

**`ctx.nom`** — [`NomSpectrum`](../HumSpectra/mass_spectra/pipeline/nomspectra/spectrum.py#L48):
таблица пик-листа + `MetaData` (ключи в нижнем регистре, пробелы → `_`). Строка =
пик (включая неприписанные), а не формула. Колонки появляются стадиями
последовательно: `mass, intensity` (load) → `assign, charge, C, H, O, N, S*`
(assign) → `calc_mass, abs_error, rel_error` (calc) → `DBE, DBE-O, DBE_AI, CAI,
AI_nom, DBE-OC, H/C, O/C, class, CRAM_nom, NOSC, brutto, Ke, KMD` (descriptors).
`sha256()` = хэш таблицы + метаданных, поэтому `output_hash` шага чувствителен и
к метаданным (`sign`, `elems`, `noise filter`, …).

**`ctx.formulas`** — [`formula_metrics`](../HumSpectra/mass_spectra/pipeline/descriptors.py#L23)
+ `FORMULAS_COLUMNS` (27 колонок, [contracts.py](../HumSpectra/mass_spectra/pipeline/contracts.py#L22)):
строка = **итоговая формула**, `formula` уникальна и непустая, есть `charge,
theo_mz, mz_cal, err_ppm, n_candidates, SN, S34_check, elemental_class, AI, AI_mod, CRAM,
class_laszakovits, square`. Это контракт выхода `run_spectrum`, его читают
`build_qc`, `sample_descriptors`, dataset/paper.

Соответствие колонок (не 1:1):

| NOMspectra (`ctx.nom`) | HumSpectra (`ctx.formulas`) | Комментарий |
|---|---|---|
| `brutto` (строка «C24H23O12N») | `formula` | NOM-строка строится методом `brutto()`, порядок элементов C,H,O,N,S; в HumSpectra `formula` — ключ уникальности |
| `mass` (измеренная, ион) | `mz_cal` | в NOM `mass` — это m/z; нейтральная масса получается ионной поправкой |
| `calc_mass` (нейтральная) | `theo_mz` | `theo_mz = calc_mass − ion_shift(sign)`; отдельной колонки `calc_mass` в HumSpectra нет |
| `rel_error` | `err_ppm` | обе в ppm и одного знака, но NOM делит на измеренную массу, HumSpectra — на `theo_mz` |
| `abs_error` | — | в HumSpectra не хранится |
| `assign` (bool на пик) | `assigned` (bool на пик в `ctx.table`) | в `formulas` остаются только `final` |
| `charge` | `charge` | контракт v2: 0 у неприписанных, ≥1 у приписанных; NOM `charge_max` переносится в `AssignmentParams.charge_max` |
| `C13_peak` | `isotope = "13C"`, `parent` | разные представления изотопологов |
| `AI` → `AI_nom` | `AI` | **разные определения**: NOM = `DBE_AI/CAI` без клипа, HumSpectra клипует AI ≥ 0 и добавлен `AI_mod` |
| `CRAM` → `CRAM_nom` | `CRAM` | одинаковые условия Hertkorn, но разные имена — чтобы не смешивать происхождение |
| `Ke`, `KMD`, `class`, `NOSC`, `DBE*`, `H/C`, `O/C` | `square`, `class_laszakovits`, `elemental_class` | NOM: `class` = Laszakovits/Kellerman/Perminova, `square` нет; HumSpectra: `square` D01–D20, `elemental_class` CHO/CHON/CHOS/CHONS |
| — | `SN`, `n_candidates`, `S34_check` | шума (`noise`) в `formulas` нет — он в `ctx.table`/`ctx.peaks`; в NOM-таблице шума нет вовсе (он был отфильтрован), S34 не проверяется |
| — | `rel_intensity` | NOM нормирует интенсивность отдельным шагом |

Именно из-за `AI`/`CRAM` порт пишет `AI_nom`/`CRAM_nom` ([NOM-EXT]): обе семьи
могут оказаться в одном датасете (например, при hybrid-пайплайне), и одинаковые
имена скрыли бы, что определения разные.

#### 4.8.1. Обратный мост: `ctx.nom` → `ctx.formulas` / `ctx.spectrum`

Проверено 2026-12-07 на выходе `nomspectra_2026` (65 приписанных пиков):

- **`ctx.formulas` собирается и проходит `validate_formulas`.** Правила:
  фильтр `assign == True`; `formula = brutto`; `charge = charge` (у NOM есть
  колонка заряда); `theo_mz = calc_mass/charge − ion_shift`; `mz_cal = mass`;
  `err_ppm = (mz_cal − theo_mz)/theo_mz·1e6`;
  `rel_intensity`; остальные (`AI`, `AI_mod`, `CRAM`, `class_laszakovits`,
  `square`, `elemental_class`, `H/C`, `O/C`, `DBE*`, `NOSC`) — пересчитать
  `formula_metrics`, **не** брать `AI_nom`/`CRAM_nom` (в пробе `AI_nom = 0.43`
  против `AI = 0.00`). Обязательна дедупликация по `formula`.
- **`ctx.spectrum` собирается** как `Spectrum(mass, intensity)` — но это
  **центроидный** спектр: профиль и базовую линию NOM-таблица не хранит, поэтому
  стадии `noise`/`peaks` на нём бессмысленны и должны быть пропущены.
- **Не восстанавливается:** `noise`, `SN` (шум отфильтрован, в таблице его нет),
  `n_candidates` (NOM считает только флаг), `S34_check` (не проверялся),
  `isotope`/`parent` (есть только флаг `C13_peak` на мономерном пике). Для
  контракта они заполняются заглушками (`SN = NaN`, `n_candidates = 0`,
  `S34_check = ""`), из-за чего QC по ¹³C/³⁴S будет неполным.
- `err_ppm` и `rel_error` связаны точно: `err_ppm = rel_error · mass/theo_mz`
  (проверено, расхождение ~1e-16 ppm); прямое `rel_error` отличается на ~1e-7 ppm
  из-за знаменателя.

Обратное направление (нужно для hybrid «classic → NOM») тоже однозначно:
`T_nom` = таблица `ctx.table` с колонками `mass = mz_cal`, `intensity`,
`assign`, `C..S`, `charge = 1`, `calc_mass = theo_mz + ion_shift`,
`rel_error = err_ppm · theo_mz/mass`, `brutto = formula`; после этого работают
NOM-дескрипторы/метрики. Часть этого моста уже реализована в
[`bridge.py`](../HumSpectra/mass_spectra/pipeline/nomspectra/bridge.py)
(`nom_descriptors_from_formulas`, `formulas_from_nom`) и используется стадией
`descriptors/nomspectra_metrics` (см. §11.3).

---

## 5. Рецепты (цельные pipeline)

### `nomspectra_2026` — как `load_and_calculate`

```
load/nom_table → noise/nom_noise_filter → assign/nom_assign
→ cleanup/nom_drop_unassigned → normalize/nom_normalize
→ descriptors/nom_calc_all
→ metrics/nom_mol_metrics → metrics/nom_mol_density → metrics/nom_vk_squares
→ metrics/nom_dbe_vs_o → plot/nom_figures → export/nom_table
```

Параметры — значения NOMspectra по умолчанию: `force=1.5`, `rel_error=0.5 ppm`,
`sign=-`, `charge_max=1`, `normalize=sum`, метрики `weight`, квадраты `weight`.
Результат: таблица с колонками NOMspectra (`mass, intensity, assign, charge, C, H,
O, N, S, calc_mass, abs_error, rel_error, DBE, DBE-O, DBE_AI, CAI, AI_nom, DBE-OC,
H/C, O/C, class, CRAM_nom, NOSC, brutto, Ke, KMD`), `formulas/*.csv`, `peaks/*.json`,
`qc/*.json`, PNG-рисунки. Имена `AI_nom`/`CRAM_nom` — намеренное отличие от
оригинала (см. §4.8 и §7).

### `nomspectra_tmds_2026` — как `docs/examples/tmds`

```
load → assign → tmds/nom_tmds_calc → tmds/nom_tmds_assign → tmds/nom_assign_by_tmds
→ cleanup/nom_drop_unassigned → normalize → descriptors → metrics×4 → plot → export
```

Важно: **фильтр шума и `drop_unassigned` стоят после TMDS**. TMDS по умолчанию
(`c13_filter=True`) опирается на ¹³C-сателлиты (+1.003355 Да, ≈1 % от
мономерного пика); фильтр шума их вырезает, и TMDS получает единицы пиков.
Проверено на `sample1.txt`: `nomspectra_2026` → 3 618 формул,
`nomspectra_tmds_2026` → 6 039 формул (+2 421).

### `nomspectra_recal_2026` — как `docs/examples/recallibration` (`how='assign'`)

```
load → noise → calibrate/nom_recalibrate (method=assign, ppm=3, reassign=True)
→ cleanup → normalize → descriptors → metrics×4 → plot → export
```

`method` можно переопределить на `mdm` (карта разностей масс) или `etalon`
(эталонный спектр; `etalon=<путь>`), а `assign_params` в `NomRecalParams` задаёт
повторное приписывание после сдвига масс.

### Пропуск стадий

Шаг можно не включать в рецепт или выключить (`enabled=False`): движок выполнит
любой список, а [`check_pipeline`](../HumSpectra/mass_spectra/pipeline/stages/dependencies.py)
до запуска проверит `requires`/`provides` и финальные артефакты. В NOM-рецептах
безопасно пропускать `noise`, `cleanup`, `merge`, `normalize`, `elements`,
`calibrate`, `metrics`, `plot`, `export` — при условии, что остаются `load`,
`assign` и (если нужны метрики/дескрипторы) соответствующие стадии. Пропуск
`load`/`assign`/`descriptors`/`metrics` там, где они нужны, даёт
`DependencyError` с подсказкой. Подробнее — README §7.11.

---

## 6. Проверка паритета

```bash
python scripts/verify_nomspectra_port.py                       # синтетика
python scripts/verify_nomspectra_port.py --data ../NOMspectra/NOMspectra/tests/sample1.txt
python scripts/verify_nomspectra_port.py --json report.json
```

Скрипт сравнивает `nomspectra` (установленную 1.0.0 или клон репозитория 1.0.1,
который подхватывается через `sys.path`) и порт: 51 проверка, включая сквозной
рецепт против ручной цепочки оригинала и проверку имён `AI_nom`/`CRAM_nom`.

Фактический результат (2026-12-07, Python 3.12, `sample1.txt`, 13 374 пика):

```
итого: 50 проверок, ok 50, пропущено 0, расхождений 0
```

Машинный отчёт: [`docs/nomspectra_parity_report_2026-12-07.json`](nomspectra_parity_report_2026-12-07.json)
(50 записей `ok` с маркерами `[NOM-SRC]`).

Те же проверки в pytest:

```bash
python -m pytest tests/test_nomspectra_port.py tests/test_nomspectra_parity.py -q
```

`test_nomspectra_parity.py` целиком помечен `importorskip("nomspectra")` — без
оригинала модуль пропускается, независимые тесты переноса остаются.

---

## 7. Осознанные отличия от оригинала

Все отличия либо не меняют результат (проверено паритетом), либо добавляют
платформенную обвязку.

1. **`mass_diff_histogram` вместо двойного цикла** (`diff.py:237–252`,
   `285–298`). Алгоритм O(n²) заменён блочным расчётом (память O(chunk·n)).
   Кратности и значения совпадают: проверено
   `test_mass_diff_histogram_matches_naive_loop` и `Tmds.calc` паритетом. Мёртвый
   код `diff.py:254–256` (набор `value_zero` из 300 000 значений, никуда не
   попадающий) не переносился — маркер `[NOM-DEAD]`.
2. **`assign_by_tmds`**: внешний цикл по TMDS сохранён (важен порядок «первая
   разность выигрывает»), внутренний поиск ближайшего пика векторизован;
   `tqdm`-прогресс убран. Результат сверен на срезе 1 200 пиков.
3. **`brutto_gen`**: кэш `lru_cache` по порядку элементов (в оригинале
   `frozendict`-ключ нечувствителен к порядку, из-за чего порядок колонок зависел
   от истории вызовов); возвращается копия, чтобы вызывающий код не портил кэш.
   Таблица изотопов переиспользуется из `mass_spectra/brutto/element_table.csv`.
4. **Валидация параметров**: диапазоны элементов, взаимоисключение
   `rel_error`/`abs_error`, `0 < quantile < 1` и т. п. проверяются pydantic до
   запуска. В оригинале некорректные значения приводили к пустым таблицам или
   `IndexError`. Случай «оба None» в `assign` (оригинал молча берёт 0.5 ppm)
   заменён явным значением по умолчанию `rel_error=0.5`.
5. **Ошибки вместо тихих падений на уровне стадий**:
   `metrics/nom_dbe_vs_o` при нехватке точек пишет `{"error": ...}` в
   `ctx.meta["nom_dbe_vs_o"]` и не валит прогон (в оригинале `curve_fit` падает);
   `plot/nom_figures` пропускает сбойный рисунок и фиксирует его в
   `StepResult.metrics`. При этом `NomSpectrum.get_dbe_vs_o` как метод ведёт себя
   ровно как оригинал (падает), паритет проверен через `check_try`.
6. **`ErrorTable.assign_error`**: параметр `brutto_dict=None` вместо mutable
   default (значения те же: `C 4–29, H 4–59, O 0–19`).
7. **`Tmds.assign`**: `max_num` сохраняет оригинальное `loc[:max_num]`
   (`max_num + 1` строк) — это поведение зафиксировано в docstring и тесте.
8. **`AI_nom`/`CRAM_nom` ([NOM-EXT])**: колонки NOM-дескрипторов `AI` и `CRAM`
   переименованы с суффиксом `_nom`, чтобы их нельзя было спутать с `AI`/`CRAM`
   из `pipeline.descriptors.formula_metrics` (у NOM AI не клипуется и может быть
   отрицательным; см. §4.8). Внутренние правила `mol_class` переведены на
   `AI_nom`; `get_mol_metrics` возвращает метрики `AI_nom`/`CRAM_nom`. Паритет
   проверяется с выравниванием имён (`_nom_columns` в
   [`scripts/verify_nomspectra_port.py`](../scripts/verify_nomspectra_port.py)).
9. **Табличные входы ([NOM-EXT])**: `load/nom_table` читает не только CSV, но и
   TXT/TSV/XLSX/XLS, разделитель определяется автоматически, колонки `m/z`/`I`/…
   приводятся к `mass`/`intensity` (`auto_mapper`). Реализация — общий
   [`pipeline/tables.py`](../HumSpectra/mass_spectra/pipeline/tables.py), не
   привязанный к NOMspectra; `NomSpectrum.read_csv` оставлен как точный порт.
10. **Зависимости стадий ([STAGE-DEPS])**: платформа проверяет `requires/provides`
    до запуска ([`stages/dependencies.py`](../HumSpectra/mass_spectra/pipeline/stages/dependencies.py)),
    поэтому пропуск стадии даёт `DependencyError` с подсказкой, а не `KeyError`.
    QC стал адаптивным: отсутствующие колонки необязательных стадий дают нули.
11. **Платформенная обвязка**: `ctx.nom`, `NomSpectrum.sha256()`,
    `build_nom_qc` (QC в контракте HumSpectra + поля NOMspectra), запись
    `run/spectrum/step/artifact` в `provenance.sqlite`, `replay` для рецептов
    `nomspectra_*` (`replay.py`), CLI `nom-run`/`nom-batch`.
12. **Не переносилось**: GUI NOMspectra (`gui*.py`, `qt_design/`) — вне задачи;
    `notebooks/` и `docs/` оригинала; `spectrum.Spectrum.__main__`.
13. **Мост формул и NOM-дескрипторов ([NOM-EXT])**:
    [`bridge.py`](../HumSpectra/mass_spectra/pipeline/nomspectra/bridge.py) —
    `nom_descriptors_from_formulas` (NOM-колонки прямо по `C,H,O,N,S` без
    `ctx.nom`), `formulas_from_nom` (обратный мост) и `error_table_to_model`
    (карта ошибок NOM → `CalibrationModel` с обратным знаком). Первые два
    используются стадией `descriptors/nomspectra_metrics`, третий —
    `calibrate/nomspectra_error`; значения сверены с NOMspectra.

---

## 8. Ограничения

- **Вход — таблица пиков** (CSV/TXT/TSV/XLSX/XLS с `mass`, `intensity`; колонки
  `m/z`/`I` распознаются автоматически), а не mzML. Для профильного mzML
  остаётся `classic_2026`/`recommended_2026`; связать оба мира можно, выгрузив
  пики `classic_2026` (`peaks/*.csv`) и подав их в `load/nom_table`
  (колонка `mz_cal` → `mass`).
- **Excel `.xls`** (старый формат) требует `xlrd`; `.xlsx` работает через
  `openpyxl` из `install_requires`.
- **Web-интерфейс** HumSpectra поддерживает три семейства рецептов: mzML/`.d`
  (classic/recommended), таблицы пиков (`peaks_table_2026`) и NOMspectra
  (`nomspectra_*`). NOM-алгоритмы по-прежнему не входят в **общий** конструктор
  mzML-пайплайна: они требуют `ctx.nom`, и для смешивания нужен мост
  `ctx.peaks → ctx.nom` (см. §11).
- **TMDS** требует достаточно богатого спектра: при `p=0.2` на синтетике из
  ~200 пиков разностей не остаётся; для малых спектров уменьшайте `p`
  (override `tmds.nom_tmds_calc.p`) или используйте `c13_filter=False`.
- **`get_dbe_vs_o`** наследует ограничение оригинала: если для какого-то `nO`
  в диапазоне нет пиков, `curve_fit` получает NaN.
- **`plot`** зависит от matplotlib/seaborn; `venn` — от `matplotlib-venn`
  (не входит в `install_requires`).
- Рекурсивные `run_nom_batch`-сводки (`similarity.csv`, `mol_density.csv`,
  `vk_squares.csv`) считаются по сохранённым `peaks/*.csv`, то есть повторно
  вызывают `calc_all_metrics`; для больших серий это заметно по времени.

---

## 9. Лицензия

NOMspectra распространяется под **GPLv3** (см.
[`LICENSE.txt`](../../NOMspectra/NOMspectra/LICENSE.txt)). Код порта — производная
работа (построчный перенос алгоритмов и выражений), поэтому пакет
`HumSpectra/mass_spectra/pipeline/nomspectra/` наследует GPLv3. При публикации
HumSpectra с этим пакетом нужно соблюдать требования GPLv3 (распространение
исходников, сохранение уведомлений, отсутствие дополнительных ограничений).
Если HumSpectra должна остаться на другой лицензии, этот пакет следует вынести в
отдельный GPLv3-дистрибутив и подключать опционально.

---

## 10. Чек-лист переноса

- [x] каждый модуль NOMspectra имеет модуль-аналог в порту;
- [x] каждый метод `Spectrum`/`Tmds`/`ErrorTable` имеет маркер `[NOM-SRC]`;
- [x] все части доступны отдельно (методы/функции + стадии);
- [x] цельные pipeline: 3 рецепта + `run_nom_spectrum` + `run_nom_batch`;
- [x] параметры стадий — pydantic, без «глобальных дефолтов»;
- [x] провенанс, артефакты, replay;
- [x] паритет с оригиналом: 51/51 проверок, 0 расхождений;
- [x] `AI`/`CRAM` помечены `_nom` и задокументированы (§4.8, §7.8);
- [x] табличные входы CSV/TXT/TSV/XLSX/XLS (§7.9, `pipeline/tables.py`);
- [x] пропуск стадий и проверка зависимостей (§5, `stages/dependencies.py`);
- [x] web: табличный рецепт `peaks_table_2026` и отдельные `nomspectra_*` (§11);
- [x] единый NOM-набор дескрипторов в общем конструкторе — `descriptors/nomspectra_metrics` (§11.3);
- [x] калибровка NOMspectra до assign — `calibrate/nomspectra_error` (§11.4);
- [x] нативное TMDS-приписывание — `assign/tmds`, `assign/tmds_auto` (§11.5);
- [x] тесты: независимые + паритетные + входы + зависимости + web + дескрипторы + калибровка;
- [x] ссылки и маркеры (этот документ);
- [ ] лицензионное решение по GPLv3 (см. §9) — за владельцем репозитория.

---

## 11. Web-интерфейс и алгоритмы NOMspectra для общего конструктора

### 11.1. Что добавлено в web

| Рецепт | Вход | Что заменяет/делает |
|---|---|---|
| `classic_2026`, `recommended_2026` | mzML/`.d` | как раньше: convert → read → noise → peaks → … |
| `peaks_table_2026` | CSV/TXT/TSV/XLSX/XLS | стадия [`load/peak_table`](../HumSpectra/mass_spectra/pipeline/stages/catalog.py#L18) читает готовые пики в `ctx.spectrum`/`ctx.peaks`, поэтому `convert/read/noise/peaks` **пропущены**; далее library → calibrate → assign → isotopes → cleanup ×4 → descriptors |
| `peaks_table_nom_2026` | CSV/TXT/TSV/XLSX/XLS | то же, но `descriptors/nomspectra_metrics`: базовые дескрипторы + NOM-колонки (`AI_nom`, `CRAM_nom`, `Ke`, `KMD`, `class_nom`, `brutto`) |
| `classic_nomcal_2026`, `peaks_table_nomcal_2026` | mzML/`.d` или таблица | `calibrate/nomspectra_error`: калибровка NOMspectra (`ErrorTable`) **до** assign, по сырым пикам |
| `classic_tmds_2026`, `peaks_table_tmds_2026` | mzML/`.d` или таблица | `assign/nearest` → `assign/tmds`: нативное TMDS-обогащение (§11.5) |
| `classic_tmds_auto_2026`, `peaks_table_tmds_auto_2026` | mzML/`.d` или таблица | `assign/tmds_auto`: nearest + TMDS одной стадией |
| `nomspectra_2026` | таблица пиков | отдельный NOMspectra-пайплайн (`run_nom_batch`) |
| `nomspectra_tmds_2026` | таблица пиков | NOMspectra + TMDS |
| `nomspectra_recal_2026` | таблица пиков | NOMspectra + `ErrorTable`/`recalibrate` |

Список рецептов — [`app.py::_RECIPE_CATALOG`](../HumSpectra/mass_spectra/pipeline/web/app.py#L64),
диспетчеризация заданий — [`_run_job`](../HumSpectra/mass_spectra/pipeline/web/app.py#L400):
`classic → run_batch`, `table → run_table_batch`, `nom → run_nom_batch`.
`/api/scan` теперь возвращает и таблицы (`is_table`, `format`), `/api/recipes` —
`kind` (`classic`/`table`/`nom`), конструктор проверяет семейство шагов
(`_validated_pipeline`): нельзя смешать `nom_*` с mzML-рецептом и наоборот.
Бланк и группы доступны только для classic (для табличного входа бланк
считается через `process_table_blank` в Python API).

Артефакты web-задания одинаковы для всех семейств: `peaks/`, `formulas/`,
`qc/`, `summary_qc.csv`, `summary_descriptors.csv` (+ `statistics.csv` при двух
группах), ZIP для скачивания.

### 11.2. Алгоритмы NOMspectra: что можно добавить в общий конструктор

Все 37 алгоритмов NOMspectra работают с `ctx.nom`; «просто добавить» их в
mzML-конструктор нельзя. Ниже — классификация. «Мост» — заполнение `ctx.nom`
из `ctx.peaks`/`ctx.table`; для дескрипторов он уже реализован в упрощённом
виде: [`nom_descriptors_from_formulas`](../HumSpectra/mass_spectra/pipeline/nomspectra/bridge.py)
считает NOM-колонки прямо по формулам (см. §11.3), поэтому
`descriptors/nomspectra_metrics` доступен в общем конструкторе уже сейчас.
Остальным алгоритмам нужен полный мост `ctx.nom` (и «обратный мост»
`nom_to_table` для тех, что меняют модель данных).

| Стадия | Алгоритм | Роль | В общий конструктор |
|---|---|---|---|
| `load` | `nom_table` | чтение CSV/TXT/TSV/XLSX (NOM-формат) | **NOM-only** — в общем уже есть `load/peak_table` |
| `export` | `nom_table` | сохранение NOM-таблицы | **NOM-only** — в общем сохраняет `formulas` |
| `noise` | `nom_noise_filter` | отсечение по интенсивности/квантилю | после моста; для профиля не нужен (пики уже извлечены) |
| `assign` | `nom_assign` | формула по массе + заряд | после моста **и** обратного моста: заменяет модель `ctx.table` на `ctx.nom` |
| `cleanup` | `nom_drop_unassigned` | оставить приписанные | после моста |
| `merge` | `nom_merge_duplicates` | слияние по `calc_mass` | после моста |
| `isotopes` | `nom_filter_by_c13` | флаг ¹³C-сателлита | после моста (доп. флаг) |
| `normalize` | `nom_normalize` | sum/max/median/mean | после моста |
| `elements` | `nom_merge_isotopes` | `C_13 → C` | после моста |
| `calc` | `nom_calc_mass` | точная масса по формуле | после моста |
| `calc` | `nom_calc_error` | `abs_error`/`rel_error` | после моста |
| `calibrate` | `nom_error_table` | карта ошибок assign/MDM/etalon | **реализовано** как `calibrate/nomspectra_error` (pre-assign, §11.4); полный вариант — после моста |
| `calibrate` | `nom_recalibrate` | применить карту + reassign | после полного моста (требует `ctx.nom`; NOM-рецепт `nomspectra_recal_2026`) |
| `descriptors` | `nom_calc_all` | все NOM-дескрипторы | **additive**; реализовано как `descriptors/nomspectra_metrics` (см. §11.3): `AI_nom`, `CRAM_nom`, `Ke`, `KMD`, `class_nom`, `brutto` |
| `descriptors` | `nom_dbe`, `nom_dbe_o`, `nom_dbe_oc`, `nom_dbe_ai`, `nom_cai`, `nom_ai`, `nom_cram`, `nom_hc_oc`, `nom_kendrick`, `nom_nosc`, `nom_brutto`, `nom_mol_class` | отдельные дескрипторы | **additive** после полного моста (в общем уже доступен объединённый набор) |
| `metrics` | `nom_mol_metrics`, `nom_mol_density`, `nom_vk_squares`, `nom_dbe_vs_o` | средние, классы, квадраты, DBE(nO) | **additive** после моста (в qc/артефакты) |
| `tmds` | `nom_tmds_calc`, `nom_tmds_assign`, `nom_tmds_brutto`, `nom_assign_by_tmds` | TMDS и дозапись формул | **реализовано нативно** как `assign/tmds` и `assign/tmds_auto` (§11.5), без `ctx.nom` |
| `compare` | `nom_set_op`, `nom_similarity` | операции над спектрами, сходство | **аналитика** после моста (нужен второй спектр) |
| `plot` | `nom_figures` | PNG-рисунки | **additive** после моста |

Итого: **2** алгоритма NOM-only (`load`, `export`), **2** аналитических
(`compare` — 2), **18** additive (дескрипторы 13, метрики 4,
рисунки 1), **11** — замены/фильтры, требующие моста и обратного моста
(assign, calibrate ×2, cleanup, isotopes, merge, normalize, elements, calc ×2,
noise); TMDS-4 реализованы нативно (`assign/tmds*`, §11.5).

Рекомендуемый порядок внедрения в общий конструктор:

1. мост `load/nom_from_peaks` (`ctx.peaks/table → ctx.nom`) — без него остальные
   NOM-алгоритмы не работают в classic/table-пайплайне;
2. additive-группа: `descriptors/nom_*` (**частично реализовано** —
   `nomspectra_metrics`, §11.3), `metrics/nom_*`, `plot/nom_figures`;
3. аналитика: `tmds/*`, `compare/*` (результаты в qc/артефакты);
4. замены: `assign/nom_assign`, `calibrate/nom_*`, фильтры — только после
   обратного моста и явного выбора, какая модель данных главная (`ctx.table`
   или `ctx.nom`).

Сейчас в общий конструктор уже добавлены единый `descriptors/nomspectra_metrics`
(§11.3), `calibrate/nomspectra_error` — калибровка NOMspectra до assign
(§11.4) и нативные `assign/tmds`/`assign/tmds_auto` (§11.5). Остальные
NOM-алгоритмы доступны внутри отдельных NOM-рецептов; для их переноса в общий
конструктор нужен полный мост и решение по модели данных.

### 11.3. Реализовано: `descriptors/nomspectra_metrics`

Стадия-обёртка над [`nom_descriptors_from_formulas`](../HumSpectra/mass_spectra/pipeline/nomspectra/bridge.py):

- вход — `ctx.formulas` (если их нет, строятся `formula_metrics` из `ctx.table`,
  как в `formula_metrics`); выход — те же формулы + NOM-колонки;
- считает `calc_mass → dbe_ai → cai → ai → cram → kendrick → mol_class →
  brutto` на временном `NomSpectrum`, поэтому значения совпадают с
  `NomSpectrum.calc_all_metrics` (сверка в `tests/test_nom_descriptors.py`);
- параметры: `mol_class` (`kellerman`/`perminova`/`laszakovits`), флаги
  `add_ai`/`add_cram`/`add_kendrick`/`add_class`/`add_brutto`;
- `qc["nom_descriptors"]` получает `mean_AI_nom`, `mean_CRAM_nom`, `mean_Ke`,
  `mean_KMD` и распределение `classes`;
- рецепт `peaks_table_nom_2026` (web: «таблица пиков + NOM-дескрипторы»);
- в конструкторе web `nomspectra_metrics` — альтернатива `formula_metrics` в
  стадии `descriptors` для classic и table.

### 11.4. Реализовано: `calibrate/nomspectra_error` (калибровка до assign)

Стадия-обёртка над `ErrorTable` NOMspectra для общего конструктора:

- вход — `ctx.peaks` (сырые m/z/intensity; опционально `SN >= calib_sn`);
- методы: `assign` (`ErrorTable.assign_error` — собственная библиотека NOM),
  `mdm` (`massdiff_error`), `etalon` (`etalon_error` по таблице-эталону);
- мост [`error_table_to_model`](../HumSpectra/mass_spectra/pipeline/nomspectra/bridge.py)
  переводит карту `mass → ppm` в `CalibrationModel`: `predict(mz) = -ppm`
  (NOM хранит поправку `mass_new = mass·(1+ppm·1e-6)`, HumSpectra применяет
  `mz_cal = mz/(1+p·1e-6)`);
- пишет `peaks["calib_ppm"]`, `peaks["mz_cal"]`, `ctx.calibration` с отчётом
  `kind="nomspectra_error"` (`method`, `bins`, `rms`, `ppm_median`, `corr_median`);
- fallback при вырожденном KDE (`LinAlgError`/NaN/мало точек): `median` —
  постоянная поправка по медиане ошибки приписывания (только `assign`), `none` —
  без поправки, `error` — пробросить исключение;
- параметры: `method`, `ppm`, `brutto_dict`, `mode` (None → sign из library),
  `quart`, `etalon`, `calib_sn`, `min_points`, `min_bins`, `fallback`,
  `extrapolate` (`clip`/`linear`);
- рецепты `classic_nomcal_2026`, `peaks_table_nomcal_2026`; в web-конструкторе —
  вариант `calibrate` для classic и table;
- тесты: `tests/test_nom_calibration.py` (знак модели, совпадение с
  `recallibrate`, порядок «calibrate до assign», fallback, web-задание).

Ограничение: это калибровка **до** приписывания; полный NOM-сценарий
«assign → recalibrate → assign» остаётся в `nomspectra_recal_2026` и требует
варианта B (обратный мост + reassign). Бланк: `peaks_table_nomcal_2026`
поддерживает `run_table_batch(..., blank=...)`; `classic_nomcal_2026` в web —
нет (NOM-калибровка не использует `reference_offset`).

### 11.5. Реализовано нативно: `assign/tmds` и `assign/tmds_auto`

[`tmds.py`](../HumSpectra/mass_spectra/pipeline/tmds.py) — новое TMDS-приписывание
HumSpectra, не импортирует `nomspectra`; принципы NOM `Tmds.calc/assign` и
`assign_by_tmds` сохранены, но расчёт идёт в нейтральной массе:

```text
M = (mz + shift) * z
theo_mz = M_formula / z - shift
```

- разности TMDS и ¹³C-фильтр не зависят от заряда; C13-фильтр — только по массе
  (`mz + 1.003355/z`), без проверки интенсивности;
- неприписанный пик проверяется для `z = 1…charge_max`; выбирается лучший ppm,
  при равенстве — меньший z;
- `max_anchors` ограничивает число якорей (сильнейшие по интенсивности);
- `formulas` уникальны по `(formula, charge)`; `mark_duplicates` — по той же паре;
- `assign/tmds` — обогащение (`requires table`); `assign/tmds_auto` — nearest +
  TMDS (`requires peaks/library/cho`);
- рецепты: `classic_tmds_2026`, `peaks_table_tmds_2026` (nearest→tmds),
  `classic_tmds_auto_2026`, `peaks_table_tmds_auto_2026` (одной стадией);
- `qc["tmds"]`: `status`, `anchors_used`, `tmds`, `added`, `c13_filtered`,
  `fallback`, распределение зарядов;
- тесты: [`test_tmds_native.py`](../tests/test_tmds_native.py).
