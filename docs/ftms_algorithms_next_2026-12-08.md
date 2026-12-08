# Следующие 5 алгоритмов: статус и решения

Дата: 2026-12-08. Первая пятёрка из P0-списка:

1. `peaks.wavelet`
2. `peaks.baseline`
3. `assign.chofit`
4. `assign.consensus`
5. `assign.isotope_scored`

## 1. Статус

| Алгоритм | Сложность | Статус | Что сделано |
|---|---|---|---|
| `peaks.baseline` | низкая | **реализован** | `baseline/lower_envelope`: rolling lower envelope + ALS; параметры `window_da/quantile/lam/p/iterations` |
| `peaks.wavelet` | низкая–средняя | **реализован** | Ricker CWT, локальные максимумы по масштабам, слияние кандидатов, параболический центроид |
| `assign.chofit` | средняя | **не начат** | нужен порт CHOFIT/адаптер |
| `assign.consensus` | высокая | **не начат** | нужен candidate-level API |
| `assign.isotope_scored` | высокая | **не начат** | нужны теоретические изотопные паттерны и scoring |

## 2. Что уже добавлено

### `peaks.baseline`

- файл `pipeline/baseline.py`;
- карточка `baseline/lower_envelope`;
- стадия ставится **после `read`, до `noise`**;
- `rolling`: нижний конверт по окнам `window_da`, квантиль `quantile`;
- `asls`: asymmetric least squares (`lam`, `p`, `iterations`);
- вычитает baseline, клипует отрицательные значения, пишет `baseline_median` и `removed_fraction`;
- рецепт `wavelet_2026` использует `rolling` baseline.

### `peaks.wavelet`

- файл `pipeline/peaks_wavelet.py`;
- карточка `peaks/wavelet`;
- Ricker CWT по масштабам `1..max_scale`;
- локальные максимумы `|CWT| ≥ sn·noise`;
- слияние кандидатов в пределах `merge_points`;
- параболический центроид по трём точкам;
- выход — те же колонки, что у `local_max_parabola`: `mz, intensity, noise, SN, apex`;
- рецепт `wavelet_2026`: `read → baseline → noise → wavelet → …`.

### Тесты

`tests/test_baseline_wavelet.py` — 4 теста:

- rolling baseline убирает постоянную подложку;
- wavelet находит три гауссовых пика;
- ALS возвращает конечную кривую;
- сквозной `wavelet_2026` на синтетическом `cho_easy` даёт пики и калибровку.

## 3. `assign.chofit` — средняя сложность

CHOFIT (Green & Perdue, 2015) — быстрый комбинаторный поиск формул: перебирает C/H/O/N/S в заданных диапазонах, часть элементов определяет по масс-балансу, а не полным перебором.

Что нужно решить:

1. **Библиотека.** Использовать наш `formula_library` (CHONS, правила) или собственную CHOFIT-генерацию с другими правилами?
2. **Заряд.** CHOFIT в оригинале работает с ионами; у нас `charge` уже есть в контракте v2. Нужно определить, перебирать ли `z=1..charge_max` или только z=1.
3. **Изотопы.** CHOFIT сам по себе не проверяет ¹³C/³⁴S; это отдельный scorer. Нужно ли включать isotope filter внутрь CHOFIT или оставить композицию.
4. **Контракт.** CHOFIT должен выдавать один `formula` на пик или top-N кандидатов? Для consensus нужен top-N.

Оценка: **1–2 дня** на порт + тесты, если использовать текущую библиотеку и один кандидат. Top-N — ещё +1–2 дня.

## 4. `assign.consensus` — высокая сложность, требует решений

Консенсус нельзя сделать «поверх» текущего `assign_nearest`, потому что он возвращает только одну формулу. Нужен промежуточный слой:

```
peaks → candidates (top-N: formula, err_ppm, isotope_score, source)
      → voters (nearest/CHOFIT/NOM/MFAssignR)
      → score/voте → final formula + confidence
```

Решения:

1. **Кто голосует.** `nearest`, `chofit`, `nom_assign`, `mfassignr`, `corems`? Каждый — отдельный adapter.
2. **Что голосует.** Формула, `(formula, charge)`, или формула+изотопный паттерн.
3. **Веса.** Равные, по ошибке массы, по ¹³C-подтверждению, по числу кандидатов?
4. **Порог.** Что делать, если консенсуса нет: `nearest` с флагом `low_confidence`, `no assignment`, или несколько кандидатов?
5. **Контракт.** Новые колонки `assign_confidence`, `assign_n_votes`, `assign_sources` — это изменение `FORMULAS_COLUMNS`/`CONTRACTS_VERSION`.
6. **QC.** Считать долю консенсусных формул, расхождения между методами, влияние на 13C.

Оценка: **3–5 дней** после candidate API.

## 5. `assign.isotope_scored` — высокая сложность, требует решений

Сейчас `isotopes.delta_mass` только помечает ¹³C/³⁴S после приписывания. Скоринг должен работать **до** финального выбора формулы.

Нужно:

1. **Теоретические паттерны** для ¹³C, ¹⁵N, ³⁴S, ¹⁸O (и, возможно, Cl/Br для PFAS).
2. **Разрешение/видимость:** при каком S/N и разрешении сателлит считается видимым; как учитывать перекрытие изотопных кластеров.
3. **Заряд:** `+1.003355/z`; для z>1 паттерн сжимается.
4. **Scoring:** likelihood/ratio score, penalty за отсутствие обязательного сателлита, бонус за подтверждение.
5. **Интеграция:** scorer возвращает `isotope_score` для кандидата; его использует `consensus` или `chofit`.
6. **Контракт:** `isotope_score` может быть внутренним полем candidate-таблицы, не обязательно в `formulas`.

Оценка: **3–5 дней** после candidate API.

## 6. Рекомендуемый порядок

1. **`assign.chofit`** — можно делать сразу, без изменения контракта, если выдавать один кандидат.
2. **Candidate API** (`assign.candidates`): top-N формул на пик, `err_ppm`, `n_candidates`, `source`.
3. **`assign.isotope_scored`** — как scorer кандидатов.
4. **`assign.consensus`** — как комбинация voters + isotope score.
5. **Контракт v3** — только после того, как станет ясно, какие поля нужны в `formulas`.

## 7. Что легко, а что нет

| Легко | Требует решений |
|---|---|
| baseline (rolling/ALS) | выбор дефолта и окна для 1e6 точек |
| wavelet CWT | масштабы, слияние, порог; сравнение с local_max |
| CHOFIT-порт | библиотека, заряд, top-N, изотопы |
| — | consensus: voters, weights, confidence, contract |
| — | isotope_scored: паттерны, видимость, заряд, scoring |

Текущий итог: **2 из 5 реализованы**, 1 средний, 2 требуют сначала candidate API и решения по контракту.
