# Приписывание молекулярных формул FT-ICR MS для DOM: библиотеки и новые алгоритмы

Дайджест по состоянию на 23.11.2026. Уклон — растворённое органическое вещество (DOM),
гуминовые/гуминоподобные вещества, природное органическое вещество (NOM). Ссылки — на
исходные статьи, репозитории и документацию.

## 1. Коротко: что реально нового в 2024–2026

1. **От «одного пика — одной формулы» к работе на уровне набора спектров.**
   Формулы согласуются между всеми образцами серии, а не назначаются независимо в каждом
   спектре; выбирается наименее «неуверенный» вариант (Dewey et al., 2025).
2. **Калибровка без калибрантов.** Построение спектра разностей масс (mass difference
   spectrum) и его оптимизация дают ~80 ppb rms без опоры на известные m/z (Rodgers et al.,
   2025). Для DOM это снимает главный источник ошибок приписывания.
3. **Изотопная тонкая структура как арбитр.** Показано, что пары замещений типа
   N7 ↔ N1S1, N1S2 ↔ N5 дают одинаковую ¹³C-ИФС, поэтому различать их нужно по ¹⁵N/³⁴S
   ИФС и химическим ограничениям; лимиты «≤3 N, ≤1 S» для N/S-богатых DOM (сточные воды,
   аквакультура) слишком узкие (Herzsprung et al., 2026).
4. **ML/DL-ранжирование кандидатов** вместо ручной настройки правил: от «классического»
   ML на эталонных наборах формул (Pan et al., 2023) до kNN/деревьев/леса на курированных
   датасетах DOM (2026) и трансформеров для MS/MS (FIDDLE, 2025; MIST-CF, 2023).
5. **Специализированные rule-engine для галоидов/PFAS** (FTMSDeu, 2025; HaloFormula с
   ¹⁴N/¹⁵N-мечением, 2026) — важно, если в матрице есть F/Cl и мешающий DOM.
6. **Появление «второго поколения» удобных GUI/пакетов**: HRMS-Viewer (2025),
   Formultitude (обновлённый Formularity), CoreMS 2.x, NOMspectra.

## 2. Библиотеки и программы

| Инструмент | Язык/формат | Что даёт | Ссылка |
|---|---|---|---|
| **CoreMS** (EMSL/PNNL) | Python, open source | Полный фреймворк: аподдизация, калибровка (Ledford/лин./квадр.), поиск гомологов, генерация формульной БД (SQLite/PostgreSQL), приписывание с **confidence score**, тонкая изотопная структура, Kendrick-фильтр, LC-MS/IM-MS | [GitHub](https://github.com/EMSL-Computing/CoreMS), [docs](https://emsl-computing.github.io/CoreMS/), [Zenodo 10.5281/zenodo.4641553](https://doi.org/10.5281/zenodo.4641553) |
| **NOMspectra** (МГУ, Перминова/Воликов) | Python, open source, GUI | Заточен под NOM/DOM/гуминовые: приписывание с изотопами, **перекалибровка по эталону / по ошибке приписывания / по карте разностей масс**, алгоритм **TMDS** (total mass difference statistics), дескрипторы (DBE, AI, NOSC, CRAM), ван Кревелен | [GitHub](https://github.com/NOMspectra/nomspectra), [docs](https://nomspectra.readthedocs.io/), [JASMS 2023, 34(7), 1524–1527](https://doi.org/10.1021/jasms.3c00003) |
| **MFAssignR** (Schum et al.) | R, open source | Оценка шума, фильтрация полиизотопов ¹³C/³⁴S, перекалибровка, многоэлементное приписывание, работа с неоднозначностями | [GitHub](https://github.com/skschum/MFAssignR), [Anal. Chim. Acta 2020 (PMID 32866496)](https://europepmc.org/article/MED/32866496) |
| **Formultitude** (ранее **Formularity**, PNNL) | GUI | Два алгоритма: CIA (C,H,O,N,S,P) и IPA (изотопные шаблоны, в т.ч. галогены), калибровка, выравнивание, инспекция | [GitHub](https://github.com/PNNL-Comp-Mass-Spec/Formultitude), [Anal. Chem. 2017, 89(23), 12659–12665](https://www.osti.gov/biblio/1422342) |
| **ICBM-OCEAN** (Merder et al.) | серверный инструмент + скрипты | Интегрированный reproducible-пайплайн: MDL-оценка шума по бланкам, приписывание мультиэлементных формул, статистика; ориентирован на серии образцов | [Anal. Chem. 2020, 92(10), 6832–6838](https://doi.org/10.1021/acs.analchem.9b05659) |
| **TEnvR** (Goranov et al.) | MATLAB toolbox | Приписывание формул + фильтры + расчёт метрик (H/C, O/C, DBE, AImod и др.) в number- и magnitude-режимах | [GitHub](https://github.com/alex-goranov/TEnvR), [Anal. Methods 2023](https://doi.org/10.1039/d3ay00750b) |
| **HRMS-Viewer** (Chen, He, Shi et al.) | Python, GUI | Приписывание + визуализация для нефти и NOM; KMD-анализ и KMD-калибровка, автоматический workflow, ручная валидация | [JASMS 2025, 36(3), 565–572](https://doi.org/10.1021/jasms.4c00442) |
| **dom-formula-assignment-using-ml** (Saeed Lab) | Python/scikit-learn | kNN по курированным формульным датасетам DOM + Decision Tree / Random Forest регрессоры; открытые данные и бенчмарк | [GitHub](https://github.com/pcdslab/dom-formula-assignment-using-ml), [модель на HF](https://huggingface.co/SaeedLab/dom-formula-assignment-using-ml) |
| **FTMSDeu (upgraded)** | алгоритм (Китай) | Изотопное уточнение + динамическая проверка гомологических серий; нетаргетный поиск PFAS в присутствии DOM | [Anal. Chem. 2025, 97(10), 5698–5706](https://doi.org/10.1021/acs.analchem.4c06674) |
| **HaloFormula** | программа | Кандидаты из новой формульной БД + динамическая изотопная матрица + spectral similarity; ¹⁴N/¹⁵N-мечение для N-DBP | [Environ. Sci. Technol. 2026, 60, 5724–5734](https://europepmc.org/article/MED/41665000) |

## 3. Статьи с новыми алгоритмами

### 3.1. Согласование назначений по всему набору данных
**Dewey C., Corilo Y., Kew W., Boiteau R.M. Data Set Analysis to Reduce Uncertainty in
Formula Assignments of Ultrahigh Resolution Mass Spectra. Anal. Chem. 2025, 97(25),
13031–13039.** DOI [10.1021/acs.analchem.4c06826](https://doi.org/10.1021/acs.analchem.4c06826)

Ключевая идея — «консолидация»: аналитически неразличимые m/z считаются одним ионом,
по всем спектрам серии собираются все приписанные ему формулы, и выбирается назначение с
наименьшей неопределённостью (по confidence score CoreMS, ошибке массы и обнаружению
изотопологов). Это не заменяет обычное приписывание, а надстраивается над ним и использует
размер датасета как дополнительный источник уверенности. Для лабораторных серий
(гуминовые кислоты, фракции, кинетика) — самый «дешёвый» способ поднять надёжность.

**Код (открыт, MIT).**
- Пакет `coremstools`: [github.com/deweycw/corems-tools](https://github.com/deweycw/corems-tools),
  PyPI [`coremstools`](https://pypi.org/project/coremstools/) 0.0.8.4 (15.05.2025).
  Консолидация — модуль [`coremstools/Consolidate.py`](https://github.com/deweycw/corems-tools/blob/main/coremstools/Consolidate.py),
  второй компонент (флаг ошибок) — `Features.flag_errors()` в
  [`coremstools/FeatureList.py`](https://github.com/deweycw/corems-tools/blob/main/coremstools/FeatureList.py).
- Скрипты статьи (BATS, LC-FT-ICR): [github.com/boiteaulab/BATSassignments](https://github.com/boiteaulab/BATSassignments) —
  `assign.py` (приписывание CoreMS), `cal-gen.py`, `feature-list.py` (выравнивание →
  `dset.run_consolidation()` → `dset.flag_errors()`).
- Свободная принятая рукопись: [OSTI 2572973 (PDF)](https://www.osti.gov/servlets/purl/2572973).
- Данные BATS: [BCO-DMO 896754](https://www.bco-dmo.org/dataset/896754).

**Алгоритм (восстановлен по коду).**
1. После выравнивания таблица признаков: строка = «формула × время удержания», колонки —
   интенсивности по образцам и средние/SE для m/z, resolving power, m/z error,
   isotopologue score, confidence score.
2. Для каждой ещё не консолидированной строки: `dm = k · (m/z_cal / R)`, где
   `k = 1/√(2 ln 2) ≈ 0.849` для окна ±2σ (`0.4247` для ±1σ, `0.5` для ±FWHM/2).
   Ищутся все строки в `[m/z − dm, m/z + dm]` с тем же `Time` (тот же
   хроматографический интервал).
3. Если совпадений > 1: группа получает id, интенсивности суммируются, «главной» формуле
   присваивается лучший score (по умолчанию **max Confidence Score**; альтернативно —
   min |m/z error|), остальные помечаются `consolidated flag = 1`; для каждой считается
   `replacement pair` — остаточный элементный состав относительно главной формулы
   (например, N vs S).
4. `flag_errors()`: сортировка по рассчитанной m/z, скользящее среднее ошибки
   (окно ≈ N/50, центрированное, 3 итерации), флаг
   `|rolling mean − error| / (4 · SE ошибки признака)`; флаг > 1 — статистически
   маловероятное отклонение.

**Ограничения.** Полный `DataSet`-пайплайн заточен под LC-MS Thermo `.raw`. Сам
`Consolidate.run()` — это pandas и работает с любой таблицей, но требует колонок
`Resolving Power`, `Calibrated m/z`, `Time`, `Molecular Formula`, интенсивностей и score.
Для direct-infusion FT-ICR можно задать общий `Time` (например, 0) и проверить, что на
каждый образец приходится одна строка на m/z.

### 3.2. Калибровка без внутренних калибрантов
**Rodgers R.P. et al. Internal Calibration without Internal Calibrants by Mass Difference
Analysis in FT-ICR Mass Spectrometry. Anal. Chem. 2025, 97(34), 18543.**
DOI [10.1021/acs.analchem.5c02420](https://doi.org/10.1021/acs.analchem.5c02420)

Вводится спектр разностей масс: наиболее интенсивным разностям 0–50 Da можно уверенно
приписать формулы даже при плохой калибровке. Оптимизация этих разностей даёт rms-ошибку
до ~80 ppb **без обращения к известным массам**, после чего заметно улучшается приписывание.
Практически важно для спектров, где нет надёжного внутреннего стандарта.

### 3.3. N/S-неоднозначность и изотопная тонкая структура
**Herzsprung P., Lechtenfeld O., Kamjunke N., von Tümpling W., Gao S.-X. Improving Molecular
Formula Assignment of Nitrogen- and Sulfur-Rich DOM in Ultrahigh-Resolution Mass
Spectrometry: Validation of Oligopeptides. Anal. Chem. 2026, 98(44), 31085.**
DOI [10.1021/acs.analchem.6c04588](https://doi.org/10.1021/acs.analchem.6c04588)

Систематически разобраны «multi-assignments» (N7↔N1S1, N1S2↔N5 и т.п.): такие пары дают
одинаковую ¹³C-ИФС, так что различить их можно только по ¹⁵N/³⁴S ИФС и химической логике.
Проверка на олигопептидах показала, что заметная доля N-богатых формул реальна, а
консервативные лимиты (≤3 N, ≤1 S) для белково-богатых DOM занижают состав. Полезно как
готовый набор правил и как аргумент в пользу расширения элементных окон.

### 3.4. Разности масс + термодинамическое ранжирование для больших масс
**Roussis S.G. Formulas of High MW Unknown Compounds from Accurate Mass Differences and
Ranking of Best Candidates from First Principles. Anal. Chem. 2024, 96(28), 11216–11225.**
DOI [10.1021/acs.analchem.4c00621](https://doi.org/10.1021/acs.analchem.4c00621)

Для высоких масс (пример — 20-мерные олигонуклеотиды) перебор формул экспоненциален.
Предложено сокращать список через измеренные разности масс и структурные «строительные
блоки», а остаток ранжировать по рассчитанным из первых принципов энергиям образования/
сгорания и изотопным распределениям. Метод не DOM-специфичный, но идея «разности масс +
физико-химический рейтинг» переносится на крупные молекулы в DOM.

### 3.5. ML-ранжирование кандидатов
- **Pan Q., Hu W., He D., He C., Zhang L., Shi Q. Machine-learning assisted molecular formula
  assignment to high-resolution mass spectrometry data of dissolved organic matter. Talanta
  2023, 259, 124484.** DOI [10.1016/j.talanta.2023.124484](https://doi.org/10.1016/j.talanta.2023.124484).
  ML-модель снимает необходимость вручную подбирать пороги и правила для отсева
  множественных решений; обучение на эталонных формульных наборах.
- **Saeed Lab, 2026 (kNN + DTR/RFR).** Открытый датасет и код; kNN по курированным
  формульным наборам DOM (речные континуумы, тропические сезоны), оценка влияния точности
  массы 0.15–1 ppm. В абстракте: +43 % формул против традиционного метода (5796 vs 4047),
  accuracy DTR 86.5 %, RFR 60.4 %.
  [GitHub](https://github.com/pcdslab/dom-formula-assignment-using-ml),
  [HF-карточка](https://huggingface.co/SaeedLab/dom-formula-assignment-using-ml).
- **FIDDLE (2025).** Deep-learning предсказание брутто-формулы прямо из MS/MS-спектра
  (бинаризация спектра → формульный вектор). Для MS/MS-данных (в т.ч. фрагментации на
  FT-ICR) — способ подтверждать формулы независимо от одной лишь точной массы.
  [Nat. Commun. 2025](https://doi.org/10.1038/s41467-025-66060-9).
- **MIST-CF (2023).** Трансформер, энергетически ранжирующий пары «формула + аддукт» по
  MS/MS без спектральных библиотек; полезен для ESI± и аддуктов.
  DOI [10.1021/acs.jcim.3c01082](https://doi.org/10.1021/acs.jcim.3c01082).
- **ZODIAC (2020) + SIRIUS.** Байесовская переранжировка формульных кандидатов SIRIUS по
  сети молекулярных формул (Gibbs sampling); в DOM-работах встречается связка
  SIRIUS + ZODIAC для LC-MS фич.
  [Nat. Mach. Intell. 2020, 2, 629–641](https://doi.org/10.1038/s42256-020-00234-6).

### 3.6. Галоиды и PFAS в матрице DOM
- **FTMSDeu (2025):** изотопное уточнение + динамическая проверка гомологов; показано, как
  DOM-пики мешают приписыванию PFAS и как это обходить.
  DOI [10.1021/acs.analchem.4c06674](https://doi.org/10.1021/acs.analchem.4c06674).
- **HaloFormula (2026):** ¹⁴N/¹⁵N-мечение моноклорамином, динамическая изотопная матрица,
  ранжирование по spectral similarity; заявлена высокая точность для N-DBP и DOM.

## 4. Бенчмарки и обзоры

- **Deng Z. et al. Evaluation of the current methods for assigning molecular formulas to
  dissolved organic matter using high resolution mass spectrometry. Sci. Rep. 2025, 15, 8105.**
  DOI [10.1038/s41598-025-87539-x](https://doi.org/10.1038/s41598-025-87539-x).
  Сравнение шести открытых кодов (Formularity, TRFu, ICBM, MFAssignR, TEnvR, NOMspectra) по
  шести метрикам на реальных DOM-сериях с градиентом DOC; отдельно показано, как элементные
  лимиты и фильтры меняют результат. Первое, что стоит прочитать перед выбором инструмента.
- **Qi Y. et al. Deciphering dissolved organic matter by FT-ICR MS: from bulk to fractions and
  individuals. Carbon Research 2022, 1, 3.**
  [DOI 10.1007/s44246-022-00002-8](https://doi.org/10.1007/s44246-022-00002-8) — обзор возможностей и ограничений
  FT-ICR MS для DOM, включая приписывание формул.
- **Pan Q. et al., Talanta 2023** (см. выше) — одновременно и обзор правил/фильтров, и
  ML-подход.

## 5. Что из этого стоит внедрять в наш пайплайн

1. **Кросс-валидация двумя движками.** Считать формулы NOMspectra и CoreMS (или MFAssignR)
   и хранить оба результата + флаг расхождения. Это дёшево и сразу показывает
   проблемные зоны (обычно CHON/CHOS при m/z > 400).
2. **Консолидация по датасету** (Dewey 2025): после приписывания по пикам собрать по всем
   образцам серии все варианты для одного m/z и выбрать лучший по confidence/ошибке/изотопологам,
   а не по «правилам по умолчанию».
3. **Явная работа с N/S-парами:** помечать формулы, у которых есть конкурирующий вариант
   N↔S-замещения, и не считать такие формулы «однозначными» в статистике.
4. **Калибровка по разностям масс** как fallback, когда внутренних калибрантов мало
   (Rodgers 2025).
5. **Единая метрика уверенности** (массовая ошибка + изотопологи + согласованность между
   образцами), чтобы фильтровать не «по ppm», а по воспроизводимости.

## 6. Ссылки на репозитории (сводка)

- CoreMS — https://github.com/EMSL-Computing/CoreMS
- NOMspectra — https://github.com/NOMspectra/nomspectra
- MFAssignR — https://github.com/skschum/MFAssignR
- Formultitude (Formularity) — https://github.com/PNNL-Comp-Mass-Spec/Formultitude
- TEnvR — https://github.com/alex-goranov/TEnvR
- ML-приписывание DOM (kNN/DTR/RFR) — https://github.com/pcdslab/dom-formula-assignment-using-ml
