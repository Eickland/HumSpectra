# УФ-спектры гуминовых веществ: обзор современных алгоритмов и что добавить в HumSpectra

**Дата:** 03.12.2026  
**Область:** `HumSpectra.ultraviolet`, `HumSpectra.sample`, `HumSpectra.hum_statistic`  
**Вопрос:** какие новые или популярные алгоритмы обработки УФ-спектров гуминовых веществ (ГВ) и растворённого органического вещества (DOM) имеет смысл добавить в проект.

Обзор опирается на литературу 2016–2026 гг. и на аудит УФ-кода. Практическая
часть реализована в пакете [HumSpectra/ultraviolet/](../HumSpectra/ultraviolet/):
старый код разложен по модулям, P0-функции добавлены отдельно, тесты —
в [tests/uv/](../tests/uv/) (79 тестов, все проходят). Публичный API сохранён:
`from HumSpectra import ultraviolet as uv` работает как раньше.

---

## 0. Коротко

1. **Главный пробел проекта — не «ещё один индекс», а модель формы спектра.**
   Сейчас наклоны считаются по двум точкам. В литературе стандартом стали
   нелинейная подгонка `a(λ) = a0·exp(−S(λ−λ0)) + K` и гауссова декомпозиция
   (Massicotte & Markager, 2016): они дают устойчивый `S`, не зависящий от
   выбранного диапазона и сдвига базовой линии.
2. **Дифференциальная спектроскопия (DAS) — самый «гуминовый» метод последних лет.**
   ΔA-спектры при разных pH, дозах металла или окислителя, разложенные на
   гауссовы полосы (203/250/276/316/358/400 нм), дают количественные прокси
   протонных и металл-связывающих центров (Yan & Korshin; Zhang et al., 2025).
   Для серий «доза O₂ × время», которые уже есть в проекте, это прямой аналог
   EEM-PARAFAC.
3. **Для серий (pH, доза, время) в литературе доминируют три метода:**
   MCR-ALS, 2D-COS (включая moving-window) и PARAFAC на трёхмерных массивах.
   2D-COS особенно популярен в 2023–2026 гг. и хорошо ложится на
   «доза × время × λ».
4. **ML стоит добавлять осторожно и не вместо физики.** Рабочие варианты:
   PLS/ridge на индексах, XGBoost на оптических индексах, 1D-CNN на сырых
   спектрах. При `n < 50` нужен group-CV и `Q²`, а не `R²`; 1D-CNN имеет смысл
   только при наличии сотен спектров.
5. **Уникальная возможность проекта — связать УФ с FT-ICR MS.** В проекте уже
   есть молекулярные дескрипторы (AI, DBE, NOSC, CRAM) и статистика с BH-FDR.
   Корреляция/PLS «УФ-индексы → молекулярные классы» — это статья, а не просто
   функция.
6. **Есть конкретные дефекты, которые надо исправить до добавления нового:**
   `calc_e3_e4` считает `A365/A465` (не E3/E4 и не E4/E6),
   `calc_differential_absorption_spectrum` возвращает отношение, а не ΔA,
   `base_recall_uv` прибавляет `|min|` вместо вычитания нулевой точки,
   `setup.py` разрешает numpy 1.x при использовании `np.trapezoid`.

---

## 1. Аудит текущего модуля

### 1.1. Что было в старом модуле (историческое поведение сохранено)

| Функция | Что считает | Замечание |
|---|---|---|
| [`base_recall_uv`](../HumSpectra/ultraviolet/baseline.py) | прибавляет `1.001·abs(min)` ко всему спектру | помечен deprecated: это сдвиг, а не вычитание нулевой точки; меняет абсолютные `A` и `SUVA` |
| [`calc_e2_e3`](../HumSpectra/ultraviolet/descriptors.py) | `A250/A365` | докстринг исправлен на 250/365 (коммит `1742d86`) |
| [`calc_e3_e4`](../HumSpectra/ultraviolet/descriptors.py) | `A365/A465` | ни E3/E4 (обычно 300/400), ни E4/E6 (465/665); поведение сохранено, докстринг предупреждает |
| [`calc_e4_e6`](../HumSpectra/ultraviolet/descriptors.py) | `A465/A665` | корректно, но без проверки диапазона |
| [`calc_suva`](../HumSpectra/ultraviolet/descriptors.py) | `A254/TOC` | нет нормировки на длину пути; единицы не фиксированы |
| [`calc_spectral_slope`](../HumSpectra/ultraviolet/slopes.py) | две точки, `ln(a)` | нет `R²`, ошибки, учёта сдвига `K`; заменён на `fit_exponential_slope` |
| [`calc_lambda_UV`](../HumSpectra/ultraviolet/slopes.py) | `1/abs(наклон ln A)` на 450–550 нм | это длина волны (нм), а не `S`; нет `R²` и ошибки |
| [`calc_B1_band`](../HumSpectra/ultraviolet/descriptors.py) / [`calc_B2_band`](../HumSpectra/ultraviolet/descriptors.py) | отклонение от экспоненты в точках 305 и 410 нм | происхождение «B1/B2» не указано; в DAS-литературе B-полосы определяются иначе |
| [`calc_differential_absorption_spectrum`](../HumSpectra/ultraviolet/descriptors.py) | отношение `a_g/DOC` образца и эталона | помечен deprecated: это не ΔA; для DAS — `differential_absorbance` |
| [`calc_integral_ratio_uv`](../HumSpectra/ultraviolet/descriptors.py) | отношение интегралов | ок, но без погрешности |
| [`smooth_uv_spectrum`](../HumSpectra/ultraviolet/smoothing.py) | эвристическое сглаживание по градиенту и пикам | `find_peaks` на монотонном спектре ГВ даёт ложные «пики»; оставлен как legacy |
| [`check_uv_spectra_type_by_path`](../HumSpectra/ultraviolet/io.py) | отдельный токен `R` в имени файла | исправлено: `SRFA` больше не считается отражением |
| [`read_csv_uv`](../HumSpectra/ultraviolet/io.py) / [`read_excel_uv`](../HumSpectra/ultraviolet/io.py) | чтение | нет длины пути, разведения, единиц; добавлен `baseline_method` |

### 1.2. Системные пробелы

- **Нет неопределённости.** Ни один дескриптор не возвращает ошибку. Для `S`,
  `SR`, `E4/E6` это критично: шум в спектре даёт разброс в разы.
- **Нет коррекции рассеяния.** У ГВ и DOM заметная мутность; стандарт — нулевая
  точка 700 нм и/или модель `a_scat = k·λ^−n`.
- **Нет единого грида длин волн.** Спектры разных приборов имеют разный шаг;
  сравнение `S` без интерполяции на общий грид некорректно.
- **Нет метаданных измерения.** `path_length_cm`, разведение, `DOC`, температура
  не фиксируются в `attrs`, поэтому `SUVA` и `a_g` нельзя пересчитать.
- **Нет тестов на УФ.** Все тесты в `tests/` относятся к масс-спектрометрии.
- **Версии numpy.** `setup.py` требует `numpy>=1.2.0`, а код использует
  `np.trapezoid` (появился в numpy 2.0).

### 1.3. Что это значит

Добавлять новые методы поверх двухточечных наклонов и сдвига `|min|` опасно:
новые дескрипторы унаследуют их смещение. Разумный порядок — сначала
«фундамент» (базовая линия, единицы, неопределённость), затем модели формы,
затем серийная хемометрика и ML.

---

## 2. Ландшафт литературы

### 2.1. Предобработка

| Метод | Суть | Ссылки | Зачем ГВ |
|---|---|---|---|
| Null point (700 нм) | вычитание `A(700)` | стандарт CDOM-практики, ASFit | убирает дрейф и мутность; не меняет форму |
| ALS | асимметричное сглаживание | Eilers & Boelens, 2005 | базовая линия при сильном рассеянии |
| airPLS | адаптивное перевзвешивание | Zhang et al., 2010 | устойчивее ALS на широких полосах |
| O-ALS | оптимизированный ALS | Dong & Xu, 2024 | меньше ручных параметров |
| Savitzky–Golay | сглаживание + производные | Savitzky & Golay, 1964 | стандарт для спектроскопии |
| Модель рассеяния | `a(λ) = a_CDOM(λ) + k·λ^−n` | Twardowski et al., 2004; Schwarz et al., 2002 | отделяет мутность от «истинного» поглощения |
| Обзор предобработки | систематика методов | Rinnan et al., 2009 | чек-лист |

Практический вывод: нужен один явный параметр коррекции. Реализовано:
`correct_baseline(method="null_point"|"als"|"als+null_point")` и
`apply_baseline` для ридеров; у `read_csv_uv`/`read_excel_uv` появился
`baseline_method` (по умолчанию `legacy`, чтобы не менять старые расчёты).

### 2.2. Наклоны и форма спектра

Классика:

- `S275–295`, `S350–400`, `SR = S275–295 / S350–400` (Helms et al., 2008);
  `SR` отрицательно связан с молекулярной массой и растёт при фотобличинге.
- Спектральная кривизна `S_c = S350–400 − S275–295` (Loiselle et al., 2009).
- `SUVA254` (Weishaar et al., 2003), `E2/E3` (Peuravuori & Pihlaja, 1997),
  `E4/E6` (Chen et al., 1977).

Современное развитие:

1. **Нелинейная подгонка с аддитивным сдвигом.**
   `a(λ) = a0·exp(−S·(λ−λ0)) + K`. Двухточечная оценка — это вырожденный случай
   при `K = 0`; при ненулевом `K` она смещена. Реализация есть в R-пакете
   `cdom` (`cdom_exponential`), в `staRdom` (`abs_fit_slope`).
   Важно: на узком диапазоне (20–50 нм) `S` и `K` неразличимы — там используют
   лог-линейную модель без сдвига, а `K` добавляют только при ширине
   диапазона от ~80 нм.
2. **Гауссова декомпозиция** (Massicotte & Markager, 2016):
   `a(λ) = a0·exp(−S_G·(λ−λ0)) + Σ φ_i·exp(−(λ−μ_i)²/(2σ_i²)) + K`.
   Смысл: `S_G` перестаёт зависеть от выбранного диапазона, а полосы `φ_i`
   интерпретируются как хромофорные группы. Метод стал де-факто стандартом
   в океанографии CDOM.
3. **Проверка методов на «эталонных» компонентах** (Zeng et al., 2023):
   из восьми параметров `S275–295` сильнее всего коррелирует с `H/C`,
   а `SR` и `E4/E6` — с `O/C`; гауссова подгонка хороша для индивидуальных
   компонент, но не для сложных смесей; производные помогают различать
   отдельные компоненты.
4. **Новая интерпретация** (Yan et al., 2025): молярная поглощательная
   способность `ε` обратно пропорциональна наклону `S` в спектрах CDOM.
   Это даёт физическую рамку для связки «наклон ↔ состав» и объясняет,
   почему `S` чувствителен к перекрыванию хромофоров.
5. **Двухкомпонентные модели** (Schwarz et al., 2002; Twardowski et al., 2004):
   сумма экспоненты и гауссова/степенного члена; альтернатива чистой экспоненте.

Для проекта: заменить `calc_spectral_slope` на NLS-версию с `R²`, `SE` и
бутстреп-CI; добавить `SR`, `S_c`, `S_G` и параметры гауссовых полос.

### 2.3. Дифференциальная спектроскопия (DAS)

Идея (Yan & Korshin, 2014; обзор в Yan et al., 2013): измерять не абсолютный
спектр, а разность

`ΔA(λ) = A_s(λ)/DOC_s − A_r(λ)/DOC_r`,

где `s` и `r` — один и тот же образец при разных pH, концентрациях металла,
дозах окислителя или времени. ΔA-спектр раскладывается на гауссовы полосы с
центрами около **203, 250, 276, 316, 358, 400 нм**; амплитуды полос
интерпретируются как вклады конкретных хромофоров и координационных центров.

Свежие применения:

- Zhang et al. (2025, *Chemosphere*): влияние pH на DAS комплексов Cu(II) с
  гуминовыми веществами; разложение d–d-переходов на гауссовы полосы;
  квантово-химическая интерпретация.
- DAS как прокси предшественников побочных продуктов дезинфекции и
  реакционной способности DOM — устойчивая линия работ группы Korshin.

Почему это важно именно здесь: в проекте уже есть серии «доза O₂ × время»
(`_humspectra_2026-11-18`, `analysis/knp_ab_*`). DAS даст по УФ-спектрам то же,
что PARAFAC даёт по EEM: разложение на компоненты и количественные амплитуды.

Ограничения: нужен корректный референс (тот же образец, стабильные условия),
нормировка на DOC, контроль рассеяния; вырождение при малых ΔA.

### 2.4. Производные спектры

- Производные 1–4 порядка (Savitzky–Golay) подавляют широкий фон и разрешают
  перекрывающиеся полосы; классика — Talsky (1978), O'Haver (1981).
- В Zeng et al. (2023) производные считались последовательным сглаживанием SG
  и первой производной; отмечено усиление шума.
- Производные отношения (derivative ratio) и «нулевые точки» производных —
  стандартные приёмы для смесей ГВ + белка/лигнина.

Для проекта: `derivative_spectrum(order=1..4, window_length, polyorder)` с
нормировкой и без; детекция экстремумов для поиска «скрытых» полос.

### 2.5. Хемометрика для серий

| Метод | Модель | Когда применять | Ссылки |
|---|---|---|---|
| MCR-ALS | `X = C·Sᵀ + E`, ограничения неотрицательности, унимодальности, замкнутости | титрование, кинетика, смеси | Jaumot et al. (2005); MCR-ALS для Al(III)/гуминовых кислот |
| PCA / EFA | разложение матрицы «образец × λ» | разведка, число компонент | стандарт |
| 2D-COS | `Φ`, `Ψ` из динамических спектров `ỹ(ν,t) = y − ȳ` | серии pH/доза/время; порядок отклика полос | Noda (2000); Park et al. (2026) |
| MW2D-COS | 2D-COS в скользящем окне | локальные изменения вдоль возмущения | Park et al. (2026) |
| PARAFAC | трёхмерный массив `образец × λ × условие` | серии с общим базисом | уже есть в `parafac.py` для EEM |

2D-COS в 2023–2026 гг. — один из самых быстрорастущих методов в изучении DOM:
обзор Park, Lee, Noda & Jung (2026) в *Applied Spectroscopy*; примеры —
УФ-облучение ГВ (Hur et al., 2011), разделение перекрывающихся полос
гуминовой кислоты и BGP (Lei et al., 2023).

### 2.6. Машинное обучение

| Подход | Данные | Что даёт | Примеры |
|---|---|---|---|
| PLS / ridge | индексы или спектр | устойчив при `n` от 20–30 | классика хемометрики |
| Random Forest | индексы | нелинейность, важности | уже есть в `hum_statistic.py` |
| XGBoost | оптические индексы | лучшая точность на глобальных данных | Lee et al. (2026): BDOC, `R² > 0.6` |
| 1D-CNN | сырой спектр | автоматические признаки | Li et al. (2025): COD по УФ-вис |
| Fusion EEM + UV-Vis | оба блока | DOC/COD в реальном времени | 2025–2026, городские стоки |
| Calibration transfer | несколько приборов | переносимость моделей | обзор 2026: DS, PDS, domain adaptation |

Ключевые предостережения из литературы и практики:

- при малом `n` — только PLS/ridge и групповое CV (по образцу/станции), метрика
  `Q²`, а не `R²`;
- 1D-CNN требует сотен–тысяч спектров и внешней валидации;
- перенос между приборами — отдельная задача (PDS/COW/domain adaptation);
- интерпретируемость (SHAP, VIP) обязательна, иначе результат не публикуется.

### 2.7. Связь с молекулярным составом

- `SUVA254`, `S275–295`, `SR` — прокси ароматичности и молекулярной массы;
  связи с `H/C` и `O/C` показаны в Zeng et al. (2023), ограничения прокси —
  в обзоре Korak & McKay (2024).
- Прямые связи с FT-ICR-метриками (`AI_mod`, `DBE`, `CRAM`, `NOSC`) слабее и
  зависят от источника; их надо проверять на своих данных, а не переносить
  коэффициенты из литературы.
- Совместный анализ оптики, стабильных изотопов и FT-ICR MS для разделения
  источников — 2025, *ACS ES&T Water*.
- EMMA (end-member mixing analysis) по оптическим индексам — Hur et al. (2006).
- Консервативное смешение и проверка аддитивности оптических свойств —
  *Water Research* (2026).

Для проекта это самая ценная линия: `mass_spectra` уже считает молекулярные
дескрипторы, а `hum_statistic` — корреляции, перестановочные p и BH-FDR.
Не хватает модуля, который строит таблицу «УФ-дескрипторы × молекулярные
дескрипторы» и устойчивые модели (PLS2, RV-коэффициент, Procrustes).

### 2.8. Метрология и QC

- Единицы: `A` (оптическая плотность) vs `a` (коэффициент поглощения, м⁻¹);
  путаница систематически встречается (Hu et al., 2002).
- Насыщение: `A > 1.5–2` — вне линейности; нужен флаг и разведение.
- Проверка линейности по серии разведений (`R² > 0.999`).
- Контроль длины волны (гольмий/дидимий), контроль stray light на 200–220 нм.
- Предел обнаружения по холостому раствору (`3σ`).
- Повторяемость: CV параллельных проб.
- Неопределённость дескриптора: бутстреп/Монте-Карло по шуму `A`, длине пути
  и `DOC`.

### 2.9. Твёрдые фазы и отражение

Если в проекте есть ветка `reflection` (а она есть — `spectra_type`), полезны:

- преобразование Кубелки–Мунка `F(R) = (1−R)²/(2R)`;
- график Тауца `(αhν)²` vs `hν` (для прямых разрешённых переходов) для оценки
  оптической ширины запрещённой зоны;
- энергия Урбаха из экспоненциального края поглощения.

Это уместно для плёнок, порошков, почвенных препаратов, но не для aqueous DOM —
для растворов физический смысл `Tauc` сомнителен. Добавлять как отдельную
ветку, не смешивая с водными дескрипторами.

---

## 3. Что добавить: приоритеты

Оценка сложности: **S** — до дня, **M** — 2–4 дня, **L** — неделя и больше.
Оценка дана для одного разработчика с учётом тестов и документации.

### P0 — фундамент и методы «первого дня»

| № | Что | Зачем | API | Сложность |
|---|---|---|---|---|
| 1 | Коррекция базовой линии: null point 700 нм, ALS | убрать дрейф и мутность; не менять форму | `correct_baseline(data, method="null_point", ...)` | S |
| 2 | NLS-наклон `S` + `SE` + бутстреп-CI | устойчивый `S`, не зависящий от двух точек | `fit_exponential_slope(data, wl_min, wl_max, l_ref=350, n_boot=200)` | S |
| 3 | `SR`, `S_c` | стандартные индексы 2008–2009 гг. | `calc_slope_ratio(data)` | S |
| 4 | Гауссова декомпозиция | `S_G` + полосы; интерпретируемость | `gaussian_decomposition(data, max_components=3)` | M |
| 5 | DAS + разложение на полосы | серии pH/доза/металл | `differential_absorbance(...)`, `fit_das_bands(...)` | M |
| 6 | Производные SG 1–4 | разрешение перекрытий | `derivative_spectrum(order, window_length, polyorder)` | S |
| 7 | Исправить `calc_e3_e4`, `calc_differential_absorption_spectrum`, `base_recall_uv`; обновить докстринги | корректность | правки в `HumSpectra/ultraviolet/` | S |
| 8 | Тесты на УФ (синтетика + golden) | защита от регрессий | `tests/uv/` | S–M |

**Статус на 03.12.2026.** Пункты 1–6 и 8 реализованы в пакете
[HumSpectra/ultraviolet/](../HumSpectra/ultraviolet/) и покрыты тестами
`tests/uv/` (**79 passed**). Пункт 7 выполнен в щадящем режиме: докстринги
исправлены, legacy-функции помечены deprecated, но их поведение сохранено —
иначе старые расчёты перестали бы воспроизводиться. Breaking-переименование
`calc_e3_e4` и замена `base_recall_uv` на `correct_baseline` — отдельное
решение для следующей мажорной версии.

### P1 — серии и связь с молекулярным составом

| № | Что | Зачем | Сложность |
|---|---|---|---|
| 9 | MCR-ALS для серий | разложение титрования/кинетики на компоненты | M |
| 10 | 2D-COS (sync/async) + MW2D | порядок отклика полос вдоль дозы/времени | M |
| 11 | Неопределённость всех дескрипторов | публикуемые CI, а не точечные оценки | S–M |
| 12 | QC-флаги: насыщение, линейность, LOD, CV | качество данных до модели | S |
| 13 | Модуль «УФ ↔ FT-ICR»: таблица + PLS2 + BH-FDR | статья на стыке двух блоков | M–L |
| 14 | Интерполяция на общий грид + harmonization | сравнимость приборов | S |

### P2 — ML и расширения

| № | Что | Зачем | Сложность |
|---|---|---|---|
| 15 | PLS/ridge на индексах и на спектре | базовый прогноз DOC/AOC | S–M |
| 16 | XGBoost на индексах | нелинейность, важности | M |
| 17 | 1D-CNN на сырых спектрах | только при сотнях спектров | L |
| 18 | Calibration transfer (PDS/COW) | перенос моделей между приборами | M–L |
| 19 | Kubelka–Munk + Tauc/Urbach | ветка отражения | S |
| 20 | EMMA по оптическим индексам | разделение источников | M |

### Что добавлять не стоит

- **Гауссову декомпозицию для сложных смесей** — Zeng et al. (2023) прямо
  показывают, что для смесей она не работает; ограничить 3–4 компонентами и
  всегда смотреть `R²`/BIC.
- **Tauc для водных растворов ГВ** — физически не обоснован.
- **Глубокое обучение при `n < 100`** — переобучение и невоспроизводимость.
- **PARAFAC на УФ-матрицах «образец × λ»** — второго измерения нет; для УФ
  нужен третий режим (время/доза/pH), иначе это PCA с неоднозначностью.

---

## 4. Предлагаемый API

Стиль — как в пакете `ultraviolet`: функции принимают `DataFrame` с индексом
длин волн, возвращают `DataFrame` или словарь; `attrs` сохраняются.

```python
from HumSpectra import ultraviolet as uv

# 1. Базовая линия
corrected = uv.correct_baseline(spectrum, method="null_point", null_point=700.0)

# 2. Наклон с доверительным интервалом
fit = uv.fit_exponential_slope(corrected, 275, 295, l_ref=350, n_boot=200)
# {'S': 0.0173, 'S_stderr': 2.1e-4, 'S_ci': (0.0169, 0.0177), 'r2': 0.9991, ...}

# 3. Slope ratio и кривизна
sr = uv.calc_slope_ratio(corrected)
# {'SR': 0.68, 'S_short': ..., 'S_long': ..., 'curvature': ...}

# 4. Гауссова декомпозиция
dec = uv.gaussian_decomposition(corrected, wl_min=240, wl_max=700, max_components=3)
dec["components"]   # DataFrame: amplitude, center_nm, sigma_nm, area

# 5. DAS и полосы
das = uv.differential_absorbance(sample, reference, doc_sample=5.2, doc_ref=5.0)
bands = uv.fit_das_bands(das)["bands"]

# 6. Производная
d2 = uv.derivative_spectrum(corrected, order=2, window_length=15, normalize=True)
```

Контракт метаданных, который стоит зафиксировать в `attrs`:

| Ключ | Смысл |
|---|---|
| `recall` | калибровка выполнена (уже есть) |
| `spectra_type` | `absorption` / `reflection` (уже есть) |
| `path_length_cm` | длина оптического пути |
| `dilution` | разведение |
| `TOC` | органический углерод (уже есть) |
| `baseline` | параметры коррекции |
| `wavelength_step_nm` | шаг сетки |
| `descriptor_version` | версия формул |
| `uncertainty` | словарь `{descriptor: (low, high)}` |

---

## 5. Как встроить в архитектуру

### Вариант A — минимальный (уже реализован)

Монолитный `ultraviolet.py` разложен на пакет
[HumSpectra/ultraviolet/](../HumSpectra/ultraviolet/) с сохранением публичного
API: старые функции лежат по доменным модулям, новые — рядом. Плюс: не ломает
импорты, не требует реестра. Минус: нет провенанса — для него нужен вариант B.

### Вариант B — стадии и алгоритмы, как в `mass_spectra`

Для УФ-конвейера можно повторить паттерн `pipeline/stages`:

```
read → baseline → grid → descriptors → decomposition → series → report
```

с `AlgorithmCard`, pydantic-параметрами и записью в provenance. Это даст
воспроизводимость и сравнение алгоритмов (`null_point` vs `als`,
`S` двумя точками vs NLS vs гауссова декомпозиция). Цена — больше кода и
инфраструктуры; имеет смысл, если УФ-результаты пойдут в статьи с
воспроизводимыми расчётами.

Компромисс: P0 — вариант A (сделан), P1 — минимальный `uv_recipe` с явным
списком шагов и хэшем параметров, без полного реестра.

### Тесты

- Синтетика с известными `S`, положениями и амплитудами полос
  (`tests/uv/conftest.py`).
- Инварианты: умножение спектра на константу не меняет `S` и `SR`;
  добавление константы не меняет `S` при `with_offset=True`.
- Golden: 3–5 реальных спектров (SRFA, Байкал, КНП) с зафиксированными
  значениями дескрипторов — пока не добавлены, нужны реальные данные.
- Граничные случаи: `< 5` точек, отрицательные значения, NaNs, шаг 5 нм.

---

## 6. Ограничения и подводные камни

1. **Гауссова декомпозиция неоднозначна.** Разные наборы полос дают близкий
   `R²`. Всегда фиксировать `max_components`, сообщать BIC и CI, не
   интерпретировать полосы без независимого подтверждения.
2. **DAS требует дисциплины референса.** Референс — тот же образец, та же
   кювета, та же температура; иначе ΔA отражает дрейф прибора.
3. **Производные усиливают шум.** Сначала SG-сглаживание, потом производная;
   порядок выше 2-го — только для отчётов, не для модели.
4. **ML на малых `n`.** `Q²` по группам, внешняя валидация, отчет о
   неопределённости.
5. **Переносимость `S`.** Значение `S` бессмысленно без указания диапазона,
   модели (с `K` или без) и способа коррекции базовой линии. Это надо
   фиксировать в `attrs` и в подписях таблиц.
6. **Литература в основном про океанический CDOM.** Для почвенных ГВ и
   торфяных FA диапазоны и интерпретации могут отличаться; валидировать на
   IHSS-стандартах (SRFA, SRHA, Leonardite HA).
7. **Русская школа.** `E4/E6`, `ΔlogK`, коэффициент цветности — полезные
   индексы, но формулы в разных работах отличаются; перед добавлением
   зафиксировать определение в докстринге.
8. **Идентифицируемость `S`.** На 20–50 нм `S` и `K` неразличимы: подгонка со
   сдвигом на узком окне может «упереться» в границу и вернуть почти ноль при
   высоком `R²`. Проверять `with_offset`, ширину диапазона и `SE`, а не только
   `R²`.

---

## 7. Библиография

1. Massicotte, P., Markager, S. (2016). Using a Gaussian decomposition approach
   to model absorption spectra of chromophoric dissolved organic matter.
   *Marine Chemistry* 180, 24–32.
   [doi:10.1016/j.marchem.2016.01.008](https://doi.org/10.1016/j.marchem.2016.01.008)
2. Yan, M., Mo, S., Liu, Z., Korshin, G. (2025). Absorptivity Inversely
   Proportional to Spectral Slope in CDOM. *Environmental Science & Technology*
   59(14), 7156–7164.
   [doi:10.1021/acs.est.5c01019](https://doi.org/10.1021/acs.est.5c01019)
3. Zhang, C., Chen, P.-A., Kuznetsov, A.M., Masliy, A.N., Yan, M., Korshin, G.V.
   (2025). Effects of pH on the differential absorbance spectra, d-d transition
   bands and structural properties of copper complexes with humic substances and
   model compounds. *Chemosphere* 370, 143949.
   [doi:10.1016/j.chemosphere.2024.143949](https://doi.org/10.1016/j.chemosphere.2024.143949)
4. Zeng, R., Mannaerts, C.M., Lievens, C. (2023). Assessment of UV-VIS spectra
   analysis methods for quantifying the absorption properties of chromophoric
   dissolved organic matter (CDOM). *Frontiers in Environmental Science* 11,
   1152536.
   [doi:10.3389/fenvs.2023.1152536](https://doi.org/10.3389/fenvs.2023.1152536)
5. Korak, J.A., McKay, G. (2024). Critical review of fluorescence and absorbance
   measurements as surrogates for the molecular weight and aromaticity of
   dissolved organic matter. *Environmental Science: Processes & Impacts* 26,
   1663–1702.
   [doi:10.1039/d4em00183d](https://doi.org/10.1039/d4em00183d)
6. Park, Y., Lee, S., Noda, I., Jung, Y.M. (2026). Current Status and Trends of
   Two-Dimensional Correlation Spectroscopy (2D-COS). *Applied Spectroscopy* 80,
   939–980.
   [doi:10.1177/00037028261462577](https://doi.org/10.1177/00037028261462577)
7. Lee, C.E., Oh, H., Zhou, Y., Hur, J. (2026). A harmonized global prediction of
   biodegradable dissolved organic carbon in freshwater systems using optical
   indices and machine learning. *Environmental Research* 298, 124308.
   [doi:10.1016/j.envres.2026.124308](https://doi.org/10.1016/j.envres.2026.124308)
8. Helms, J.R., Stubbins, A., Ritchie, J.D., Minor, E.C., Kieber, D.J., Mopper, K.
   (2008). Absorption spectral slopes and slope ratios as indicators of molecular
   weight, source, and photobleaching of chromophoric dissolved organic matter.
   *Limnology and Oceanography* 53(3), 955–969.
   [doi:10.4319/lo.2008.53.3.0955](https://doi.org/10.4319/lo.2008.53.3.0955)
9. Loiselle, H., Bracchini, L., Dattilo, A.M., Ricci, M., Tognazzi, A., Cozar, A.,
   Rossi, C. (2009). The optical characterization of chromophoric dissolved
   organic matter using wavelength distribution of absorption spectral slopes.
   *Limnology and Oceanography* 54(2), 590–597.
   [doi:10.4319/lo.2009.54.2.0590](https://doi.org/10.4319/lo.2009.54.2.0590)
10. Twardowski, M.S., Boss, E., Sullivan, J.M., Donaghay, P.L. (2004). Modeling
    the spectral shape of absorption by chromophoric dissolved organic matter.
    *Marine Chemistry* 89, 69–88.
    [doi:10.1016/j.marchem.2004.02.008](https://doi.org/10.1016/j.marchem.2004.02.008)
11. Weishaar, J.L., Aiken, G.R., Bergamaschi, B.A., Fram, M.S., Fujii, R.,
    Mopper, K. (2003). Evaluation of specific ultraviolet absorbance as an
    indicator of the chemical composition and reactivity of dissolved organic
    carbon. *Environmental Science & Technology* 37, 4702–4708.
    [doi:10.1021/es030360x](https://doi.org/10.1021/es030360x)
12. Peuravuori, J., Pihlaja, K. (1997). Molecular size distribution and
    spectroscopic properties of aquatic humic substances. *Analytica Chimica
    Acta* 337, 133–149.
    [doi:10.1016/S0003-2670(96)00412-6](https://doi.org/10.1016/S0003-2670(96)00412-6)
13. Chen, Y., Senesi, N., Schnitzer, M. (1977). Information provided on humic
    substances by E4/E6 ratios. *Soil Science Society of America Journal* 41,
    352–358.
    [doi:10.2136/sssaj1977.03615995004100020037x](https://doi.org/10.2136/sssaj1977.03615995004100020037x)
14. Li, P., Hur, J. (2017). Utilization of UV-Vis spectroscopy and related data
    analyses for dissolved organic matter (DOM) studies: A review. *Critical
    Reviews in Environmental Science and Technology* 47, 131–154.
    [doi:10.1080/10643389.2017.1309186](https://doi.org/10.1080/10643389.2017.1309186)
15. Yan, M., Korshin, G.V. (2013). In situ study of binding of copper by fulvic
    acid: Comparison of differential absorbance data and model predictions.
    *Water Research* 47, 588–596.
    [doi:10.1016/j.watres.2012.10.020](https://doi.org/10.1016/j.watres.2012.10.020)
16. Hur, J., Lee, D.-H., Shin, H.-S. (2011). Characterization of spectral
    responses of humic substances upon UV irradiation using two-dimensional
    correlation spectroscopy. *Water Research* 45, 2965–2974.
    [doi:10.1016/j.watres.2011.03.013](https://doi.org/10.1016/j.watres.2011.03.013)
17. Hur, J., Williams, M.A., Schlautman, M.A. (2006). Evaluating spectroscopic
    and chromatographic techniques to resolve dissolved organic matter via end
    member mixing analysis. *Chemosphere* 63, 387–402.
    [doi:10.1016/j.chemosphere.2005.08.069](https://doi.org/10.1016/j.chemosphere.2005.08.069)
18. Noda, I. (2000). Generalized two-dimensional correlation spectroscopy.
    *Applied Spectroscopy* 54, 236A–248A.
    [doi:10.1366/0003702001950454](https://doi.org/10.1366/0003702001950454)
19. Savitzky, A., Golay, M.J.E. (1964). Smoothing and differentiation of data by
    simplified least squares procedures. *Analytical Chemistry* 36, 1627–1639.
    [doi:10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047)
20. O'Haver, T.C., Begley, T. (1981). Signal-to-noise ratio in higher-order
    derivative spectrometry. *Analytical Chemistry* 53, 1876–1878.
    [doi:10.1021/ac00235a036](https://doi.org/10.1021/ac00235a036)
21. Zhang, Z.-M., Chen, S., Liang, Y.-Z. (2010). Baseline correction using
    adaptive iteratively reweighted penalized least squares. *Analyst* 135,
    1138–1146.
    [doi:10.1039/b922045c](https://doi.org/10.1039/b922045c)
22. Eilers, P.H.C., Boelens, H.F.M. (2005). Baseline correction with asymmetric
    least squares smoothing. Leiden University Medical Centre report.
23. Rinnan, Å., van den Berg, F., Engelsen, S.B. (2009). Review of the most
    common pre-processing techniques for near-infrared spectra. *TrAC Trends in
    Analytical Chemistry* 28, 1201–1222.
    [doi:10.1016/j.trac.2009.07.007](https://doi.org/10.1016/j.trac.2009.07.007)
24. Hu, C., Muller-Karger, F.E., Vargo, G.A. (2002). Absorbance, absorption
    coefficient, and apparent quantum yield: A comment on common ambiguity in the
    use of these optical concepts. *Limnology and Oceanography* 47, 1261–1267.
    [doi:10.4319/lo.2002.47.4.1261](https://doi.org/10.4319/lo.2002.47.4.1261)
25. Omanović, D., Santín, A., Vukosav, P., et al. (2019). ASFit — an
    all-inclusive tool for analysis of UV–Vis spectra of colored dissolved
    organic matter (CDOM). *Computers & Geosciences* 133, 104334.
    [doi:10.1016/j.cageo.2019.104334](https://doi.org/10.1016/j.cageo.2019.104334)
26. Massicotte, P. (2026). cdom: R Functions to Model CDOM Spectra. CRAN.
    [CRAN](https://cran.r-project.org/web/packages/cdom/)
27. Pucher, M., Wünsch, U., Weigelhofer, G., Murphy, K., Hein, T., Graeber, D.
    (2019). staRdom: Versatile Software for Analyzing Spectroscopic Data of
    Dissolved Organic Matter in R. *Water* 11(11), 2366.
    [doi:10.3390/w11112366](https://doi.org/10.3390/w11112366)
28. Li, J., Liu, J., Tauqeer, M., Shao, Z. (2025). Water chemical oxygen demand
    prediction based on a one-dimensional multi-scale feature fusion
    convolutional neural network and ultraviolet-visible spectroscopy. *RSC
    Advances* 15.
    [doi:10.1039/d5ra00933b](https://doi.org/10.1039/d5ra00933b)
29. Lei, T., Zhang, H., Yang, R., Dong, G., Liu, H., Wu, N. (2023). Separation of
    the overlapped humic acid and BGP characteristic peaks using two-dimensional
    correlation fluorescence-UV-vis spectroscopy. *Spectrochimica Acta Part A*
    286, 121999.
    [doi:10.1016/j.saa.2022.121999](https://doi.org/10.1016/j.saa.2022.121999)
30. Dong, Z., Xu, J. (2024). Baseline estimation using optimized asymmetric least
    squares (O-ALS). *Measurement*.
31. Tauc, J. (1968). Optical properties of amorphous semiconductors. *Materials
    Research Bulletin* 3, 37–46.
32. Kubelka, P., Munk, F. (1931). Ein Beitrag zur Optik der Farbanstriche.
    *Zeitschrift für Technische Physik* 12, 593–601.
33. Jaumot, J., Gargallo, R., de Juan, A., Tauler, R. (2005). A graphical user
    friendly interface for MCR-ALS: a new tool for multivariate curve resolution
    in MATLAB. *Chemometrics and Intelligent Laboratory Systems* 76, 101–110.
    [doi:10.1016/j.chemolab.2005.01.003](https://doi.org/10.1016/j.chemolab.2005.01.003)

---

## Приложение A. Структура пакета и покрытие тестами

```
HumSpectra/ultraviolet/
  __init__.py        публичный API (обратная совместимость)
  base.py            as_series, frame_from, r2_score, check_recall_flag
  io.py              read_csv_uv, read_excel_uv, standart_uv_formatting,
                     check_uv_spectra_type_by_path, add_toc_to_spectra
  baseline.py        base_recall_uv (legacy), als_baseline, correct_baseline,
                     apply_baseline
  descriptors.py     отношения, интегралы, SUVA, E2/E3, E3/E4, E4/E6, CDOM
  slopes.py          calc_spectral_slope, calc_lambda_UV (legacy),
                     fit_exponential_slope, calc_slope_ratio (P0)
  decomposition.py   gaussian_decomposition (P0)
  differential.py    DAS_BAND_CENTERS/WIDTHS, differential_absorbance,
                     fit_das_bands (P0)
  derivatives.py     derivative_spectrum (P0)
  smoothing.py       smooth_uv_spectrum (legacy)
  plotting.py        plot_uv
```

| Файл тестов | Что проверяет |
|---|---|
| `tests/uv/test_api.py` | публичный API и обратная совместимость |
| `tests/uv/test_base.py` | `as_series`, `frame_from`, `R²`, `recall` |
| `tests/uv/test_baseline.py` | legacy-сдвиг, null point, ALS |
| `tests/uv/test_descriptors.py` | отношения, интегралы, SUVA, E2/E3, E4/E6, CDOM |
| `tests/uv/test_slopes.py` | два наклона, NLS, `SR`, кривизна, CI |
| `tests/uv/test_decomposition.py` | восстановление полос, BIC, чистый экспоненциал |
| `tests/uv/test_differential.py` | ΔA, DOC-нормировка, полосы DAS |
| `tests/uv/test_derivatives.py` | производные Савицкого-Голея |
| `tests/uv/test_io.py` | форматирование, CSV/Excel, тип спектра, TOC |
| `tests/uv/test_plotting_smoothing.py` | `plot_uv`, `smooth_uv_spectrum` |
| `tests/uv/test_uv_pipeline.py` | сквозной P0-конвейер на спектре ГВ |

Тесты: `python -m pytest tests/uv -q` → **79 passed**.

Проверка на синтетическом «гуминовом» спектре (220–600 нм, экспонента
`0.85·exp(−0.016(λ−250))` + полосы 278/16 нм и 350/30 нм + шум `2·10⁻⁴`):
`S275–295 = 0.0166 ± 0.0003` (истинное `0.016`), `SR = 0.94`,
`S_G = 0.0161`, обе полосы восстановлены (278 и 349 нм); время — 2.4 с
с бутстрепом на 100 итераций.

Legacy-функции сохранены с прежним поведением: `calc_e3_e4` по-прежнему
считает `A365/A465`, `calc_differential_absorption_spectrum` — отношение,
`base_recall_uv` — сдвиг. Это осознанно: старые расчёты воспроизводятся,
а новые методы доступны под явными именами (`fit_exponential_slope`,
`differential_absorbance`, `correct_baseline`).

---

## Приложение B. Чек-лист внедрения

- [ ] зафиксировать единицы (`A`, `a_g`, `SUVA`) и `path_length_cm` в `attrs`;
- [ ] `correct_baseline` как обязательный шаг до всех дескрипторов
      (сейчас доступен, но по умолчанию не включён);
- [x] NLS-наклон и `SR` вместо двухточечных;
- [x] гауссова декомпозиция с `max_components` и BIC;
- [x] DAS + полосы для серий;
- [x] производные SG;
- [ ] неопределённость (бутстреп) для всех дескрипторов
      (сейчас только для `S`);
- [ ] QC-флаги (насыщение, линейность, LOD, CV);
- [ ] golden-тесты на 3–5 реальных спектрах;
- [x] исправить докстринги `calc_e2_e3`, `calc_e3_e4`,
      `calc_differential_absorption_spectrum`;
- [x] обновить `README.md` и `docs/`;
- [x] решить судьбу `smooth_uv_spectrum`: оставлен как legacy.

---

## Приложение C. Миграция

Импорт не изменился:

```python
from HumSpectra import ultraviolet as uv          # как раньше
from HumSpectra.ultraviolet import calc_suva      # тоже работает
```

Что делать со старыми вызовами:

| Было | Стало | Комментарий |
|---|---|---|
| `calc_spectral_slope(ag, 275, 295)` | `fit_exponential_slope(data, 275, 295)` | возвращает `S`, `SE`, `CI`, `R²` |
| `base_recall_uv(data)` | `correct_baseline(data, method="null_point")` | старая функция помечена deprecated |
| `calc_differential_absorption_spectrum(...)` | `differential_absorbance(sample, reference)` | старая возвращала отношение |
| `read_csv_uv(path, baseline=True)` | `read_csv_uv(path, baseline=True, baseline_method="null_point")` | по умолчанию сохранён `legacy` |
| `smooth_uv_spectrum(df)` | без замены | оставлен как legacy; для новых задач — SG-сглаживание |

Версия пакета — `0.9.0` (`HumSpectra/ultraviolet/__init__.py`, `setup.py`).
Старые результаты воспроизводятся: поведение legacy-функций не менялось.




