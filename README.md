# Этот модуль предназначен для обработки и анализа спектров флуоресценции и ультрафиолетовых спектров гуминовых и гуминоподобных веществ. Модуль содержит необходимые функции для чтение, калибровки, обработки и анализа спектров.

# В модуле присутствуют следующие блоки кода:
## Модуль utilits, в котором находятся технические обработчики чтения и записи спектров, а также в нем находится блок удаления пика воды из спектров флуоресценции
## Модуль fluorescense,  в котором находятся функции расчета дескрипторов флуоресценции и функции создания графиков - 3D и 2D спектров флуоресценции соответственно
## Пакет `ultraviolet` (`HumSpectra/ultraviolet/`) — обработка УФ-спектров: чтение и форматирование, базовая линия (null point / ALS), дескрипторы (SUVA, E2/E3, E4/E6, интегральные отношения, наклоны), P0-алгоритмы (NLS-наклон с доверительным интервалом, slope ratio, гауссова декомпозиция, дифференциальная абсорбция DAS, производные Савицкого-Голея) и графики. Старый API сохранён: `from HumSpectra import ultraviolet as uv`. Обзор методов и план развития: [docs/uv_literature_review_2026-12-03.md](docs/uv_literature_review_2026-12-03.md). Тесты УФ: `python -m pytest tests/uv -q`.

# Установка:
## pip install git+https://github.com/Eickland/HumSpectra.git

# Обновление:
## pip install git+https://github.com/Eickland/HumSpectra.git --upgrade


# Масс-спектры FT-ICR: конвейер обработки
## Подпакет `HumSpectra.mass_spectra.pipeline` — модульная обработка FT-ICR MS: стадии с выбором алгоритмов, провенанс, replay, dataset-уровень, статья.
## Быстрый старт, стадии и инструкция по добавлению алгоритмов: [HumSpectra/mass_spectra/README.md](HumSpectra/mass_spectra/README.md).
## Для `.d`/`.raw` нужен msconvert; путь ищется автоматически (`humspectra-ms doctor`), новое устройство готовится скриптом `install.ps1`.
## Тесты: `python -m pytest tests -q`; CLI: `humspectra-ms describe --stage calibrate`.
