"""Pydantic-модели параметров алгоритмов (этап 1.2).

Каждая модель — контракт параметров одного шага: extra="forbid", frozen=True,
валидация диапазонов. Значения по умолчанию соответствуют classic_2026.

Описания полей (``description``) попадают в JSON Schema шага и показываются в
конструкторе web-интерфейса как всплывающие подсказки.
"""
from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..library import DEFAULT_ELEMENTS


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConvertParams(_Frozen):
    exe: Optional[str] = Field(
        default=None,
        description="Путь к msconvert.exe. Пусто — автопоиск: HUMSPECTRA_MSCONVERT, "
                    "сохранённая настройка, PATH, стандартные каталоги ProteoWizard.")
    ms_levels: str = Field(
        default="1-", description="Какие MS-уровни выгружать (msconvert --msLevel), "
                                  "например 1- или 1.")
    extra_filters: Tuple[str, ...] = Field(
        default=(), description="Дополнительные фильтры msconvert (по одному в строке), "
                                "например peakPicking false.")
    timeout_s: float = Field(default=1800.0, gt=0,
                             description="Таймаут конвертации одного файла, секунды.")
    overwrite: bool = Field(default=False,
                            description="Перезаписывать уже готовый mzML.")


class ReadParams(_Frozen):
    ms_level: int = Field(default=1, ge=1,
                          description="Номер MS-уровня для чтения профиля (обычно 1).")
    use_pyopenms: Optional[bool] = Field(
        default=None, description="Читать через pyopenms: да/нет. Пусто — авто "
                                  "(pyopenms, если установлен).")


class NoiseParams(_Frozen):
    window: float = Field(default=50.0, gt=0,
                          description="Ширина окна оценки шума по m/z, Да.")
    min_points: int = Field(default=2000, ge=1,
                            description="Минимум точек профиля в окне; иначе окно расширяется.")


class PeaksParams(_Frozen):
    sn: float = Field(default=6.0, gt=0,
                      description="Порог детекции: вершина пика ≥ SN × локальный шум. "
                                  "Это не число пиков.")
    noise_window: float = Field(
        default=50.0, gt=0,
        description="Окно шума, Да. Используется только если шум не передан "
                    "предыдущей стадией (обычно задаётся в шаге «Шум»).")


class BaselineParams(_Frozen):
    """Удаление базовой линии профиля (rolling/asls в одной карточке)."""
    method: Literal["rolling", "asls"] = Field(
        default="rolling", description="rolling — быстрый нижний конверт; asls — asymmetric least squares.")
    window_da: float = Field(default=50.0, gt=0, description="Окно нижнего конверта, Да (rolling).")
    quantile: float = Field(default=0.05, ge=0, le=1, description="Квантиль нижнего конверта (rolling).")
    lam: float = Field(default=1e5, gt=0, description="Параметр гладкости ALS.")
    p: float = Field(default=0.01, gt=0, lt=0.5, description="Асимметрия ALS.")
    iterations: int = Field(default=10, ge=1, le=50, description="Итерации ALS.")


class RollingBaselineParams(_Frozen):
    """Нижний конверт по окнам массы."""
    window_da: float = Field(default=50.0, gt=0, description="Окно нижнего конверта, Да.")
    quantile: float = Field(default=0.05, ge=0, le=1, description="Квантиль нижнего конверта.")


class ALSBaselineParams(_Frozen):
    """Asymmetric least squares baseline."""
    lam: float = Field(default=1e5, gt=0, description="Параметр гладкости.")
    p: float = Field(default=0.01, gt=0, lt=0.5, description="Асимметрия.")
    iterations: int = Field(default=10, ge=1, le=50, description="Число итераций.")


class SNIPParams(_Frozen):
    """Statistics-sensitive Non-linear Iterative Peak-clipping."""
    iterations: int = Field(default=40, ge=1, le=500,
                            description="Максимальная полуширина клиппинга, точки.")
    decreasing: bool = Field(default=True,
                             description="Идти от больших окон к малым (классический SNIP).")
    log_transform: bool = Field(default=True,
                                description="Лог-лог преобразование для широкого динамического диапазона.")


class PolyfitParams(_Frozen):
    """Полиномиальная базовая линия по нижнему конверту."""
    window_da: float = Field(default=100.0, gt=0, description="Окно для нижнего конверта, Да.")
    order: int = Field(default=3, ge=0, le=10, description="Степень полинома.")
    quantile: float = Field(default=0.05, ge=0, le=1, description="Квантиль нижнего конверта.")


class WaveletParams(_Frozen):
    """Пик-пикинг по непрерывному вейвлет-преобразованию (Ricker)."""
    sn: float = Field(default=6.0, gt=0, description="Порог по локальному шуму.")
    max_scale: int = Field(default=8, ge=1, le=50, description="Максимальный масштаб CWT, точки.")
    merge_points: int = Field(default=3, ge=1, le=50,
                              description="Склеивать кандидатов в пределах стольких точек профиля.")
    wavelet: Literal["ricker"] = "ricker"


class CalibrationParams(_Frozen):
    calib_sn: float = Field(
        default=10.0, gt=0,
        description="Пики с S/N ≥ значения участвуют в калибровке (кандидаты в калибранты).")
    n_strong: int = Field(default=1500, ge=1,
                          description="Сколько самых сильных пиков учитывать максимум.")
    max_shift_ppm: float = Field(
        default=5.0, gt=0,
        description="Полуширина поиска постоянного сдвига масс, ppm (свободный член "
                    "модели err = a + b·(m−400)/100). Не окно приписывания формул и не "
                    "предел итоговой поправки.")
    max_slope_ppm_per_100da: float = Field(
        default=2.0, ge=0, description="Предел наклона ошибки, ppm на 100 Да.")
    periodic: bool = Field(default=True,
                           description="Искать периодическую составляющую ошибки по 1/m.")
    period_range: Tuple[float, float] = Field(
        default=(1.40e-5, 1.48e-5),
        description="Диапазон периода периодической ошибки, 1/Да.")
    tolerances: Tuple[float, ...] = Field(
        default=(2.0, 1.2, 0.8, 0.6),
        description="Окна отбора калибрантов, ppm: перебираются по порядку (2 → 1.2 → "
                    "0.8 → 0.6).")
    min_calibrants: int = Field(default=30, ge=2,
                                description="Минимум калибрантов; иначе калибровка не применяется.")

    @field_validator("period_range")
    @classmethod
    def _period_range(cls, v):
        if v[0] <= 0 or v[1] <= v[0]:
            raise ValueError("period_range must be (min, max) with 0 < min < max")
        return v

    @field_validator("tolerances")
    @classmethod
    def _tolerances(cls, v):
        if not v or any(x <= 0 for x in v):
            raise ValueError("tolerances must be non-empty and positive")
        return v


class LibraryParams(_Frozen):
    elements: Dict[str, Tuple[int, int]] = Field(
        default_factory=lambda: dict(DEFAULT_ELEMENTS),
        description="Допустимые диапазоны элементов как JSON {элемент: [min, max]}.")
    sign: Literal["-", "+", "0"] = Field(
        default="-", description="Знак иона: [M−H]⁻ (−), [M+H]⁺ (+) или 0 (без заряда).")

    @field_validator("elements")
    @classmethod
    def _elements(cls, v):
        if "C" not in v:
            raise ValueError("elements must contain C")
        for el, (lo, hi) in v.items():
            if lo < 0 or hi <= lo:
                raise ValueError(f"elements[{el}] must be (lo, hi) with 0 <= lo < hi")
        return v


class AssignmentParams(_Frozen):
    sigma_k: float = Field(
        default=3.0, gt=0,
        description="Окно приписывания = k·σ точности спектра, но в пределах "
                    "tol_min…tol_max.")
    tol_min: float = Field(default=0.5, gt=0,
                           description="Нижняя граница окна приписывания, ppm.")
    tol_max: float = Field(default=1.0, gt=0,
                           description="Верхняя граница окна приписывания, ppm.")
    tol_ppm: Optional[float] = Field(
        default=None, gt=0,
        description="Фиксированное окно приписывания, ppm. Пусто — адаптивное по σ.")
    charge_max: int = Field(
        default=1, ge=1, le=10,
        description="Максимальный заряд иона при приписывании (1 — только [M±H]).")

    @model_validator(mode="after")
    def _tol_order(self):
        if self.tol_min > self.tol_max:
            raise ValueError("tol_min must be <= tol_max")
        return self


class ChofitParams(_Frozen):
    """Fused CHOFIT-подобное приписывание: N/S-перебор + C/O-сетка + H по массе."""
    c_min: int = Field(default=4, ge=1)
    c_max: int = Field(default=50, ge=1)
    h_min: int = Field(default=4, ge=0)
    h_max: int = Field(default=100, ge=1)
    o_min: int = Field(default=0, ge=0)
    o_max: int = Field(default=25, ge=0)
    n_max: int = Field(default=1, ge=0)
    s_max: int = Field(default=1, ge=0)
    charge_max: int = Field(default=1, ge=1, le=10)
    tol_ppm: float = Field(default=0.5, gt=0, le=10)


class MassDiffParams(_Frozen):
    """Масс-разностная калибровка: пары пиков, повторяющиеся разности, робастная подгонка."""
    max_delta_da: float = Field(default=50.0, gt=0,
                                description="Максимальная разность масс в паре, Да.")
    max_neighbors: int = Field(default=250, ge=1,
                               description="Сколько соседних пиков перебирать для пар.")
    strong_sn: float = Field(default=50.0, gt=0,
                             description="Пики с S/N ≥ значения участвуют в поиске разностей.")
    tol_mda: float = Field(default=2.0, gt=0,
                           description="Абсолютный допуск совпадения разности, мДа.")
    tol_rel: float = Field(default=3e-6, gt=0,
                           description="Относительный допуск совпадения разности (доля).")
    bin_width_da: float = Field(default=25.0, gt=0,
                                description="Ширина бина по массе для оценки повторяемости "
                                            "разностей, Да.")
    min_pairs: int = Field(default=200, ge=1,
                           description="Минимум пар пиков для калибровки.")
    min_bin_pairs: int = Field(default=30, ge=1,
                               description="Минимум пар пиков в бине.")
    min_recurrence: int = Field(default=3, ge=1,
                                description="Минимум повторов разности, чтобы считать её "
                                            "фрагментом.")
    fit: Literal["linear", "quadratic"] = Field(
        default="linear", description="Модель ошибки: линейная или квадратичная.")
    fragment_set: Literal["dom", "dom_ns", "lignosulfonate", "custom", "file"] = Field(
        default="dom", description="Набор фрагментов: DOM, DOM+NS, лигносульфонаты, "
                                   "свой список или файл.")
    custom_diffs: Dict[str, float] = Field(
        default_factory=dict,
        description="Свои разности {имя: масса} — только для fragment_set=custom.")
    fragments_file: Optional[str] = Field(
        default=None, description="Файл с фрагментами — только для fragment_set=file.")

    @model_validator(mode="after")
    def _fragments(self):
        if self.fragment_set == "custom":
            if len(self.custom_diffs) < 2:
                raise ValueError("custom_diffs must contain at least 2 fragments")
            if any((not k) or (v <= 0) for k, v in self.custom_diffs.items()):
                raise ValueError("custom_diffs must be non-empty names with positive masses")
            if self.fragments_file:
                raise ValueError("fragments_file is only for fragment_set='file'")
        elif self.fragment_set == "file":
            if not self.fragments_file:
                raise ValueError("fragments_file is required for fragment_set='file'")
            if self.custom_diffs:
                raise ValueError("custom_diffs only allowed with fragment_set='custom'")
        else:
            if self.custom_diffs or self.fragments_file:
                raise ValueError("custom_diffs/fragments_file require custom/file fragment_set")
        return self


class ReferenceOffsetParams(_Frozen):
    """Калибровка бланка/пробы по эталонной пробе: мода сдвига по общим пикам."""
    window_ppm: float = Field(default=5.0, gt=0,
                              description="Окно поиска общих пиков с эталоном, ppm.")
    bin_ppm: float = Field(default=0.1, gt=0,
                           description="Ширина бина по сдвигу при поиске моды, ppm.")
    select_ppm: float = Field(default=0.5, gt=0,
                              description="Окно отбора общих пиков после оценки сдвига, ppm.")
    min_common: int = Field(default=10, ge=1,
                            description="Минимум общих пиков для оценки сдвига.")


class CompositeParams(_Frozen):
    """Load-поправка + CHO/Hough + sigma(m)."""
    load_a: float = Field(default=0.0,
                          description="Свободный член load-поправки, ppm.")
    load_b: float = Field(default=0.0,
                          description="Коэффициент load-поправки при log10(TIC/ref), ppm.")
    load_ref: float = Field(default=1e9, gt=0,
                            description="Опорный TIC для load-поправки.")
    load_ppm: Optional[float] = Field(
        default=None, description="Фиксированная load-поправка, ppm. Пусто — по модели или "
                                  "параметрам load_a/load_b.")
    sigma_bins: int = Field(default=6, ge=2,
                            description="Число бинов по массе для кривой σ(m).")
    use_sigma_curve: bool = Field(
        default=True, description="Использовать σ(m) как окно приписывания вместо константы.")
    hough: CalibrationParams = Field(
        default_factory=CalibrationParams,
        description="Параметры внутренней калибровки Хаф/LOWESS.")


class AutoParams(_Frozen):
    """Явная цепочка: composite -> mass_diff -> none, с fallback_from."""
    composite: CompositeParams = Field(
        default_factory=CompositeParams,
        description="Параметры первой попытки — composite (load + Хаф + σ(m)).")
    mass_diff: MassDiffParams = Field(
        default_factory=MassDiffParams,
        description="Параметры второй попытки — масс-разностная калибровка.")
    cho_min: int = Field(default=30, ge=0,
                         description="Минимум CHO-формул, чтобы запускать composite.")


class IsotopeParams(_Frozen):
    ppm: float = Field(default=1.0, gt=0,
                       description="Допуск поиска изотополога (+1.00336 Да), ppm.")
    ratio_min: float = Field(default=0.33, gt=0,
                             description="Нижняя граница отношения интенсивности изотополога "
                                         "к ожидаемому.")
    ratio_max: float = Field(default=3.0, gt=0,
                             description="Верхняя граница отношения интенсивности изотополога "
                                         "к ожидаемому.")
    visible_sn: float = Field(
        default=8.0, gt=0,
        description="Изотополог обязателен, если ожидаемая интенсивность ≥ SN × шум.")

    @model_validator(mode="after")
    def _ratio_order(self):
        if self.ratio_min >= self.ratio_max:
            raise ValueError("ratio_min must be < ratio_max")
        return self


class CleanupParams(_Frozen):
    fatty_acids: Tuple[int, int] = Field(
        default=(12, 18), description="Диапазон длин углеродной цепи жирных кислот.")
    remove_blank: bool = Field(default=True,
                               description="Удалять формулы, найденные в бланке.")
    remove_contaminants: bool = Field(default=True,
                                      description="Удалять загрязнители ESI(−).")
    remove_polyether: bool = Field(default=True,
                                   description="Удалять полиэфирные гомологические ряды.")
    hc_range: Tuple[float, float] = Field(default=(0.3, 2.0),
                                          description="Допустимый диапазон H/C.")
    oc_max: float = Field(default=1.0, gt=0,
                          description="Максимальное отношение O/C.")
    o_min: int = Field(default=1, ge=0,
                       description="Минимальное число атомов кислорода в формуле.")

    @field_validator("fatty_acids")
    @classmethod
    def _fatty(cls, v):
        if v[0] <= 0 or v[1] < v[0]:
            raise ValueError("fatty_acids must be (min, max) with 0 < min <= max")
        return v

    @field_validator("hc_range")
    @classmethod
    def _hc(cls, v):
        if v[0] >= v[1]:
            raise ValueError("hc_range must be (min, max) with min < max")
        return v


class DescriptorParams(_Frozen):
    """Дескрипторы формул сейчас без параметров."""
    pass


class NomspectraDescriptorParams(_Frozen):
    """[NOM-EXT] Единый набор дескрипторов NOMspectra поверх формул HumSpectra.

    ``mol_class`` — схема классов NOMspectra (None → laszakovits); флаги
    отключают группы колонок (``AI_nom``/``DBE_AI``/``CAI``, ``CRAM_nom``,
    ``Ke``/``KMD``, ``class_nom``, ``brutto``).
    """
    mol_class: Optional[Literal["kellerman", "perminova", "laszakovits"]] = Field(
        default=None, description="Схема молекулярных классов. Пусто — laszakovits.")
    add_ai: bool = Field(default=True,
                         description="Добавить AI_nom, DBE_AI и CAI.")
    add_cram: bool = Field(default=True, description="Добавить CRAM_nom.")
    add_kendrick: bool = Field(default=True,
                               description="Добавить дескрипторы Кендрика (Ke, KMD).")
    add_class: bool = Field(default=True, description="Добавить классы NOMspectra (class_nom).")
    add_brutto: bool = Field(default=True, description="Добавить брутто-формулу NOMspectra.")


class TmdsParams(_Frozen):
    """[NOM-EXT] Нативное TMDS-приписывание в нейтральной массе.

    Разности считаются по ``M = (mz + shift)·z``; C13-фильтр — только по массе;
    при неоднозначности заряда выбирается лучший ppm, при равенстве — меньший z.
    ``max_anchors`` ограничивает число якорей (сильнейшие по интенсивности).
    """
    p: float = Field(default=0.2, gt=0, lt=1,
                     description="Минимальная относительная интенсивность разности TMDS.")
    wide: int = Field(default=10, ge=1,
                      description="Минимальное расстояние между пиками TMDS, шагов по 0.001 Да.")
    max_delta: float = Field(default=300.0, gt=0, le=2000,
                             description="Максимальная разность масс TMDS, Да.")
    c13_filter: bool = Field(default=True,
                             description="Использовать только якоря с ¹³C-сателлитом.")
    c13_ppm: float = Field(default=0.5, gt=0,
                           description="Допуск поиска ¹³C-сателлита, ppm.")
    tmds_error: float = Field(default=0.001, gt=0,
                              description="Допуск приписывания формулы разности, Да.")
    tmds_brutto_dict: Optional[Dict[str, Tuple[int, int]]] = Field(
        default=None,
        description="Диапазоны формулы разности (могут быть отрицательными). "
                    "Пусто — C(-1,20), H(-4,40), O(-1,20), N(-1,2).")
    tmds_max_num: Optional[int] = Field(
        default=None, ge=1, description="Оставить не более N самых интенсивных разностей.")
    rel_error: float = Field(default=3.0, gt=0,
                             description="Допуск совпадения массы с якорем, ppm.")
    charge_max: Optional[int] = Field(
        default=None, ge=1, le=10,
        description="Максимальный заряд при TMDS; пусто — из assign/ctx.meta.")
    max_anchors: int = Field(default=2000, ge=2,
                             description="Максимум якорей (сильнейшие по интенсивности).")
    formula_check: Literal["basic", "none"] = Field(
        default="basic",
        description="Проверка формулы: basic — CHONS, C≥1, элементы ≥0.")
    fallback: Literal["assign", "error"] = Field(
        default="assign",
        description="Если TMDS не построился: оставить исходное assign или ошибка.")

    @model_validator(mode="after")
    def _check_tmds(self):
        if self.tmds_brutto_dict is not None:
            for el, rng in self.tmds_brutto_dict.items():
                if not isinstance(rng, (tuple, list)) or len(rng) != 2:
                    raise ValueError(f"tmds_brutto_dict[{el}] must be (lo, hi)")
                if int(rng[1]) <= int(rng[0]):
                    raise ValueError(f"tmds_brutto_dict[{el}] must be (lo, hi) with lo < hi")
        return self


class TmdsAutoParams(_Frozen):
    """[NOM-EXT] Композит: обычное assign/nearest + нативный TMDS в одной стадии."""
    assign: AssignmentParams = Field(default_factory=AssignmentParams,
                                     description="Параметры первичного assign/nearest.")
    tmds: TmdsParams = Field(default_factory=TmdsParams,
                             description="Параметры TMDS-обогащения.")


class PeakTableParams(_Frozen):
    """[TABLE-IN] Таблица уже извлечённых пиков → ``ctx.spectrum``/``ctx.peaks``.

    Заменяет начальные стадии ``convert → read → noise → peaks``: файл
    CSV/TXT/TSV/XLSX/XLS читается напрямую (см. ``pipeline.tables``), профиль не
    нужен. Шум для ``SN``: колонка ``noise``, затем ``SN``, иначе квантиль
    интенсивностей ``noise_quantile`` (не ниже ``noise_floor``).
    """
    sep: Optional[str] = Field(default=None,
                               description="Разделитель колонок. Пусто — автоопределение.")
    sheet: Union[int, str] = Field(default=0,
                                   description="Лист Excel: номер (с 0) или имя.")
    engine: Optional[str] = Field(default=None,
                                  description="Движок чтения Excel. Пусто — авто.")
    auto_mapper: bool = Field(
        default=True,
        description="Автоматически приводить m/z, I и похожие колонки к mass/intensity.")
    mapper: Dict[str, str] = Field(
        default_factory=dict,
        description="Переименование колонок как JSON {из файла: к виду HumSpectra}.")
    intens_min: Optional[float] = Field(default=None,
                                        description="Отбросить пики с интенсивностью ниже.")
    intens_max: Optional[float] = Field(default=None,
                                        description="Отбросить пики с интенсивностью выше.")
    mass_min: Optional[float] = Field(default=None,
                                      description="Отбросить пики с m/z ниже.")
    mass_max: Optional[float] = Field(default=None,
                                      description="Отбросить пики с m/z выше.")
    use_columns: bool = Field(
        default=True,
        description="Брать шум из колонок noise/SN файла, а не считать квантиль.")
    noise_quantile: float = Field(
        default=0.1, gt=0, lt=1,
        description="Квантиль интенсивностей как оценка шума, если колонок нет.")
    noise_floor: float = Field(default=1e-12, gt=0,
                               description="Минимальный шум (защита от деления на ноль).")

    @model_validator(mode="after")
    def _limits(self):
        if self.intens_min is not None and self.intens_max is not None and self.intens_min >= self.intens_max:
            raise ValueError("intens_min must be < intens_max")
        if self.mass_min is not None and self.mass_max is not None and self.mass_min >= self.mass_max:
            raise ValueError("mass_min must be < mass_max")
        return self


class NomCalibrationParams(_Frozen):
    """[NOM-EXT] Калибровка NOMspectra **до assign**: ``ErrorTable`` → модель масс.

    Строит временный NOM-спектр из ``ctx.peaks`` (сырые m/z), считает карту
    ошибок ``ErrorTable.assign_error`` / ``massdiff_error`` / ``etalon_error``
    и превращает её в ``CalibrationModel`` (``mz_cal = mz/(1+ppm·1e-6)``).
    ``fallback`` срабатывает, если KDE-карта вырождена/пуста: ``median`` —
    постоянная поправка по медиане ошибки приписывания (только ``assign``),
    ``none`` — без поправки, ``error`` — пробросить исключение.
    """
    method: Literal["assign", "mdm", "etalon"] = Field(
        default="assign", description="Метод карты ошибок NOMspectra.")
    ppm: float = Field(default=3.0, gt=0, le=100,
                       description="Допуск приписывания для карты ошибок, ppm.")
    brutto_dict: Optional[Dict[str, Tuple[int, int]]] = Field(
        default=None,
        description="Диапазоны элементов для assign_error (JSON). Пусто — NOMspectra "
                    "C 4–29, H 4–59, O 0–19.")
    mode: Optional[Literal["-", "+", "0"]] = Field(
        default=None, description="Режим ионизации. Пусто — sign из library-стадии.")
    quart: float = Field(default=0.9, gt=0, lt=1,
                         description="Квантиль интенсивностей для etalon_error.")
    etalon: Optional[str] = Field(
        default=None, description="Путь к эталонному спектру для method='etalon'.")
    calib_sn: float = Field(
        default=0.0, ge=0,
        description="Брать в калибровку только пики с SN не ниже. 0 — все пики.")
    min_points: int = Field(default=30, ge=3,
                            description="Минимум пиков для построения карты ошибок.")
    min_bins: int = Field(default=20, ge=2,
                          description="Минимум точек карты ошибок после KDE.")
    fallback: Literal["median", "none", "error"] = Field(
        default="median",
        description="Что делать, если карта ошибок вырождена: медиана, без поправки, ошибка.")
    extrapolate: Literal["clip", "linear"] = Field(
        default="clip", description="Поведение модели вне диапазона карты ошибок.")

    @model_validator(mode="after")
    def _check(self):
        if self.method == "etalon" and not self.etalon:
            raise ValueError("etalon path is required for method='etalon'")
        if self.brutto_dict is not None:
            for el, rng in self.brutto_dict.items():
                if not isinstance(rng, (tuple, list)) or len(rng) != 2:
                    raise ValueError(f"brutto_dict[{el}] must be (lo, hi)")
                if int(rng[1]) <= int(rng[0]):
                    raise ValueError(f"brutto_dict[{el}] must be (lo, hi) with lo < hi")
        return self
