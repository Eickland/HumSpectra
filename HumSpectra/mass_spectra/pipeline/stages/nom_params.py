"""Pydantic-модели параметров стадий NOMspectra.

[NOM-PORT] Один класс = параметры одной стадии. ``extra="forbid"`` и
``frozen=True`` — как у остальных стадий HumSpectra; значения по умолчанию
повторяют значения NOMspectra 1.0.0 (если в оригинале их не было — указаны
явно и отмечены ``[NOM-DEF]``).

Описания полей (``description``) попадают в JSON Schema шага и показываются в
конструкторе web-интерфейса как всплывающие подсказки.
"""
from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple, Union

from pydantic import Field, model_validator

from .params import _Frozen

Sign = Literal["-", "+", "0"]
MolClass = Literal["kellerman", "perminova", "laszakovits"]


def _check_ranges(v, name: str):
    """Проверить полуинтервалы ``{элемент: (lo, hi)}``."""
    for el, rng in v.items():
        if not isinstance(rng, (tuple, list)) or len(rng) != 2:
            raise ValueError(f"{name}[{el}] must be (lo, hi)")
        lo, hi = int(rng[0]), int(rng[1])
        if hi <= lo:
            raise ValueError(f"{name}[{el}] must be (lo, hi) with lo < hi")
    return v


class NomLoadParams(_Frozen):
    """[NOM-STAGE: load/nom_table] Чтение таблицы пиков: CSV/TXT/TSV/XLSX/XLS.

    ``sep=None`` — автоопределение разделителя; ``sheet`` — лист Excel;
    ``auto_mapper`` — приведение ``m/z``/``I``/… к ``mass``/``intensity``.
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
        description="Переименование колонок как JSON {из файла: к виду NOMspectra}.")
    take_columns: Tuple[str, ...] = Field(
        default=(), description="Оставить только эти колонки (имена из файла).")
    ignore_columns: Tuple[str, ...] = Field(
        default=(), description="Исключить эти колонки (имена из файла).")
    take_only_mz: bool = Field(default=False,
                               description="Читать только колонку m/z (без интенсивности).")
    intens_min: Optional[float] = Field(default=None,
                                        description="Отбросить пики с интенсивностью ниже.")
    intens_max: Optional[float] = Field(default=None,
                                        description="Отбросить пики с интенсивностью выше.")
    mass_min: Optional[float] = Field(default=None, description="Отбросить пики с m/z ниже.")
    mass_max: Optional[float] = Field(default=None, description="Отбросить пики с m/z выше.")
    assign_mark: bool = Field(default=False,
                              description="Брать готовую метку assign из колонки файла.")
    name: Optional[str] = Field(default=None,
                                description="Имя спектра. Пусто — имя файла.")

    @model_validator(mode="after")
    def _limits(self):
        if self.intens_min is not None and self.intens_max is not None and self.intens_min >= self.intens_max:
            raise ValueError("intens_min must be < intens_max")
        if self.mass_min is not None and self.mass_max is not None and self.mass_min >= self.mass_max:
            raise ValueError("mass_min must be < mass_max")
        return self


class NomNoiseFilterParams(_Frozen):
    """[NOM-STAGE: noise/nom_noise_filter] Отсечение шума (intensity | quantile | auto×force)."""
    force: float = Field(
        default=1.5, gt=0,
        description="Множитель к авто-порогу шума (режим auto × force).")
    intensity: Optional[float] = Field(
        default=None, description="Абсолютный порог интенсивности (взаимоисключающе с quantile).")
    quantile: Optional[float] = Field(
        default=None, gt=0, lt=1,
        description="Квантиль интенсивности как порог, 0…1 (взаимоисключающе с intensity).")

    @model_validator(mode="after")
    def _one_mode(self):
        if self.intensity is not None and self.quantile is not None:
            raise ValueError("use either intensity or quantile")
        return self


class NomAssignParams(_Frozen):
    """[NOM-STAGE: assign/nom_assign] Приписывание формул по массе (NOMspectra ``assign``).

    ``rel_error`` и ``abs_error`` взаимоисключающие; при ``abs_error`` нужно
    явно передать ``rel_error=None``. ``charge_max`` — максимальный заряд.
    """
    brutto_dict: Optional[Dict[str, Tuple[int, int]]] = Field(
        default=None,
        description="Допустимые диапазоны элементов {элемент: [min, max]}; пусто — из рецепта.")
    rel_error: Optional[float] = Field(
        default=0.5, gt=0, description="Относительная ошибка приписывания, ppm.")
    abs_error: Optional[float] = Field(
        default=None, gt=0,
        description="Абсолютная ошибка приписывания, Да; вместо rel_error.")
    sign: Sign = Field(default="-", description="Знак иона: −, + или 0 (без заряда).")
    mass_min: Optional[float] = Field(default=None,
                                      description="Нижняя граница m/z для приписывания.")
    mass_max: Optional[float] = Field(default=None,
                                      description="Верхняя граница m/z для приписывания.")
    intensity_min: Optional[float] = Field(default=None,
                                           description="Нижняя граница интенсивности пиков.")
    intensity_max: Optional[float] = Field(default=None,
                                           description="Верхняя граница интенсивности пиков.")
    charge_max: int = Field(default=1, ge=1, description="Максимальный заряд иона.")

    @model_validator(mode="after")
    def _errors(self):
        if self.rel_error is not None and self.abs_error is not None:
            raise ValueError("one of rel_error or abs_error must be None")
        if self.rel_error is None and self.abs_error is None:
            raise ValueError("rel_error or abs_error is required")
        if self.brutto_dict is not None:
            _check_ranges(self.brutto_dict, "brutto_dict")
        return self


class NomBasicParams(_Frozen):
    """[NOM-STAGE: cleanup/nom_drop_unassigned, merge/*, elements/*, calc/nom_calc_mass] Без параметров."""


class NomCalcErrorParams(_Frozen):
    """[NOM-STAGE: calc/nom_calc_error] ``sign``: None — из метаданных/по средней ошибке."""
    sign: Optional[Sign] = Field(
        default=None, description="Знак иона; пусто — из метаданных или по средней ошибке.")


class NomC13Params(_Frozen):
    """[NOM-STAGE: isotopes/nom_filter_by_c13] Поиск пика +1.003355 Да."""
    rel_error: float = Field(default=0.5, gt=0,
                             description="Допуск поиска пика +1.003355 Да, ppm.")
    remove: bool = Field(default=False,
                         description="Удалять пики, опознанные как ¹³C-изотопологи.")


class NomNormalizeParams(_Frozen):
    """[NOM-STAGE: normalize/nom_normalize] Нормировка интенсивности."""
    how: Literal["sum", "max", "median", "mean"] = Field(
        default="sum", description="Нормировка: сумма, максимум, медиана или среднее.")


class NomDescriptorsParams(_Frozen):
    """[NOM-STAGE: descriptors/nom_*] Пустые параметры отдельных дескрипторов."""


class NomMolClassParams(_Frozen):
    """[NOM-STAGE: descriptors/nom_mol_class] Схема классов."""
    how: Optional[MolClass] = Field(
        default=None,
        description="Схема молекулярных классов: kellerman, perminova, laszakovits; "
                    "пусто — laszakovits.")


class NomMetricsParams(_Frozen):
    """[NOM-STAGE: metrics/nom_mol_metrics] Средние метрики (weight по умолчанию)."""
    metrics: Tuple[str, ...] = Field(
        default=(), description="Какие метрики считать; пусто — все стандартные.")
    func: Literal["weight", "mean", "median", "max", "min", "std"] = Field(
        default="weight",
        description="Агрегат: взвешенный по интенсивности, среднее, медиана, max, min, std.")


class NomDensityParams(_Frozen):
    """[NOM-STAGE: metrics/nom_mol_density] Плотность молекулярных классов."""
    how_average: Literal["weight", "count"] = Field(
        default="weight",
        description="Усреднение плотности: по интенсивности (weight) или по числу (count).")
    how: Optional[MolClass] = Field(default=None,
                                    description="Схема классов; пусто — laszakovits.")


class NomSquaresParams(_Frozen):
    """[NOM-STAGE: metrics/nom_vk_squares] 20 квадратов Ван-Кревелена."""
    how_average: Literal["weight", "count"] = Field(
        default="weight",
        description="Усреднение: по интенсивности (weight) или по числу (count).")


class NomDbeVsOParams(_Frozen):
    """[NOM-STAGE: metrics/nom_dbe_vs_o] Линейная подгонка DBE = a·nO + b."""
    olim: Optional[Tuple[int, int]] = Field(
        default=None, description="Диапазон числа атомов O для подгонки; пусто — все.")

    @model_validator(mode="after")
    def _olim(self):
        if self.olim is not None and self.olim[0] >= self.olim[1]:
            raise ValueError("olim must be (min, max) with min < max")
        return self


class NomRecalParams(_Frozen):
    """[NOM-STAGE: calibrate/nom_error_table, calibrate/nom_recalibrate] Карта ошибок масс."""
    method: Literal["assign", "mdm", "etalon"] = Field(
        default="assign",
        description="Метод карты ошибок: assign (по приписанным), mdm (масс-разности) "
                    "или etalon (по эталону).")
    ppm: float = Field(default=3.0, gt=0,
                       description="Окно отбора пиков для карты ошибок, ppm.")
    brutto_dict: Optional[Dict[str, Tuple[int, int]]] = Field(
        default=None, description="Диапазоны элементов для перекалибровки; пусто — из рецепта.")
    mode: Sign = Field(default="-", description="Знак иона для перекалибровки.")
    quart: float = Field(default=0.9, gt=0, lt=1,
                         description="Квантиль отсечения выбросов, 0…1.")
    etalon: Optional[str] = Field(
        default=None, description="Путь к эталонной таблице — для method=etalon.")
    reassign: bool = Field(default=False,
                           description="Переприписать формулы после перекалибровки.")
    assign_params: NomAssignParams = Field(
        default_factory=NomAssignParams,
        description="Параметры приписывания для перекалибровки.")

    @model_validator(mode="after")
    def _etalon(self):
        if self.method == "etalon" and not self.etalon:
            raise ValueError("etalon path is required for method='etalon'")
        if self.brutto_dict is not None:
            _check_ranges(self.brutto_dict, "brutto_dict")
        return self


class NomTmdsCalcParams(_Frozen):
    """[NOM-STAGE: tmds/nom_tmds_calc] TMDS: разности масс, ``p`` — порог интенсивности."""
    p: float = Field(default=0.2, gt=0, le=1,
                     description="Порог относительной интенсивности пиков для TMDS, 0…1.")
    wide: int = Field(default=10, ge=1, description="Ширина окна по числу пиков.")
    c13_filter: bool = Field(default=True,
                             description="Исключать ¹³C-изотопологи из расчёта.")
    other: Optional[str] = Field(default=None,
                                 description="Второй спектр для сравнения; пусто — не нужен.")


class NomTmdsAssignParams(_Frozen):
    """[NOM-STAGE: tmds/nom_tmds_assign] Формула разности по абсолютной ошибке (Да)."""
    error: float = Field(default=0.001, gt=0,
                         description="Допуск совпадения разности масс, Да.")
    brutto_dict: Optional[Dict[str, Tuple[int, int]]] = Field(
        default=None, description="Диапазоны элементов для формул разностей; пусто — из рецепта.")
    max_num: Optional[int] = Field(default=None, ge=1,
                                   description="Максимум формул разности на один пик.")

    @model_validator(mode="after")
    def _brutto(self):
        if self.brutto_dict is not None:
            _check_ranges(self.brutto_dict, "brutto_dict")
        return self


class NomAssignByTmdsParams(_Frozen):
    """[NOM-STAGE: tmds/nom_assign_by_tmds] Дописать неприписанные пики по TMDS."""
    rel_error: float = Field(default=3.0, gt=0,
                             description="Относительная ошибка приписывания по TMDS, ppm.")
    p: float = Field(default=0.2, gt=0, le=1,
                     description="Порог относительной интенсивности пиков, 0…1.")
    max_num: Optional[int] = Field(default=None, ge=1,
                                   description="Максимум формул на один пик.")
    c13_filter: bool = Field(default=True,
                             description="Исключать ¹³C-изотопологи.")
    tmds_brutto_dict: Optional[Dict[str, Tuple[int, int]]] = Field(
        default=None, description="Диапазоны элементов для TMDS-брутто; пусто — из рецепта.")
    reuse_tmds: bool = Field(default=True,
                             description="Использовать уже найденные TMDS, не пересчитывать.")

    @model_validator(mode="after")
    def _brutto(self):
        if self.tmds_brutto_dict is not None:
            _check_ranges(self.tmds_brutto_dict, "tmds_brutto_dict")
        return self


class NomTmdsBruttoParams(_Frozen):
    """[NOM-STAGE: tmds/nom_tmds_brutto] TMDS по расчётным массам формул."""


class NomSetOpParams(_Frozen):
    """[NOM-STAGE: compare/nom_set_op] Теоретико-множественная операция над двумя спектрами."""
    op: Literal["or", "and", "sub", "xor", "intens_sub"] = Field(
        default="or", description="Операция: or, and, sub, xor, intens_sub.")
    other: str = Field(description="Путь ко второму спектру (таблица пиков).")

    @model_validator(mode="after")
    def _other(self):
        if not self.other.strip():
            raise ValueError("other spectrum path is required")
        return self


class NomSimilarityParams(_Frozen):
    """[NOM-STAGE: compare/nom_similarity] Сходство с другим спектром."""
    other: str = Field(description="Путь ко второму спектру (таблица пиков).")
    mode: Literal["cosine", "tanimoto", "jaccard"] = Field(
        default="cosine", description="Мера сходства: cosine, tanimoto, jaccard.")

    @model_validator(mode="after")
    def _other(self):
        if not self.other.strip():
            raise ValueError("other spectrum path is required")
        return self


class NomPlotParams(_Frozen):
    """[NOM-STAGE: plot/nom_figures] Рисунки NOMspectra в PNG-артефакты."""
    figures: Tuple[Literal["spectrum", "vk", "error", "scatter", "density_2d", "density"],
                   ...] = Field(
        default=("spectrum", "vk", "error"),
        description="Какие рисунки строить: spectrum, vk, error, scatter, density_2d, density.")
    out_dir: Optional[str] = Field(default=None,
                                   description="Папка для PNG; пусто — папка результатов.")
    dpi: int = Field(default=100, ge=30, le=600, description="Разрешение рисунков, DPI.")
    x: Optional[str] = Field(default=None,
                             description="Колонка для оси X (для scatter/density), пусто — авто.")
    y: Optional[str] = Field(default=None,
                             description="Колонка для оси Y (для scatter/density), пусто — авто.")

    @model_validator(mode="after")
    def _nonempty(self):
        if not self.figures:
            raise ValueError("figures must be non-empty")
        return self


class NomExportParams(_Frozen):
    """[NOM-STAGE: export/nom_table] Сохранение таблицы (CSV/JSON) как артефактов."""
    out_dir: Optional[str] = Field(default=None,
                                   description="Папка для таблиц; пусто — папка результатов.")
    write_csv: bool = Field(default=True, description="Писать полную таблицу в CSV.")
    write_json: bool = Field(default=True, description="Писать полную таблицу в JSON.")
    write_assigned_csv: bool = Field(default=True,
                                     description="Писать только приписанные формулы в CSV.")
    basename: Optional[str] = Field(default=None,
                                    description="Базовое имя файлов; пусто — имя спектра.")
