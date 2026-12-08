"""Каталог алгоритмов NOMspectra в реестре HumSpectra.

[NOM-PORT] 37 алгоритмов (стадии ``load``, ``noise``, ``assign``, ``cleanup``,
``merge``, ``isotopes``, ``normalize``, ``elements``, ``calc``, ``calibrate``,
``descriptors``, ``metrics``, ``tmds``, ``compare``, ``plot``, ``export``).
Карточка содержит маркер ``[NOM-SRC: ...]`` — ссылку на функцию оригинала.

Загрузка отделена от ``classic_2026`` (``load_catalog``), чтобы существующие
рецепты и golden-тесты не менялись.
"""
from __future__ import annotations

from typing import Tuple

from ..core.registry import AlgorithmCard
from .nom_params import (
    NomAssignByTmdsParams, NomAssignParams, NomBasicParams, NomCalcErrorParams,
    NomC13Params, NomDbeVsOParams, NomDensityParams, NomDescriptorsParams,
    NomExportParams, NomLoadParams, NomMetricsParams, NomMolClassParams,
    NomNoiseFilterParams, NomNormalizeParams, NomPlotParams, NomRecalParams,
    NomSetOpParams, NomSimilarityParams, NomSquaresParams, NomTmdsAssignParams,
    NomTmdsBruttoParams, NomTmdsCalcParams,
)


def _c(stage: str, id: str, model, description: str, citation=None,
       deterministic: bool = True) -> AlgorithmCard:
    return AlgorithmCard(stage=stage, id=id, version="1.0.0", params_model=model,
                         deterministic=deterministic, citation=citation,
                         description=description)


NOM_CARDS: Tuple[AlgorithmCard, ...] = (
    # ---------------------------------------------------------------- ввод
    _c("load", "nom_table", NomLoadParams,
       "[NOM-SRC: spectrum.py:63-166 Spectrum.read_csv] таблица пиков CSV/TXT (mass, intensity)"),
    _c("export", "nom_table", NomExportParams,
       "[NOM-SRC: spectrum.py:168-223 to_csv/to_json] сохранение таблицы и формул"),
    # --------------------------------------------------------------- шум
    _c("noise", "nom_noise_filter", NomNoiseFilterParams,
       "[NOM-SRC: spectrum.py:425-484 noise_filter] отсечение шума по интенсивности/квантилю/авто"),
    # -------------------------------------------------------- приписывание
    _c("assign", "nom_assign", NomAssignParams,
       "[NOM-SRC: spectrum.py:272-401 Spectrum.assign] ближайшая брутто-формула, заряд, ppm/Да"),
    _c("cleanup", "nom_drop_unassigned", NomBasicParams,
       "[NOM-SRC: spectrum.py:486-506 drop_unassigned] оставить только приписанные пики"),
    _c("merge", "nom_merge_duplicates", NomBasicParams,
       "[NOM-SRC: spectrum.py:508-522 merge_duplicates] слияние одинаковых calc_mass (sum intensity)"),
    _c("isotopes", "nom_filter_by_c13", NomC13Params,
       "[NOM-SRC: spectrum.py:524-573 filter_by_C13] поиск пика +1.003355 Да, флаг C13_peak"),
    _c("normalize", "nom_normalize", NomNormalizeParams,
       "[NOM-SRC: spectrum.py:575-606 normalize] нормировка sum/max/median/mean"),
    _c("elements", "nom_merge_isotopes", NomBasicParams,
       "[NOM-SRC: spectrum.py:608-635 merge_isotopes] C_13 → C и т.п."),
    # -------------------------------------------------------------- массы
    _c("calc", "nom_calc_mass", NomBasicParams,
       "[NOM-SRC: spectrum.py:651-676 calc_mass] точная масса по формуле"),
    _c("calc", "nom_calc_error", NomCalcErrorParams,
       "[NOM-SRC: spectrum.py:703-747 calc_error] abs_error/rel_error с ионной поправкой"),
    # ---------------------------------------------------------- калибровка
    _c("calibrate", "nom_error_table", NomRecalParams,
       "[NOM-SRC: recal.py:114-413 ErrorTable] карта ошибок: assign / mass-difference / etalon",
       citation="Smirnov et al., Anal. Chem. 2019, 91, 3350-3358"),
    _c("calibrate", "nom_recalibrate", NomRecalParams,
       "[NOM-SRC: recal.py:30-91 recallibrate] применить карту ошибок (+повторный assign)",
       citation="Smirnov et al., Anal. Chem. 2019, 91, 3350-3358"),
    # --------------------------------------------------------- дескрипторы
    _c("descriptors", "nom_calc_all", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1696-1721 calc_all_metrics] цепочка всех дескрипторов"),
    _c("descriptors", "nom_dbe", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1159-1182 dbe] DBE = 1 + C − 0.5(H − N)"),
    _c("descriptors", "nom_dbe_o", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1184-1202 dbe_o] DBE − O"),
    _c("descriptors", "nom_dbe_oc", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1204-1222 dbe_oc] (DBE − O)/C"),
    _c("descriptors", "nom_dbe_ai", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1134-1157 dbe_ai] 1 + C − O − S − 0.5(H+N+P)"),
    _c("descriptors", "nom_cai", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1109-1132 cai] CAI = C − O − N − S − P"),
    _c("descriptors", "nom_ai", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1076-1107 ai] AI = DBE_AI / CAI → колонка AI_nom",
       citation="Koch & Dittmar, Rapid Commun. Mass Spectrom. 2006, 20, 926-932"),
    _c("descriptors", "nom_cram", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1038-1074 cram] CRAM-условия → колонка CRAM_nom",
       citation="Hertkorn et al., Geochim. Cosmochim. Acta 2006, 70, 2990-3010"),
    _c("descriptors", "nom_hc_oc", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1224-1243 hc_oc] H/C и O/C"),
    _c("descriptors", "nom_kendrick", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1245-1264 kendrick] Ke = m·14/14.01565, KMD"),
    _c("descriptors", "nom_nosc", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1266-1302 nosc] NOSC",
       citation="Boye et al., Nature Geoscience 2017, 10, 415-419"),
    _c("descriptors", "nom_brutto", NomDescriptorsParams,
       "[NOM-SRC: spectrum.py:1004-1036 brutto] строка брутто-формулы"),
    _c("descriptors", "nom_mol_class", NomMolClassParams,
       "[NOM-SRC: spectrum.py:1304-1414 mol_class] классы kellerman/perminova/laszakovits",
       citation="Laszakovits & MacKay, JASMS 2021, 33, 198-202; Kellerman et al., Nat. Commun. 2014, 5, 3804; "
                "Perminova, Pure Appl. Chem. 2019, 91, 851-864"),
    # ------------------------------------------------------------ метрики
    _c("metrics", "nom_mol_metrics", NomMetricsParams,
       "[NOM-SRC: spectrum.py:1645-1694 get_mol_metrics] средние (weight/mean/median/... )"),
    _c("metrics", "nom_mol_density", NomDensityParams,
       "[NOM-SRC: spectrum.py:1416-1487 get_mol_class] плотность молекулярных классов"),
    _c("metrics", "nom_vk_squares", NomSquaresParams,
       "[NOM-SRC: spectrum.py:1564-1643 get_squares_vk] 20 квадратов Ван-Кревелена",
       citation="Perminova, Pure Appl. Chem. 2019, 91, 851-864"),
    _c("metrics", "nom_dbe_vs_o", NomDbeVsOParams,
       "[NOM-SRC: spectrum.py:1489-1562 get_dbe_vs_o] DBE = a·nO + b",
       citation="Bae et al., Anal. Chem. 2011, 83, 4193-4199"),
    # --------------------------------------------------------------- TMDS
    _c("tmds", "nom_tmds_calc", NomTmdsCalcParams,
       "[NOM-SRC: diff.py:189-271 Tmds.calc] TMDS: статистика разностей масс",
       citation="Kunenkov et al., Anal. Chem. 2009, 81, 10106-10115"),
    _c("tmds", "nom_tmds_assign", NomTmdsAssignParams,
       "[NOM-SRC: diff.py:304-349 Tmds.assign] формула разности по массе"),
    _c("tmds", "nom_tmds_brutto", NomTmdsBruttoParams,
       "[NOM-SRC: diff.py:273-302 Tmds.calc_by_brutto] TMDS по расчётным массам"),
    _c("tmds", "nom_assign_by_tmds", NomAssignByTmdsParams,
       "[NOM-SRC: diff.py:30-144 assign_by_tmds] дозапись формул по TMDS"),
    # ------------------------------------------------------------ сравнение
    _c("compare", "nom_set_op", NomSetOpParams,
       "[NOM-SRC: spectrum.py:753-936 or/and/sub/xor/intens_sub] операции над двумя спектрами"),
    _c("compare", "nom_similarity", NomSimilarityParams,
       "[NOM-SRC: spectrum.py:938-998 simmilarity] cosine/tanimoto/jaccard"),
    # -------------------------------------------------------------- вывод
    _c("plot", "nom_figures", NomPlotParams,
       "[NOM-SRC: draw.py:30-478] спектр, Ван-Кревелен, карта ошибки, KDE — PNG-артефакты",
       deterministic=False),
)


def load_nom_catalog(registry, replace: bool = False) -> int:
    """Зарегистрировать ``NOM_CARDS``; возвращает число добавленных карточек."""
    if replace:
        for card in NOM_CARDS:
            registry.remove(card.key)
    n = 0
    for card in NOM_CARDS:
        if card.key in registry:
            continue
        registry.add(card)
        n += 1
    return n
