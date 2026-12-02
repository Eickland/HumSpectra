"""Набор сценариев синтетических спектров для golden и стресс-тестов."""
from synthetic_contracts import ErrorModel, NoiseModel, Scenario

CHO = {"C": (4, 51), "H": (4, 101), "O": (0, 26), "N": (0, 1), "S": (0, 1)}
CHONS = {"C": (4, 51), "H": (4, 101), "O": (0, 26), "N": (0, 4), "S": (0, 3)}

SCENARIOS = {
    "cho_easy": Scenario(
        id="cho_easy", seed=11, mz_range=(250.0, 600.0), resolution=300_000.0,
        n_formulas=250, composition=CHO, hc_range=(0.8, 1.7), oc_range=(0.2, 0.7),
        min_separation_ppm=15.0, sn_range=(20.0, 500.0), isotopes=["13C"],
        noise=NoiseModel(level_200=1000.0, growth=2.0),
        error=ErrorModel(offset_ppm=1.5, slope_ppm_per_100da=0.3),
    ),
    "dom_like": Scenario(
        id="dom_like", seed=23, mz_range=(220.0, 700.0), resolution=300_000.0,
        n_formulas=500, composition=CHONS, hc_range=(0.7, 1.8), oc_range=(0.2, 0.8),
        min_separation_ppm=1.0, sn_range=(6.0, 600.0), isotopes=["13C", "34S"],
        intensity_distribution="lognormal",
        noise=NoiseModel(level_200=1000.0, growth=2.2),
        error=ErrorModel(offset_ppm=2.0, slope_ppm_per_100da=0.2, periodic_ppm=0.3),
    ),
    "low_signal": Scenario(
        id="low_signal", seed=37, mz_range=(250.0, 650.0), resolution=300_000.0,
        n_formulas=60, composition=CHO, hc_range=(0.8, 1.7), oc_range=(0.2, 0.7),
        min_separation_ppm=15.0, sn_range=(4.0, 15.0), isotopes=["13C"],
        noise=NoiseModel(level_200=2000.0, growth=1.5),
        error=ErrorModel(offset_ppm=0.5, slope_ppm_per_100da=0.1),
    ),
    "big_offset": Scenario(
        id="big_offset", seed=41, mz_range=(250.0, 650.0), resolution=300_000.0,
        n_formulas=250, composition=CHO, hc_range=(0.8, 1.7), oc_range=(0.2, 0.7),
        min_separation_ppm=20.0, sn_range=(20.0, 400.0), isotopes=["13C"],
        noise=NoiseModel(level_200=1000.0, growth=2.0),
        error=ErrorModel(offset_ppm=6.0, slope_ppm_per_100da=1.0, periodic_ppm=0.5),
    ),
    "series_offset": Scenario(
        id="series_offset", seed=53, mz_range=(250.0, 650.0), resolution=300_000.0,
        n_formulas=40, composition=CHO, hc_range=(0.8, 1.7), oc_range=(0.2, 0.7),
        min_separation_ppm=100.0, series_length=8, series_step="CH2",
        sn_range=(50.0, 300.0), isotopes=["13C"],
        noise=NoiseModel(level_200=1000.0, growth=2.0),
        error=ErrorModel(offset_ppm=5.0, slope_ppm_per_100da=1.0, periodic_ppm=0.0),
    ),
}

GOLDEN_SCENARIOS = ("cho_easy", "dom_like", "low_signal", "big_offset")
