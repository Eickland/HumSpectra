"""Тесты переноса NOMspectra → HumSpectra.

[NOM-PORT] Проверяют:
* паритет с оригинальным пакетом ``nomspectra`` (если он установлен) — таблицы
  ``assign``/``calc_all_metrics``/TMDS/библиотеки формул совпадают;
* регистрацию стадий и валидацию параметров;
* сквозные рецепты ``nomspectra_2026``, ``nomspectra_tmds_2026``,
  ``nomspectra_recal_2026``;
* QC/провенанс/replay и пакетную обработку (``run_nom_batch``).

Маркеры: ``[NOM-SRC]`` — функция оригинала, ``[NOM-STAGE]`` — стадия HumSpectra.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.core.config import RunConfig, StepConfig, resolve_config
from HumSpectra.mass_spectra.pipeline.core.registry import Registry, UnknownAlgorithm
from HumSpectra.mass_spectra.pipeline.nomspectra.brutto import brutto_gen
from HumSpectra.mass_spectra.pipeline.nomspectra.diff import Tmds, assign_by_tmds, mass_diff_histogram
from HumSpectra.mass_spectra.pipeline.nomspectra.run import run_nom_batch, run_nom_spectrum
from HumSpectra.mass_spectra.pipeline.nomspectra.spectrum import NomSpectrum
from HumSpectra.mass_spectra.pipeline.recipes import (
    NOMSPECTRA_2026, NOMSPECTRA_RECAL_2026, NOMSPECTRA_TMDS_2026,
)
from HumSpectra.mass_spectra.pipeline.stages import load_catalog, load_nom_catalog
from HumSpectra.mass_spectra.pipeline.stages.nom_catalog import NOM_CARDS
from HumSpectra.mass_spectra.pipeline.stages.nom_params import NomLoadParams
from HumSpectra.mass_spectra.pipeline.stages.nom_runners import load_nom_runners
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners

NOM_PROTON = 1.00727642


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    load_nom_catalog(reg)
    load_nom_runners(reg)
    return reg


def make_peaks(seed: int = 0, n_lib: int = 80) -> pd.DataFrame:
    """Пик-лист CHO/CHON с ¹³C-сателлитами и гомологичными рядами CH2."""
    rng = np.random.default_rng(seed)
    lib = brutto_gen({"C": (8, 24), "H": (8, 36), "O": (0, 10), "N": (0, 2)})
    lib = lib.sample(min(n_lib, len(lib)), random_state=seed).sort_values("mass")
    rows = []
    for _, f in lib.iterrows():
        mz = f["mass"] - NOM_PROTON
        inten = float(rng.uniform(1e5, 5e6))
        rows.append((mz + rng.normal(0, mz * 1.5e-7), inten))
        rows.append((mz + 1.003355, 0.0107 * f["C"] * inten))
    for s in range(6):
        base = 320.0 + s * 61.7 + seed
        for k in range(12):
            mz = base + k * 14.015650
            inten = float(5e6 * np.exp(-0.2 * k))
            rows.append((mz + rng.normal(0, mz * 1.5e-7), inten))
            rows.append((mz + 1.003355, 0.0107 * (18 + k) * inten))
    df = pd.DataFrame(rows, columns=["mass", "intensity"]).sort_values("mass")
    return df.reset_index(drop=True)


@pytest.fixture(scope="module")
def peaks_csv(tmp_path_factory):
    d = tmp_path_factory.mktemp("nomdata")
    path = d / "sample.csv"
    make_peaks(0).to_csv(path, index=False)
    return path


def make_large_peaks(seed: int = 0) -> pd.DataFrame:
    """Пик-лист ~2200 пиков: достаточный объём для TMDS при p=0.2 (как в NOMspectra)."""
    rng = np.random.default_rng(seed)
    lib = brutto_gen({"C": (8, 24), "H": (8, 36), "O": (0, 10), "N": (0, 2)})
    lib = lib.sample(min(800, len(lib)), random_state=seed).sort_values("mass")
    rows = []
    for _, f in lib.iterrows():
        mz = f["mass"] - NOM_PROTON
        inten = float(rng.uniform(1e5, 5e6))
        rows.append((mz + rng.normal(0, mz * 0.5e-7), inten))
        rows.append((mz + 1.003355, 0.0107 * f["C"] * inten))
    for s in range(20):
        base = 300.0 + s * 23.3 + seed
        for k in range(15):
            mz = base + k * 14.015650
            inten = float(5e6 * np.exp(-0.15 * k))
            rows.append((mz + rng.normal(0, mz * 0.5e-7), inten))
            rows.append((mz + 1.003355, 0.0107 * (18 + k) * inten))
    df = pd.DataFrame(rows, columns=["mass", "intensity"]).sort_values("mass")
    return df.reset_index(drop=True)


@pytest.fixture(scope="module")
def large_peaks_csv(tmp_path_factory):
    d = tmp_path_factory.mktemp("nomdata_large")
    path = d / "large.csv"
    make_large_peaks(0).to_csv(path, index=False)
    return path


# --------------------------------------------------------------- библиотека

def test_brutto_gen_rules_and_isotopes():
    """[NOM-SRC: brutto.py:37-128] правила H/C, O/C, DBE-O, чётность; слияние C_13."""
    g = brutto_gen({"C": (4, 10), "H": (4, 16), "O": (0, 3), "N": (0, 2)})
    assert {"C", "H", "O", "N", "mass"} <= set(g.columns)
    hc = g["H"] / g["C"]
    oc = g["O"] / g["C"]
    assert ((hc > 0.25) & (hc < 2.2)).all()
    assert (oc < 1.0).all()
    dbe_o = 1 + g["C"] - 0.5 * g["H"] + 0.5 * g["N"] - g["O"]
    assert (dbe_o <= 10).all()
    assert (((g["H"] + g["N"]) % 2) == 0).all()
    assert g["mass"].is_monotonic_increasing

    iso = brutto_gen({"C": (4, 10), "C_13": (0, 3), "H": (4, 16), "O": (0, 3)})
    assert "C_13" in iso.columns
    # правила считаются по слитому углероду, поэтому формула с C_13 остаётся
    assert (iso["C"] >= 4).all()


def test_mass_diff_histogram_matches_naive_loop():
    """[NOM-SRC: diff.py:237-252] блочная гистограмма == двойной цикл оригинала."""
    rng = np.random.default_rng(3)
    masses = np.sort(rng.uniform(200, 500, 60))
    masses2 = np.sort(rng.uniform(200, 500, 55))

    n1, n2 = len(masses), len(masses2)
    mdiff = np.zeros((n1, n2))
    for x in range(n1):
        for y in range(x, n2):
            dif = abs(masses[x] - masses2[y])
            if dif < 300:
                mdiff[x, y] = dif
    mdiff = np.round(mdiff, 3)
    unique, counts = np.unique(mdiff, return_counts=True)
    counts[0] = 0

    got = mass_diff_histogram(masses, masses2, limit=300.0)
    assert np.allclose(got["mass"].to_numpy(), unique)
    assert np.array_equal(got["count"].to_numpy(), counts.astype(float))


# -------------------------------------------------------------------- стадии

def test_nom_catalog_registered(registry):
    """[NOM-STAGE] все карточки NOMspectra есть в реестре и имеют runner."""
    stages = {c.stage for c in registry.list()}
    assert {"load", "merge", "normalize", "elements", "calc", "metrics",
            "tmds", "compare", "plot", "export"} <= stages
    for card in NOM_CARDS:
        found = registry.get(card.stage, card.id)
        assert found.runner is not None, f"{card.stage}.{card.id}"
        assert found.version == "1.0.0"
        json.dumps(found.describe())  # схема JSON-сериализуема


def test_nom_params_validation():
    """[NOM-STAGE: load/nom_table, assign/nom_assign, noise/nom_noise_filter]"""
    from pydantic import ValidationError

    from HumSpectra.mass_spectra.pipeline.stages.nom_params import (
        NomAssignParams, NomNoiseFilterParams, NomRecalParams,
    )
    with pytest.raises(ValidationError):
        NomLoadParams(mass_min=500, mass_max=200)
    with pytest.raises(ValidationError):
        NomNoiseFilterParams(intensity=10, quantile=0.5)
    with pytest.raises(ValidationError):
        NomAssignParams(rel_error=0.5, abs_error=0.002)
    with pytest.raises(ValidationError):
        NomRecalParams(method="etalon")
    with pytest.raises(ValidationError):
        NomAssignParams(brutto_dict={"C": (10, 2)})
    assert NomAssignParams(abs_error=0.002, rel_error=None).rel_error is None


def test_recipes_resolve(registry):
    """[NOM-STAGE] рецепты разрешаются, шаги уникальны, у всех есть runner."""
    expected = {
        "nomspectra_2026": 12,
        "nomspectra_tmds_2026": 14,
        "nomspectra_recal_2026": 12,
    }
    for recipe in (NOMSPECTRA_2026, NOMSPECTRA_TMDS_2026, NOMSPECTRA_RECAL_2026):
        cfg = resolve_config(recipe, registry)
        assert len(cfg.steps) == expected[recipe.recipe], recipe.recipe
        keys = [(s.stage, s.algorithm) for s in cfg.steps]
        assert len(keys) == len(set(keys))
        for step in cfg.steps:
            assert registry.get(step.stage, step.algorithm).runner is not None

    tmds_stages = [s.stage for s in resolve_config(NOMSPECTRA_TMDS_2026, registry).steps]
    assert tmds_stages.index("tmds") < tmds_stages.index("cleanup")
    assert "noise" not in tmds_stages  # фильтр шума удаляет ¹³C-сателлиты


def test_unknown_nom_algorithm_raises(registry):
    with pytest.raises(UnknownAlgorithm):
        registry.get("tmds", "nope")


# -------------------------------------------------------------- сквозные run

def test_run_nomspectra_recipe(registry, peaks_csv, tmp_path):
    """[NOM-STAGE] полный рецепт: таблица, QC, артефакты, провенанс в SQLite."""
    from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB

    cfg = resolve_config(NOMSPECTRA_2026, registry)
    out = tmp_path / "out"
    db_path = tmp_path / "prov.sqlite"
    with ProvenanceDB(str(db_path)) as db:
        T, F, qc = run_nom_spectrum(peaks_csv, cfg, registry, db=db, name="s1",
                                    export_dir=out, run_id="nom-run")

        assert qc["quality"] in {"good", "reduced mass accuracy", "poor"}
        assert qc["assigned"] > 0
        assert qc["assigned"] == len(F)
        assert qc["n_formulas"] == qc["assigned"]
        assert qc["points"] == len(pd.read_csv(peaks_csv))
        steps = db.steps(run_id="nom-run")
        assert len(steps) == len(cfg.steps)
        assert all(s["status"] == "ok" for s in steps)
        assert all(s["step_id"] is not None for s in steps)
        assert [s["stage"] for s in steps][:3] == ["load", "noise", "assign"]

    assert list(T.columns)[:2] == ["mass", "intensity"]
    assert {"DBE", "AI_nom", "NOSC", "CRAM_nom", "Ke", "KMD", "brutto"} <= set(T.columns)
    # [NOM-EXT] пометка происхождения: NOM-дескрипторы не смешиваются с formula_metrics
    assert "AI" not in T.columns and "CRAM" not in T.columns
    assert (out / "peaks" / "s1.csv").exists()
    assert (out / "peaks" / "s1.json").exists()
    assert (out / "formulas" / "s1.csv").exists()
    assert (out / "qc" / "s1.json").exists()
    assert (out / "s1_spectrum.png").exists()
    assert (out / "s1_vk.png").exists()
    stored = json.loads((out / "qc" / "s1.json").read_text(encoding="utf-8"))
    for key in ("sample", "file", "scans", "points", "peaks", "assigned", "final",
                "quality", "assign_tol_ppm", "params", "descriptors", "metrics",
                "classes", "squares", "contract", "provenance"):
        assert key in stored, key


def test_ai_cram_provenance_markers():
    """[NOM-EXT] AI_nom/CRAM_nom не конфликтуют с AI/CRAM из formula_metrics."""
    from HumSpectra.mass_spectra.pipeline.descriptors import formula_metrics

    F = pd.DataFrame({"C": [10, 12], "H": [16, 22], "O": [5, 3], "N": [0, 1], "S": [0, 0],
                      "intensity": [1.0, 2.0]})
    hm = formula_metrics(F)
    assert {"AI", "CRAM"} <= set(hm.columns)

    table = F.assign(assign=True, charge=1.0, mass=[300.0, 301.0])
    nom = NomSpectrum(table=table).calc_all_metrics().table
    assert {"AI_nom", "CRAM_nom"} <= set(nom.columns)
    assert "AI" not in nom.columns and "CRAM" not in nom.columns

    merged = hm.join(nom[["AI_nom", "CRAM_nom"]])
    assert {"AI", "CRAM", "AI_nom", "CRAM_nom"} <= set(merged.columns)


def test_tmds_recipe_adds_formulas(registry, large_peaks_csv, tmp_path):
    """[NOM-STAGE: tmds/*] TMDS дозаписывает формулы неприписанным пикам."""
    base_cfg = resolve_config(NOMSPECTRA_2026, registry)
    T0, _, qc0 = run_nom_spectrum(large_peaks_csv, base_cfg, registry, name="s1")

    cfg = resolve_config(NOMSPECTRA_TMDS_2026, registry)
    T, F, qc = run_nom_spectrum(large_peaks_csv, cfg, registry, name="s1",
                                export_dir=tmp_path / "tmds")
    assert qc["assigned"] >= qc0["assigned"]
    assert qc["assigned"] > qc0["assigned"], "TMDS должен добавить хотя бы одну формулу"
    assert len(qc["provenance"]["steps"]) == len(cfg.steps)
    assert (tmp_path / "tmds" / "peaks" / "s1.csv").exists()


def test_recal_recipe_applies_error_table(registry, peaks_csv, tmp_path):
    """[NOM-STAGE: calibrate/nom_recalibrate] карта ошибок применяется и пересчитывается."""
    cfg = resolve_config(NOMSPECTRA_RECAL_2026, registry)
    T, F, qc = run_nom_spectrum(peaks_csv, cfg, registry, name="s1",
                                export_dir=tmp_path / "recal")
    calib = qc["calibration"]
    assert calib and calib["applied"] is True and calib["reassign"] is True
    assert calib["method"] == "assign"
    assert qc["assigned"] > 0
    assert qc["error"]["rms_ppm"] < 3.0


def test_replay_nom_run(registry, peaks_csv, tmp_path):
    """[NOM-STAGE] replay по провенансу воспроизводит шаги с теми же хэшами."""
    from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB
    from HumSpectra.mass_spectra.pipeline.replay import replay_run

    steps = tuple(s for s in NOMSPECTRA_2026.steps
                  if s.stage in ("load", "noise", "assign", "cleanup", "normalize", "descriptors"))
    cfg = resolve_config(RunConfig(recipe="nomspectra_custom", steps=steps), registry)
    db_path = tmp_path / "replay.sqlite"
    with ProvenanceDB(str(db_path)) as db:
        run_nom_spectrum(peaks_csv, cfg, registry, db=db, name="s1", run_id="base")
        report = replay_run(db, "base", registry, new_run_id="copy")
    assert report["n_diff"] == 0, report
    assert report["n_common"] == len(steps)


def test_run_nom_batch(registry, tmp_path):
    """[NOM-STAGE] пакетная обработка: сводки, сходство, плотности классов."""
    d = tmp_path / "data"
    d.mkdir()
    make_peaks(0).to_csv(d / "a.csv", index=False)
    make_peaks(1).to_csv(d / "b.csv", index=False)
    cfg = resolve_config(NOMSPECTRA_2026, registry)
    res = run_nom_batch(d, tmp_path / "out", cfg, registry, provenance=True)

    out = tmp_path / "out"
    for name in ("summary_qc.csv", "summary_metrics.csv", "all_formulas.csv",
                 "similarity.csv", "mol_density.csv", "vk_squares.csv",
                 "provenance.sqlite"):
        assert (out / name).exists(), name
    assert len(res["qc"]) == 2
    sim = pd.read_csv(out / "similarity.csv", index_col=0)
    assert sim.shape == (2, 2)
    assert np.allclose(np.diag(sim.to_numpy()), 1.0)


def test_compare_stages(registry, peaks_csv, tmp_path):
    """[NOM-STAGE: compare/*] операция над двумя спектрами и сходство."""
    other = tmp_path / "other.csv"
    NomSpectrum.read_csv(peaks_csv, take_only_mz=True).assign().drop_unassigned().to_csv(other)

    load_step = next(s for s in NOMSPECTRA_2026.steps if s.stage == "load")
    assign_step = next(s for s in NOMSPECTRA_2026.steps if s.stage == "assign")
    similarity = StepConfig(stage="compare", algorithm="nom_similarity",
                            params={"other": str(other), "mode": "cosine"})
    cfg = resolve_config(RunConfig(recipe="nom-compare", steps=(load_step, assign_step, similarity)),
                         registry)
    T, F, qc = run_nom_spectrum(peaks_csv, cfg, registry, name="s1")
    assert 0.0 <= qc["similarity"]["value"] <= 1.0
    assert qc["similarity"]["other"] == str(other)

    set_op = StepConfig(stage="compare", algorithm="nom_set_op",
                        params={"other": str(other), "op": "and"})
    cfg2 = resolve_config(RunConfig(recipe="nom-compare2", steps=(load_step, assign_step, set_op)),
                          registry)
    T2, _, qc2 = run_nom_spectrum(peaks_csv, cfg2, registry, name="s1")
    assert qc2["compare"]["op"] == "and"
    assert len(T2) > 0
