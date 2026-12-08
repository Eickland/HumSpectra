"""Пропуск стадий и проверка зависимостей pipeline.

[STAGE-DEPS] Пропуск шага — это либо отсутствие ``StepConfig`` в рецепте, либо
``enabled=False``. Движок выполняет любую последовательность, а
``check_pipeline`` до запуска проверяет, что у каждого шага есть производитель
входа и что финальные артефакты будут созданы. Тесты проверяют оба сценария и
что сокращённый пайплайн доходит до QC.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_nomspectra_port import make_peaks  # noqa: E402

from HumSpectra.mass_spectra.pipeline.core.config import StepConfig, resolve_config  # noqa: E402
from HumSpectra.mass_spectra.pipeline.core.registry import Registry  # noqa: E402
from HumSpectra.mass_spectra.pipeline.nomspectra.run import run_nom_spectrum  # noqa: E402
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum  # noqa: E402
from HumSpectra.mass_spectra.pipeline.recipes import (  # noqa: E402
    CLASSIC_2026, CLASSIC_NOMCAL_2026, NOMSPECTRA_2026, NOMSPECTRA_RECAL_2026,
    NOMSPECTRA_TMDS_2026, PEAKS_TABLE_2026, PEAKS_TABLE_NOMCAL_2026, PEAKS_TABLE_NOM_2026,
)
from HumSpectra.mass_spectra.pipeline.stages import load_catalog, load_nom_catalog  # noqa: E402
from HumSpectra.mass_spectra.pipeline.stages.dependencies import (  # noqa: E402
    ALGORITHM_IO, DependencyError, check_pipeline, pipeline_summary,
)
from HumSpectra.mass_spectra.pipeline.stages.nom_runners import load_nom_runners  # noqa: E402
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners  # noqa: E402


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    load_nom_catalog(reg)
    load_nom_runners(reg)
    return reg


def _drop(steps, names):
    keys = {tuple(n.split(".")) for n in names}
    return tuple(s for s in steps if (s.stage, s.algorithm) not in keys)


def _disable(steps, names):
    keys = {tuple(n.split(".")) for n in names}
    return tuple(s.model_copy(update={"enabled": False})
                 if (s.stage, s.algorithm) in keys else s for s in steps)


# --------------------------------------------------------------- декларации

def test_every_registered_algorithm_has_io(registry):
    """У каждого шага реестра есть запись requires/provides (или явно пустая)."""
    for card in registry.list():
        key = (card.stage, card.id)
        if key[0] in ("convert", "read", "noise", "peaks", "library", "calibrate",
                      "assign", "isotopes", "cleanup", "descriptors", "load", "export",
                      "merge", "elements", "calc", "metrics", "tmds", "compare", "plot"):
            assert key in ALGORITHM_IO, key


@pytest.mark.parametrize("recipe", [CLASSIC_2026, CLASSIC_NOMCAL_2026,
                                    PEAKS_TABLE_2026, PEAKS_TABLE_NOM_2026,
                                    PEAKS_TABLE_NOMCAL_2026,
                                    NOMSPECTRA_2026, NOMSPECTRA_TMDS_2026,
                                    NOMSPECTRA_RECAL_2026])
def test_recipes_have_no_missing_deps(recipe, registry):
    cfg = resolve_config(recipe, registry)
    kind = ("nom" if recipe.recipe.startswith("nomspectra")
            else "table" if recipe.recipe.startswith("peaks_table") else "classic")
    check_pipeline(cfg, kind=kind)
    summary = pipeline_summary(cfg)
    assert summary["provided"]
    assert all(not s["skipped"] for s in summary["steps"])


def test_missing_producer_raises(registry):
    steps = _drop(CLASSIC_2026.steps, {"noise.local_robust", "peaks.local_max_parabola",
                                       "library.brutto_rules"})
    cfg = resolve_config(CLASSIC_2026.model_copy(update={"steps": steps, "recipe": "broken"}), registry)
    with pytest.raises(DependencyError, match="peaks"):
        check_pipeline(cfg, kind="classic")


def test_missing_final_artifact_raises(registry):
    steps = _drop(CLASSIC_2026.steps, {"descriptors.formula_metrics"})
    cfg = resolve_config(CLASSIC_2026.model_copy(update={"steps": steps, "recipe": "broken"}), registry)
    with pytest.raises(DependencyError, match="formulas"):
        check_pipeline(cfg, kind="classic")


def test_raw_input_requires_convert(registry):
    steps = _drop(CLASSIC_2026.steps, {"convert.msconvert_profile"})
    cfg = resolve_config(CLASSIC_2026.model_copy(update={"steps": steps, "recipe": "no-convert"}), registry)
    check_pipeline(cfg, kind="classic", source="sample.mzML")
    with pytest.raises(DependencyError, match="convert"):
        check_pipeline(cfg, kind="classic", source="sample.d")


def test_nom_tmds_requires_calc(registry):
    steps = _drop(NOMSPECTRA_TMDS_2026.steps,
                  {"tmds.nom_tmds_calc", "tmds.nom_assign_by_tmds"})
    cfg = resolve_config(NOMSPECTRA_TMDS_2026.model_copy(
        update={"steps": steps, "recipe": "broken"}), registry)
    with pytest.raises(DependencyError, match="nom_tmds"):
        check_pipeline(cfg, kind="nom")


# ------------------------------------------------------------- сквозной запуск

@pytest.fixture(scope="module")
def mzml(tmp_path_factory):
    pytest.importorskip("pyopenms")
    from synthetic_ftms import make_spectrum, write_mzml

    mz, I, F, truth = make_spectrum(seed=3, n_formulas=300)
    path = tmp_path_factory.mktemp("dep") / "sample.mzML"
    write_mzml(path, mz, I)
    return path


def test_skip_isotopes_and_cleanup(registry, mzml):
    """Без isotopes и cleanup пайплайн доходит до формул, QC пишет нули."""
    names = {"isotopes.delta_mass", "cleanup.contaminants", "cleanup.polyether",
             "cleanup.blank", "cleanup.filters"}
    steps = _drop(CLASSIC_2026.steps, names)
    cfg = resolve_config(CLASSIC_2026.model_copy(
        update={"steps": steps, "recipe": "short"}), registry)
    T, F, qc = run_spectrum(str(mzml), cfg, registry, name="short")
    assert len(F) > 0
    assert qc["final"] == len(F)
    assert qc["iso13C"] == 0 and qc["iso34S"] == 0 and qc["duplicate"] == 0
    assert qc["removed_filters"] == 0 and qc["removed_blank"] == 0
    assert "isotopes.delta_mass" not in qc["steps"]
    assert "descriptors.formula_metrics" in qc["steps"]
    assert qc["n_steps"] == len(steps)


def test_disabled_step_equals_absent(registry, mzml):
    """enabled=False работает как отсутствие шага (калибровка пропущена)."""
    steps = _disable(CLASSIC_2026.steps, {"calibrate.hough_lowess", "isotopes.delta_mass"})
    cfg = resolve_config(CLASSIC_2026.model_copy(
        update={"steps": steps, "recipe": "disabled"}), registry)
    T, F, qc = run_spectrum(str(mzml), cfg, registry, name="disabled")
    assert len(F) > 0
    assert qc["calibration"] is None
    assert qc["quality"] == "poor"           # без калибровки точность не гарантирована
    assert "calibrate.hough_lowess" not in qc["steps"]
    assert "mz_cal" in F.columns             # восстановлен из сырых m/z


def test_skip_noise_stage(registry, mzml):
    """Без noise пики сами считают локальный шум (pick_peaks)."""
    steps = _drop(CLASSIC_2026.steps, {"noise.local_robust"})
    cfg = resolve_config(CLASSIC_2026.model_copy(
        update={"steps": steps, "recipe": "no-noise"}), registry)
    T, F, qc = run_spectrum(str(mzml), cfg, registry, name="no-noise")
    assert len(F) > 0
    assert "noise" in T.columns
    assert qc["noise_ratio_max_min"] is None


def test_nom_skip_optional_stages(registry, tmp_path):
    """NOM-пайплайн из load → assign → calc_all → metrics без шума/чистки/нормировки."""
    peaks = make_peaks(2)
    path = tmp_path / "peaks.csv"
    peaks.to_csv(path, index=False)
    keep = {("load", "nom_table"), ("assign", "nom_assign"),
            ("descriptors", "nom_calc_all"), ("metrics", "nom_mol_metrics")}
    steps = tuple(s for s in NOMSPECTRA_2026.steps if (s.stage, s.algorithm) in keep)
    cfg = resolve_config(NOMSPECTRA_2026.model_copy(
        update={"steps": steps, "recipe": "nom-short"}), registry)
    T, F, qc = run_nom_spectrum(path, cfg, registry, name="short")
    assert qc["assigned"] > 0
    assert qc["final"] == qc["assigned"]
    assert qc["metrics"], "mol_metrics должен посчитать средние"
    assert qc["n_steps"] == len(steps)
    assert len(qc["provenance"]["steps"]) == len(steps)
