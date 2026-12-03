"""Тесты конфигурации и recipe classic_2026 (этап 1.3)."""
import pytest
from pydantic import ValidationError

from HumSpectra.mass_spectra.pipeline.core import (
    ConfigError, Registry, RunConfig, StepConfig, UnknownAlgorithm, resolve_config,
)
from HumSpectra.mass_spectra.pipeline.recipes import CLASSIC_2026
from HumSpectra.mass_spectra.pipeline.stages import load_catalog


@pytest.fixture()
def reg():
    r = Registry()
    load_catalog(r)
    return r


def test_classic_resolves(reg):
    cfg = resolve_config(CLASSIC_2026, reg)
    assert cfg.recipe == "classic_2026"
    assert len(cfg.steps) == 13
    assert all(s.enabled for s in cfg.steps)
    assert len(cfg.config_hash) == 64
    assert cfg.step("peaks", "local_max_parabola").params["sn"] == 6.0
    assert cfg.step("calibrate", "hough_lowess").params["max_shift_ppm"] == 5.0
    assert cfg.step("library", "brutto_rules").params["sign"] == "-"
    assert all(len(s.params_hash) == 64 for s in cfg.steps)


def test_hash_stable(reg):
    a = resolve_config(CLASSIC_2026, reg)
    b = resolve_config(CLASSIC_2026, reg)
    assert a.config_hash == b.config_hash
    assert [s.params_hash for s in a.steps] == [s.params_hash for s in b.steps]


def test_override_precedence(reg):
    steps = CLASSIC_2026.steps
    cfg = RunConfig(recipe="t", steps=steps, overrides={
        "peaks": {"sn": 5.0},
        "peaks.local_max_parabola": {"sn": 7.0},
    }, sample_overrides={"peaks.local_max_parabola": {"sn": 9.0}})
    r = resolve_config(cfg, reg)
    assert r.step("peaks", "local_max_parabola").params["sn"] == 9.0

    cfg2 = RunConfig(recipe="t", steps=steps, overrides={"peaks": {"sn": 5.0}})
    assert resolve_config(cfg2, reg).step("peaks", "local_max_parabola").params["sn"] == 5.0

    cfg3 = RunConfig(recipe="t", steps=steps, overrides={
        "peaks": {"sn": 5.0}, "peaks.local_max_parabola": {"sn": 7.0}})
    assert resolve_config(cfg3, reg).step("peaks", "local_max_parabola").params["sn"] == 7.0


def test_one_param_changes_only_its_hash(reg):
    base = resolve_config(CLASSIC_2026, reg)
    cfg = RunConfig(recipe="classic_2026", steps=CLASSIC_2026.steps,
                    overrides={"peaks": {"sn": 5.0}})
    changed = resolve_config(cfg, reg)
    assert base.config_hash != changed.config_hash
    b = {s.key if hasattr(s, "key") else (s.stage, s.algorithm): s for s in base.steps}
    c = {(s.stage, s.algorithm): s for s in changed.steps}
    assert b[("peaks", "local_max_parabola")].params_hash != c[("peaks", "local_max_parabola")].params_hash
    assert b[("calibrate", "hough_lowess")].params_hash == c[("calibrate", "hough_lowess")].params_hash


def test_unknown_algorithm(reg):
    cfg = RunConfig(recipe="t", steps=(StepConfig(stage="peaks", algorithm="nope"),))
    with pytest.raises(UnknownAlgorithm):
        resolve_config(cfg, reg)


def test_unknown_override_key(reg):
    cfg = RunConfig(recipe="t", steps=CLASSIC_2026.steps, overrides={"nope": {"x": 1}})
    with pytest.raises(ConfigError):
        resolve_config(cfg, reg)
    cfg2 = RunConfig(recipe="t", steps=CLASSIC_2026.steps,
                     overrides={"peaks.unknown": {"x": 1}})
    with pytest.raises(ConfigError):
        resolve_config(cfg2, reg)


def test_invalid_params(reg):
    cfg = RunConfig(recipe="t", steps=CLASSIC_2026.steps, overrides={"peaks": {"sn": -1.0}})
    with pytest.raises(ConfigError):
        resolve_config(cfg, reg)


def test_duplicate_steps():
    with pytest.raises(ValidationError):
        RunConfig(recipe="t", steps=(
            StepConfig(stage="peaks", algorithm="local_max_parabola"),
            StepConfig(stage="peaks", algorithm="local_max_parabola"),
        ))


def test_disabled_step(reg):
    steps = tuple(
        s.model_copy(update={"enabled": False})
        if (s.stage, s.algorithm) == ("peaks", "local_max_parabola") else s
        for s in CLASSIC_2026.steps
    )
    cfg = RunConfig(recipe="t", steps=steps)
    r = resolve_config(cfg, reg)
    assert len(r.enabled_steps()) == 12
    base = resolve_config(CLASSIC_2026, reg)
    assert r.config_hash != base.config_hash


def test_resolved_json_roundtrip(reg):
    r = resolve_config(CLASSIC_2026, reg)
    restored = type(r).model_validate_json(r.model_dump_json())
    assert restored.config_hash == r.config_hash


def test_config_from_explicit_steps():
    from HumSpectra.mass_spectra.pipeline.run import PipelineParams, _config_from_params, _config_from_steps
    base = _config_from_params(PipelineParams(), recipe="classic_2026")
    steps = [StepConfig(stage=step.stage, algorithm=step.algorithm, params=step.params)
             for step in base.steps]
    steps = [StepConfig(stage="calibrate", algorithm="composite", params={})
             if step.stage == "calibrate" else step for step in steps]
    custom = _config_from_steps(steps, PipelineParams())
    calibrate = custom.step("calibrate", "composite")
    assert calibrate.params["load_a"] == 0.0
    assert custom.config_hash != base.config_hash
