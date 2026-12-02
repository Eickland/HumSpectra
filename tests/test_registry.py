"""Тесты реестра алгоритмов и pydantic-параметров (этап 1.2)."""
import json

import pytest
from pydantic import ValidationError

from HumSpectra.mass_spectra.pipeline.core import (
    AlgorithmCard, DuplicateAlgorithm, InvalidCard, Registry, UnknownAlgorithm, algorithm,
)
from HumSpectra.mass_spectra.pipeline.stages import (
    CARDS, AssignmentParams, CalibrationParams, CleanupParams, LibraryParams, PeaksParams,
    load_catalog,
)


def test_add_get_latest_and_unknown():
    reg = Registry()
    c1 = AlgorithmCard("peaks", "p", "1.0.0", PeaksParams)
    c2 = AlgorithmCard("peaks", "p", "1.1.0", PeaksParams)
    reg.add(c1)
    reg.add(c2)
    assert reg.get("peaks", "p") is c2
    assert reg.get("peaks", "p", "1.0") is c1
    assert len(reg.list("peaks")) == 2
    with pytest.raises(UnknownAlgorithm):
        reg.get("peaks", "missing")


def test_duplicate_and_invalid_cards():
    reg = Registry()
    reg.add(AlgorithmCard("peaks", "p", "1.0.0", PeaksParams))
    with pytest.raises(DuplicateAlgorithm):
        reg.add(AlgorithmCard("peaks", "p", "1.0.0", PeaksParams))
    with pytest.raises(InvalidCard):
        AlgorithmCard("", "p", "1.0.0", PeaksParams)
    with pytest.raises(InvalidCard):
        AlgorithmCard("peaks", "p", "1.0.0", dict)  # not a BaseModel
    with pytest.raises(InvalidCard):
        AlgorithmCard("peaks", "p", "v1", PeaksParams)


def test_describe_and_schema():
    reg = Registry()
    reg.add(AlgorithmCard("peaks", "p", "1.0.0", PeaksParams, citation="ref"))
    d = reg.describe("peaks")[0]
    assert d["stage"] == "peaks" and d["citation"] == "ref"
    assert "sn" in d["params_schema"]["properties"]
    json.dumps(d)  # JSON-сериализуемо


def test_validate_and_hash_params():
    card = AlgorithmCard("peaks", "p", "1.0.0", PeaksParams)
    p = card.validate_params({"sn": 6.0, "noise_window": 50.0})
    assert p.sn == 6.0
    assert card.hash_params(p) == card.hash_params({"noise_window": 50.0, "sn": 6.0})
    with pytest.raises(ValidationError):
        card.validate_params({"sn": 6.0, "unknown": 1})


def test_decorator_registers_runner():
    reg = Registry()

    @algorithm(stage="x", id="y", version="1.0", params_model=PeaksParams, reg=reg)
    class A:
        def run(self, ctx, params):
            return None

    card = reg.get("x", "y")
    assert card.runner is A
    assert card.version == "1.0.0"


def test_catalog_loads_and_is_unique():
    reg = Registry()
    assert load_catalog(reg) == len(CARDS)
    assert load_catalog(reg) == 0  # идемпотентно
    keys = [c.key for c in reg.list()]
    assert len(keys) == len(set(keys))
    stages = {c.stage for c in reg.list()}
    assert {"convert", "read", "noise", "peaks", "calibrate", "library", "assign",
            "isotopes", "cleanup", "descriptors"} <= stages
    assert load_catalog(reg, replace=True) == len(CARDS)


def test_params_validation_and_freeze():
    with pytest.raises(ValidationError):
        PeaksParams(sn=0)
    with pytest.raises(ValidationError):
        CalibrationParams(period_range=(1.5e-5, 1.4e-5))
    with pytest.raises(ValidationError):
        AssignmentParams(tol_min=2.0, tol_max=1.0)
    with pytest.raises(ValidationError):
        LibraryParams(elements={"H": (1, 2)})
    with pytest.raises(ValidationError):
        CleanupParams(hc_range=(2.0, 1.0))
    p = PeaksParams()
    with pytest.raises(ValidationError):
        p.sn = 10.0


def test_invalid_isotope_ratios():
    from HumSpectra.mass_spectra.pipeline.stages import IsotopeParams
    with pytest.raises(ValidationError):
        IsotopeParams(ratio_min=2.0, ratio_max=1.0)
