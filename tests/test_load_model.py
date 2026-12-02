"""Load-модель TIC/NS -> scale (этап 2.3)."""
import numpy as np
import pytest

from HumSpectra.mass_spectra.pipeline.core import LoadModel, fit_load_model
from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB
from HumSpectra.mass_spectra.pipeline.db.repository import SCHEMA_VERSION


def test_fit_load_model_recovers_line():
    loads = np.array([1e8, 2e8, 4e8, 8e8, 1.6e9])
    ref = float(np.median(loads))
    scales = 1.0 + 0.5 * np.log10(loads / ref)
    m = fit_load_model(loads, scales, "BATS")
    assert m.a == pytest.approx(1.0, abs=0.05)
    assert m.b == pytest.approx(0.5, abs=0.05)
    assert m.n == len(loads)
    assert m.rms < 0.01
    assert m.predict(ref) == pytest.approx(m.a, abs=1e-9)


def test_fit_requires_points():
    with pytest.raises(ValueError):
        fit_load_model([1e8, 2e8], [1.0, 2.0], "x")
    with pytest.raises(ValueError):
        LoadModel(method="x", a=0, b=0, ref=0, n=1)


def test_load_model_db(tmp_path):
    db = ProvenanceDB(str(tmp_path / "prov.sqlite"))
    assert db.schema_version == SCHEMA_VERSION
    loads = np.array([1e8, 2e8, 4e8, 8e8])
    m = fit_load_model(loads, [1.0, 1.2, 1.4, 1.6], "BATS")
    db.upsert_load_model(m)
    row = db.get_load_model("BATS")
    assert row["method"] == "BATS"
    assert row["a"] == pytest.approx(m.a)
    assert db.load_models()[0]["method"] == "BATS"
    m2 = m.model_copy(update={"a": 2.0})
    db.upsert_load_model(m2)
    assert db.get_load_model("BATS")["a"] == pytest.approx(2.0)
    db.close()
