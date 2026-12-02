"""Replay, compare и CLI (этап 1.7)."""
import json
from pathlib import Path

import pytest

from HumSpectra.mass_spectra.pipeline.cli import main as cli_main
from HumSpectra.mass_spectra.pipeline.core import Registry, resolve_config
from HumSpectra.mass_spectra.pipeline.core.hashing import hash_file
from HumSpectra.mass_spectra.pipeline.db import ProvenanceDB
from HumSpectra.mass_spectra.pipeline.pipeline import run_spectrum
from HumSpectra.mass_spectra.pipeline.recipes import CLASSIC_2026
from HumSpectra.mass_spectra.pipeline.replay import compare_runs, replay_run
from HumSpectra.mass_spectra.pipeline.stages import load_catalog
from HumSpectra.mass_spectra.pipeline.stages.runners import load_runners
from synthetic_generator import generate
from synthetic_scenarios import SCENARIOS


@pytest.fixture(scope="module")
def registry():
    reg = Registry()
    load_catalog(reg)
    load_runners(reg)
    return reg


@pytest.fixture(scope="module")
def config(registry):
    return resolve_config(CLASSIC_2026, registry)


def test_replay_and_compare(registry, config, tmp_path):
    synth = generate(SCENARIOS["cho_easy"])
    mzml = tmp_path / "cho_easy.mzML"
    synth.write_mzml(mzml)
    db_path = tmp_path / "prov.sqlite"
    with ProvenanceDB(str(db_path)) as db:
        run_spectrum(str(mzml), config, registry, db=db, run_id="A", name="cho_easy")
        convert = [s for s in db.steps(run_id="A") if s["stage"] == "convert"][0]
        assert convert["output_hash"] == hash_file(mzml)

        report = replay_run(db, "A", registry, new_run_id="B")
        assert report["n_diff"] == 0
        assert report["n_matched"] == 13
        assert report["config_equal"] is True
        assert len(db.runs()) == 2
        cmp = compare_runs(db, "A", "B")
        assert cmp["n_diff"] == 0 and cmp["n_matched"] == 13

    export = tmp_path / "steps.csv"
    assert cli_main(["provenance-export", "--db", str(db_path), "--out", str(export),
                     "--run", "A"]) == 0
    assert export.exists()
    assert len(export.read_text(encoding="utf-8").strip().splitlines()) == 14  # header + 13

    assert cli_main(["compare", "--db", str(db_path), "--run-a", "A", "--run-b", "B"]) == 0


def test_cli_describe(capsys):
    assert cli_main(["describe", "--stage", "peaks"]) == 0
    out = capsys.readouterr().out
    assert "local_max_parabola" in out
    assert "peaks" in out


def test_cli_describe_json(capsys):
    assert cli_main(["describe", "--stage", "peaks", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["params_schema"]["properties"]["sn"]["type"] == "number"
