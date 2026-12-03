"""Ресурсы пакета должны попадать в установку."""
from pathlib import Path

import HumSpectra


def test_package_data_present():
    root = Path(HumSpectra.__file__).parent
    base = root / "mass_spectra"
    assert (base / "pipeline" / "db" / "schema.sql").is_file()
    assert (base / "pipeline" / "db" / "migrations" / "004_sample.sql").is_file()
    assert (base / "brutto" / "element_table.csv").is_file()
    assert (base / "pipeline" / "web" / "templates" / "index.html").is_file()
    assert (base / "pipeline" / "web" / "static" / "app.js").is_file()
