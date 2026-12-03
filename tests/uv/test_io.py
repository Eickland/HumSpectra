"""Чтение, форматирование и метаданные УФ-файлов."""

import numpy as np
import pandas as pd
import pytest

from HumSpectra import ultraviolet as uv


def _write_csv(path, rows, sep=";", decimal_comma=False):
    lines = [f"wavelength{sep}absorption"]
    for wavelength, value in rows:
        w = str(wavelength).replace(".", ",") if decimal_comma else str(wavelength)
        v = str(value).replace(".", ",") if decimal_comma else str(value)
        lines.append(f"{w}{sep}{v}")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_standart_formatting_converts_decimal_comma():
    raw = pd.DataFrame(
        {"absorption": ["1,5", " 1,4 ", "1,3"]},
        index=pd.Index(["240,0", "241,0", "242,0"]),
    )

    formatted = uv.standart_uv_formatting(raw)

    assert formatted.index.tolist() == [240.0, 241.0, 242.0]
    assert formatted["absorption"].tolist() == [1.5, 1.4, 1.3]


def test_spectra_type_detection():
    assert uv.check_uv_spectra_type_by_path("SRFA.csv") == "absorption"
    assert uv.check_uv_spectra_type_by_path("sample.xlsx") == "absorption"
    assert uv.check_uv_spectra_type_by_path("SLB-R-1.csv") == "reflection"
    assert uv.check_uv_spectra_type_by_path("R-1.csv") == "reflection"
    assert uv.check_uv_spectra_type_by_path("sample_reflection.xlsx") == "reflection"


def test_read_csv_uv(tmp_path):
    path = tmp_path / "spectrum.csv"
    _write_csv(path, [(240.0, 1.5), (300.0, 1.0), (600.0, 0.3), (700.0, 0.1)],
               decimal_comma=True)

    data = uv.read_csv_uv(str(path), ignore_name=True)

    assert list(data.index) == [240.0, 300.0, 600.0, 700.0]
    assert list(data.columns) == ["absorption"]
    assert data.attrs["spectra_type"] == "absorption"
    assert data.attrs["path"] == str(path)
    assert float(data.loc[700.0].iloc[0]) == pytest.approx(0.1)


def test_read_csv_uv_null_point_baseline(tmp_path):
    path = tmp_path / "spectrum.csv"
    _write_csv(path, [(240.0, 1.5), (300.0, 1.0), (600.0, 0.3), (700.0, 0.1)])

    data = uv.read_csv_uv(str(path), ignore_name=True, baseline=True,
                          baseline_method="null_point")

    assert data.attrs["recall"] is True
    assert float(data.loc[700.0].iloc[0]) == pytest.approx(0.0, abs=1e-12)


def test_read_csv_uv_legacy_baseline(tmp_path):
    path = tmp_path / "spectrum.csv"
    _write_csv(path, [(240.0, 1.5), (300.0, 1.0), (600.0, 0.3), (700.0, 0.1)])

    data = uv.read_csv_uv(str(path), ignore_name=True, baseline=True)

    assert data.attrs["recall"] is True
    assert float(data.loc[700.0].iloc[0]) == pytest.approx(0.2001, abs=1e-9)


def test_read_csv_uv_spectra_type_mismatch(tmp_path):
    path = tmp_path / "SLB-R-1.csv"
    _write_csv(path, [(240.0, 1.5), (700.0, 0.1)])

    assert uv.read_csv_uv(str(path), ignore_name=True, spectra_type="absorption") is None


def test_read_csv_uv_missing_file():
    with pytest.raises(FileNotFoundError):
        uv.read_csv_uv("does_not_exist_12345.csv")


def test_read_csv_uv_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(pd.errors.EmptyDataError):
        uv.read_csv_uv(str(path))


def test_read_excel_uv_single_sheet(tmp_path):
    path = tmp_path / "spectra.xlsx"
    frame = pd.DataFrame({"absorption": [1.5, 1.0, 0.1]},
                         index=pd.Index([240.0, 400.0, 700.0], name="wavelength"))
    frame.to_excel(path, sheet_name="P-1")

    data = uv.read_excel_uv(str(path), ignore_name=True, baseline=False)

    assert isinstance(data, pd.DataFrame)
    assert list(data.columns) == ["absorption"]
    assert data.attrs["spectra_type"] == "absorption"
    assert data.attrs["name"] == "spectra"


def test_read_excel_uv_multiple_sheets(tmp_path):
    path = tmp_path / "series.xlsx"
    frame = pd.DataFrame({"absorption": [1.5, 1.0, 0.1]},
                         index=pd.Index([240.0, 400.0, 700.0], name="wavelength"))
    with pd.ExcelWriter(path) as writer:
        frame.to_excel(writer, sheet_name="P-1")
        (frame * 0.5).to_excel(writer, sheet_name="P-2")

    data = uv.read_excel_uv(str(path), ignore_name=True, baseline=False)

    assert isinstance(data, list) and len(data) == 2
    assert [item.attrs["name"] for item in data] == ["P-1", "P-2"]
    assert all(item.attrs["spectra_type"] == "absorption" for item in data)


def test_read_excel_uv_null_point(tmp_path):
    path = tmp_path / "spectrum.xlsx"
    frame = pd.DataFrame({"absorption": [1.5, 0.3, 0.1]},
                         index=pd.Index([240.0, 600.0, 700.0], name="wavelength"))
    frame.to_excel(path, sheet_name="P-1")

    data = uv.read_excel_uv(str(path), ignore_name=True, baseline=True,
                            baseline_method="null_point")

    assert float(data.loc[700.0].iloc[0]) == pytest.approx(0.0, abs=1e-12)


def test_add_toc_to_spectra(spectrum_factory):
    spectra = []
    for sample_name in ["P-1", "P-2", "P-3"]:
        item = spectrum_factory([1.0, 0.5], wavelength=[240.0, 250.0])
        item.attrs["name"] = sample_name
        spectra.append(item)

    toc_table = pd.DataFrame({"Sample": ["P-1", "P-3"], "C_org": [2.0, 4.0]})
    result = uv.add_toc_to_spectra(spectra, toc_table, verbose=False)

    assert [item.attrs["name"] for item in result] == ["P-1", "P-3"]
    assert [item.attrs["TOC"] for item in result] == [2.0, 4.0]


def test_add_toc_drops_spectra_without_name(spectrum_factory):
    named = spectrum_factory([1.0, 0.5], wavelength=[240.0, 250.0])
    named.attrs["name"] = "P-1"
    unnamed = spectrum_factory([1.0, 0.5], wavelength=[240.0, 250.0])

    toc_table = pd.DataFrame({"Sample": ["P-1"], "C_org": [2.0]})
    result = uv.add_toc_to_spectra([named, unnamed], toc_table, verbose=False)

    assert len(result) == 1
