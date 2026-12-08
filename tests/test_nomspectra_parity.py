"""Паритет порта NOMspectra с оригинальным пакетом ``nomspectra``.

[NOM-PORT] Тесты этого модуля требуют установленный ``nomspectra>=1.0`` и
сравнивают таблицы/числа бит-в-бит (с допуском для float). Если оригинал не
установлен — модуль пропускается; независимые проверки переноса находятся в
``test_nomspectra_port.py``, расширенная проверка — в
``scripts/verify_nomspectra_port.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from HumSpectra.mass_spectra.pipeline.nomspectra.brutto import brutto_gen
from HumSpectra.mass_spectra.pipeline.nomspectra.diff import Tmds
from HumSpectra.mass_spectra.pipeline.nomspectra.recal import ErrorTable as PortET
from HumSpectra.mass_spectra.pipeline.nomspectra.spectrum import NomSpectrum

nomspectra = pytest.importorskip("nomspectra")

PROTON = 1.00727642


def _nom_columns(df: pd.DataFrame) -> pd.DataFrame:
    """[NOM-EXT] В порту AI/CRAM помечены суффиксом ``_nom`` — выравниваем оригинал."""
    return df.rename(columns={"AI": "AI_nom", "CRAM": "CRAM_nom"})


def _nom_metric_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["metric"] = out["metric"].replace({"AI": "AI_nom", "CRAM": "CRAM_nom"})
    return out


def _nom_metric_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = [{"AI": "AI_nom", "CRAM": "CRAM_nom"}.get(x, x) for x in out.index]
    return out


def make_peaks(seed: int = 0, n_lib: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lib = brutto_gen({"C": (8, 24), "H": (8, 36), "O": (0, 10), "N": (0, 2)})
    lib = lib.sample(min(n_lib, len(lib)), random_state=seed).sort_values("mass")
    rows = []
    for _, f in lib.iterrows():
        mz = f["mass"] - PROTON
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
    d = tmp_path_factory.mktemp("nomparity")
    path = d / "sample.csv"
    make_peaks(0).to_csv(path, index=False)
    return path


def test_parity_brutto(peaks_csv):
    """[NOM-SRC: brutto.py:37-128] библиотека формул и правила идентичны."""
    from nomspectra.brutto import brutto_gen as orig_brutto_gen
    from nomspectra.brutto import elements_table as orig_elements

    from HumSpectra.mass_spectra.pipeline.nomspectra.brutto import elements_table

    pd.testing.assert_frame_equal(orig_elements(), elements_table(), check_dtype=False)
    cfg = {"C": (4, 20), "H": (4, 30), "O": (0, 8), "N": (0, 3)}
    pd.testing.assert_frame_equal(orig_brutto_gen(cfg), brutto_gen(cfg), check_dtype=False)
    iso = {"C": (4, 14), "H": (4, 20), "O": (0, 4), "C_13": (0, 2)}
    pd.testing.assert_frame_equal(orig_brutto_gen(iso), brutto_gen(iso), check_dtype=False)


def test_parity_assign_and_metrics(peaks_csv):
    """[NOM-SRC: spectrum.py:272-401, 1696-1721] assign и все дескрипторы."""
    from nomspectra.spectrum import Spectrum as Orig

    o = Orig.read_csv(peaks_csv, take_only_mz=True).assign()
    p = NomSpectrum.read_csv(peaks_csv, take_only_mz=True).assign()
    pd.testing.assert_frame_equal(o.table, p.table, check_dtype=False)

    om = o.drop_unassigned().calc_all_metrics()
    pm = p.drop_unassigned().calc_all_metrics()
    pd.testing.assert_frame_equal(_nom_columns(om.table), pm.table, check_dtype=False,
                                  rtol=1e-6, atol=1e-9)
    assert list(_nom_columns(om.table).columns) == list(pm.table.columns)

    pd.testing.assert_frame_equal(_nom_metric_names(om.get_mol_metrics()), pm.get_mol_metrics(),
                                  check_dtype=False, rtol=1e-9, atol=1e-12)
    pd.testing.assert_frame_equal(om.get_mol_class(how="kellerman"),
                                  pm.get_mol_class(how="kellerman"),
                                  check_dtype=False, rtol=1e-9, atol=1e-12)
    pd.testing.assert_frame_equal(om.get_squares_vk(), pm.get_squares_vk(),
                                  check_dtype=False, rtol=1e-9, atol=1e-12)


def test_parity_tmds(peaks_csv):
    """[NOM-SRC: diff.py:189-349] TMDS и приписывание разностей совпадают."""
    from nomspectra.diff import Tmds as OrigTmds
    from nomspectra.spectrum import Spectrum as Orig

    o = Orig.read_csv(peaks_csv, take_only_mz=True).assign()
    p = NomSpectrum.read_csv(peaks_csv, take_only_mz=True).assign()
    ot = OrigTmds(spec=o).calc(p=0.05)
    pt = Tmds(spec=p).calc(p=0.05)
    assert len(ot.table) > 0
    pd.testing.assert_frame_equal(ot.table, pt.table, check_dtype=False)
    pd.testing.assert_frame_equal(ot.assign(max_num=20).calc_mass().table,
                                  pt.assign(max_num=20).calc_mass().table,
                                  check_dtype=False)


def test_parity_noise_and_c13(peaks_csv):
    """[NOM-SRC: spectrum.py:425-484, 524-573] фильтр шума и поиск ¹³C."""
    from nomspectra.spectrum import Spectrum as Orig

    for kwargs in ({}, {"force": 3.0}, {"quantile": 0.5}):
        pd.testing.assert_frame_equal(
            Orig.read_csv(peaks_csv).noise_filter(**kwargs).table,
            NomSpectrum.read_csv(peaks_csv).noise_filter(**kwargs).table,
            check_dtype=False)
    pd.testing.assert_frame_equal(
        Orig.read_csv(peaks_csv).assign().filter_by_C13(remove=True).table,
        NomSpectrum.read_csv(peaks_csv).assign().filter_by_C13(remove=True).table,
        check_dtype=False)


def test_parity_error_table(peaks_csv):
    """[NOM-SRC: recal.py:270-314] карта ошибок по приписыванию совпадает."""
    from nomspectra.recal import ErrorTable as OrigET
    from nomspectra.spectrum import Spectrum as Orig

    o = Orig.read_csv(peaks_csv).assign().drop_unassigned()
    p = NomSpectrum.read_csv(peaks_csv).assign().drop_unassigned()
    pd.testing.assert_frame_equal(OrigET.assign_error(o, show_map=False).table,
                                  PortET.assign_error(p, show_map=False).table,
                                  check_dtype=False, rtol=1e-9, atol=1e-12)


def test_parity_set_ops_and_list(peaks_csv):
    """[NOM-SRC: spectrum.py:753-998, spectra.py:152-283] операции и SpectrumList."""
    from nomspectra.spectra import SpectrumList as OrigList
    from nomspectra.spectrum import Spectrum as Orig

    from HumSpectra.mass_spectra.pipeline.nomspectra.spectra import NomSpectrumList as PortList

    oa = Orig.read_csv(peaks_csv, take_only_mz=True).assign().drop_unassigned()
    pa = NomSpectrum.read_csv(peaks_csv, take_only_mz=True).assign().drop_unassigned()
    o1 = Orig(table=oa.table.head(200).copy(), metadata={"name": "a"})
    p1 = NomSpectrum(table=pa.table.head(200).copy(), metadata={"name": "a"})
    o2 = Orig(table=oa.table.tail(200).reset_index(drop=True), metadata={"name": "b"})
    p2 = NomSpectrum(table=pa.table.tail(200).reset_index(drop=True), metadata={"name": "b"})

    for op in (lambda a, b: a | b, lambda a, b: a & b, lambda a, b: a - b, lambda a, b: a ^ b):
        pd.testing.assert_frame_equal(op(o1, o2).table, op(p1, p2).table, check_dtype=False)
    for mode in ("cosine", "tanimoto", "jaccard"):
        assert o1.simmilarity(o2, mode=mode) == pytest.approx(p1.simmilarity(p2, mode=mode), abs=1e-12)

    ol, pl = OrigList([o1, o2]), PortList([p1, p2])
    pd.testing.assert_frame_equal(pd.DataFrame(ol.get_simmilarity()),
                                  pd.DataFrame(pl.get_simmilarity()), check_dtype=False)
    pd.testing.assert_frame_equal(_nom_metric_index(ol.get_mol_metrics()), pl.get_mol_metrics(),
                                  check_dtype=False, rtol=1e-9, atol=1e-12)
    pd.testing.assert_frame_equal(ol.get_square_vk(), pl.get_square_vk(),
                                  check_dtype=False, rtol=1e-9, atol=1e-12)
    pd.testing.assert_frame_equal(ol.get_mol_density(), pl.get_mol_density(),
                                  check_dtype=False, rtol=1e-9, atol=1e-12)
