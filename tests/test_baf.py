"""BAF TIC/NS (только при наличии реального .d)."""
from pathlib import Path

import pytest

from HumSpectra.mass_spectra.pipeline.baf import baf_tic_per_scan, read_baf_summary

D = Path(r"C:\Users\Kirill\Desktop\Lab\calibration\dom\B-1-1_000001.d")


@pytest.mark.skipif(not D.is_dir(), reason="real Bruker .d not available")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_baf_summary():
    s = read_baf_summary(str(D))
    assert len(s) >= 1
    assert s["tic"].iloc[0] > 0
    assert baf_tic_per_scan(str(D)) > 0
