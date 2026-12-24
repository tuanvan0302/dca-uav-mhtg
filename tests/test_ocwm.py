"""World-model data and calibration helpers."""
import numpy as np
import pytest

from uavnav.calibration import _table, run_lengths
from uavnav.ocwm.data import collect
from uavnav.paths import AGENT_DATASET


@pytest.mark.skipif(not AGENT_DATASET.exists(), reason="dataset not present")
def test_collector_regenerates_set_1():
    a = collect(2, 0, verbose=False)
    with np.load(AGENT_DATASET) as b:
        for k in a:
            np.testing.assert_array_equal(a[k], b[k][:2], err_msg=k)


def test_run_lengths():
    vis = np.array([[1, 0], [1, 1], [0, 1], [1, 1]], dtype=bool)
    np.testing.assert_array_equal(run_lengths(vis), [[1, 0], [2, 1], [0, 2], [1, 3]])


def test_quantile_table_with_fallback():
    rng = np.random.default_rng(0)
    err = np.abs(rng.normal(size=(1000, 4)))
    cls = np.zeros(1000, dtype=int)
    nvb = (np.arange(1000) < 20).astype(int)          # bin 1 has only 20 samples -> pooled
    tab, count = _table(err, cls, [nvb], (2,), [0.9])
    assert count[0, 1] == 20
    np.testing.assert_allclose(tab[0, 0, 1, 1:], np.quantile(err, 0.9, axis=0))
    np.testing.assert_allclose(tab[0, 0, 0, 1:], np.quantile(err[nvb == 0], 0.9, axis=0))
