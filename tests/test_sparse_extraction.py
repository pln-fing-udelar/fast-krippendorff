"""Tests for sparse rating extraction and value-count construction."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha


def test_reliability_data_to_value_counts_special_dtypes_and_out_of_domain() -> None:
    """_reliability_data_to_value_counts handles complex, datetime64, and ignores out-of-domain entries."""
    c_arr = np.array([[1 + 2j, complex(np.nan, 0.0)], [1 + 2j, 3 + 4j]])
    c_dom = np.array([1 + 2j, 3 + 4j])
    c_vc = krippendorff.krippendorff._reliability_data_to_value_counts(c_arr, c_dom)
    assert np.array_equal(c_vc, np.array([[2, 0], [0, 1]]))

    dt_arr = np.array(
        [
            [np.datetime64("2020-01-01"), np.datetime64("NaT")],
            [np.datetime64("2020-01-01"), np.datetime64("2020-01-02")],
        ]
    )
    dt_dom = np.array([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")])
    dt_vc = krippendorff.krippendorff._reliability_data_to_value_counts(dt_arr, dt_dom)
    assert np.array_equal(dt_vc, np.array([[2, 0], [0, 1]]))

    ood_vc = krippendorff.krippendorff._reliability_data_to_value_counts(np.array([[1, 2], [1, 3]]), np.array([1, 2]))
    assert np.array_equal(ood_vc, np.array([[2, 0], [0, 1]]))


def test_dict_mapping_path_detects_out_of_domain_large_int64() -> None:
    """Mixed float64 domain and int64 >= 2**53 ratings use exact Python comparison without silent rounding."""
    b = 2**53
    with pytest.raises(ValueError, match="out-of-domain"):
        alpha(
            np.array([[0, b + 1], [0, b + 1]], dtype=np.int64),
            value_domain=np.array([0.0, float(b)], dtype=np.float64),
            level_of_measurement="nominal",
        )


def test_reliability_data_to_value_counts_avoids_3d_broadcast_peak() -> None:
    """Sparse extraction avoids allocating an (N, M, V) boolean tensor when converting ratings to counts."""
    rng = np.random.default_rng(7)
    # 50 coders x 500 units x 200 categories: (N, M, V) bool would allocate 5 MB; dense vc is 800 KB.
    # Use 100 coders x 500 units x 500 categories: (N, M, V) bool would be 25 MB, sparse path < 5 MB.
    data = rng.integers(0, 500, size=(100, 500))
    domain = np.arange(500)

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        vc = krippendorff.krippendorff._reliability_data_to_value_counts(data, domain)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert vc.shape == (500, 500)
    assert int(vc.sum()) == 50_000
    assert peak < 10 * 1024 * 1024
