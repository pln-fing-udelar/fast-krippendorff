"""Tests for InsufficientRatingsError, ZeroExpectedDisagreementError, and zero_division."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import (
    AlphaResult,
    InsufficientRatingsError,
    ZeroExpectedDisagreementError,
    alpha,
    bootstrap_ci,
    circular_metric,
)


def test_exception_hierarchy_and_exports() -> None:
    assert issubclass(InsufficientRatingsError, ValueError)
    assert issubclass(ZeroExpectedDisagreementError, ValueError)
    assert "InsufficientRatingsError" in krippendorff.__all__
    assert "ZeroExpectedDisagreementError" in krippendorff.__all__
    assert "ZeroDivision" in krippendorff.__all__


def test_insufficient_ratings_error_cases() -> None:
    # Empty / all-missing arrays
    with pytest.raises(InsufficientRatingsError):
        alpha([[np.nan, np.nan], [np.nan, np.nan]])
    with pytest.raises(InsufficientRatingsError):
        alpha([[np.nan, np.nan], [np.nan, np.nan]], zero_division=1.0)

    # Single-value non-pairable slice (still InsufficientRatingsError even with zero_division=1.0)
    with pytest.raises(InsufficientRatingsError):
        alpha([[1.0, np.nan], [np.nan, np.nan]], zero_division=1.0)

    # Multi-value non-pairable slice
    with pytest.raises(InsufficientRatingsError):
        alpha([[1.0, np.nan], [np.nan, 2.0]], zero_division=1.0)

    # Empty / missing tidy tables
    with pytest.raises(InsufficientRatingsError):
        alpha({"c": ["a"], "u": [None], "v": [1]}, coder_col="c", unit_col="u", value_col="v")
    with pytest.raises(InsufficientRatingsError):
        alpha({"c": ["a"], "u": ["u1"], "v": [None]}, coder_col="c", unit_col="u", value_col="v")

    # Reference without pairable units (matrix-free and dense paths)
    with pytest.raises(InsufficientRatingsError):
        alpha([[1, 2], [1, 2]], all_reliability_data=[[1, np.nan], [np.nan, 2]], level_of_measurement="nominal")
    with pytest.raises(InsufficientRatingsError):
        alpha([[1, 2], [1, 2]], all_reliability_data=[[1, np.nan], [np.nan, 2]], level_of_measurement="ratio")

    # Bootstrap with < 2 valid resamples
    with pytest.raises(InsufficientRatingsError):
        bootstrap_ci([[1, 1, 1], [1, 1, 2]], level_of_measurement="nominal", n_resamples=2, random_state=1)


def test_zero_expected_disagreement_error_cases() -> None:
    # Unanimous inferred 1-value domain across array, dict, and tidy table
    with pytest.raises(ZeroExpectedDisagreementError):
        alpha([[1, 1], [1, 1]])
    with pytest.raises(ZeroExpectedDisagreementError):
        alpha({"c1": {"u1": 1, "u2": 1}, "c2": {"u1": 1, "u2": 1}})
    with pytest.raises(ZeroExpectedDisagreementError):
        alpha({"c": ["c1", "c2"], "u": ["u1", "u1"], "v": [1, 1]}, coder_col="c", unit_col="u", value_col="v")

    # Explicit multi-value domain with unanimous ratings across matrix-free & dense paths
    for lvl in ("nominal", "ordinal", "interval", "ratio", "bipolar"):
        with pytest.raises(ZeroExpectedDisagreementError):
            alpha([[1, 1], [1, 1]], value_domain=[1, 2], level_of_measurement=lvl)

    # Circular wraparound coincidence (0 == 360 mod 360)
    with pytest.raises(ZeroExpectedDisagreementError):
        alpha([[0.0, 360.0], [0.0, 360.0]], level_of_measurement=circular_metric(360.0))


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval", "ratio", "bipolar", circular_metric(360.0)])
def test_zero_division_unanimous_inferred_and_explicit_domain(level: Any) -> None:
    # Inferred 1-value unanimous domain
    val_1 = alpha([[1.0, 1.0], [1.0, 1.0]], level_of_measurement=level, zero_division=1.0)
    assert val_1 == 1.0
    val_nan = alpha([[1.0, 1.0], [1.0, 1.0]], level_of_measurement=level, zero_division="nan")
    assert np.isnan(val_nan)
    val_np_nan = alpha([[1.0, 1.0], [1.0, 1.0]], level_of_measurement=level, zero_division=np.nan)
    assert np.isnan(val_np_nan)

    comp = alpha([[1.0, 1.0], [1.0, 1.0]], level_of_measurement=level, return_components=True, zero_division=1.0)
    assert isinstance(comp, AlphaResult)
    assert comp.alpha == 1.0
    assert comp.d_o == 0.0
    assert comp.d_e == 0.0

    # Explicit multi-value domain with unanimous ratings (exercises every evaluator's zero_de_result path)
    comp_exp = alpha(
        [[1.0, 1.0], [1.0, 1.0]],
        value_domain=[1.0, 2.0],
        level_of_measurement=level,
        return_components=True,
        zero_division=1.0,
        dtype=np.float32,
    )
    assert np.asarray(comp_exp.alpha).dtype == np.dtype(np.float32)
    assert comp_exp.alpha == np.float32(1.0)
    assert comp_exp.d_o == np.float32(0.0)
    assert comp_exp.d_e == np.float32(0.0)


def test_zero_division_all_matrix_free_and_subsample_paths() -> None:
    # Nominal float64 path (counts > int64.max across rows)
    vc_huge = np.array([[2**62, 0], [2**62, 0]], dtype=np.int64)
    assert alpha(value_counts=vc_huge, level_of_measurement="nominal", zero_division=1.0) == 1.0

    # Continuous non-integer 1D squared path
    assert np.isnan(
        alpha([[0.1, 0.1], [0.1, 0.1]], value_domain=[0.1, 1.3], level_of_measurement="interval", zero_division="nan")
    )

    # Circular wraparound coincidence
    assert alpha([[0.0, 360.0], [0.0, 360.0]], level_of_measurement=circular_metric(360.0), zero_division=1.0) == 1.0

    # Subsample with constant reference where subsample disagrees (d_o > 0, d_e == 0)
    res_sub = alpha(
        [[1, 2], [2, 1]],
        all_reliability_data=[[1, 1], [1, 1]],
        value_domain=[1, 2],
        level_of_measurement="nominal",
        return_components=True,
        zero_division="nan",
    )
    assert np.isnan(res_sub.alpha)
    assert res_sub.d_o == 1.0
    assert res_sub.d_e == 0.0

    # Dense path with random_coincidences on single-value domain
    res_rc = alpha(
        [[1, 1], [1, 1]],
        random_coincidences=[[1.0]],
        level_of_measurement="nominal",
        zero_division=1.0,
    )
    assert res_rc == 1.0


def test_zero_division_validation_errors() -> None:
    for bad in ("invalid", True, False, np.inf, -np.inf, None):
        bad_any: Any = bad
        with pytest.raises(ValueError, match="Invalid zero_division"):
            alpha([[1, 2], [1, 2]], zero_division=bad_any)

    # Still validates metric name & domain types even on 1-value unanimous data
    bad_metric: Any = "not_a_metric"
    with pytest.raises(ValueError, match="Unknown level_of_measurement"):
        alpha([[1, 1], [1, 1]], level_of_measurement=bad_metric, zero_division=1.0)
    with pytest.raises(ValueError, match="requires set-valued ratings"):
        alpha([[1, 1], [1, 1]], level_of_measurement="jaccard", zero_division=1.0)
