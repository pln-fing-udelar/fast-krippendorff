"""Tests for pairwise_metric() and distance_matrix() ergonomic custom distance factories."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha, bootstrap_ci, distance_matrix, pairwise_metric


def test_exports_pairwise_metric_and_distance_matrix() -> None:
    assert "pairwise_metric" in krippendorff.__all__
    assert "distance_matrix" in krippendorff.__all__
    assert hasattr(krippendorff, "pairwise_metric")
    assert hasattr(krippendorff, "distance_matrix")


def test_pairwise_metric_scalar_symmetric_and_call_count() -> None:
    """pairwise_metric(fn) works on strings without value_domain and halves calls when symmetric=True."""
    calls: list[tuple[Any, Any]] = []
    embeddings = {
        "cat": np.array([1.0, 0.0]),
        "dog": np.array([0.8, 0.6]),
        "car": np.array([0.0, 1.0]),
    }

    def cosine_dist(a: str, b: str) -> float:
        calls.append((a, b))
        return 1.0 - float(embeddings[a] @ embeddings[b])

    data = [
        ["cat", "dog", "car", "cat", "dog"],
        ["cat", "cat", "car", "dog", "dog"],
    ]
    metric = pairwise_metric(cosine_dist)
    assert getattr(metric, "marginal_dependent", None) is False
    assert getattr(metric, "order_independent", False) is True

    res = alpha(data, level_of_measurement=metric)
    # V = 3 -> symmetric grid calls only V*(V+1)/2 = 6 pairs
    assert len(calls) == 6
    assert np.isfinite(res)

    # Matches explicit asymmetric evaluation (V*V = 9 calls) identically
    calls_asym: list[tuple[Any, Any]] = []

    def cosine_dist_asym(a: str, b: str) -> float:
        calls_asym.append((a, b))
        return 1.0 - float(embeddings[a] @ embeddings[b])

    res_asym = alpha(data, level_of_measurement=pairwise_metric(cosine_dist_asym, symmetric=False))
    assert len(calls_asym) == 9
    assert np.isclose(res, res_asym, rtol=1e-12, atol=1e-12)


def test_pairwise_metric_vectorized_and_direct_broadcast_call() -> None:
    data = [[1.0, 2.0, 3.0, 4.0], [1.0, 2.5, 3.0, 3.5]]
    vec_metric = pairwise_metric(lambda a, b: np.abs(a - b), vectorized=True)
    scalar_metric = pairwise_metric(lambda a, b: abs(a - b))

    a_vec = alpha(data, level_of_measurement=vec_metric)
    a_sca = alpha(data, level_of_measurement=scalar_metric)
    assert np.isclose(a_vec, a_sca, rtol=1e-12, atol=1e-12)

    # Direct call with non-self-grid arrays falls through to general broadcast path even with symmetric=True
    out = scalar_metric(
        np.array([1.0, 2.0]),
        np.array([2.0, 5.0]),
        np.array([0, 1]),
        np.array([1, 2]),
        np.array([1.0, 1.0, 1.0]),
        dtype=np.dtype(np.float64),
    )
    np.testing.assert_allclose(out, [1.0, 3.0])

    # Works with set-valued object ratings without value_domain
    set_data = [
        [{"a", "b"}, {"a"}, {"b", "c"}],
        [{"a", "b"}, {"a", "b"}, {"b", "c"}],
    ]
    jacc_custom = pairwise_metric(lambda a, b: 0.0 if a == b else 1.0 - len(a & b) / len(a | b))
    assert np.isclose(
        alpha(set_data, level_of_measurement=jacc_custom),
        alpha(set_data, level_of_measurement="jaccard"),
        rtol=1e-12,
        atol=1e-12,
    )


def test_pairwise_metric_bootstrap_and_validation() -> None:
    data = [["a", "b", "c", "a", "b", "c"], ["a", "b", "b", "a", "c", "c"]]
    metric = pairwise_metric(lambda a, b: 0.0 if a == b else 1.0)
    res_boot = bootstrap_ci(data, level_of_measurement=metric, method="bca", n_resamples=200, random_state=42)
    ref_boot = bootstrap_ci(data, level_of_measurement="nominal", method="bca", n_resamples=200, random_state=42)
    assert np.isclose(res_boot.alpha, ref_boot.alpha, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_boot.ci_low, ref_boot.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_boot.ci_high, ref_boot.ci_high, rtol=1e-12, atol=1e-12)

    not_fn: Any = "not_callable"
    with pytest.raises(TypeError, match="fn must be callable"):
        pairwise_metric(not_fn)


def test_distance_matrix_unlabeled_and_labeled() -> None:
    d = np.array(
        [
            [0.0, 0.25, 1.0],
            [0.25, 0.0, 0.5],
            [1.0, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    data = [
        ["low", "med", "high", "low", "med"],
        ["low", "high", "high", "med", "med"],
    ]

    # Unlabeled requires explicit value_domain for strings and matches positional indices
    m_pos = distance_matrix(d)
    assert getattr(m_pos, "marginal_dependent", None) is False
    assert getattr(m_pos, "order_independent", False) is False
    with pytest.raises(ValueError, match="ordered value_domain is required"):
        alpha(data, level_of_measurement=m_pos)

    res_pos = alpha(data, value_domain=["low", "med", "high"], level_of_measurement=m_pos)

    # Labeled works without value_domain, is invariant to value_domain permutation, and handles subsets
    m_lbl = distance_matrix(d, labels=["low", "med", "high"])
    assert getattr(m_lbl, "marginal_dependent", None) is False
    assert getattr(m_lbl, "order_independent", False) is True
    res_lbl = alpha(data, level_of_measurement=m_lbl)
    res_perm = alpha(data, value_domain=["high", "low", "med"], level_of_measurement=m_lbl)
    assert np.isclose(res_lbl, res_pos, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_perm, res_pos, rtol=1e-12, atol=1e-12)

    # Mutating original input array does not corrupt the constructed metric
    d[0, 1] = 999.0
    assert np.isclose(alpha(data, level_of_measurement=m_lbl), res_pos, rtol=1e-12, atol=1e-12)

    # Subset of labels present in data works seamlessly without passing value_domain
    sub_data = [["low", "high", "low"], ["low", "low", "high"]]
    res_sub = alpha(sub_data, level_of_measurement=m_lbl)
    res_sub_nom = alpha(sub_data, level_of_measurement="nominal")
    assert np.isclose(res_sub, res_sub_nom, rtol=1e-12, atol=1e-12)

    # Works with value_counts and bootstrap_ci (exact vectorized non-marginal path)
    vc = np.array([[2, 0, 0], [0, 1, 1], [0, 0, 2], [1, 1, 0], [0, 2, 0]], dtype=np.int_)
    assert np.isclose(alpha(value_counts=vc, level_of_measurement=m_pos), res_pos, rtol=1e-12, atol=1e-12)
    boot_pos = bootstrap_ci(value_counts=vc, level_of_measurement=m_pos, method="bca", n_resamples=200, random_state=7)
    boot_lbl = bootstrap_ci(data, level_of_measurement=m_lbl, method="bca", n_resamples=200, random_state=7)
    assert np.isclose(boot_pos.ci_low, boot_lbl.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(boot_pos.ci_high, boot_lbl.ci_high, rtol=1e-12, atol=1e-12)


def test_distance_matrix_validation_errors() -> None:
    # Non-2D / non-square / empty
    with pytest.raises(ValueError, match="non-empty square 2D array"):
        distance_matrix([0.0, 1.0])
    with pytest.raises(ValueError, match="non-empty square 2D array"):
        distance_matrix([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="non-empty square 2D array"):
        distance_matrix(np.empty((0, 0)))

    # Non-real / bool / complex / non-numeric string
    with pytest.raises(ValueError, match="finite real numbers"):
        distance_matrix([[False, True], [True, False]])
    with pytest.raises(ValueError, match="finite real numbers"):
        distance_matrix([[0.0, 1.0 + 1j], [1.0 - 1j, 0.0]])
    with pytest.raises(ValueError, match="finite real numbers"):
        distance_matrix(np.array([[0.0, True], [True, 0.0]], dtype=object))
    with pytest.raises(ValueError, match="finite real numbers"):
        distance_matrix([["a", "b"], ["b", "a"]])

    # Non-finite / negative / asymmetric / non-zero diagonal (e.g. similarity matrix)
    with pytest.raises(ValueError, match="finite and non-negative"):
        distance_matrix([[0.0, np.nan], [np.nan, 0.0]])
    with pytest.raises(ValueError, match="finite and non-negative"):
        distance_matrix([[0.0, -1.0], [-1.0, 0.0]])
    with pytest.raises(ValueError, match="must be symmetric"):
        distance_matrix([[0.0, 1.0], [2.0, 0.0]])
    with pytest.raises(ValueError, match="zeros on the diagonal"):
        distance_matrix([[1.0, 0.5], [0.5, 1.0]])

    # Label length mismatch & missing label lookup
    with pytest.raises(ValueError, match="labels length"):
        distance_matrix([[0.0, 1.0], [1.0, 0.0]], labels=["a", "b", "c"])

    m_lbl = distance_matrix([[0.0, 1.0], [1.0, 0.0]], labels=["a", "b"])
    with pytest.raises(ValueError, match="not present in distance_matrix labels"):
        alpha([["a", "c"], ["a", "b"]], level_of_measurement=m_lbl)

    # Positional matrix shape mismatch against value_domain length
    m_pos = distance_matrix([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="must match value_domain length"):
        alpha([[0, 1, 2], [0, 1, 2]], level_of_measurement=m_pos)
