from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha, bootstrap_ci, table_to_value_counts


def _oracle_jaccard(a: frozenset[Any], b: frozenset[Any]) -> float:
    if a == b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def _oracle_masi(a: frozenset[Any], b: frozenset[Any]) -> float:
    if a == b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 1.0
    union = len(a | b)
    if a < b or b < a:
        m = 2.0 / 3.0
    else:
        m = 1.0 / 3.0
    return 1.0 - m * (inter / union)


def _oracle_alpha(data: Sequence[Sequence[set[Any] | frozenset[Any] | None]], dist_fn: Any) -> float:
    """Direct textbook / NLTK-style Krippendorff's alpha oracle for set-valued annotations."""
    n_coders = len(data)
    n_units = len(data[0])
    # Collect non-missing ratings per unit
    units: list[list[frozenset[Any]]] = []
    for u in range(n_units):
        ratings = [frozenset(data[c][u]) for c in range(n_coders) if data[c][u] is not None]  # ty:ignore[invalid-argument-type]
        if len(ratings) >= 2:
            units.append(ratings)
    all_pairable = [r for ratings in units for r in ratings]
    n_total = len(all_pairable)
    do_num = 0.0
    for ratings in units:
        m_u = len(ratings)
        pair_sum = sum(dist_fn(ratings[i], ratings[j]) for i in range(m_u) for j in range(m_u) if i != j)
        do_num += pair_sum / (m_u - 1)
    d_o = do_num / n_total

    de_num = sum(dist_fn(all_pairable[i], all_pairable[j]) for i in range(n_total) for j in range(n_total) if i != j)
    d_e = de_num / (n_total * (n_total - 1))
    return 1.0 - d_o / d_e


# ---------------------------------------------------------------------------
# Distance Matrix Exactness (Jaccard & MASI)
# ---------------------------------------------------------------------------


def test_jaccard_and_masi_pairwise_distances_exact() -> None:
    domain = np.array(
        [
            frozenset(),
            frozenset({"a"}),
            frozenset({"a", "b"}),
            frozenset({"b", "c"}),
            frozenset({"d"}),
        ],
        dtype=object,
    )
    n_v = np.ones(len(domain), dtype=np.float64)
    d_jac = krippendorff.krippendorff._distances(
        domain, krippendorff.krippendorff._distance_metric("jaccard"), n_v, dtype=np.dtype(np.float64)
    )
    d_masi = krippendorff.krippendorff._distances(
        domain, krippendorff.krippendorff._distance_metric("masi"), n_v, dtype=np.dtype(np.float64)
    )

    for i, a in enumerate(domain):
        for j, b in enumerate(domain):
            assert np.isclose(d_jac[i, j], _oracle_jaccard(a, b))
            assert np.isclose(d_masi[i, j], _oracle_masi(a, b))

    # Spot-check key analytical values:
    # empty vs empty = 0, empty vs non-empty = 1
    assert d_jac[0, 0] == 0.0 and d_masi[0, 0] == 0.0
    assert d_jac[0, 1] == 1.0 and d_masi[0, 1] == 1.0
    # strict subset {a} vs {a, b}: Jaccard = 1/2, MASI = 1 - (2/3)*(1/2) = 2/3
    assert np.isclose(d_jac[1, 2], 0.5)
    assert np.isclose(d_masi[1, 2], 2.0 / 3.0)
    # partial overlap {a, b} vs {b, c}: Jaccard = 2/3, MASI = 1 - (1/3)*(1/3) = 8/9
    assert np.isclose(d_jac[2, 3], 2.0 / 3.0)
    assert np.isclose(d_masi[2, 3], 8.0 / 9.0)
    # disjoint {a, b} vs {d}: Jaccard = 1, MASI = 1
    assert d_jac[2, 4] == 1.0 and d_masi[2, 4] == 1.0


def test_set_metrics_dense_sparse_and_general_broadcast_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    domain = np.array(
        [frozenset(), frozenset({"a"}), frozenset({"a", "b"}), frozenset({"b", "c"})],
        dtype=object,
    )
    idx = np.arange(len(domain))
    n_v = np.ones(len(domain), dtype=np.float64)

    # Dense BLAS path
    d_jac_dense = krippendorff.krippendorff._jaccard_metric(
        domain[:, None], domain[None, :], idx[:, None], idx[None, :], n_v, dtype=np.dtype(np.float64)
    )
    d_masi_dense = krippendorff.krippendorff._masi_metric(
        domain[:, None], domain[None, :], idx[:, None], idx[None, :], n_v, dtype=np.dtype(np.float64)
    )

    # Non-identical (V1, 1) vs (1, V2) dense path
    v1_sub = domain[:2, None]
    v2_sub = domain[1:, None].T
    d_jac_rect = krippendorff.krippendorff._jaccard_metric(
        v1_sub, v2_sub, idx[:2, None], idx[None, 1:], n_v, dtype=np.dtype(np.float64)
    )
    np.testing.assert_allclose(d_jac_rect, d_jac_dense[:2, 1:])

    # All-empty domain path (n_labels == 0)
    empty_dom = np.array([frozenset(), frozenset()], dtype=object)
    d_empty = krippendorff.krippendorff._masi_metric(
        empty_dom[:, None], empty_dom[None, :], np.arange(2)[:, None], np.arange(2)[None, :], np.ones(2, dtype=np.int_)
    )
    np.testing.assert_array_equal(d_empty, np.zeros((2, 2)))

    # Sparse fallback path when indicator matrix exceeds max elements
    monkeypatch.setattr(krippendorff.krippendorff, "_SET_MATRIX_MAX_ELEMENTS", 1)
    d_jac_sparse = krippendorff.krippendorff._jaccard_metric(
        domain[:, None], domain[None, :], idx[:, None], idx[None, :], n_v, dtype=np.dtype(np.float64)
    )
    d_masi_sparse = krippendorff.krippendorff._masi_metric(
        domain[:, None], domain[None, :], idx[:, None], idx[None, :], n_v, dtype=np.dtype(np.float64)
    )
    np.testing.assert_allclose(d_jac_sparse, d_jac_dense)
    np.testing.assert_allclose(d_masi_sparse, d_masi_dense)

    # General 1-D broadcast path (non-(V, 1) x (1, V))
    v1_1d = np.array([frozenset({"a"}), frozenset({"a", "b"}), frozenset()], dtype=object)
    v2_1d = np.array([frozenset({"a", "b"}), frozenset({"b", "c"}), frozenset()], dtype=object)
    d_jac_1d = krippendorff.krippendorff._jaccard_metric(v1_1d, v2_1d, np.arange(3), np.arange(3), n_v)
    d_masi_1d = krippendorff.krippendorff._masi_metric(v1_1d, v2_1d, np.arange(3), np.arange(3), n_v)
    np.testing.assert_allclose(d_jac_1d, [0.5, 2.0 / 3.0, 0.0])
    np.testing.assert_allclose(d_masi_1d, [2.0 / 3.0, 8.0 / 9.0, 0.0])


# ---------------------------------------------------------------------------
# End-to-End alpha() Agreement Values & Equivalence Properties
# ---------------------------------------------------------------------------


def test_alpha_jaccard_and_masi_match_oracle() -> None:
    data: list[list[set[Any] | frozenset[Any] | None]] = [
        [{"a", "b"}, {"c"}, {"a", "c"}, None, set()],
        [{"a"}, {"c"}, {"b", "c"}, {"a", "b"}, set()],
        [{"a", "b"}, {"c", "d"}, {"a", "c"}, {"a"}, {"d"}],
    ]
    assert np.isclose(alpha(data, level_of_measurement="jaccard"), _oracle_alpha(data, _oracle_jaccard))
    assert np.isclose(alpha(data, level_of_measurement="masi"), _oracle_alpha(data, _oracle_masi))

    # MASI penalizes partial overlaps more than Jaccard, so alpha_masi <= alpha_jaccard on partial overlaps
    assert alpha(data, level_of_measurement="masi") < alpha(data, level_of_measurement="jaccard")


def test_singletons_reduce_identically_to_nominal() -> None:
    nominal_data = [
        ["a", "b", "c", "a", None],
        ["a", "b", "a", "c", "b"],
        ["a", "c", "c", "a", "b"],
    ]
    set_data = [[{v} if v is not None else None for v in row] for row in nominal_data]

    expected = alpha(nominal_data, level_of_measurement="nominal")
    assert np.isclose(alpha(set_data, level_of_measurement="jaccard"), expected)
    assert np.isclose(alpha(set_data, level_of_measurement="masi"), expected)
    assert np.isclose(alpha(set_data, level_of_measurement="nominal"), expected)


def test_empty_set_distinct_from_missing_and_perfect_agreement() -> None:
    # Empty set means "actively annotated with zero labels", NOT missing (None)
    data = [
        [set(), {"a"}, None],
        [frozenset(), {"a"}, {"a"}],
    ]
    assert np.isclose(alpha(data, level_of_measurement="jaccard"), 1.0)
    assert np.isclose(alpha(data, level_of_measurement="masi"), 1.0)

    # Disagreement between empty set and non-empty set
    data_disagree: list[list[set[Any] | frozenset[Any] | None]] = [
        [set(), {"a"}, {"a", "b"}],
        [{"a"}, {"a"}, set()],
    ]
    assert np.isclose(
        alpha(data_disagree, level_of_measurement="jaccard"), _oracle_alpha(data_disagree, _oracle_jaccard)
    )
    assert np.isclose(alpha(data_disagree, level_of_measurement="masi"), _oracle_alpha(data_disagree, _oracle_masi))


def test_set_scalar_normalization_and_dtypes() -> None:
    # Equivalent numeric labels inside sets ({1, 2.0} == {np.int64(1), 2}) and frozenset vs set
    data = [
        [{1, 2.0}, frozenset({3})],
        [{np.int64(1), 2}, {3.0}],
    ]
    assert np.isclose(alpha(data, level_of_measurement="jaccard"), 1.0)
    assert np.isclose(alpha(data, level_of_measurement="masi"), 1.0)

    # Different float / complex output dtypes
    data_partial = [
        [{"a", "b"}, {"c"}, {"a"}],
        [{"a"}, {"c"}, {"b", "c"}],
    ]
    expected_masi = _oracle_alpha(data_partial, _oracle_masi)
    res_f32 = alpha(data_partial, level_of_measurement="masi", dtype=np.float32)
    assert np.isclose(res_f32, expected_masi, atol=1e-6)
    res_c128 = alpha(data_partial, level_of_measurement="masi", dtype=np.complex128)
    assert np.isclose(res_c128, expected_masi)


# ---------------------------------------------------------------------------
# All Input Modes: Dicts, DataFrames, Tidy Tables, Subsamples, value_counts, bootstrap_ci
# ---------------------------------------------------------------------------


def test_multilabel_dicts_dataframes_tables_and_value_counts() -> None:
    matrix: list[list[set[Any] | frozenset[Any] | None]] = [
        [{"a", "b"}, {"c"}, {"a", "c"}],
        [{"a"}, {"c"}, {"b", "c"}],
    ]
    expected_jac = alpha(matrix, level_of_measurement="jaccard")
    expected_masi = alpha(matrix, level_of_measurement="masi")

    # Dict of dicts
    dict_data = {
        "c1": {"u1": {"a", "b"}, "u2": {"c"}, "u3": {"a", "c"}},
        "c2": {"u1": {"a"}, "u2": {"c"}, "u3": {"b", "c"}},
    }
    assert np.isclose(alpha(dict_data, level_of_measurement="jaccard"), expected_jac)
    assert np.isclose(alpha(dict_data, level_of_measurement="masi"), expected_masi)

    # Wide column-oriented dict & DataFrame with coders_axis="columns"
    wide_dict = {
        "c1": [{"a", "b"}, {"c"}, {"a", "c"}],
        "c2": [{"a"}, {"c"}, {"b", "c"}],
    }
    assert np.isclose(alpha(wide_dict, coders_axis="columns", level_of_measurement="masi"), expected_masi)

    class MockSetDF:
        def __init__(self, cols: dict[str, list[Any]]) -> None:
            self._cols = cols
            self.columns = list(cols.keys())
            self.dtypes = [np.dtype("O")] * len(self.columns)

        def __getitem__(self, key: str) -> list[Any]:
            return self._cols[key]

    assert np.isclose(alpha(MockSetDF(wide_dict), coders_axis="columns", level_of_measurement="masi"), expected_masi)

    # Long / tidy table & table_to_value_counts
    tidy = {
        "coder": ["c1", "c1", "c1", "c2", "c2", "c2"],
        "unit": ["u1", "u2", "u3", "u1", "u2", "u3"],
        "tags": [{"a", "b"}, {"c"}, {"a", "c"}, {"a"}, {"c"}, {"b", "c"}],
    }
    assert np.isclose(
        alpha(tidy, coder_col="coder", unit_col="unit", value_col="tags", level_of_measurement="masi"),
        expected_masi,
    )
    vc, dom = table_to_value_counts(
        tidy, coder_col="coder", unit_col="unit", value_col="tags", level_of_measurement="masi"
    )
    assert np.isclose(alpha(value_counts=vc, value_domain=dom, level_of_measurement="masi"), expected_masi)
    assert np.isclose(alpha(value_counts=vc, value_domain=dom, level_of_measurement="jaccard"), expected_jac)

    # Explicit value_domain with mutable sets & subsample all_reliability_data
    explicit_dom = [{"a"}, {"a", "b"}, {"a", "c"}, {"b", "c"}, {"c"}, {"d"}]
    assert np.isclose(alpha(matrix, value_domain=explicit_dom, level_of_measurement="masi"), expected_masi)

    ref_matrix = [
        [{"a", "b"}, {"c"}, {"a", "c"}, {"d"}],
        [{"a"}, {"c"}, {"b", "c"}, {"d"}],
    ]
    res_sub = alpha(matrix, all_reliability_data=ref_matrix, level_of_measurement="masi")
    assert isinstance(res_sub, float) and np.isfinite(res_sub)


def test_multilabel_ordinal_with_explicit_domain() -> None:
    data = [
        [frozenset(), {"a"}, {"a", "b"}],
        [frozenset(), {"a", "b"}, {"a", "b"}],
    ]
    ordered_dom = [frozenset(), {"a"}, {"a", "b"}]
    res = alpha(data, value_domain=ordered_dom, level_of_measurement="ordinal")
    expected = alpha([[0, 1, 2], [0, 2, 2]], level_of_measurement="ordinal")
    assert np.isclose(res, expected)


def test_multilabel_bootstrap_ci_percentile_and_bca() -> None:
    data = [
        [{"a", "b"}, {"c"}, {"a", "c"}, {"a"}, {"b", "c"}, {"a", "b"}],
        [{"a"}, {"c"}, {"b", "c"}, {"a"}, {"b", "c"}, {"a", "b"}],
        [{"a", "b"}, {"c"}, {"a", "c"}, {"a", "c"}, {"b"}, {"a", "b"}],
    ]
    expected_masi = alpha(data, level_of_measurement="masi")
    expected_jac = alpha(data, level_of_measurement="jaccard")

    res_pct = bootstrap_ci(data, level_of_measurement="masi", method="percentile", n_resamples=200, random_state=42)
    assert np.isclose(res_pct.alpha, expected_masi)
    assert res_pct.ci_low <= res_pct.alpha <= res_pct.ci_high

    res_bca = bootstrap_ci(data, level_of_measurement="jaccard", method="bca", n_resamples=200, random_state=42)
    assert np.isclose(res_bca.alpha, expected_jac)
    assert np.isfinite(res_bca.ci_low) and np.isfinite(res_bca.ci_high)

    # Singleton sets with BCa should match nominal BCa identically
    nominal_data = [["a", "b", "c", "a", "b"], ["a", "b", "a", "c", "b"], ["a", "c", "c", "a", "b"]]
    set_data = [[{v} for v in row] for row in nominal_data]
    ci_nom = bootstrap_ci(nominal_data, level_of_measurement="nominal", method="bca", n_resamples=100, random_state=7)
    ci_masi = bootstrap_ci(set_data, level_of_measurement="masi", method="bca", n_resamples=100, random_state=7)
    assert np.isclose(ci_masi.alpha, ci_nom.alpha)
    assert np.isclose(ci_masi.ci_low, ci_nom.ci_low)
    assert np.isclose(ci_masi.ci_high, ci_nom.ci_high)


# ---------------------------------------------------------------------------
# Error Validation
# ---------------------------------------------------------------------------


def test_multilabel_validation_errors() -> None:
    # Non-set ratings with jaccard/masi
    for metric in ("jaccard", "masi"):
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            alpha([[1, 2], [1, 2]], level_of_measurement=metric)
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            alpha([["a", "b"], ["a", "b"]], level_of_measurement=metric)
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            alpha([[{"a"}, "a"], [{"a"}, "a"]], level_of_measurement=metric)
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            alpha({"c1": {"u1": "a", "u2": "b"}, "c2": {"u1": "a", "u2": "b"}}, level_of_measurement=metric)
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            alpha(value_counts=[[2, 0], [0, 2]], level_of_measurement=metric)
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            alpha([[{"a"}, {"b"}], [{"a"}, {"b"}]], value_domain=[{"a"}, {"b"}, "c"], level_of_measurement=metric)
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            table_to_value_counts(
                {"c": ["c1", "c2"], "u": ["u1", "u1"], "v": [{"a"}, {"a"}]},
                "c",
                "u",
                "v",
                value_domain=[{"a"}, "b"],
                level_of_measurement=metric,
            )
        with pytest.raises(ValueError, match=f"Level of measurement '{metric}' requires set-valued ratings"):
            bootstrap_ci([[1, 2], [1, 2]], level_of_measurement=metric, n_resamples=10, random_state=42)

    # Direct metric call with non-set elements
    with pytest.raises(ValueError, match="requires set-valued ratings"):
        krippendorff.krippendorff._jaccard_metric(
            np.array([[1], [2]]),
            np.array([[1, 2]]),
            np.array([[0], [1]]),
            np.array([[0, 1]]),
            np.ones(2, dtype=np.int_),
        )

    # Set ratings with numeric levels of measurement
    set_data = [[{"a"}, {"b"}], [{"a"}, {"b"}]]
    for numeric_metric in ("interval", "ratio", "circular", "bipolar", "polar"):
        with pytest.raises(
            ValueError, match=f"Level of measurement '{numeric_metric}' does not support set-valued ratings"
        ):
            alpha(set_data, level_of_measurement=numeric_metric)
        with pytest.raises(
            ValueError, match=f"Level of measurement '{numeric_metric}' does not support set-valued ratings"
        ):
            alpha(set_data, value_domain=[{"a"}, {"b"}], level_of_measurement=numeric_metric)
        with pytest.raises(
            ValueError, match=f"Level of measurement '{numeric_metric}' does not support set-valued ratings"
        ):
            bootstrap_ci(set_data, value_domain=[{"a"}, {"b"}], level_of_measurement=numeric_metric, n_resamples=10)

    # Set ratings with ordinal without explicit value_domain (matrix, dict, and tidy table)
    expected_set_domain_msg = (
        "When using sets, an ordered value_domain is required"
        " for level_of_measurement other than 'nominal', 'jaccard', or 'masi'."
    )
    with pytest.raises(ValueError, match=re.escape(expected_set_domain_msg)):
        alpha(set_data, level_of_measurement="ordinal")
    with pytest.raises(ValueError, match=re.escape(expected_set_domain_msg)):
        alpha({"c1": {"u1": {"a"}, "u2": {"b"}}, "c2": {"u1": {"a"}, "u2": {"b"}}}, level_of_measurement="ordinal")
    with pytest.raises(ValueError, match=re.escape(expected_set_domain_msg)):
        table_to_value_counts(
            {"c": ["c1", "c2", "c1", "c2"], "u": ["u1", "u1", "u2", "u2"], "v": [{"a"}, {"a"}, {"b"}, {"b"}]},
            "c",
            "u",
            "v",
            level_of_measurement="ordinal",
        )

    # Missing values inside a set are rejected
    with pytest.raises(ValueError, match=re.escape("Set-valued ratings cannot contain missing values.")):
        alpha([[{"a", None}, {"b"}], [{"a"}, {"b"}]], level_of_measurement="masi")
    with pytest.raises(ValueError, match=re.escape("Set-valued ratings cannot contain missing values.")):
        alpha([[{"a", np.nan}, {"b"}], [{"a"}, {"b"}]], level_of_measurement="jaccard")
