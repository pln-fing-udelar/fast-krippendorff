"""Tests for cluster-robust bootstrapping (`clusters=` and `cluster_col=`) in bootstrap_ci()."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest

import krippendorff
from krippendorff import LevelOfMeasurement, alpha, bootstrap_ci, circular_metric, distance_matrix


def _brute_force_cluster_bootstrap(
    data: np.ndarray,
    clusters: list[Any],
    level: LevelOfMeasurement,
    *,
    n_resamples: int,
    seed: int,
    all_data: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicitly resample whole clusters and call alpha() on each replicate & leave-one-cluster-out."""
    unique_clusters: list[Any] = list(dict.fromkeys(clusters))
    n_g = len(unique_clusters)
    cluster_cols = [np.array([i for i, c in enumerate(clusters) if c == g], dtype=np.intp) for g in unique_clusters]

    rng = np.random.default_rng(seed)
    w_all = rng.multinomial(n_g, [1.0 / n_g] * n_g, size=n_resamples)
    resamples = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        cols = [col for g, mult in enumerate(w_all[b]) for _ in range(int(mult)) for col in cluster_cols[g]]
        sub = data[:, cols]
        try:
            resamples[b] = float(alpha(sub, all_reliability_data=all_data, level_of_measurement=level))
        except ValueError:
            resamples[b] = np.nan

    jack = np.empty(n_g, dtype=np.float64)
    for g in range(n_g):
        cols = [col for idx, col_arr in enumerate(cluster_cols) if idx != g for col in col_arr]
        sub = data[:, cols]
        try:
            jack[g] = float(alpha(sub, all_reliability_data=all_data, level_of_measurement=level))
        except ValueError:
            jack[g] = np.nan
    return resamples, jack


def _make_custom_md_metric() -> Any:
    """Custom marginal-dependent metric (routes through dense marginal-dependent path)."""

    def _metric(
        v1: np.ndarray,
        v2: np.ndarray,
        i1: np.ndarray,
        i2: np.ndarray,
        n_v: np.ndarray,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        return krippendorff.krippendorff._ordinal_metric(v1, v2, i1, i2, n_v, dtype=dtype)

    return _metric


@pytest.mark.parametrize(
    "level",
    [
        "nominal",
        "ordinal",
        "interval",
        "circular",
        circular_metric(360.0),
        "ratio",
        distance_matrix([[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, 1.0], [3.0, 2.0, 1.0, 0.0]]),
        _make_custom_md_metric(),
    ],
)
@pytest.mark.parametrize("method", ["percentile", "basic", "normal", "bca"])
def test_cluster_bootstrap_matches_brute_force_oracle_all_metrics(
    level: LevelOfMeasurement,
    method: Literal["percentile", "basic", "normal", "bca"],
) -> None:
    """Verify exact replicate and CI agreement against brute-force cluster resampling across every code path."""
    rng = np.random.default_rng(101)
    # 16 units grouped into 5 unequal clusters (sizes 4, 3, 4, 2, 3), values in {1, 2, 3, 4} (ratio-safe)
    data = rng.integers(1, 5, size=(3, 16)).astype(np.float64)
    data[0, 0] = np.nan
    data[1:, 1] = np.nan  # unpairable unit inside cluster "c0"
    clusters = ["c0", "c0", "c0", "c0", "c1", "c1", "c1", "c2", "c2", "c2", "c2", "c3", "c3", "c4", "c4", "c4"]

    res = bootstrap_ci(
        data,
        level_of_measurement=level,
        method=method,
        n_resamples=120,
        random_state=42,
        clusters=clusters,
        return_distribution=True,
    )
    ref_resamples, _ = _brute_force_cluster_bootstrap(data, clusters, level, n_resamples=120, seed=42)

    assert res.resamples is not None
    np.testing.assert_allclose(res.resamples, ref_resamples, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert res.ci_low <= res.ci_high


def test_cluster_bootstrap_singleton_clusters_equals_unit_bootstrap() -> None:
    """When every unit is its own cluster, cluster bootstrap matches unit bootstrap identically."""
    rng = np.random.default_rng(7)
    data = rng.integers(1, 5, size=(3, 12)).astype(np.float64)
    data[0, 2] = np.nan
    singleton = list(range(12))

    cases: list[LevelOfMeasurement] = ["nominal", "ordinal", "interval", circular_metric(10.0), "ratio"]
    for level in cases:
        res_u = bootstrap_ci(
            data, level_of_measurement=level, method="bca", n_resamples=100, random_state=19, return_distribution=True
        )
        res_c = bootstrap_ci(
            data,
            level_of_measurement=level,
            method="bca",
            n_resamples=100,
            random_state=19,
            clusters=singleton,
            return_distribution=True,
        )
        assert np.isclose(res_c.ci_low, res_u.ci_low, rtol=1e-12, atol=1e-12)
        assert np.isclose(res_c.ci_high, res_u.ci_high, rtol=1e-12, atol=1e-12)
        assert res_c.resamples is not None and res_u.resamples is not None
        np.testing.assert_allclose(res_c.resamples, res_u.resamples, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_cluster_bootstrap_continuous_float_subsamples_and_float_ordinal() -> None:
    """Exercise continuous float64 interval/circular, fixed-ref subsamples, and float64 ordinal with clusters."""
    rng = np.random.default_rng(55)
    full = rng.uniform(0.0, 360.0, size=(3, 24))
    sub = full[:, :15]
    clusters = [i // 3 for i in range(15)]  # 5 clusters of 3 units

    # Continuous float64 interval & circular + constant-cluster jackknife fallback
    for level in ("interval", circular_metric(360.0)):
        lvl: LevelOfMeasurement = level
        res = bootstrap_ci(
            sub,
            level_of_measurement=lvl,
            method="bca",
            n_resamples=80,
            random_state=9,
            clusters=clusters,
            return_distribution=True,
        )
        ref_res, _ = _brute_force_cluster_bootstrap(sub, clusters, lvl, n_resamples=80, seed=9)
        assert res.resamples is not None
        np.testing.assert_allclose(res.resamples, ref_res, rtol=1e-12, atol=1e-12, equal_nan=True)

        # Subsample with fixed reference
        res_sub = bootstrap_ci(
            sub,
            all_reliability_data=full,
            level_of_measurement=lvl,
            method="bca",
            n_resamples=80,
            random_state=9,
            clusters=clusters,
            return_distribution=True,
        )
        ref_sub, _ = _brute_force_cluster_bootstrap(sub, clusters, lvl, n_resamples=80, seed=9, all_data=full)
        assert res_sub.resamples is not None
        np.testing.assert_allclose(res_sub.resamples, ref_sub, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Fixed-reference ordinal subsample with clusters
    res_ord_sub = bootstrap_ci(
        sub,
        all_reliability_data=full,
        level_of_measurement="ordinal",
        method="bca",
        n_resamples=80,
        random_state=9,
        clusters=clusters,
        return_distribution=True,
    )
    ref_ord_sub, _ = _brute_force_cluster_bootstrap(sub, clusters, "ordinal", n_resamples=80, seed=9, all_data=full)
    assert res_ord_sub.resamples is not None
    np.testing.assert_allclose(res_ord_sub.resamples, ref_ord_sub, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Float64 ordinal (use_exact == False via large counts) with clusters & BCa
    vc_big = np.array(
        [
            [10_000_000, 5_000_000, 0],
            [10_000_000, 5_000_000, 0],
            [0, 10_000_000, 5_000_000],
            [0, 10_000_000, 5_000_000],
            [5_000_000, 5_000_000, 5_000_000],
            [0, 0, 15_000_000],
        ],
        dtype=np.int64,
    )
    res_of = bootstrap_ci(
        value_counts=vc_big,
        level_of_measurement="ordinal",
        method="bca",
        n_resamples=40,
        random_state=3,
        clusters=[0, 0, 1, 1, 2, 2],
    )
    assert np.isfinite(res_of.ci_low) and np.isfinite(res_of.ci_high)

    # Constant-cluster jackknife refinement for float64 1D interval & 2D circular
    data_const_1d = np.array([[0.1, 0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1, 0.3]], dtype=np.float64)
    with pytest.warns(UserWarning, match="BCa jackknife acceleration could not be computed"):
        bootstrap_ci(
            data_const_1d,
            level_of_measurement="interval",
            method="bca",
            n_resamples=100,
            random_state=42,
            clusters=[0, 0, 1, 1, 2],
        )

    data_const_circ = np.array([[0.0, 360.0, 0.0, 360.0, 0.0], [360.0, 0.0, 360.0, 0.0, 90.0]], dtype=np.float64)
    with pytest.warns(UserWarning, match="BCa jackknife acceleration could not be computed"):
        bootstrap_ci(
            data_const_circ,
            level_of_measurement=circular_metric(360.0),
            method="bca",
            n_resamples=100,
            random_state=42,
            clusters=[0, 0, 1, 1, 2],
        )


def test_cluster_bootstrap_widens_ci_under_intracluster_correlation() -> None:
    """When ratings are identical within clusters (correlated blocks), cluster SE exceeds i.i.d. unit SE."""
    # 6 clusters x 10 identical units each (60 units total):
    # 3 clusters have perfect agreement, 3 clusters have disagreement
    blocks = [
        np.tile([[1.0], [1.0]], (1, 10)),
        np.tile([[2.0], [2.0]], (1, 10)),
        np.tile([[3.0], [3.0]], (1, 10)),
        np.tile([[1.0], [3.0]], (1, 10)),
        np.tile([[2.0], [1.0]], (1, 10)),
        np.tile([[3.0], [2.0]], (1, 10)),
    ]
    data = np.hstack(blocks)
    clusters = [g for g in range(6) for _ in range(10)]

    res_iid = bootstrap_ci(data, level_of_measurement="nominal", n_resamples=500, random_state=42)
    res_cls = bootstrap_ci(data, level_of_measurement="nominal", n_resamples=500, random_state=42, clusters=clusters)

    assert np.isclose(res_cls.alpha, res_iid.alpha)
    assert res_cls.standard_error > 2.0 * res_iid.standard_error
    assert (res_cls.ci_high - res_cls.ci_low) > 2.0 * (res_iid.ci_high - res_iid.ci_low)


def test_cluster_bootstrap_dict_tidy_column_and_iterator_inputs() -> None:
    """Support mapping clusters on dicts/arrays and cluster_col on column dicts & single-pass record iterators."""
    data = np.array([[1, 1, 2, 2, 3, 3, 1, 2], [1, 2, 2, 2, 3, 1, 1, 2]], dtype=np.float64)
    clusters_seq = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"]
    unit_names = [f"u{i}" for i in range(data.shape[1])]
    cluster_map = dict(zip(unit_names, clusters_seq, strict=True))

    ref = bootstrap_ci(
        data, level_of_measurement="nominal", method="bca", n_resamples=100, random_state=42, clusters=clusters_seq
    )

    # Integer-indexed mapping on 2D array
    int_map = dict(enumerate(clusters_seq))
    res_int_map = bootstrap_ci(
        data, level_of_measurement="nominal", method="bca", n_resamples=100, random_state=42, clusters=int_map
    )
    assert np.isclose(res_int_map.ci_low, ref.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_int_map.ci_high, ref.ci_high, rtol=1e-12, atol=1e-12)

    # Dict-of-dicts with unit->cluster mapping
    dict_data = {
        f"c{r}": {unit_names[u]: float(data[r, u]) for u in range(data.shape[1])} for r in range(data.shape[0])
    }
    res_dict = bootstrap_ci(
        dict_data, level_of_measurement="nominal", method="bca", n_resamples=100, random_state=42, clusters=cluster_map
    )
    assert np.isclose(res_dict.ci_low, ref.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_dict.ci_high, ref.ci_high, rtol=1e-12, atol=1e-12)

    # Tidy dict of columns with cluster_col (plus a missing-unit row that is skipped cleanly)
    records = [
        {"coder": f"c{r}", "unit": unit_names[u], "val": float(data[r, u]), "group": clusters_seq[u]}
        for u in range(data.shape[1])
        for r in range(data.shape[0])
    ]
    records_with_missing_u = [*records, {"coder": "c0", "unit": None, "val": 1.0, "group": None}]
    col_table = {k: [row[k] for row in records_with_missing_u] for k in ("coder", "unit", "val", "group")}
    res_col = bootstrap_ci(
        col_table,
        coder_col="coder",
        unit_col="unit",
        value_col="val",
        cluster_col="group",
        level_of_measurement="nominal",
        method="bca",
        n_resamples=100,
        random_state=42,
    )
    assert np.isclose(res_col.ci_low, ref.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_col.ci_high, ref.ci_high, rtol=1e-12, atol=1e-12)

    # Single-pass generator of row dicts with cluster_col
    res_gen = bootstrap_ci(
        (row for row in records),
        coder_col="coder",
        unit_col="unit",
        value_col="val",
        cluster_col="group",
        level_of_measurement="nominal",
        method="bca",
        n_resamples=100,
        random_state=42,
    )
    assert np.isclose(res_gen.ci_low, ref.ci_low, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_gen.ci_high, ref.ci_high, rtol=1e-12, atol=1e-12)

    # Two clusters only -> BCa falls back to percentile with warning
    with pytest.warns(UserWarning, match="BCa bootstrap interval requires at least 3"):
        res_two = bootstrap_ci(
            data,
            level_of_measurement="nominal",
            method="bca",
            n_resamples=50,
            random_state=42,
            clusters=[0, 0, 0, 0, 1, 1, 1, 1],
        )
    assert res_two.ci_low <= res_two.ci_high


def test_cluster_bootstrap_validation_errors() -> None:
    data = [[1, 2, 3, 4], [1, 2, 2, 4]]

    with pytest.raises(ValueError, match="Cannot provide both clusters and cluster_col"):
        bootstrap_ci(
            {"c": ["a", "b"], "u": ["u1", "u1"], "v": [1, 2], "g": [0, 0]},
            coder_col="c",
            unit_col="u",
            value_col="v",
            clusters={"u1": 0},
            cluster_col="g",
        )
    with pytest.raises(ValueError, match="cluster_col can only be used together with"):
        bootstrap_ci(data, cluster_col="g")
    with pytest.raises(ValueError, match="tabular dataset must be provided"):
        bootstrap_ci(value_counts=[[2, 0], [0, 2]], coder_col="c", unit_col="u", value_col="v", cluster_col="g")

    # Wrong length / 2D / missing / < 2 clusters / missing mapping key
    with pytest.raises(ValueError, match="1D sequence of length 4"):
        bootstrap_ci(data, clusters=[0, 1])
    with pytest.raises(ValueError, match="1D sequence of length 4"):
        bootstrap_ci(data, clusters=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="cannot contain missing values"):
        bootstrap_ci(data, clusters=[0, None, 1, 1])
    with pytest.raises(ValueError, match="at least 2 distinct clusters"):
        bootstrap_ci(data, clusters=[0, 0, 0, 0])
    with pytest.raises(ValueError, match="missing from clusters mapping"):
        bootstrap_ci(data, clusters={0: "a", 1: "b"})

    # Tidy table cluster_col errors: length mismatch, missing cluster, conflicting cluster per unit
    with pytest.raises(ValueError, match="must all have the same length"):
        bootstrap_ci(
            {"c": ["a", "b"], "u": ["u1", "u1"], "v": [1, 2], "g": [0]},
            coder_col="c",
            unit_col="u",
            value_col="v",
            cluster_col="g",
        )
    with pytest.raises(ValueError, match="cannot contain missing values"):
        bootstrap_ci(
            {"c": ["a", "b"], "u": ["u1", "u1"], "v": [1, 2], "g": [None, 0]},
            coder_col="c",
            unit_col="u",
            value_col="v",
            cluster_col="g",
        )
    with pytest.raises(ValueError, match="assigned to multiple clusters"):
        bootstrap_ci(
            {"c": ["a", "b"], "u": ["u1", "u1"], "v": [1, 2], "g": ["g1", "g2"]},
            coder_col="c",
            unit_col="u",
            value_col="v",
            cluster_col="g",
        )
