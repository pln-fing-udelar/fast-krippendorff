"""Optional smoke tests against real Pandas, Polars, PyTorch, JAX, and array-api-strict libraries.

Each test skips automatically when the corresponding optional library is not installed,
keeping core installs and the main Python 3.11-3.15t matrix dependency-free.
"""

from __future__ import annotations

import numpy as np
import pytest

from krippendorff import alpha, bootstrap_ci, table_to_value_counts

# ---------------------------------------------------------------------------
# Pandas
# ---------------------------------------------------------------------------


def test_real_pandas_wide_and_nullable_dtypes() -> None:
    pd = pytest.importorskip("pandas")

    # Wide float DataFrame with NaN (coders as columns)
    df_wide = pd.DataFrame(
        {
            "coder_1": [3.0, 1.0, 2.0, np.nan],
            "coder_2": [3.0, 2.0, 2.0, 4.0],
            "coder_3": [4.0, 1.0, np.nan, 4.0],
        }
    )
    expected = alpha(df_wide.to_numpy().T, level_of_measurement="interval")
    assert np.isclose(alpha(df_wide, coders_axis="columns", level_of_measurement="interval"), expected)
    assert np.isclose(alpha(df_wide.T, coders_axis="rows", level_of_measurement="interval"), expected)

    ci = bootstrap_ci(df_wide, coders_axis="columns", level_of_measurement="interval", n_resamples=100, random_state=42)
    assert np.isclose(ci.alpha, expected)

    # Mixed native int64 + float64 (small ints -> fast path; large ints >= 2**53 -> exact fallback)
    df_small_mixed = pd.DataFrame({"c1": [1, 2, 3], "c2": [1.0, np.nan, 4.0]})
    assert np.isclose(
        alpha(df_small_mixed, coders_axis="columns", level_of_measurement="interval"),
        alpha([[1, 2, 3], [1.0, np.nan, 4.0]], level_of_measurement="interval"),
    )

    b = 2**53
    df_large_mixed = pd.DataFrame({"u0": [0.0, 0.0], "u1": [b, b + 1], "u2": [b + 1, b]})
    assert np.isclose(alpha(df_large_mixed, level_of_measurement="nominal"), 1.0 / 6.0)

    # Mixed int64 + uint64 preserves 2**63 + 1 vs 2**63 + 2
    df_int_uint = pd.DataFrame(
        {
            "u0": pd.Series([-1, -1], dtype="int64"),
            "u1": pd.Series([2**63 + 1, 2**63 + 2], dtype="uint64"),
            "u2": pd.Series([2**63 + 2, 2**63 + 1], dtype="uint64"),
        }
    )
    assert np.isclose(alpha(df_int_uint, level_of_measurement="nominal"), 1.0 / 6.0)

    # Nullable Pandas extension dtypes: Int64, Int32, Float64, boolean, string (with literal "nan" + pd.NA)
    df_nullable_int = pd.DataFrame(
        {
            "c1": pd.Series([0, b, b + 1, pd.NA], dtype="Int64"),
            "c2": pd.Series([0, b + 1, b, 0], dtype="Int64"),
        }
    )
    assert np.isclose(alpha(df_nullable_int, coders_axis="columns", level_of_measurement="nominal"), 1.0 / 6.0)

    df_nullable_i32 = pd.DataFrame(
        {
            "c1": pd.Series([1, 2, pd.NA], dtype="Int32"),
            "c2": pd.Series([1, 2, 3], dtype="Int32"),
        }
    )
    assert np.isclose(alpha(df_nullable_i32, coders_axis="columns", level_of_measurement="interval"), 1.0)

    df_nullable_f64 = pd.DataFrame(
        {
            "c1": pd.Series([1.0, 2.0, pd.NA], dtype="Float64"),
            "c2": pd.Series([1.0, 2.0, 3.0], dtype="Float64"),
        }
    )
    assert np.isclose(alpha(df_nullable_f64, coders_axis="columns", level_of_measurement="interval"), 1.0)

    df_nullable_bool = pd.DataFrame(
        {
            "c1": pd.Series([True, False, pd.NA], dtype="boolean"),
            "c2": pd.Series([True, False, True], dtype="boolean"),
        }
    )
    assert np.isclose(alpha(df_nullable_bool, coders_axis="columns", level_of_measurement="nominal"), 1.0)

    df_nullable_str = pd.DataFrame(
        {
            "c1": pd.Series(["nan", "yes", pd.NA], dtype="string"),
            "c2": pd.Series(["nan", "no", "no"], dtype="string"),
        }
    )
    assert np.isclose(alpha(df_nullable_str, coders_axis="columns", level_of_measurement="nominal"), 0.4)

    # Duplicate column names (exercises .iloc extraction)
    df_dup_cols = pd.DataFrame([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]], columns=["u", "u", "u"])
    assert np.isclose(
        alpha(df_dup_cols, level_of_measurement="interval"),
        alpha([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]], level_of_measurement="interval"),
    )

    # Pandas Series as value_domain
    assert np.isclose(
        alpha(
            df_wide,
            coders_axis="columns",
            value_domain=pd.Series([1.0, 2.0, 3.0, 4.0]),
            level_of_measurement="interval",
        ),
        expected,
    )


def test_real_pandas_tidy_table_and_multilabel() -> None:
    pd = pytest.importorskip("pandas")

    df_tidy = pd.DataFrame(
        {
            "unit_id": [1, 1, 2, 2, 2, 3, 3, 3],
            "coder_id": ["A", "B", "A", "B", "C", "A", "B", "C"],
            "score": [4, 4, 2, 3, 2, 5, pd.NA, 5],
        }
    )
    expected = alpha([[4, 2, 5], [4, 3, np.nan], [np.nan, 2, 5]], level_of_measurement="interval")
    res = alpha(df_tidy, coder_col="coder_id", unit_col="unit_id", value_col="score", level_of_measurement="interval")
    assert np.isclose(res, expected)

    vc, dom = table_to_value_counts(df_tidy, coder_col="coder_id", unit_col="unit_id", value_col="score")
    assert np.isclose(alpha(value_counts=vc, value_domain=dom, level_of_measurement="interval"), expected)

    ci = bootstrap_ci(
        df_tidy,
        coder_col="coder_id",
        unit_col="unit_id",
        value_col="score",
        level_of_measurement="interval",
        n_resamples=100,
        random_state=42,
    )
    assert np.isclose(ci.alpha, expected)

    # Multi-label DataFrame with sets, empty set(), and pd.NA
    df_sets = pd.DataFrame(
        {
            "c1": [{"a", "b"}, {"c"}, set(), pd.NA],
            "c2": [{"a"}, {"c"}, set(), {"b"}],
        }
    )
    expected_masi = alpha([[{"a", "b"}, {"c"}, set(), None], [{"a"}, {"c"}, set(), {"b"}]], level_of_measurement="masi")
    assert np.isclose(alpha(df_sets, coders_axis="columns", level_of_measurement="masi"), expected_masi)


# ---------------------------------------------------------------------------
# Polars
# ---------------------------------------------------------------------------


def test_real_polars_wide_tidy_and_large_ints() -> None:
    pl = pytest.importorskip("polars")

    # Wide Float64 / Int32 DataFrames with nulls
    df_float = pl.DataFrame({"c1": [3.0, 1.0, 2.0, None], "c2": [3.0, 2.0, 2.0, 4.0], "c3": [4.0, 1.0, None, 4.0]})
    expected = alpha([[3, 1, 2, np.nan], [3, 2, 2, 4], [4, 1, np.nan, 4]], level_of_measurement="interval")
    assert np.isclose(alpha(df_float, coders_axis="columns", level_of_measurement="interval"), expected)

    df_i32 = pl.DataFrame({"c1": [1, 2, None], "c2": [1, 2, 3]}, schema={"c1": pl.Int32, "c2": pl.Int32})
    assert np.isclose(alpha(df_i32, coders_axis="columns", level_of_measurement="interval"), 1.0)

    # Large Int64 labels (>= 2**53) preserved without float64 collapse
    b = 2**53
    df_i64 = pl.DataFrame(
        {"c1": [0, b, b + 1, None], "c2": [0, b + 1, b, 0]},
        schema={"c1": pl.Int64, "c2": pl.Int64},
    )
    assert np.isclose(alpha(df_i64, coders_axis="columns", level_of_measurement="nominal"), 1.0 / 6.0)

    # String Polars DataFrame with literal "nan" and null
    df_str = pl.DataFrame({"c1": ["nan", "yes", None], "c2": ["nan", "no", "no"]})
    assert np.isclose(alpha(df_str, coders_axis="columns", level_of_measurement="nominal"), 0.4)

    # Tidy Polars DataFrame
    df_tidy = pl.DataFrame(
        {
            "unit_id": [1, 1, 2, 2, 2, 3, 3, 3],
            "coder_id": ["A", "B", "A", "B", "C", "A", "B", "C"],
            "score": [4, 4, 2, 3, 2, 5, None, 5],
        }
    )
    expected_tidy = alpha([[4, 2, 5], [4, 3, np.nan], [np.nan, 2, 5]], level_of_measurement="interval")
    assert np.isclose(
        alpha(df_tidy, coder_col="coder_id", unit_col="unit_id", value_col="score", level_of_measurement="interval"),
        expected_tidy,
    )
    vc, dom = table_to_value_counts(df_tidy, coder_col="coder_id", unit_col="unit_id", value_col="score")
    assert np.isclose(alpha(value_counts=vc, value_domain=dom, level_of_measurement="interval"), expected_tidy)

    # Polars DataFrame as value_counts
    df_vc = pl.DataFrame({"v0": [2, 0], "v1": [0, 2]})
    assert np.isclose(alpha(value_counts=df_vc, level_of_measurement="nominal"), 1.0)


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


def test_real_pytorch_tensors_autograd_and_large_ints() -> None:
    torch = pytest.importorskip("torch")

    raw = [[1.0, 2.0, float("nan"), 4.0], [1.0, 2.0, 3.0, 4.0], [float("nan"), 2.0, 3.0, 5.0]]
    expected = alpha(raw, level_of_measurement="interval")

    # Float64 tensor with NaNs
    t_f64 = torch.tensor(raw, dtype=torch.float64)
    assert np.isclose(alpha(t_f64, level_of_measurement="interval"), expected)

    # Float32 tensor with requires_grad=True (non-leaf autograd tensor too)
    base = torch.tensor(raw, dtype=torch.float32, requires_grad=True)
    non_leaf = base * 1.0
    assert np.isclose(alpha(non_leaf, level_of_measurement="interval"), expected, atol=1e-6)
    assert np.isclose(alpha(non_leaf.T, coders_axis="columns", level_of_measurement="interval"), expected, atol=1e-6)

    ci = bootstrap_ci(non_leaf, level_of_measurement="interval", n_resamples=100, random_state=42)
    assert np.isclose(ci.alpha, expected, atol=1e-6)

    # Int64 tensor with large values >= 2**53
    b = 2**53
    t_i64 = torch.tensor([[0, b, b + 1], [0, b + 1, b]], dtype=torch.int64)
    assert np.isclose(alpha(t_i64, level_of_measurement="nominal"), 1.0 / 6.0)

    # Tensor as value_counts, value_domain, and all_reliability_data
    t_vc = torch.tensor([[2, 0], [0, 2]], dtype=torch.int64)
    assert np.isclose(alpha(value_counts=t_vc, level_of_measurement="nominal"), 1.0)
    t_dom = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64, requires_grad=True)
    assert np.isclose(alpha(t_f64, value_domain=t_dom, level_of_measurement="interval"), expected)
    assert np.isclose(
        alpha(t_f64[:, :3], all_reliability_data=t_f64, level_of_measurement="interval"),
        alpha(np.asarray(raw)[:, :3], all_reliability_data=raw, level_of_measurement="interval"),
    )


# ---------------------------------------------------------------------------
# JAX
# ---------------------------------------------------------------------------


def test_real_jax_arrays() -> None:
    jnp = pytest.importorskip("jax.numpy")

    raw = [[1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0], [np.nan, 2.0, 3.0, 5.0]]
    expected = alpha(raw, level_of_measurement="interval")

    arr = jnp.array(raw, dtype=jnp.float32)
    assert np.isclose(alpha(arr, level_of_measurement="interval"), expected, atol=1e-6)
    assert np.isclose(alpha(arr.T, coders_axis="columns", level_of_measurement="interval"), expected, atol=1e-6)

    ci = bootstrap_ci(arr, level_of_measurement="interval", n_resamples=100, random_state=42)
    assert np.isclose(ci.alpha, expected, atol=1e-6)

    vc_jax = jnp.array([[2, 0], [0, 2]], dtype=jnp.int32)
    assert np.isclose(alpha(value_counts=vc_jax, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        alpha(arr[:, :3], all_reliability_data=arr, level_of_measurement="interval"),
        alpha(np.asarray(raw)[:, :3], all_reliability_data=raw, level_of_measurement="interval"),
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Array API Standard (array-api-strict via __dlpack__)
# ---------------------------------------------------------------------------


def test_real_array_api_strict() -> None:
    xp = pytest.importorskip("array_api_strict")

    raw = [[1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0], [np.nan, 2.0, 3.0, 5.0]]
    expected = alpha(raw, level_of_measurement="interval")

    arr = xp.asarray(raw, dtype=xp.float64)
    assert callable(getattr(arr, "__dlpack__", None))
    assert np.isclose(alpha(arr, level_of_measurement="interval"), expected)
    assert np.isclose(alpha(arr.mT, coders_axis="columns", level_of_measurement="interval"), expected)

    ci = bootstrap_ci(arr, level_of_measurement="interval", n_resamples=100, random_state=42)
    assert np.isclose(ci.alpha, expected)

    # Large int64 labels preserved through DLPack
    b = 2**53
    arr_i64 = xp.asarray([[0, b, b + 1], [0, b + 1, b]], dtype=xp.int64)
    assert np.isclose(alpha(arr_i64, level_of_measurement="nominal"), 1.0 / 6.0)

    # Array API arrays as value_counts, value_domain, and all_reliability_data
    vc_arr = xp.asarray([[2, 0], [0, 2]], dtype=xp.int64)
    assert np.isclose(alpha(value_counts=vc_arr, level_of_measurement="nominal"), 1.0)
    dom_arr = xp.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=xp.float64)
    assert np.isclose(alpha(arr, value_domain=dom_arr, level_of_measurement="interval"), expected)
    assert np.isclose(
        alpha(arr[:, :3], all_reliability_data=arr, level_of_measurement="interval"),
        alpha(np.asarray(raw)[:, :3], all_reliability_data=raw, level_of_measurement="interval"),
    )
