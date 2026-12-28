from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import alpha, bootstrap_ci


class MockTorchTensor:
    """Mock PyTorch tensor supporting .detach(), .cpu(), and .numpy()."""

    def __init__(self, data: Any, requires_grad: bool = False, device: str = "cpu") -> None:
        self._data = np.asarray(data)
        self.requires_grad = requires_grad
        self.device = device
        self.detached = False
        self.cpu_called = False

    def detach(self) -> MockTorchTensor:
        res = MockTorchTensor(self._data.copy(), requires_grad=False, device=self.device)
        res.detached = True
        res.cpu_called = self.cpu_called
        return res

    def cpu(self) -> MockTorchTensor:
        res = MockTorchTensor(self._data.copy(), requires_grad=self.requires_grad, device="cpu")
        res.detached = self.detached
        res.cpu_called = True
        return res

    def numpy(self) -> np.ndarray:
        if self.requires_grad:
            raise RuntimeError("Can't call numpy() on Variable that requires grad. Use var.detach().numpy() instead.")
        if self.device != "cpu":
            raise RuntimeError("Can't call numpy() on CUDA tensor. Use var.cpu().numpy() instead.")
        return self._data


class MockJAXArray:
    """Mock JAX / Array API object supporting __array__."""

    def __init__(self, data: Any) -> None:
        self._data = np.asarray(data)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._data, dtype=dtype)


class MockArrayInterface:
    """Mock object implementing __array_interface__."""

    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data)

    @property
    def __array_interface__(self) -> dict[str, Any]:
        return self._arr.__array_interface__


class MockDLPackArray:
    """Mock Array API object disabling __array__ (= None) and exposing __dlpack__ / __dlpack_device__."""

    __array__ = None

    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data)
        self._arr.setflags(write=False)

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self._arr.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._arr.__dlpack_device__()


class MockCuPyArray:
    """Mock CuPy GPU array that disallows __array__ and exposes __cuda_array_interface__ + .get()."""

    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data)

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {"shape": self._arr.shape, "typestr": self._arr.dtype.str, "data": (0, False), "version": 3}

    def __array__(self, dtype: Any = None) -> np.ndarray:
        raise TypeError("Implicit conversion to a NumPy array is not allowed. Please use `.get()`.")

    def get(self) -> np.ndarray:
        return self._arr


class MockPolarsArray:
    """Mock object implementing .to_numpy()."""

    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data)

    def to_numpy(self) -> np.ndarray:
        return self._arr


class MockSeries:
    """Mock pandas Series supporting iteration, indexing, and .to_numpy()."""

    def __init__(self, values: list[Any], name: Any = None) -> None:
        self._values = list(values)
        self.name = name

    def __iter__(self) -> Any:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._values)

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self._values)


class MockDataFrame:
    """Mock pandas/polars DataFrame supporting columns, indexing, and .to_numpy()."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = {k: list(v) for k, v in data.items()}
        self.columns = list(data.keys())

    def __getitem__(self, key: str) -> MockSeries:
        return MockSeries(self._data[key], name=key)

    def to_numpy(self) -> np.ndarray:
        if not self.columns:
            return np.empty((0, 0))
        return np.array([self._data[k] for k in self.columns]).T

    @property
    def dtypes(self) -> list[np.dtype]:
        res = []
        for k in self.columns:
            types = {type(x) for x in self._data[k]}
            if len(types) > 1:
                res.append(np.dtype("O"))
            else:
                res.append(np.array(self._data[k]).dtype)
        return res

    @property
    def values(self) -> np.ndarray:
        return self.to_numpy()

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])


class MockDataFrameWithValues:
    """Mock DataFrame with non-callable .values attribute and no to_numpy method."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self.columns = list(data.keys())
        self.values = np.array([data[k] for k in self.columns]).T


class MockDataFrameWithILoc:
    """Mock DataFrame implementing .iloc column indexing."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self.columns = list(data.keys())
        self._data = data
        self.shape = (len(next(iter(data.values()))), len(data.keys())) if data else (0, 0)

        class _ILoc:
            def __init__(self, parent: MockDataFrameWithILoc) -> None:
                self.parent = parent

            def __getitem__(self, item: Any) -> list[Any]:
                col_idx = item[1]
                col_name = self.parent.columns[col_idx]
                return self.parent._data[col_name]

        self.iloc = _ILoc(self)


class MockDataFrameFaultyExtraction:
    """Mock DataFrame whose column indexing raises an exception, falling back to to_numpy()."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self.columns = list(data.keys())
        self._data = data

    def __getitem__(self, key: str) -> Any:
        raise RuntimeError("Indexing failed")

    def to_numpy(self) -> np.ndarray:
        return np.array([self._data[k] for k in self.columns]).T


# ---------------------------------------------------------------------------
# Framework Interoperability (PyTorch, JAX, Polars)
# ---------------------------------------------------------------------------


def test_torch_tensor_cpu_and_cuda_and_grad() -> None:
    data = [
        [1.0, 2.0, np.nan, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        [np.nan, 2.0, 3.0, 5.0],
    ]
    expected_alpha = alpha(data, level_of_measurement="interval")

    t_cpu = MockTorchTensor(data)
    assert np.isclose(alpha(t_cpu, level_of_measurement="interval"), expected_alpha)

    t_grad = MockTorchTensor(data, requires_grad=True)
    assert np.isclose(alpha(t_grad, level_of_measurement="interval"), expected_alpha)

    t_cuda = MockTorchTensor(data, requires_grad=True, device="cuda:0")
    assert np.isclose(alpha(t_cuda, level_of_measurement="interval"), expected_alpha)

    res_np = bootstrap_ci(data, level_of_measurement="interval", random_state=42)
    res_cuda = bootstrap_ci(t_cuda, level_of_measurement="interval", random_state=42)
    assert np.isclose(res_cuda.alpha, res_np.alpha)
    assert np.isclose(res_cuda.standard_error, res_np.standard_error)


def test_jax_and_array_interface_interop() -> None:
    data = [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 4.0],
    ]
    expected = alpha(data, level_of_measurement="interval")

    assert np.isclose(alpha(MockJAXArray(data), level_of_measurement="interval"), expected)
    assert np.isclose(alpha(MockArrayInterface(data), level_of_measurement="interval"), expected)
    assert np.isclose(alpha(MockDLPackArray(data), level_of_measurement="interval"), expected)
    assert np.isclose(alpha(MockCuPyArray(data), level_of_measurement="interval"), expected)
    assert np.isclose(alpha(MockPolarsArray(data), level_of_measurement="interval"), expected)

    # DLPack (read-only Array API) and CuPy in bootstrap_ci, coders_axis, value_counts, and reference inputs
    ci_expected = bootstrap_ci(data, level_of_measurement="interval", n_resamples=50, random_state=42)
    ci_dlpack = bootstrap_ci(
        MockDLPackArray(np.asarray(data).T),
        coders_axis="columns",
        level_of_measurement="interval",
        n_resamples=50,
        random_state=42,
    )
    assert np.isclose(ci_dlpack.alpha, ci_expected.alpha)
    assert np.isclose(ci_dlpack.standard_error, ci_expected.standard_error)

    ci_cupy = bootstrap_ci(MockCuPyArray(data), level_of_measurement="interval", n_resamples=50, random_state=42)
    assert np.isclose(ci_cupy.alpha, ci_expected.alpha)

    assert np.isclose(alpha(value_counts=MockDLPackArray([[2, 0], [0, 2]]), level_of_measurement="nominal"), 1.0)
    assert np.isclose(alpha(value_counts=MockCuPyArray([[2, 0], [0, 2]]), level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        alpha(MockDLPackArray(data), all_reliability_data=MockDLPackArray(data), level_of_measurement="interval"),
        expected,
    )

    df_values = MockDataFrameWithValues({"u1": [1.0, 1.0], "u2": [2.0, 2.0], "u3": [3.0, 4.0]})
    assert np.isclose(alpha(df_values, level_of_measurement="interval"), expected)


# ---------------------------------------------------------------------------
# Wide DataFrames, Column Dicts, and coders_axis
# ---------------------------------------------------------------------------


def test_dataframe_wide_coders_axis() -> None:
    matrix_coders_as_rows = np.array(
        [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 4.0],
        ]
    )
    expected_alpha = alpha(matrix_coders_as_rows, level_of_measurement="interval")

    df_rows = MockDataFrame({"unit1": [1.0, 1.0], "unit2": [2.0, 2.0], "unit3": [3.0, 4.0]})
    assert np.isclose(alpha(df_rows, coders_axis="rows", level_of_measurement="interval"), expected_alpha)
    assert np.isclose(alpha(df_rows, coders_axis=0, level_of_measurement="interval"), expected_alpha)
    assert np.isclose(alpha(df_rows, coders_axis="row", level_of_measurement="interval"), expected_alpha)

    df_cols = MockDataFrame({"coder1": [1.0, 2.0, 3.0], "coder2": [1.0, 2.0, 4.0]})
    assert np.isclose(alpha(df_cols, coders_axis="columns", level_of_measurement="interval"), expected_alpha)
    assert np.isclose(alpha(df_cols, coders_axis=1, level_of_measurement="interval"), expected_alpha)
    assert np.isclose(alpha(df_cols, coders_axis="col", level_of_measurement="interval"), expected_alpha)
    assert np.isclose(alpha(df_cols, coders_axis="cols", level_of_measurement="interval"), expected_alpha)

    ci_rows = bootstrap_ci(matrix_coders_as_rows, level_of_measurement="interval", random_state=42)
    ci_cols = bootstrap_ci(df_cols, coders_axis="columns", level_of_measurement="interval", random_state=42)
    assert np.isclose(ci_cols.alpha, ci_rows.alpha)
    assert np.isclose(ci_cols.confidence_interval[0], ci_rows.confidence_interval[0])
    assert np.isclose(ci_cols.confidence_interval[1], ci_rows.confidence_interval[1])


def test_dict_of_columns_as_wide_data() -> None:
    col_dict = {
        "coder1": [1.0, 2.0, 3.0],
        "coder2": [1.0, 2.0, 4.0],
    }
    expected_alpha = alpha([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]], level_of_measurement="interval")
    df = MockDataFrame(col_dict)

    assert np.isclose(alpha(col_dict, coders_axis="columns", level_of_measurement="interval"), expected_alpha)
    assert np.isclose(alpha(df, coders_axis="columns", level_of_measurement="interval"), expected_alpha)

    res_ci_dict = bootstrap_ci(col_dict, coders_axis="columns", level_of_measurement="interval", random_state=42)
    res_ci_df = bootstrap_ci(df, coders_axis="columns", level_of_measurement="interval", random_state=42)
    assert np.isclose(res_ci_dict.alpha, expected_alpha)
    assert np.isclose(res_ci_dict.alpha, res_ci_df.alpha)
    assert np.isclose(res_ci_dict.confidence_interval[0], res_ci_df.confidence_interval[0])
    assert np.isclose(res_ci_dict.confidence_interval[1], res_ci_df.confidence_interval[1])


def test_coders_axis_subsample_all_reliability_data() -> None:
    subsample = [[1.0, 2.0], [1.0, 3.0]]
    reference = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]])

    alpha_sub_ref = alpha(subsample, all_reliability_data=reference, level_of_measurement="interval")

    ref_cols = reference.T
    alpha_sub_ref_rows = alpha(
        subsample, all_reliability_data=ref_cols.T, coders_axis="rows", level_of_measurement="interval"
    )
    assert np.isclose(alpha_sub_ref, alpha_sub_ref_rows)

    alpha_both_cols = alpha(
        np.array(subsample).T, all_reliability_data=ref_cols, coders_axis="columns", level_of_measurement="interval"
    )
    assert np.isclose(alpha_sub_ref, alpha_both_cols)


def test_bootstrap_ci_with_reference_matrix_and_coders_axis_columns() -> None:
    matrix = np.array([[1.0, 2.0, 1.0, 2.0], [2.0, 2.0, 1.0, 1.0]])
    reference = np.array([[1.0, 2.0, 3.0, 1.0, 2.0], [2.0, 2.0, 3.0, 1.0, 1.0]])

    res_rows = bootstrap_ci(
        matrix, all_reliability_data=reference, coders_axis="rows", level_of_measurement="interval", random_state=42
    )
    res_cols = bootstrap_ci(
        matrix.T,
        all_reliability_data=reference.T,
        coders_axis="columns",
        level_of_measurement="interval",
        random_state=42,
    )
    assert np.isclose(res_rows.alpha, res_cols.alpha)
    assert np.isclose(res_rows.confidence_interval[0], res_cols.confidence_interval[0])
    assert np.isclose(res_rows.confidence_interval[1], res_cols.confidence_interval[1])
    assert np.isclose(res_rows.standard_error, res_cols.standard_error)


def test_coders_axis_validation_errors_and_value_counts() -> None:
    data = [[1, 2], [1, 2]]
    with pytest.raises(ValueError, match="Invalid coders_axis 'diagonal'"):
        alpha(data, coders_axis="diagonal")  # ty:ignore[no-matching-overload]
    with pytest.raises(ValueError, match="Invalid coders_axis 'diagonal'"):
        alpha(data, all_reliability_data=data, coders_axis="diagonal")  # ty:ignore[no-matching-overload]
    with pytest.raises(ValueError, match="Invalid coders_axis"):
        alpha(value_counts=[[2, 0], [0, 2]], coders_axis="diagonal")  # ty:ignore[no-matching-overload]
    with pytest.raises(ValueError, match="Invalid coders_axis"):
        alpha([{"u1": 1, "u2": 2}, {"u1": 1, "u2": 2}], coders_axis="diagonal")  # ty:ignore[no-matching-overload]

    # Transposing coders_axis is rejected for dict data and for value_counts without reference data
    with pytest.raises(
        ValueError, match=re.escape("coders_axis='columns' is not supported for dict reliability_data.")
    ):
        alpha([{"u1": 1, "u2": 2}, {"u1": 1, "u2": 2}], coders_axis="columns")
    with pytest.raises(
        ValueError,
        match=re.escape("coders_axis='columns' is not supported for value_counts without all_reliability_data."),
    ):
        alpha(value_counts=[[2, 0], [0, 2]], coders_axis="columns")

    # Transposing coders_axis IS allowed when all_reliability_data is provided alongside value_counts
    ref = np.array([[1, 2, 3], [1, 2, 3]])
    expected_vc = alpha(value_counts=[[2, 0, 0], [0, 2, 0]], value_domain=[1, 2, 3], all_reliability_data=ref)
    actual_vc = alpha(
        value_counts=[[2, 0, 0], [0, 2, 0]], value_domain=[1, 2, 3], all_reliability_data=ref.T, coders_axis="columns"
    )
    assert np.isclose(actual_vc, expected_vc)


# ---------------------------------------------------------------------------
# DataFrame Fast Paths, Precision Preservation, and Mapping Interop
# ---------------------------------------------------------------------------


def test_wide_mapping_preserves_large_integers_booleans_and_mixed_nominal() -> None:
    data = {"c1": [-1, 2**63, 2**63 + 1], "c2": [-1, 2**63 + 1, 2**63]}
    assert np.isclose(alpha(data, coders_axis="columns", level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(
        bootstrap_ci(data, coders_axis="columns", level_of_measurement="nominal", random_state=42).alpha, 1.0 / 6.0
    )

    wide_bool = {"c1": [False, True, False], "c2": [False, True, False]}
    assert np.isclose(alpha(wide_bool, coders_axis="columns", level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(
            wide_bool, coders_axis="columns", level_of_measurement="nominal", n_resamples=10, random_state=42
        ).alpha,
        1.0,
    )
    with pytest.raises(
        ValueError, match="ordered value_domain is required for level_of_measurement other than 'nominal'"
    ):
        alpha(wide_bool, coders_axis="columns", level_of_measurement="ordinal")

    mixed_wide = {"c1": [1, "a"], "c2": [1, "a"]}
    assert np.isclose(alpha(mixed_wide, coders_axis="columns", level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(mixed_wide, coders_axis="columns", level_of_measurement="nominal", random_state=42).alpha, 1.0
    )


def test_dataframe_literal_nan_string_and_object_counts_interop() -> None:
    class MockWideDF:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_numpy(self) -> np.ndarray:
            return self._arr

    data = np.array([["nan", "yes"], ["nan", "no"]], dtype=object)
    df_obj = MockWideDF(data)
    assert np.isclose(alpha(df_obj, level_of_measurement="nominal"), 0.4)
    assert np.isclose(bootstrap_ci(df_obj, level_of_measurement="nominal", random_state=42).alpha, 0.4)

    # Column mappings and object-backed DataFrames in value_counts / all_value_counts
    vc_dict = {"a": [2, 0], "b": [0, 2]}
    assert np.isclose(alpha(value_counts=vc_dict, level_of_measurement="nominal"), 1.0)
    assert np.isclose(bootstrap_ci(value_counts=vc_dict, level_of_measurement="nominal", random_state=42).alpha, 1.0)

    sample = [[0, 1], [0, 1]]
    assert np.isclose(alpha(sample, all_value_counts=vc_dict, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(sample, all_value_counts=vc_dict, level_of_measurement="nominal", random_state=42).alpha, 1.0
    )

    df_vc = MockWideDF(np.asarray([[2, 0], [0, 2]], dtype=object))
    assert np.isclose(alpha(value_counts=df_vc, level_of_measurement="nominal"), 1.0)
    assert np.isclose(bootstrap_ci(value_counts=df_vc, level_of_measurement="nominal", random_state=42).alpha, 1.0)
    assert np.isclose(alpha(sample, all_value_counts=df_vc, level_of_measurement="nominal"), 1.0)
    assert np.isclose(
        bootstrap_ci(sample, all_value_counts=df_vc, level_of_measurement="nominal", random_state=42).alpha, 1.0
    )


def test_bootstrap_ci_reusable_iterator_reference_inputs() -> None:
    sample = [[0, 1], [0, 1]]
    all_vc_iter = {"a": iter([2, 0]), "b": iter([0, 2])}
    assert np.isclose(
        bootstrap_ci(sample, all_value_counts=all_vc_iter, level_of_measurement="nominal", random_state=42).alpha, 1.0
    )

    rand_coinc_iter = {"col1": iter([1.0, 1.0]), "col2": iter([1.0, 1.0])}
    assert np.isclose(
        bootstrap_ci(
            sample, random_coincidences=rand_coinc_iter, level_of_measurement="nominal", random_state=42
        ).alpha,
        1.0,
    )


def test_homogeneous_and_mixed_dataframe_fast_paths() -> None:
    # Homogeneous float, integer, and boolean DataFrames
    df_float = MockDataFrame({"u1": [1.0, 2.0], "u2": [3.0, 4.0]})
    arr_float = krippendorff.krippendorff._to_numpy_array(df_float)
    assert np.issubdtype(arr_float.dtype, np.floating)
    assert np.isclose(alpha(df_float, level_of_measurement="interval"), 0.7)

    df_int = MockDataFrame({"u1": [1, 2], "u2": [3, 4]})
    arr_int = krippendorff.krippendorff._to_numpy_array(df_int)
    assert np.issubdtype(arr_int.dtype, np.integer)
    assert np.isclose(alpha(df_int, level_of_measurement="interval"), 0.7)

    df_bool = MockDataFrame({"u1": [True, False], "u2": [False, True]})
    arr_bool = krippendorff.krippendorff._to_numpy_array(df_bool)
    assert arr_bool.dtype == bool
    assert np.isclose(alpha(df_bool, level_of_measurement="nominal"), -0.5)

    # Small native int64 + float64 DataFrame takes fast .to_numpy() path
    df_small_mixed = MockDataFrame({"u0": [1, 1], "u1": [2.0, np.nan], "u2": [3, 4]})
    assert krippendorff.krippendorff._is_homogeneous_native_numeric_df(df_small_mixed)
    arr_small = krippendorff.krippendorff._to_numpy_array(df_small_mixed)
    assert np.issubdtype(arr_small.dtype, np.floating)
    assert np.isclose(alpha(df_small_mixed, level_of_measurement="interval"), alpha([[1, 2.0, 3], [1, np.nan, 4]]))

    # Large native int64 (>= 2**53 or <= -2**53) + float64 DataFrame must NOT take fast path
    b = 2**53
    df_large_pos = MockDataFrame({"u0": [0.0, 0.0], "u1": [b, b + 1], "u2": [b + 1, b]})
    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(df_large_pos)
    assert np.isclose(alpha(df_large_pos, level_of_measurement="nominal"), 1 / 6)
    assert np.isclose(bootstrap_ci(df_large_pos, level_of_measurement="nominal", random_state=42).alpha, 1 / 6)

    df_cols = MockDataFrame({"c0": [0.0, b, b + 1], "c1": [0.0, b + 1, b]})
    assert np.isclose(alpha(df_cols, coders_axis="columns", level_of_measurement="nominal"), 1 / 6)
    assert np.isclose(
        bootstrap_ci(df_cols, coders_axis="columns", level_of_measurement="nominal", random_state=42).alpha, 1 / 6
    )

    df_large_neg = MockDataFrame({"u0": [0.0, 0.0], "u1": [-b, -b - 1], "u2": [-b - 1, -b]})
    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(df_large_neg)
    assert np.isclose(alpha(df_large_neg, level_of_measurement="nominal"), 1 / 6)

    # Mixed native int64 + string DataFrame must NOT take fast path
    df_int_str = MockDataFrame({"u0": [1, 2], "u1": ["a", "b"]})
    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(df_int_str)

    # Empty (0-row) mixed int64 + float64 DataFrame with .iloc
    class EmptyMixedILocDF:
        def __init__(self) -> None:
            self.columns = ["u0", "u1"]
            self.dtypes = [np.dtype("int64"), np.dtype("float64")]
            self._cols = [np.array([], dtype=np.int64), np.array([], dtype=np.float64)]

            class _ILoc:
                def __init__(self, cols: list[np.ndarray]) -> None:
                    self._cols = cols

                def __getitem__(self, item: Any) -> np.ndarray:
                    return self._cols[item[1]]

            self.iloc = _ILoc(self._cols)

    assert krippendorff.krippendorff._is_homogeneous_native_numeric_df(EmptyMixedILocDF())


def test_mixed_int_uint64_and_polars_dataframes() -> None:
    # int64 + uint64 DataFrame must NOT take fast path (would coerce to float64 and merge 2**63 + 1 vs 2**63 + 2)
    class MixedIntUintDF:
        def __init__(self) -> None:
            self.columns = ["u0", "u1", "u2"]
            self._cols = {
                "u0": np.array([-1, -1], dtype=np.int64),
                "u1": np.array([2**63 + 1, 2**63 + 2], dtype=np.uint64),
                "u2": np.array([2**63 + 2, 2**63 + 1], dtype=np.uint64),
            }
            self.dtypes = [self._cols[c].dtype for c in self.columns]

        def __getitem__(self, key: str) -> np.ndarray:
            return self._cols[key]

        def to_numpy(self) -> np.ndarray:
            return np.column_stack([self._cols[c] for c in self.columns])

    df_iu = MixedIntUintDF()
    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(df_iu)
    assert np.isclose(alpha(df_iu, level_of_measurement="nominal"), 1.0 / 6.0)
    assert np.isclose(
        bootstrap_ci(df_iu, level_of_measurement="nominal", n_resamples=10, random_state=42).alpha, 1.0 / 6.0
    )

    # Polars-style DataFrame with float-safe dtypes takes fast .to_numpy() path; Int64 falls back safely
    class Float64:
        pass

    class Int32:
        pass

    class Int64:
        pass

    class MockPolarsNumericDF:
        def __init__(self) -> None:
            self.columns = ["u0", "u1", "u2"]
            self.dtypes = [Float64(), Int32(), Float64()]
            self.to_numpy_called = False

        def to_numpy(self) -> np.ndarray:
            self.to_numpy_called = True
            return np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 4.0]])

    pl_df = MockPolarsNumericDF()
    assert krippendorff.krippendorff._is_homogeneous_native_numeric_df(pl_df)
    assert np.isclose(alpha(pl_df, level_of_measurement="interval"), alpha([[1, 2, 3], [1, 2, 4]]))
    assert pl_df.to_numpy_called

    class MockPolarsInt64DF:
        def __init__(self) -> None:
            self.columns = ["u0", "u1"]
            self.dtypes = [Int64(), Float64()]

    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(MockPolarsInt64DF())


def test_to_numpy_array_dataframe_edge_cases() -> None:
    df_iloc = MockDataFrameWithILoc({"u1": [1.0, 2.0], "u2": [1.0, 2.0]})
    assert np.isclose(alpha(df_iloc, level_of_measurement="interval"), -0.5)

    class MockDataFrameEmpty:
        def __init__(self) -> None:
            self.columns: list[str] = []

    with pytest.raises(ValueError, match="reliability_data must be a 2D array"):
        alpha(MockDataFrameEmpty())

    df_faulty = MockDataFrameFaultyExtraction({"u1": [1.0, 2.0], "u2": [1.0, 2.0]})
    assert np.isclose(alpha(df_faulty, level_of_measurement="interval"), -0.5)

    class EmptyDF:
        def __init__(self) -> None:
            self.dtypes: list[Any] = []

    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(EmptyDF())

    class FaultyDtypesDF:
        @property
        def dtypes(self) -> Any:
            raise RuntimeError("Faulty dtypes")

    assert not krippendorff.krippendorff._is_homogeneous_native_numeric_df(FaultyDtypesDF())

    class ValuesOnlyDF:
        def __init__(self) -> None:
            self.columns = ["a", "b"]
            self.dtypes = [np.dtype("float64"), np.dtype("float64")]
            self.values = np.array([[1.0, 2.0], [3.0, 4.0]])

    arr_values = krippendorff.krippendorff._to_numpy_array(ValuesOnlyDF())
    np.testing.assert_array_equal(arr_values, np.array([[1.0, 2.0], [3.0, 4.0]]))

    class NoItemAccessDF:
        def __init__(self) -> None:
            self.columns = ["a"]

    assert isinstance(krippendorff.krippendorff._to_numpy_array(NoItemAccessDF()), np.ndarray)

    class MockDataFrameEmptyWithGetItem:
        def __init__(self) -> None:
            self.columns: list[str] = []

        def __getitem__(self, key: str) -> Any:
            raise KeyError(key)

    assert krippendorff.krippendorff._to_numpy_array(MockDataFrameEmptyWithGetItem()).shape == (0, 0)
