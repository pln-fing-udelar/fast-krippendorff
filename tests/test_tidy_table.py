from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

import krippendorff
from krippendorff import AlphaResult, BootstrapResult, alpha, bootstrap_ci, table_to_value_counts


class NA:
    """Simulates a generic NA sentinel."""

    def __repr__(self) -> str:
        return "<NA>"


class MockSeries:
    """Mock pandas Series supporting iteration and indexing."""

    def __init__(self, values: list[Any], name: Any = None) -> None:
        self._values = list(values)
        self.name = name

    def __iter__(self) -> Any:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]


class MockDataFrame:
    """Mock pandas/polars DataFrame supporting columns and indexing."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = {k: list(v) for k, v in data.items()}
        self.columns = list(data.keys())

    def __getitem__(self, key: str) -> MockSeries:
        return MockSeries(self._data[key], name=key)


class CustomRowIndexedTable:
    """Table implementing __getitem__ for integer row indexing and raising KeyError for string column lookup."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, int):
            return self.rows[idx]
        raise KeyError(f"Invalid column access {idx}")

    def __iter__(self) -> Any:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


# ---------------------------------------------------------------------------
# Long / Tidy Tabular Format (table_to_value_counts, alpha/bootstrap_ci)
# ---------------------------------------------------------------------------


def test_table_to_value_counts_and_alpha_dict_columns() -> None:
    table = {
        "rater": ["c1", "c1", "c1", "c2", "c2", "c2"],
        "item": ["u1", "u2", "u3", "u1", "u2", "u3"],
        "score": [1, 2, 3, 1, 2, 4],
    }
    vc, dom = table_to_value_counts(table, coder_col="rater", unit_col="item", value_col="score")
    assert vc.shape == (3, 4)
    assert list(dom) == [1, 2, 3, 4]

    expected_alpha = alpha([[1, 2, 3], [1, 2, 4]], level_of_measurement="interval")
    res_direct = alpha(table, coder_col="rater", unit_col="item", value_col="score", level_of_measurement="interval")
    assert np.isclose(res_direct, expected_alpha)

    res_boot = bootstrap_ci(
        table,
        coder_col="rater",
        unit_col="item",
        value_col="score",
        level_of_measurement="interval",
        random_state=42,
        return_distribution=True,
    )
    assert isinstance(res_boot, BootstrapResult)
    assert np.isclose(res_boot.alpha, expected_alpha)
    assert res_boot.resamples is not None


def test_tidy_table_dataframe_mock_and_components() -> None:
    df = MockDataFrame(
        {
            "annotator": ["A", "B", "A", "B"],
            "document": ["d1", "d1", "d2", "d2"],
            "label": ["pos", "pos", "neg", "pos"],
        }
    )
    expected_alpha = alpha([["pos", "neg"], ["pos", "pos"]], level_of_measurement="nominal")
    res = alpha(df, coder_col="annotator", unit_col="document", value_col="label", level_of_measurement="nominal")
    assert np.isclose(res, expected_alpha)

    comp = alpha(
        df,
        coder_col="annotator",
        unit_col="document",
        value_col="label",
        level_of_measurement="nominal",
        return_components=True,
    )
    assert isinstance(comp, AlphaResult)
    assert np.isclose(comp.alpha, expected_alpha)


def test_tidy_table_records_tuples_2d_array_and_custom_rows() -> None:
    expected = alpha([[10, 20], [10, 30]], level_of_measurement="interval")

    records = [
        {"c": 1, "u": "x", "v": 10},
        {"c": 2, "u": "x", "v": 10},
        {"c": 1, "u": "y", "v": 20},
        {"c": 2, "u": "y", "v": 30},
    ]
    assert np.isclose(
        alpha(records, coder_col="c", unit_col="u", value_col="v", level_of_measurement="interval"), expected
    )

    tuples = [(1, "x", 10), (2, "x", 10), (1, "y", 20), (2, "y", 30)]
    assert np.isclose(alpha(tuples, coder_col=0, unit_col=1, value_col=2, level_of_measurement="interval"), expected)

    table_arr = np.array([[1, 10, 1], [2, 10, 2], [1, 20, 1], [2, 20, 2]])
    expected_arr = alpha([[1, 1], [2, 2]], level_of_measurement="interval")
    assert np.isclose(
        alpha(table_arr, coder_col=0, unit_col=1, value_col=2, level_of_measurement="interval"), expected_arr
    )

    custom_rows = CustomRowIndexedTable(
        [
            {"rater": "c1", "item": "u1", "score": 1},
            {"rater": "c2", "item": "u1", "score": 1},
            {"rater": "c1", "item": "u2", "score": 2},
            {"rater": "c2", "item": "u2", "score": 2},
        ]
    )
    assert np.isclose(alpha(custom_rows, coder_col="rater", unit_col="item", value_col="score"), 1.0)


def test_table_missing_values_and_all_missing_unit_retained() -> None:
    table = {
        "coder": ["c1", "c2", "c3", None, "c1", "c2", "c3", "c1"],
        "unit": ["u1", "u1", "u1", "u1", "u2", "u2", "u2", None],
        "value": [1, 1, NA(), 1, None, 2, 2, 2],
    }
    vc, dom = table_to_value_counts(table, coder_col="coder", unit_col="unit", value_col="value")
    assert vc.tolist() == [[2, 0], [0, 2]]
    assert list(dom) == [1, 2]

    # Unit u2 with only missing ratings is retained as a row with count 0
    table_all_missing_unit = {
        "coder": ["c1", "c2", "c1", "c2"],
        "unit": ["u1", "u1", "u2", "u2"],
        "value": [1, 2, np.nan, None],
    }
    vc2, dom2 = table_to_value_counts(table_all_missing_unit, coder_col="coder", unit_col="unit", value_col="value")
    assert vc2.shape == (2, 2)
    assert vc2[0].sum() == 2
    assert vc2[1].sum() == 0
    assert list(dom2) == [1, 2]


def test_table_explicit_value_domain_and_bootstrap_ci() -> None:
    table = {
        "coder": ["c1", "c2", "c1", "c2"],
        "unit": ["u1", "u1", "u2", "u2"],
        "value": [1, 2, 1, 2],
    }
    vc, dom = table_to_value_counts(
        table, coder_col="coder", unit_col="unit", value_col="value", value_domain=[1, 2, 3]
    )
    assert list(dom) == [1, 2, 3]
    assert vc.shape == (2, 3)

    with pytest.raises(ValueError, match=re.escape("The reliability data contains out-of-domain values.")):
        table_to_value_counts(table, coder_col="coder", unit_col="unit", value_col="value", value_domain=[1])

    table_agree = {"rater": ["c1", "c1", "c2", "c2"], "item": ["u1", "u2", "u1", "u2"], "score": [1, 2, 1, 2]}
    res = bootstrap_ci(
        table_agree, coder_col="rater", unit_col="item", value_col="score", value_domain=[1, 2, 3], random_state=42
    )
    assert np.isclose(res.alpha, 1.0)


def test_table_with_all_reliability_data_and_coders_axis() -> None:
    subsample_table = {
        "coder": ["c1", "c2", "c1", "c2"],
        "unit": ["u1", "u1", "u2", "u2"],
        "value": [1, 2, 1, 2],
    }
    reference_matrix = np.array([[1, 2, 3], [1, 2, 3]])

    expected = alpha([[1, 1], [2, 2]], all_reliability_data=reference_matrix, level_of_measurement="interval")
    res_rows = alpha(
        subsample_table,
        coder_col="coder",
        unit_col="unit",
        value_col="value",
        all_reliability_data=reference_matrix,
        level_of_measurement="interval",
    )
    assert np.isclose(res_rows, expected)

    # Transposing coders_axis transposes all_reliability_data cleanly
    res_cols = alpha(
        subsample_table,
        coder_col="coder",
        unit_col="unit",
        value_col="value",
        all_reliability_data=reference_matrix.T,
        coders_axis="columns",
        level_of_measurement="interval",
    )
    assert np.isclose(res_cols, expected)

    # Transposing coders_axis without all_reliability_data is rejected
    with pytest.raises(
        ValueError,
        match=re.escape(
            "coders_axis='columns' is not supported for tabular reliability_data without all_reliability_data."
        ),
    ):
        alpha(subsample_table, coder_col="coder", unit_col="unit", value_col="value", coders_axis="columns")

    # All-missing ratings in table with all_reliability_data raises
    table_all_missing = {"coder": ["c1", "c2"], "unit": ["u1", "u1"], "value": [None, np.nan]}
    with pytest.raises(ValueError, match=re.escape("No valid non-missing ratings found in the table.")):
        alpha(
            table_all_missing,
            coder_col="coder",
            unit_col="unit",
            value_col="value",
            all_reliability_data=reference_matrix,
        )

    # Out-of-domain reference data with explicit value_domain in table alpha
    with pytest.raises(ValueError, match=re.escape("The reference reliability data contains out-of-domain values.")):
        alpha(
            subsample_table,
            coder_col="coder",
            unit_col="unit",
            value_col="value",
            value_domain=[1, 2],
            all_reliability_data=[[1, 99], [2, 99]],
        )


def test_table_iterators_none_labels_and_unhashable_selectors() -> None:
    # Single-use column iterators
    def make_iter_table() -> dict[str, Any]:
        return {
            "coder": iter(["c1", "c2", "c1", "c2"]),
            "unit": iter(["u1", "u1", "u2", "u2"]),
            "val": iter([1, 1, 2, 3]),
        }

    assert np.isclose(
        alpha(make_iter_table(), coder_col="coder", unit_col="unit", value_col="val", level_of_measurement="nominal"),
        0.4,
    )
    assert np.isclose(
        bootstrap_ci(
            make_iter_table(),
            coder_col="coder",
            unit_col="unit",
            value_col="val",
            level_of_measurement="nominal",
            random_state=42,
        ).alpha,
        0.4,
    )

    # Overlapping iterator-backed selectors (coder_col == value_col)
    def make_overlap_table() -> dict[str, Any]:
        return {"coder": iter([1, 2, 1, 2]), "unit": iter(["a", "a", "b", "b"])}

    counts, domain = table_to_value_counts(make_overlap_table(), coder_col="coder", unit_col="unit", value_col="coder")
    np.testing.assert_array_equal(counts, np.array([[1, 1], [1, 1]]))
    np.testing.assert_array_equal(domain, np.array([1, 2]))
    assert np.isclose(
        alpha(
            make_overlap_table(), coder_col="coder", unit_col="unit", value_col="coder", level_of_measurement="nominal"
        ),
        -0.5,
    )
    assert np.isclose(
        bootstrap_ci(
            make_overlap_table(),
            coder_col="coder",
            unit_col="unit",
            value_col="coder",
            level_of_measurement="nominal",
            n_resamples=10,
            random_state=42,
        ).alpha,
        -0.5,
    )

    # Single-pass record iterators
    records = [
        {"coder": "c1", "unit": "u1", "val": 1},
        {"coder": "c2", "unit": "u1", "val": 1},
        {"coder": "c1", "unit": "u2", "val": 2},
        {"coder": "c2", "unit": "u2", "val": 2},
    ]
    vc, dom = table_to_value_counts(iter(records), coder_col="coder", unit_col="unit", value_col="val")
    assert np.array_equal(vc, [[2, 0], [0, 2]])
    assert np.array_equal(dom, [1, 2])
    assert np.isclose(
        alpha(iter(records), coder_col="coder", unit_col="unit", value_col="val", level_of_measurement="nominal"), 1.0
    )
    assert np.isclose(
        bootstrap_ci(
            iter(records),
            coder_col="coder",
            unit_col="unit",
            value_col="val",
            level_of_measurement="nominal",
            random_state=42,
        ).alpha,
        1.0,
    )

    # None is a valid column label (not treated as omitted selector)
    table_c = {None: ["c1", "c2", "c1", "c2"], "unit": ["u1", "u1", "u2", "u2"], "value": [1, 1, 2, 2]}
    vc_n, dom_n = table_to_value_counts(table_c, coder_col=None, unit_col="unit", value_col="value")
    assert np.array_equal(vc_n, [[2, 0], [0, 2]])
    assert np.array_equal(dom_n, [1, 2])
    assert np.isclose(
        alpha(table_c, coder_col=None, unit_col="unit", value_col="value", level_of_measurement="nominal"), 1.0
    )
    assert np.isclose(
        bootstrap_ci(
            table_c, coder_col=None, unit_col="unit", value_col="value", level_of_measurement="nominal", random_state=42
        ).alpha,
        1.0,
    )

    table_u = {"coder": ["c1", "c2", "c1", "c2"], None: ["u1", "u1", "u2", "u2"], "value": [1, 1, 2, 2]}
    assert np.isclose(
        alpha(table_u, coder_col="coder", unit_col=None, value_col="value", level_of_measurement="nominal"), 1.0
    )

    table_v = {"coder": ["c1", "c2", "c1", "c2"], "unit": ["u1", "u1", "u2", "u2"], None: [1, 1, 2, 2]}
    assert np.isclose(
        alpha(table_v, coder_col="coder", unit_col="unit", value_col=None, level_of_measurement="nominal"), 1.0
    )

    with pytest.raises(ValueError, match="All three of coder_col, unit_col, and value_col must be specified together"):
        alpha(table_c, coder_col=None)
    with pytest.raises(ValueError, match="All three of coder_col, unit_col, and value_col must be specified together"):
        alpha(table_c, coder_col=None, unit_col="unit")

    # Unhashable column selectors
    class TableWithUnhashableCols:
        def __init__(self) -> None:
            self.columns = [["c"], ["u"], ["v"]]

        def __getitem__(self, key: Any) -> list[Any]:
            if key == ["c"]:
                return ["c1", "c2", "c1", "c2"]
            if key == ["u"]:
                return ["u1", "u1", "u2", "u2"]
            if key == ["v"]:
                return [1, 1, 2, 2]
            raise KeyError(key)

    c, u, v = krippendorff.krippendorff._extract_table_columns(TableWithUnhashableCols(), ["c"], ["u"], ["v"])
    assert c == ["c1", "c2", "c1", "c2"] and u == ["u1", "u1", "u2", "u2"] and v == [1, 1, 2, 2]
    assert np.isclose(
        alpha(
            TableWithUnhashableCols(), coder_col=["c"], unit_col=["u"], value_col=["v"], level_of_measurement="nominal"
        ),
        1.0,
    )
    assert np.isclose(
        bootstrap_ci(
            TableWithUnhashableCols(),
            coder_col=["c"],
            unit_col=["u"],
            value_col=["v"],
            level_of_measurement="nominal",
            n_resamples=10,
            random_state=42,
        ).alpha,
        1.0,
    )


# ---------------------------------------------------------------------------
# Error Validations & Edge Cases
# ---------------------------------------------------------------------------


def test_table_validation_errors() -> None:
    # Duplicate ratings
    with pytest.raises(ValueError, match=re.escape("Coder 'c1' has duplicate ratings for unit 'u1'.")):
        table_to_value_counts({"coder": ["c1", "c1"], "unit": ["u1", "u1"], "value": [1, 2]}, "coder", "unit", "value")

    # Empty table
    with pytest.raises(ValueError, match=re.escape("The provided table is empty.")):
        table_to_value_counts([], coder_col="c", unit_col="u", value_col="v")
    with pytest.raises(ValueError, match=re.escape("The provided table is empty.")):
        alpha({"coder": [], "unit": [], "value": []}, coder_col="coder", unit_col="unit", value_col="value")

    # Mismatched lengths
    with pytest.raises(
        ValueError, match=re.escape("Columns coder_col, unit_col, and value_col must all have the same length.")
    ):
        table_to_value_counts({"coder": ["c1", "c2"], "unit": ["u1"], "value": [1, 2]}, "coder", "unit", "value")
    with pytest.raises(
        ValueError, match=re.escape("Columns coder_col, unit_col, and value_col must all have the same length.")
    ):
        alpha(
            {"coder": ["c1"], "unit": ["u1", "u2"], "value": [1]}, coder_col="coder", unit_col="unit", value_col="value"
        )

    # No valid units / all missing ratings
    with pytest.raises(ValueError, match=re.escape("No valid units found in the table.")):
        table_to_value_counts({"coder": [1, 2], "unit": [None, np.nan], "value": [10, 20]}, "coder", "unit", "value")
    with pytest.raises(ValueError, match=re.escape("No valid non-missing ratings found in the table.")):
        table_to_value_counts(
            {"coder": ["c1", "c2"], "unit": ["u1", "u1"], "value": [None, np.nan]}, "coder", "unit", "value"
        )
    with pytest.raises(ValueError, match=re.escape("No valid non-missing ratings found in the table.")):
        alpha({"coder": ["c1"], "unit": ["u1"], "value": [None]}, coder_col="coder", unit_col="unit", value_col="value")

    # Insufficient domain / pairable units
    with pytest.raises(ValueError, match=re.escape("There has to be more than one value in the domain.")):
        alpha(
            {"coder": ["c1", "c2"], "unit": ["u1", "u1"], "value": [1, 1]},
            coder_col="coder",
            unit_col="unit",
            value_col="value",
        )
    with pytest.raises(
        ValueError,
        match=re.escape("There has to be at least one unit with values assigned by at least two coders."),
    ):
        alpha(
            {"coder": ["c1", "c2"], "unit": ["u1", "u2"], "value": [1, 2]},
            coder_col="coder",
            unit_col="unit",
            value_col="value",
        )

    # Column argument validation
    with pytest.raises(
        ValueError, match=re.escape("All three of coder_col, unit_col, and value_col must be specified together.")
    ):
        alpha([[1, 2], [1, 2]], coder_col="c")
    with pytest.raises(ValueError, match="A tabular dataset must be provided as reliability_data"):
        alpha(None, coder_col="c", unit_col="u", value_col="v")
    with pytest.raises(ValueError, match="Cannot provide value_counts when coder_col"):
        alpha(reliability_data=[(1, 2, 3)], value_counts=[[1, 1]], coder_col=0, unit_col=1, value_col=2)

    # Out-of-domain in alpha table mode & missing column KeyError
    with pytest.raises(ValueError, match=re.escape("The reliability data contains out-of-domain values.")):
        alpha(
            {"coder": [1, 2], "unit": ["u1", "u1"], "value": [1, 99]},
            coder_col="coder",
            unit_col="unit",
            value_col="value",
            value_domain=[1, 2],
        )
    with pytest.raises(KeyError, match=re.escape("missing_col")):
        alpha(
            {"coder": [1, 2], "unit": ["u1", "u2"], "value": [10, 20]},
            coder_col="missing_col",
            unit_col="unit",
            value_col="value",
        )

    # Strings require explicit ordered value_domain for non-nominal measurements
    str_table = {
        "coder": ["c1", "c2", "c1", "c2"],
        "unit": ["u1", "u1", "u2", "u2"],
        "value": ["low", "med", "low", "high"],
    }
    with pytest.raises(ValueError, match="When using strings, an ordered value_domain is required"):
        alpha(str_table, coder_col="coder", unit_col="unit", value_col="value", level_of_measurement="ordinal")
    with pytest.raises(ValueError, match="When using strings, an ordered value_domain is required"):
        table_to_value_counts(
            str_table, coder_col="coder", unit_col="unit", value_col="value", level_of_measurement="ordinal"
        )
