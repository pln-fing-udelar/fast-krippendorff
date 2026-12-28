[![Actions Status](https://github.com/pln-fing-udelar/fast-krippendorff/workflows/CI/badge.svg)](https://github.com/pln-fing-udelar/fast-krippendorff/actions)
[![Coverage](https://codecov.io/gh/pln-fing-udelar/fast-krippendorff/branch/main/graph/badge.svg)](https://codecov.io/gh/pln-fing-udelar/fast-krippendorff)
[![Version](https://img.shields.io/pypi/v/krippendorff.svg)](https://pypi.python.org/pypi/krippendorff)
[![License](https://img.shields.io/pypi/l/krippendorff.svg)](https://pypi.python.org/pypi/krippendorff)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/krippendorff.svg)](https://pypi.python.org/pypi/krippendorff)

# Fast Krippendorff

Fast computation of [Krippendorff's alpha](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha) agreement measure.

Originally based on [Thomas Grill's implementation](https://github.com/grrrr/krippendorff-alpha).

## Installation

```bash
pip install krippendorff
```

## Example usage

Given a reliability data matrix (coders as rows, units as columns), run:

```python
import krippendorff

krippendorff.alpha(reliability_data=...)
```

### Using with Pandas, Polars, PyTorch, JAX, CuPy, and Array-API

`krippendorff.alpha` and `krippendorff.bootstrap_ci` natively accept Pandas/Polars DataFrames, PyTorch tensors (CPU or CUDA, including tensors with `requires_grad=True`), JAX arrays, CuPy GPU arrays, and Array-API (`__dlpack__`) arrays without any extra runtime dependencies.

#### 1. Wide format (Units as rows, Coders as columns)

When each row represents an annotated item and each column is an annotator (with missing annotations as `NaN`, `None`, or `pd.NA`), pass `coders_axis="columns"` (or `coders_axis=1`):

```python
import pandas as pd
import krippendorff

# DataFrame where columns are coders and rows are units
df = pd.DataFrame({
    "coder_1": [3, 1, 2, None],
    "coder_2": [3, 2, 2, 4],
    "coder_3": [4, 1, None, 4],
})

alpha = krippendorff.alpha(df, coders_axis="columns", level_of_measurement="interval")
print("Krippendorff's alpha:", alpha)
```

> **Note:** Column-oriented dicts of sequences (`{"coder_1": [3, 1, 2, None], "coder_2": [3, 2, 2, 4]}`) follow the same DataFrame convention (keys are columns, so pass `coders_axis="columns"` when keys are coders), whereas nested dict-of-dicts (`{"coder_1": {"u1": 3, ...}, "coder_2": {...}}`) always map coders to unit dicts.

#### 2. Long / tidy format (Annotations table: `unit_id`, `coder_id`, `score`)

When annotations are stored as one row per rating (DataFrame, mapping of columns, or sequence of records), pass `coder_col`, `unit_col`, and `value_col` directly to `alpha` or `bootstrap_ci` (or convert once with `table_to_value_counts`):

```python
import pandas as pd
import krippendorff

df = pd.DataFrame({
    "unit_id": [1, 1, 2, 2, 2, 3, 3],
    "coder_id": ["A", "B", "A", "B", "C", "A", "C"],
    "score": [4, 4, 2, 3, 2, 5, 5],
})

alpha = krippendorff.alpha(
    df,
    coder_col="coder_id",
    unit_col="unit_id",
    value_col="score",
    level_of_measurement="interval",
)
print("Krippendorff's alpha:", alpha)

# Or convert once to (value_counts, value_domain) for reuse:
value_counts, value_domain = krippendorff.table_to_value_counts(
    df, coder_col="coder_id", unit_col="unit_id", value_col="score"
)
```

### Multi-Label / Set-Valued Annotations (`"jaccard"` and `"masi"`)

When each coder assigns a set of labels (`set` or `frozenset`) to each unit (with `set()` for an explicitly empty label set and `None` / `np.nan` / `pd.NA` for missing ratings), use `level_of_measurement="jaccard"` or `level_of_measurement="masi"` (Passonneau, 2006):

```python
import krippendorff

ratings = [
    [{"politics", "economy"}, {"sports"}, None],
    [{"politics"}, {"sports"}, {"economy", "sports"}],
]
print("Jaccard alpha:", krippendorff.alpha(ratings, level_of_measurement="jaccard"))
print("MASI alpha:", krippendorff.alpha(ratings, level_of_measurement="masi"))
```

### Circular and Bipolar / Polar Scales

Use `level_of_measurement="circular"` (or `circular_metric(circumference=...)` for custom periods) for cyclic scales such as compass headings or hours of the day, and `level_of_measurement="bipolar"` / `"polar"` (or `bipolar_metric(low=..., high=...)` / `polar_metric(...)`) for bounded bipolar scales:

```python
import krippendorff

# Cyclic 24-hour clock (0..23)
hours = [[23, 0, 12], [0, 0, 12]]
print("Circular alpha:", krippendorff.alpha(hours, level_of_measurement=krippendorff.circular_metric(24)))

# Bipolar scale anchored at [-3, 3]
ratings = [[-2, 0, 3], [-3, 0, 2]]
print("Bipolar alpha:", krippendorff.alpha(ratings, level_of_measurement=krippendorff.bipolar_metric(-3, 3)))
```

### Custom Distances (`pairwise_metric` and `distance_matrix`)

Use `pairwise_metric` to turn a plain two-argument distance function `d(a, b)` into a `level_of_measurement` metric (automatically marked non-marginal-dependent for fast `bootstrap_ci`), or `distance_matrix` to pass a precomputed `V x V` disagreement matrix with optional label alignment:

```python
import krippendorff

# Custom scalar distance function (e.g., capped squared error)
capped_sq = krippendorff.pairwise_metric(lambda a, b: min((a - b) ** 2, 4.0))
ratings = [[1, 2, 5, 1], [1, 3, 5, 2]]
print("Custom alpha:", krippendorff.alpha(ratings, level_of_measurement=capped_sq))

# Precomputed V x V distance matrix keyed by labels
costs = [
    [0.0, 0.25, 1.0],
    [0.25, 0.0, 1.0],
    [1.0, 1.0, 0.0],
]
metric = krippendorff.distance_matrix(costs, labels=["low", "mid", "high"])
labeled = [["low", "mid", "high", "low"], ["mid", "mid", "high", "low"]]
print("Matrix alpha:", krippendorff.alpha(labeled, level_of_measurement=metric))
```

### Disagreement Components and Subsample Alpha

Pass `return_components=True` to inspect observed and expected disagreement (`AlphaResult(alpha, d_o, d_e)`, also accessible via `.do` and `.de`), or supply `all_reliability_data`, `all_value_counts`, or `random_coincidences` to compute alpha for a subsample against a reference population:

```python
import krippendorff

data = [[1, 2, 3, 4], [1, 2, 3, 3], [1, 2, 4, 4]]
res = krippendorff.alpha(data, level_of_measurement="interval", return_components=True)
print(f"alpha={res.alpha:.3f}, D_o={res.d_o:.3f}, D_e={res.d_e:.3f}")

# Subsample alpha evaluated against the full dataset's expected coincidences
subsample = [row[:2] for row in data]
print("Subsample alpha:", krippendorff.alpha(subsample, all_reliability_data=data))
```

### Handling Unanimous Slices (`zero_division` and Typed Exceptions)

When every pairable rating is identical (expected disagreement `D_e == 0`), `alpha()` raises `ZeroExpectedDisagreementError` by default; when no unit has at least two ratings, it raises `InsufficientRatingsError` (both inherit from `ValueError`). In batch or grouped pipelines, pass `zero_division="nan"` or a finite numeric fallback such as `zero_division=1.0` to handle unanimous slices without catching exceptions:

```python
import krippendorff

unanimous = [[1, 1, 1], [1, 1, 1]]
print("NaN fallback:", krippendorff.alpha(unanimous, zero_division="nan"))
print("1.0 fallback:", krippendorff.alpha(unanimous, zero_division=1.0))

# Or distinguish failure modes explicitly:
try:
    krippendorff.alpha(unanimous)
except krippendorff.ZeroExpectedDisagreementError:
    print("All pairable ratings were identical (D_e == 0)")
except krippendorff.InsufficientRatingsError:
    print("Fewer than two coders rated any unit")
```

### Bootstrap Confidence Intervals and Significance Testing

Compute bootstrap confidence intervals, standard errors, and Krippendorff's *q*-value (`P(alpha* < alpha_min)`) with high-speed vectorized resampling:

```python
import numpy as np
import krippendorff

reliability_data = [
    [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
    [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
]

res = krippendorff.bootstrap_ci(
    reliability_data=reliability_data,
    level_of_measurement="interval",
    confidence_level=0.95,
    n_resamples=2000,
    alternative_threshold=0.800,  # Krippendorff q-value against minimum reliability benchmark
    random_state=42,
)

print(f"Alpha: {res.alpha:.3f}")
print(f"95% CI: [{res.ci_low:.3f}, {res.ci_high:.3f}]")
print(f"Standard Error: {res.standard_error:.4f}")
print(f"q-value (P(alpha* < 0.8)): {res.q_value:.4f}")
```

### Cluster-Robust Bootstrap Confidence Intervals (`clusters` and `cluster_col`)

When annotated units are grouped into correlated clusters (such as sentences inside documents or turns inside dialogues), pass `clusters` (a sequence of length `N` or a `{unit_id: cluster_id}` mapping) or `cluster_col` (for long/tidy tables and DataFrames) to resample whole clusters with replacement (and use leave-one-cluster-out jackknife for `method="bca"`):

```python
import krippendorff

# 8 sentences grouped into 4 documents (2 sentences per document)
ratings = [
    [1, 2, 2, 3, 3, 1, 1, 2],
    [1, 2, 2, 2, 3, 1, 1, 3],
]
doc_ids = ["doc_a", "doc_a", "doc_b", "doc_b", "doc_c", "doc_c", "doc_d", "doc_d"]
res = krippendorff.bootstrap_ci(
    ratings,
    level_of_measurement="nominal",
    clusters=doc_ids,
    random_state=42,
)
print(f"Cluster-robust 95% CI: [{res.ci_low:.3f}, {res.ci_high:.3f}]")

# Or directly from a long/tidy table (or Pandas/Polars DataFrame) via cluster_col:
table = {
    "doc_id": ["d1", "d1", "d1", "d1", "d2", "d2", "d2", "d2", "d3", "d3", "d3", "d3"],
    "unit_id": ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4", "u5", "u5", "u6", "u6"],
    "coder_id": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
    "label": [1, 1, 2, 2, 2, 3, 1, 1, 3, 3, 1, 2],
}
res_tidy = krippendorff.bootstrap_ci(
    table,
    coder_col="coder_id",
    unit_col="unit_id",
    value_col="label",
    cluster_col="doc_id",
    level_of_measurement="nominal",
    random_state=42,
)
print(f"Tidy cluster-robust 95% CI: [{res_tidy.ci_low:.3f}, {res_tidy.ci_high:.3f}]")
```

See `example.py` and function docstrings for additional examples and options.

## Cookbook / Common Patterns

### Pairwise Coder-vs-Coder Agreement

Compute agreement for every pair of coders to spot systematic disagreements between specific annotators:

```python
from itertools import combinations
import krippendorff

ratings_by_coder = {
    "alice": [1, 2, 3, 2, 1],
    "bob": [1, 2, 3, 3, 1],
    "carol": [1, 3, 2, 2, 1],
}
pairwise = {
    (c1, c2): krippendorff.alpha(
        [ratings_by_coder[c1], ratings_by_coder[c2]],
        level_of_measurement="interval",
        zero_division="nan",
    )
    for c1, c2 in combinations(ratings_by_coder, 2)
}
print(pairwise)
```

### Leave-One-Coder-Out Diagnostic

Measure how overall agreement changes when each coder is removed to identify outlier annotators:

```python
import krippendorff

ratings_by_coder = {
    "alice": [1, 2, 3, 2, 1],
    "bob": [1, 2, 3, 2, 1],
    "carol": [3, 1, 1, 3, 2],
}
full_alpha = krippendorff.alpha(list(ratings_by_coder.values()), level_of_measurement="interval")
leave_one_out = {
    dropped: krippendorff.alpha(
        [vals for coder, vals in ratings_by_coder.items() if coder != dropped],
        level_of_measurement="interval",
        zero_division="nan",
    )
    for dropped in ratings_by_coder
}
print(f"Full alpha: {full_alpha:.3f}; leave-one-out: {leave_one_out}")
```

## Caveats

For `"nominal"`, `"ordinal"`, `"interval"`, and `"circular"` measurements (including `circular_metric(...)`), both `alpha()` and `bootstrap_ci()` use exact matrix-free algorithms and handle large continuous or high-cardinality domains without allocating `N x V` or `V x V` matrices. For `"ratio"`, `"bipolar"`/`"polar"`, `"jaccard"`, `"masi"`, `random_coincidences`, and custom distance metrics, `V` should remain moderate because a `V x V` distance matrix is materialized.

## Citing

If you use this code in your research, please cite Fast Krippendorff:

```bibtex
@misc{castro-2017-fast-krippendorff,
  author = {Santiago Castro},
  title = {Fast {K}rippendorff: Fast computation of {K}rippendorff's alpha agreement measure},
  year = {2017},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/pln-fing-udelar/fast-krippendorff}}
}
```
