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

See `example.py` and function docstrings for additional examples and options.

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
