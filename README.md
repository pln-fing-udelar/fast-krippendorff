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

### Using with Pandas, Polars, PyTorch, and JAX

`krippendorff.alpha` and `krippendorff.bootstrap_ci` natively accept Pandas/Polars DataFrames, PyTorch tensors (CPU or CUDA, including tensors with `requires_grad=True`), and JAX/Array-API arrays without any extra runtime dependencies.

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

### Bootstrap Confidence Intervals and Significance Testing

Compute bootstrap confidence intervals, standard errors, and Krippendorff's $q$-value ($P(\alpha^* < \alpha_{\text{min}})$) with high-speed vectorized resampling:

```python
import krippendorff

res = krippendorff.bootstrap_ci(
    reliability_data=matrix,
    level_of_measurement="interval",
    confidence_level=0.95,
    n_resamples=2000,
    alternative_threshold=0.800,  # Krippendorff q-value against minimum reliability benchmark
    random_state=42,
)

print(f"Alpha: {res.alpha:.3f}")
print(f"95% CI: [{res.ci_low:.3f}, {res.ci_high:.3f}]")
print(f"Standard Error: {res.standard_error:.4f}")
print(f"q-value (P(alpha < 0.8)): {res.q_value:.4f}")
```

See `example.py` and function docstrings for additional examples and options.

## Caveats

The implementation is fast because it doesn't use nested loops over the coders. However, `V` should be small, since it uses a `VxV` matrix.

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
