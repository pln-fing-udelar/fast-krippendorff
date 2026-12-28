#!/usr/bin/env python
import numpy as np

import krippendorff


def main() -> None:
    print("Example from https://en.wikipedia.org/wiki/Krippendorff%27s_alpha")
    print()
    reliability_data = [
        [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
        [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
    ]
    print(np.asarray(reliability_data))
    print()

    print(
        "Krippendorff's alpha for nominal metric: ",
        krippendorff.alpha(reliability_data=reliability_data, level_of_measurement="nominal"),
    )
    print("Krippendorff's alpha for interval metric: ", krippendorff.alpha(reliability_data=reliability_data))

    print()
    print()
    print("From value counts:")
    print()
    value_counts = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 2, 1],
            [0, 0, 0, 3],
            [1, 0, 1, 0],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 0],
            [0, 0, 1, 1],
        ]
    )
    print(value_counts)
    print(
        "Krippendorff's alpha for nominal metric: ",
        krippendorff.alpha(value_counts=value_counts, level_of_measurement="nominal"),
    )
    print("Krippendorff's alpha for interval metric: ", krippendorff.alpha(value_counts=value_counts))

    print()
    print("Bootstrap confidence interval (95% CI):")
    boot_res = krippendorff.bootstrap_ci(
        value_counts=value_counts,
        level_of_measurement="nominal",
        random_state=42,
    )
    print(f"  Alpha: {boot_res.alpha:.4f}")
    print(f"  95% CI: [{boot_res.ci_low:.4f}, {boot_res.ci_high:.4f}]")
    print(f"  Standard Error: {boot_res.standard_error:.4f}")


if __name__ == "__main__":
    main()
