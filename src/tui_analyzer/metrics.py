
"""Numerical metrics for temperature uniformity analysis."""

from collections.abc import Sequence

import numpy as np


def calculate_metrics(
    temperatures: Sequence[float],
    unit: str = "K",
    include_ratio: bool = True,
) -> dict[str, float | int]:
    """Calculate temperature uniformity metrics.

    Parameters
    ----------
    temperatures:
        One-dimensional sequence of temperature samples.
    unit:
        Input unit: "K" for Kelvin or "C" for Celsius.
    include_ratio:
        Whether to include Tmin/Tmax in the returned metrics.

    Returns
    -------
    dict
        Metrics calculated on the absolute Kelvin scale.
    """
    try:
        values = np.asarray(temperatures, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Temperatures must be numeric.") from exc

    if values.ndim != 1:
        raise ValueError("Temperatures must be a one-dimensional sequence.")

    if values.size == 0:
        raise ValueError("At least one temperature sample is required.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Temperature samples cannot contain NaN or infinity.")

    unit = unit.strip().upper()

    if unit == "C":
        values = values + 273.15
    elif unit != "K":
        raise ValueError("Unit must be 'K' or 'C'.")

    if np.any(values < 0):
        raise ValueError("Temperatures cannot be below absolute zero.")

    mean_temperature = float(np.mean(values))

    if mean_temperature <= 0:
        raise ValueError(
            "Mean absolute temperature must be greater than zero."
        )

    std_temperature = float(np.std(values, ddof=0))
    min_temperature = float(np.min(values))
    max_temperature = float(np.max(values))

    coefficient_of_variation = std_temperature / mean_temperature
    tui = 1.0 / (1.0 + coefficient_of_variation)

    results = {
        "sample_count": int(values.size),
        "mean_K": mean_temperature,
        "std_K": std_temperature,
        "min_K": min_temperature,
        "max_K": max_temperature,
        "delta_T_K": max_temperature - min_temperature,
        "cv_percent": coefficient_of_variation * 100.0,
        "tui": tui,
    }

    if include_ratio:
        results["min_max_ratio"] = min_temperature / max_temperature

    return results
