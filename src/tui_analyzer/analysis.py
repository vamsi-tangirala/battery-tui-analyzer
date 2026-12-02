
"""High-level single-case and batch analysis."""

import pandas as pd

from .io import detect_temperature_column
from .metrics import calculate_metrics


def analyze_dataframe(
    dataframe: pd.DataFrame,
    temperature_column: str | None = None,
    unit: str = "K",
    include_ratio: bool = True,
) -> dict:
    """Analyze the temperature column in a dataframe."""
    if dataframe.empty:
        raise ValueError("The input dataset is empty.")

    if temperature_column is None:
        temperature_column = detect_temperature_column(dataframe)

    if temperature_column not in dataframe.columns:
        raise ValueError(
            "Select a valid temperature column explicitly."
        )

    temperatures = pd.to_numeric(
        dataframe[temperature_column],
        errors="coerce",
    )

    # Invalid rows should not be silently discarded.
    invalid_count = int(temperatures.isna().sum())

    if invalid_count:
        raise ValueError(
            f"{invalid_count} missing or non-numeric values found "
            f"in column {temperature_column!r}."
        )

    results = calculate_metrics(
        temperatures.to_numpy(),
        unit=unit,
        include_ratio=include_ratio,
    )

    results["temperature_column"] = str(temperature_column)
    results["input_unit"] = unit.upper()

    return results


def analyze_batch(
    cases: dict[str, pd.DataFrame],
    temperature_columns: dict[str, str] | None = None,
    unit: str = "K",
    include_ratio: bool = True,
) -> pd.DataFrame:
    """Analyze named cases and return a TUI-ranked summary."""
    if not cases:
        raise ValueError("At least one case is required.")

    temperature_columns = temperature_columns or {}
    rows = []

    for case_name, dataframe in cases.items():
        column = temperature_columns.get(case_name)

        result = analyze_dataframe(
            dataframe,
            temperature_column=column,
            unit=unit,
            include_ratio=include_ratio,
        )

        rows.append({"case": case_name, **result})

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        "tui",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    summary.insert(0, "rank", range(1, len(summary) + 1))

    return summary
