"""Analysis of battery packs containing multiple individual cell zones."""

import pandas as pd

from .metrics import calculate_metrics


def analyze_cell_zones(
    dataframe: pd.DataFrame,
    zone_column: str,
    temperature_column: str,
    unit: str = "K",
    expected_cells: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Calculate per-cell metrics and pack-level uniformity.

    Each row represents a temperature sample belonging to a named
    Fluent cell zone. The input must preserve actual zone identifiers.
    """
    if dataframe.empty:
        raise ValueError("The input dataset is empty.")

    for column in (zone_column, temperature_column):
        if column not in dataframe.columns:
            raise ValueError(f"Column {column!r} does not exist.")

    data = dataframe[[zone_column, temperature_column]].copy()

    if data[zone_column].isna().any():
        raise ValueError("Cell-zone identifiers cannot be missing.")

    data[zone_column] = data[zone_column].astype(str).str.strip()

    if (data[zone_column] == "").any():
        raise ValueError("Cell-zone identifiers cannot be empty.")

    data[temperature_column] = pd.to_numeric(
        data[temperature_column], errors="coerce"
    )

    if data[temperature_column].isna().any():
        raise ValueError("Temperature values contain missing or invalid data.")

    zones = data[zone_column].unique()

    if expected_cells is not None:
        if expected_cells < 1:
            raise ValueError("expected_cells must be at least 1 when specified.")
        if len(zones) != expected_cells:
            raise ValueError(
                f"Expected {expected_cells} cell zones, "
                f"but found {len(zones)}: {', '.join(zones)}."
            )

    rows = []

    for zone_name, group in data.groupby(zone_column, sort=False):
        metrics = calculate_metrics(
            group[temperature_column].to_numpy(),
            unit=unit,
        )

        rows.append({
            "cell_zone": zone_name,
            "sample_count": metrics["sample_count"],
            "mean_K": metrics["mean_K"],
            "min_K": metrics["min_K"],
            "max_K": metrics["max_K"],
            "std_K": metrics["std_K"],
            "delta_T_K": metrics["delta_T_K"],
            "cv_percent": metrics["cv_percent"],
            "tui": metrics["tui"],
        })

    cell_results = pd.DataFrame(rows)

    # Pack-level uniformity based on the selected cell mean temperatures.
    # Each cell contributes equally, regardless of its mesh-cell count.
    cell_means = cell_results["mean_K"].to_numpy()
    pack_metrics = calculate_metrics(cell_means, unit="K")

    hottest_index = cell_results["mean_K"].idxmax()
    coldest_index = cell_results["mean_K"].idxmin()

    pack_results = {
        "cell_count": len(cell_results),
        "hottest_cell": cell_results.loc[hottest_index, "cell_zone"],
        "coldest_cell": cell_results.loc[coldest_index, "cell_zone"],
        "hottest_cell_mean_K": float(
            cell_results.loc[hottest_index, "mean_K"]
        ),
        "coldest_cell_mean_K": float(
            cell_results.loc[coldest_index, "mean_K"]
        ),
        "cell_mean_spread_K": float(
            cell_results["mean_K"].max()
            - cell_results["mean_K"].min()
        ),
        "pack_mean_of_cell_means_K": pack_metrics["mean_K"],
        "std_of_cell_means_K": pack_metrics["std_K"],
        "pack_tui": pack_metrics["tui"],
        "mean_within_cell_std_K": float(cell_results["std_K"].mean()),
        "maximum_cell_temperature_K": float(cell_results["max_K"].max()),
        "minimum_cell_temperature_K": float(cell_results["min_K"].min()),
    }

    return cell_results, pack_results
