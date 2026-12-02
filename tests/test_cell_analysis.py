import numpy as np
import pandas as pd
import pytest

from tui_analyzer.cell_analysis import analyze_cell_zones


def make_data():
    rows = []

    for cell in range(1, 17):
        for temperature in (300 + cell, 301 + cell, 302 + cell):
            rows.append({
                "Cell Zone": f"Cell-{cell:02d}",
                "Temperature [K]": temperature,
            })

    return pd.DataFrame(rows)


def test_analyzes_all_16_cells():
    cells, pack = analyze_cell_zones(
        make_data(),
        zone_column="Cell Zone",
        temperature_column="Temperature [K]",
    )

    assert len(cells) == 16
    assert pack["cell_count"] == 16
    assert pack["hottest_cell"] == "Cell-16"
    assert pack["coldest_cell"] == "Cell-01"
    assert pack["cell_mean_spread_K"] == pytest.approx(15.0)
    assert cells["sample_count"].tolist() == [3] * 16


def test_rejects_wrong_number_of_zones():
    with pytest.raises(ValueError, match="Expected 16 cell zones"):
        analyze_cell_zones(
            make_data().iloc[:-3],
            zone_column="Cell Zone",
            temperature_column="Temperature [K]",
            expected_cells=16,
        )


def test_rejects_invalid_temperature():
    data = make_data()
    data.loc[0, "Temperature [K]"] = np.nan

    with pytest.raises(ValueError, match="missing or invalid"):
        analyze_cell_zones(
            data,
            zone_column="Cell Zone",
            temperature_column="Temperature [K]",
        )


def test_each_cell_has_its_own_metrics():
    cells, _ = analyze_cell_zones(
        make_data(),
        zone_column="Cell Zone",
        temperature_column="Temperature [K]",
    )

    first_cell = cells.iloc[0]

    assert first_cell["cell_zone"] == "Cell-01"
    assert first_cell["mean_K"] == pytest.approx(302.0)
    assert first_cell["std_K"] == pytest.approx(np.std([301, 302, 303]))


def test_accepts_dynamic_number_of_zones_by_default():
    data = pd.DataFrame({
        "Cell Zone": ["module_A", "module_A", "module_B", "module_B"],
        "Temperature [K]": [300.0, 301.0, 305.0, 306.0],
    })
    cells, pack = analyze_cell_zones(
        data,
        zone_column="Cell Zone",
        temperature_column="Temperature [K]",
    )
    assert len(cells) == 2
    assert pack["cell_count"] == 2
