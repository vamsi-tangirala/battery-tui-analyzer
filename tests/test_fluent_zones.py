import h5py
import numpy as np
import pytest

from tui_analyzer.fluent_zones import (
    analyze_fluent_cell_zones,
    discover_fluent_cell_zones,
    scan_fluent_folder,
)


def make_case_and_data(folder):
    case_path = folder / "model.cas.h5"
    data_path = folder / "results.dat.h5"

    with h5py.File(case_path, "w") as case:
        zones = case.create_group("meshes/1/cells/zoneTopology")
        zones.create_dataset("name", data=np.array([b"battery_A;battery_B;coolant" ]))
        zones.create_dataset("id", data=np.array([10, 11, 12]))
        zones.create_dataset("minId", data=np.array([1, 4, 7]))
        zones.create_dataset("maxId", data=np.array([3, 6, 9]))

    with h5py.File(data_path, "w") as data:
        temperature = data.create_dataset(
            "results/1/phase-1/cells/SV_T/1",
            data=np.array([300, 301, 302, 310, 311, 312, 290, 291, 292], dtype=float),
        )
        temperature.attrs["minId"] = np.array([1])
        temperature.attrs["maxId"] = np.array([9])

    return case_path, data_path


def test_scan_folder_finds_single_case_data_pair_even_if_stems_differ(tmp_path):
    case_path, data_path = make_case_and_data(tmp_path)
    result = scan_fluent_folder(tmp_path)
    assert result["case_files"] == [case_path]
    assert result["data_files"] == [data_path]
    assert result["pairs"] == [(case_path, data_path)]


def test_discovers_zones_without_fixed_cell_count(tmp_path):
    case_path, _ = make_case_and_data(tmp_path)
    zones = discover_fluent_cell_zones(case_path)
    assert [zone["cell_zone"] for zone in zones] == [
        "battery_A", "battery_B", "coolant"
    ]
    assert [zone["mesh_cells"] for zone in zones] == [3, 3, 3]
    assert [zone["suggested"] for zone in zones] == [True, True, False]


def test_analyzes_only_selected_zones(tmp_path):
    case_path, data_path = make_case_and_data(tmp_path)
    cells, pack = analyze_fluent_cell_zones(
        case_path, data_path, selected_zones=["battery_A", "battery_B"]
    )
    assert cells["cell_zone"].tolist() == ["battery_A", "battery_B"]
    assert cells["mean_K"].tolist() == pytest.approx([301.0, 311.0])
    assert pack["cell_count"] == 2
    assert pack["hottest_cell"] == "battery_B"


def test_requires_at_least_one_selected_zone(tmp_path):
    case_path, data_path = make_case_and_data(tmp_path)
    with pytest.raises(ValueError, match="Select at least one"):
        analyze_fluent_cell_zones(case_path, data_path, selected_zones=[])
