"""Discover and analyze Fluent cell zones from local HDF5 case/data files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd

from .metrics import calculate_metrics

TEMPERATURE_DATASET = "/results/1/phase-1/cells/SV_T/1"
ZONE_METADATA = "/meshes/1/cells/zoneTopology"


def _decode_zone_names(dataset) -> list[str]:
    """Decode Fluent zone-name metadata into a list of names."""
    raw = dataset[()]
    if isinstance(raw, np.ndarray):
        parts = raw.reshape(-1).tolist()
        decoded = []
        for part in parts:
            if isinstance(part, bytes):
                decoded.append(part.decode("utf-8", errors="replace"))
            else:
                decoded.append(str(part))
        text = ";".join(decoded)
    elif isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    return [name.strip().strip("\x00") for name in text.split(";") if name.strip().strip("\x00")]


def discover_fluent_cell_zones(case_file: str | Path) -> list[dict]:
    """Return every cell zone and its Fluent cell-ID range from a case file.

    The function deliberately does not assume a naming convention or a fixed
    number of battery cells. The caller can select the physical regions.
    """
    case_path = Path(case_file).expanduser()
    if not case_path.is_file():
        raise FileNotFoundError(f"Fluent case file not found: {case_path}")

    with h5py.File(case_path, "r") as case:
        if ZONE_METADATA not in case:
            raise ValueError(
                "Fluent cell-zone metadata was not found at "
                f"{ZONE_METADATA}. Confirm this is a Fluent .cas.h5 file."
            )
        zones = case[ZONE_METADATA]
        required = ("name", "id", "minId", "maxId")
        missing = [key for key in required if key not in zones]
        if missing:
            raise ValueError(
                "Fluent zone metadata is incomplete; missing: "
                + ", ".join(missing)
            )
        names = _decode_zone_names(zones["name"])
        zone_ids = np.asarray(zones["id"]).reshape(-1)
        minimums = np.asarray(zones["minId"]).reshape(-1)
        maximums = np.asarray(zones["maxId"]).reshape(-1)

    lengths = {len(names), len(zone_ids), len(minimums), len(maximums)}
    if len(lengths) != 1:
        raise ValueError(
            "Fluent zone metadata arrays have mismatched lengths: "
            f"names={len(names)}, ids={len(zone_ids)}, "
            f"minId={len(minimums)}, maxId={len(maximums)}."
        )

    records = []
    for name, zone_id, minimum, maximum in zip(
        names, zone_ids, minimums, maximums
    ):
        minimum = int(minimum)
        maximum = int(maximum)
        if not name or minimum < 1 or maximum < minimum:
            continue
        lower_name = name.casefold()
        suggested = any(token in lower_name for token in ("cell", "battery"))
        records.append({
            "cell_zone": name,
            "zone_id": int(zone_id),
            "min_id": minimum,
            "max_id": maximum,
            "mesh_cells": maximum - minimum + 1,
            "suggested": suggested,
        })

    if not records:
        raise ValueError("No usable Fluent cell zones were found in the case file.")
    return records


def scan_fluent_folder(folder: str | Path, recursive: bool = False) -> dict:
    """Find Fluent case/data HDF5 files in a directory without reading them."""
    if not str(folder).strip():
        raise ValueError("Enter a simulation folder path first.")
    directory = Path(folder).expanduser()
    if not directory.exists():
        raise FileNotFoundError(f"Simulation folder does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Simulation path is not a folder: {directory}")

    iterator = directory.rglob("*") if recursive else directory.iterdir()
    files = [path for path in iterator if path.is_file()]
    cases = sorted(
        (path for path in files if path.name.casefold().endswith(".cas.h5")),
        key=lambda path: str(path).casefold(),
    )
    data = sorted(
        (path for path in files if path.name.casefold().endswith(".dat.h5")),
        key=lambda path: str(path).casefold(),
    )

    pairs: list[tuple[Path, Path]] = []
    # Prefer exact stem matches when multiple simulations are present.
    data_by_stem = {path.name[:-7].casefold(): path for path in data}
    for case_path in cases:
        stem = case_path.name[:-7].casefold()
        if stem in data_by_stem:
            pairs.append((case_path, data_by_stem[stem]))

    # A single case + single data file is unambiguous even if their names differ.
    if not pairs and len(cases) == 1 and len(data) == 1:
        pairs = [(cases[0], data[0])]

    # If there are multiple unmatched files, let the UI offer explicit pairing.
    if not pairs and cases and data:
        pairs = [(case_path, data_path) for case_path in cases for data_path in data]

    return {"folder": directory, "case_files": cases, "data_files": data, "pairs": pairs}


def analyze_fluent_cell_zones(
    case_file: str | Path,
    data_file: str | Path,
    selected_zones: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Calculate per-zone and pack metrics for selected Fluent cell zones.

    Only the selected temperature slices are read from the HDF5 dataset. Pack
    TUI is calculated from the selected zones' mean temperatures, with each
    selected zone contributing equally.
    """
    case_path = Path(case_file).expanduser()
    data_path = Path(data_file).expanduser()
    zones = discover_fluent_cell_zones(case_path)

    if not data_path.is_file():
        raise FileNotFoundError(f"Fluent data file not found: {data_path}")

    zone_lookup = {record["cell_zone"]: record for record in zones}
    if selected_zones is None:
        selected_names = list(zone_lookup)
    else:
        selected_names = list(dict.fromkeys(str(name) for name in selected_zones))
    if not selected_names:
        raise ValueError("Select at least one cell zone to analyze.")
    unknown = [name for name in selected_names if name not in zone_lookup]
    if unknown:
        raise ValueError("Selected zone(s) were not found in the case: " + ", ".join(unknown))

    cell_rows = []
    with h5py.File(data_path, "r") as data:
        if TEMPERATURE_DATASET not in data:
            raise ValueError(
                "Fluent cell temperature field was not found at "
                f"{TEMPERATURE_DATASET}. The data file may use a different field layout."
            )
        dataset = data[TEMPERATURE_DATASET]
        if dataset.ndim != 1:
            raise ValueError("Fluent temperature data must be a one-dimensional cell field.")

        temperature_count = int(dataset.shape[0])
        data_min = int(np.asarray(dataset.attrs.get("minId", [1])).reshape(-1)[0])
        data_max = int(
            np.asarray(dataset.attrs.get("maxId", [data_min + temperature_count - 1])).reshape(-1)[0]
        )
        if data_max - data_min + 1 != temperature_count:
            raise ValueError(
                "Temperature dataset ID metadata does not match its length: "
                f"IDs {data_min}–{data_max}, dataset length {temperature_count}."
            )

        for name in selected_names:
            record = zone_lookup[name]
            start_id, end_id = record["min_id"], record["max_id"]
            if start_id < data_min or end_id > data_max:
                raise ValueError(
                    f"Zone {name!r} spans cell IDs {start_id}–{end_id}, "
                    f"outside the temperature field range {data_min}–{data_max}."
                )
            start_index = start_id - data_min
            stop_index = end_id - data_min + 1
            values = np.asarray(dataset[start_index:stop_index], dtype=float)
            metrics = calculate_metrics(values, unit="K")
            cell_rows.append({
                "cell_zone": name,
                "zone_id": record["zone_id"],
                "sample_count": metrics["sample_count"],
                "mean_K": metrics["mean_K"],
                "min_K": metrics["min_K"],
                "max_K": metrics["max_K"],
                "std_K": metrics["std_K"],
                "delta_T_K": metrics["delta_T_K"],
                "cv_percent": metrics["cv_percent"],
                "tui": metrics["tui"],
            })

    cell_results = pd.DataFrame(cell_rows)
    cell_means = cell_results["mean_K"].to_numpy()
    pack_metrics = calculate_metrics(cell_means, unit="K")
    hottest = cell_results.loc[cell_results["mean_K"].idxmax()]
    coldest = cell_results.loc[cell_results["mean_K"].idxmin()]

    pack_results = {
        "cell_count": len(cell_results),
        "hottest_cell": hottest["cell_zone"],
        "coldest_cell": coldest["cell_zone"],
        "hottest_cell_mean_K": float(hottest["mean_K"]),
        "coldest_cell_mean_K": float(coldest["mean_K"]),
        "cell_mean_spread_K": float(cell_results["mean_K"].max() - cell_results["mean_K"].min()),
        "pack_mean_of_cell_means_K": pack_metrics["mean_K"],
        "std_of_cell_means_K": pack_metrics["std_K"],
        "pack_tui": pack_metrics["tui"],
        "mean_within_cell_std_K": float(cell_results["std_K"].mean()),
        "maximum_cell_temperature_K": float(cell_results["max_K"].max()),
        "minimum_cell_temperature_K": float(cell_results["min_K"].min()),
    }
    return cell_results, pack_results
