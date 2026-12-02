
"""Streamlit interface for the TUI Analyzer."""

import sys
from pathlib import Path

# Make the local src package importable on Streamlit Cloud.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from tui_analyzer.analysis import analyze_batch, analyze_dataframe
from tui_analyzer.io import detect_temperature_column, load_temperature_file
from tui_analyzer.fluent_zones import (
    analyze_fluent_cell_zones,
    discover_fluent_cell_zones,
    scan_fluent_folder,
)

st.set_page_config(
    page_title="TUI Analyzer",
    page_icon="🌡️",
    layout="wide",
)

st.title("Temperature Uniformity Index Analyzer")
st.caption("CFD thermal-field analysis | Fluent · OpenFOAM · CSV · HDF5")
st.info("Analyze temperature distributions, compare CFD cases, and evaluate battery-cell thermal uniformity.")

with st.sidebar:
    st.header("Settings")

    unit_label = st.selectbox(
        "Input temperature unit",
        ["Kelvin (K)", "Celsius (C)"],
    )

    unit = "K" if unit_label.startswith("Kelvin") else "C"

    include_ratio = st.checkbox(
        "Calculate Tmin / Tmax ratio",
        value=True,
    )

    st.latex(r"TUI = \frac{1}{1 + \sigma_T / \overline{T}}")


single_tab, battery_tab, batch_tab, guide_tab = st.tabs(
    [
        "Single case",
        "Battery cell analysis",
        "Batch comparison",
        "Import guide",
    ]
)


def show_metrics(results):
    """Display the principal scalar results."""
    columns = st.columns(4)

    columns[0].metric("TUI", f"{results['tui']:.6f}")
    columns[1].metric("Mean temperature", f"{results['mean_K']:.3f} K")
    columns[2].metric("Temperature spread", f"{results['delta_T_K']:.3f} K")
    columns[3].metric("CV", f"{results['cv_percent']:.3f}%")


with single_tab:
    st.subheader("Import a temperature field")
    st.caption("Upload a CFD export below. For large Fluent HDF5 files, local installations can read directly from disk.")
    with st.expander("Advanced: load HDF5 from server filesystem"):
        st.caption("Only use this option when running Streamlit on your own computer. On a hosted app, this path refers to the server, not your PC.")
        local_h5_path = st.text_input(
            "HDF5 path on the Streamlit server",
            value="",
            placeholder="Enter a path (optional)",
            help="Leave blank unless the file is accessible to the Streamlit process.",
        )

    if st.button("Load local HDF5 file", disabled=not local_h5_path.strip()):
        try:
            from pathlib import Path
            local_path = Path(local_h5_path.strip()).expanduser()

            if not local_path.is_file():
                raise ValueError(
                    f"File not found: {local_path}"
                )

            dataframe = load_temperature_file(
                local_path.open("rb"),
                local_path.name,
            )

            st.session_state["local_h5_dataframe"] = dataframe
            st.session_state["local_h5_filename"] = local_path.name
            st.success(
                f"Loaded {len(dataframe):,} temperature samples "
                f"from {local_path.name}."
            )
        except (OSError, ValueError) as exc:
            st.error(str(exc))

    if "local_h5_dataframe" in st.session_state:
        local_dataframe = st.session_state["local_h5_dataframe"]
        st.write("Preview of local HDF5 temperature data")
        st.dataframe(local_dataframe.head(10), use_container_width=True)

        if st.button("Analyze local HDF5 temperatures"):
            try:
                local_results = analyze_dataframe(
                    local_dataframe,
                    temperature_column="Temperature [K]",
                    unit="K",
                    include_ratio=include_ratio,
                )
                st.session_state["local_h5_results"] = local_results
            except ValueError as exc:
                st.error(str(exc))

        if "local_h5_results" in st.session_state:
            st.subheader("Local HDF5 results")
            st.caption(
                "All samples in the stored Fluent temperature field; "
                "not yet separated into individual battery cell zones."
            )
            show_metrics(st.session_state["local_h5_results"])

            st.download_button(
                "Download local HDF5 metrics CSV",
                data=pd.DataFrame([
                    st.session_state["local_h5_results"]
                ]).to_csv(index=False),
                file_name="fluent_hdf5_metrics.csv",
                mime="text/csv",
            )

    st.divider()
    st.subheader("Or upload a smaller export")
    uploaded_file = st.file_uploader(
        "Upload one CFD export",
        type=["csv", "txt", "dat", "xy", "tsv", "h5", "hdf5"],
        key="single_file",
    )

    if uploaded_file is not None:
        try:
            dataframe = load_temperature_file(
                uploaded_file,
                uploaded_file.name,
            )

            st.subheader("Data preview")
            st.dataframe(dataframe.head(15), use_container_width=True)

            guessed_column = detect_temperature_column(dataframe)
            column_names = list(dataframe.columns)

            default_index = (
                column_names.index(guessed_column)
                if guessed_column in column_names
                else 0
            )

            temperature_column = st.selectbox(
                "Temperature column",
                column_names,
                index=default_index,
                key="single_temperature_column",
            )

            if st.button("Analyze case", type="primary"):
                results = analyze_dataframe(
                    dataframe,
                    temperature_column=temperature_column,
                    unit=unit,
                    include_ratio=include_ratio,
                )

                st.session_state["single_results"] = results
                st.session_state["single_values"] = pd.to_numeric(
                    dataframe[temperature_column]
                ).to_numpy()

                st.session_state["single_input_unit"] = unit

        except (ValueError, UnicodeError) as exc:
            st.error(str(exc))

    if "single_results" in st.session_state:
        results = st.session_state["single_results"]

        st.subheader("Results")
        show_metrics(results)

        detail_columns = [
            "sample_count",
            "min_K",
            "max_K",
            "std_K",
        ]

        if include_ratio and "min_max_ratio" in results:
            detail_columns.append("min_max_ratio")

        st.dataframe(
            pd.DataFrame([
                {"Metric": key, "Value": results[key]}
                for key in detail_columns
            ]),
            hide_index=True,
            use_container_width=True,
        )

        values = st.session_state["single_values"]
        input_unit = st.session_state["single_input_unit"]

        if input_unit == "C":
            values = values + 273.15

        figure = px.histogram(
            x=values,
            nbins=40,
            labels={"x": "Temperature (K)", "count": "Sample count"},
            title="Temperature distribution",
        )

        st.plotly_chart(figure, use_container_width=True)

        export_results = {
            key: value
            for key, value in results.items()
        }

        st.download_button(
            "Download metrics CSV",
            data=pd.DataFrame([export_results]).to_csv(index=False),
            file_name="tui_metrics.csv",
            mime="text/csv",
        )


with battery_tab:
    st.subheader("Fluent battery cell thermal analysis")
    st.caption(
        "Scan a folder containing Fluent .cas.h5 and .dat.h5 files. "
        "This works with files accessible to the Streamlit server (typically your own PC when running locally)."
    )

    folder_value = st.text_input(
        "Simulation folder",
        value=st.session_state.get("battery_folder_path", ""),
        placeholder="Enter a folder path on the Streamlit server",
        help="Enter the folder path on the computer running Streamlit. Do not enter an individual HDF5 filename.",
        key="battery_folder_input",
    )
    recursive_scan = st.checkbox(
        "Include subfolders",
        value=False,
        key="battery_recursive_scan",
    )

    if st.button("Scan simulation folder", type="primary", key="scan_battery_folder"):
        try:
            scan = scan_fluent_folder(folder_value.strip(), recursive=recursive_scan)
            st.session_state["battery_folder_path"] = str(scan["folder"])
            st.session_state["battery_case_files"] = [str(path) for path in scan["case_files"]]
            st.session_state["battery_data_files"] = [str(path) for path in scan["data_files"]]
            st.session_state["battery_file_pairs"] = [
                (str(case_path), str(data_path)) for case_path, data_path in scan["pairs"]
            ]
            st.session_state.pop("battery_pair_choice", None)
            st.session_state.pop("battery_zone_selection", None)
            st.session_state.pop("battery_zones", None)
            st.session_state.pop("battery_cell_results", None)
            st.session_state.pop("battery_pack_results", None)
            st.success(
                f"Found {len(scan['case_files'])} case file(s) and "
                f"{len(scan['data_files'])} data file(s)."
            )
        except (OSError, ValueError) as exc:
            st.error(f"Folder scan failed: {exc}")

    case_files = st.session_state.get("battery_case_files", [])
    data_files = st.session_state.get("battery_data_files", [])
    file_pairs = st.session_state.get("battery_file_pairs", [])

    if st.session_state.get("battery_folder_path"):
        st.caption(f"Current folder: {st.session_state['battery_folder_path']}")

    if not case_files and not data_files:
        st.info("Enter your simulation folder and select **Scan simulation folder**.")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("**Fluent case files**")
            if case_files:
                for item in case_files:
                    path = Path(item)
                    st.write(f"- `{path.name}` · {path.stat().st_size / (1024**2):.1f} MB")
            else:
                st.warning("No .cas.h5 file found.")
        with right:
            st.markdown("**Fluent data files**")
            if data_files:
                for item in data_files:
                    path = Path(item)
                    st.write(f"- `{path.name}` · {path.stat().st_size / (1024**2):.1f} MB")
            else:
                st.warning("No .dat.h5 file found.")

        if case_files and data_files:
            pair_labels = [
                f"{Path(case_path).name}  +  {Path(data_path).name}"
                for case_path, data_path in file_pairs
            ]
            selected_pair_index = st.selectbox(
                "Case/data pair",
                range(len(file_pairs)),
                format_func=lambda index: pair_labels[index],
                key="battery_pair_choice",
                help="A single case/data pair is selected automatically. If multiple pairs exist, verify the matching simulation before proceeding.",
            )
            selected_case, selected_data = file_pairs[selected_pair_index]
            if (
                st.session_state.get("battery_selected_case") != selected_case
                or st.session_state.get("battery_selected_data") != selected_data
            ):
                st.session_state.pop("battery_zones", None)
                st.session_state.pop("battery_cell_results", None)
                st.session_state.pop("battery_pack_results", None)

            if len(file_pairs) > 1:
                st.warning("Multiple possible file pairs were found. Verify that the selected case and data files belong to the same Fluent run.")
            else:
                st.info("One case and one data file were found and paired automatically. Confirm that they belong to the same Fluent run.")

            if st.button("Discover Fluent zones", key="discover_battery_zones"):
                try:
                    discovered = discover_fluent_cell_zones(selected_case)
                    st.session_state["battery_zones"] = discovered
                    st.session_state["battery_selected_case"] = selected_case
                    st.session_state["battery_selected_data"] = selected_data
                    st.session_state.pop("battery_zone_selection", None)
                    st.session_state.pop("battery_cell_results", None)
                    st.session_state.pop("battery_pack_results", None)
                    st.success(f"Discovered {len(discovered)} cell zone(s).")
                except (OSError, ValueError, KeyError) as exc:
                    st.error(f"Zone discovery failed: {exc}")

    discovered = st.session_state.get("battery_zones", [])
    if discovered:
        st.divider()
        st.subheader("Discovered Fluent cell zones")
        zone_table = pd.DataFrame(discovered)
        st.dataframe(
            zone_table[["cell_zone", "zone_id", "min_id", "max_id", "mesh_cells", "suggested"]].rename(
                columns={
                    "cell_zone": "Zone name",
                    "zone_id": "Zone ID",
                    "min_id": "First cell ID",
                    "max_id": "Last cell ID",
                    "mesh_cells": "Mesh cells",
                    "suggested": "Name-based suggestion",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        zone_names = [item["cell_zone"] for item in discovered]
        suggested_names = [item["cell_zone"] for item in discovered if item["suggested"]]
        selected_zones = st.multiselect(
            "Select the regions representing battery cells",
            options=zone_names,
            default=suggested_names,
            key="battery_zone_selection",
            help="Suggestions are based only on zone names. Confirm the physical meaning of each selected zone before analysis.",
        )
        st.caption(f"{len(selected_zones)} of {len(zone_names)} discovered zones selected.")

        if st.button("Analyze selected zones", type="primary", key="analyze_selected_battery_zones"):
            try:
                cell_results, pack_results = analyze_fluent_cell_zones(
                    st.session_state["battery_selected_case"],
                    st.session_state["battery_selected_data"],
                    selected_zones=selected_zones,
                )
                st.session_state["battery_cell_results"] = cell_results
                st.session_state["battery_pack_results"] = pack_results
                st.success(f"Analysis completed for {len(cell_results)} selected zone(s).")
            except (OSError, ValueError, KeyError) as exc:
                st.error(f"Battery analysis failed: {exc}")

    if "battery_cell_results" in st.session_state:
        cells = st.session_state["battery_cell_results"]
        pack = st.session_state["battery_pack_results"]

        st.divider()
        st.subheader("Pack-level summary")
        metric_columns = st.columns(4)
        metric_columns[0].metric("Selected zones", f"{pack['cell_count']}")
        metric_columns[1].metric("Pack TUI", f"{pack['pack_tui']:.6f}")
        metric_columns[2].metric("Cell mean spread", f"{pack['cell_mean_spread_K']:.3f} K")
        metric_columns[3].metric("Maximum temperature", f"{pack['maximum_cell_temperature_K']:.3f} K")

        st.write(
            f"**Hottest selected zone:** {pack['hottest_cell']} ({pack['hottest_cell_mean_K']:.3f} K)  \n"
            f"**Coldest selected zone:** {pack['coldest_cell']} ({pack['coldest_cell_mean_K']:.3f} K)  \n"
            f"**Mean of zone means:** {pack['pack_mean_of_cell_means_K']:.3f} K  \n"
            f"**Standard deviation of zone means:** {pack['std_of_cell_means_K']:.3f} K  \n"
            f"**Mean within-zone standard deviation:** {pack['mean_within_cell_std_K']:.3f} K"
        )

        display_cells = cells.copy()
        display_cells["mean_C"] = display_cells["mean_K"] - 273.15
        display_cells["min_C"] = display_cells["min_K"] - 273.15
        display_cells["max_C"] = display_cells["max_K"] - 273.15
        display_columns = [
            "cell_zone", "zone_id", "sample_count", "mean_C", "min_C",
            "max_C", "std_K", "delta_T_K", "cv_percent", "tui",
        ]
        st.subheader("Per-zone temperature statistics")
        st.dataframe(
            display_cells[display_columns].rename(columns={
                "cell_zone": "Cell zone", "zone_id": "Zone ID",
                "sample_count": "Mesh cells", "mean_C": "Mean (°C)",
                "min_C": "Minimum (°C)", "max_C": "Maximum (°C)",
                "std_K": "Std dev (K)", "delta_T_K": "Temperature spread (K)",
                "cv_percent": "CV (%)", "tui": "TUI",
            }).round(6),
            hide_index=True,
            use_container_width=True,
        )

        mean_figure = px.bar(
            display_cells, x="cell_zone", y="mean_C",
            title="Mean temperature by selected zone",
            labels={"cell_zone": "Cell zone", "mean_C": "Mean temperature (°C)"},
            hover_data=["min_C", "max_C", "std_K", "tui"],
        )
        st.plotly_chart(mean_figure, use_container_width=True)
        max_figure = px.bar(
            display_cells, x="cell_zone", y="max_C",
            title="Maximum temperature by selected zone",
            labels={"cell_zone": "Cell zone", "max_C": "Maximum temperature (°C)"},
        )
        st.plotly_chart(max_figure, use_container_width=True)
        tui_figure = px.bar(
            cells, x="cell_zone", y="tui",
            title="Within-zone temperature uniformity",
            labels={"cell_zone": "Cell zone", "tui": "TUI"},
        )
        st.plotly_chart(tui_figure, use_container_width=True)

        st.download_button(
            "Download per-zone results CSV",
            data=cells.to_csv(index=False),
            file_name="battery_per_zone_temperature_stats.csv",
            mime="text/csv",
            key="download_battery_cells",
        )
        st.download_button(
            "Download pack summary CSV",
            data=pd.DataFrame([pack]).to_csv(index=False),
            file_name="battery_pack_summary.csv",
            mime="text/csv",
            key="download_battery_pack",
        )
        with st.expander("Interpretation of metrics"):
            st.markdown(
                """
                - **Pack TUI:** calculated from the selected zones' mean temperatures; each selected zone has equal weight.
                - **Within-zone TUI:** calculated independently for each selected zone.
                - **Temperature spread:** maximum minus minimum temperature within a zone or across selected zone means.
                - **Maximum temperature:** a separate thermal-limit metric; a high TUI does not guarantee a safe maximum temperature.
                - Temperature statistics are based on cell-centred Fluent temperature values and the zone ID ranges stored in the case file.
                """
            )


with batch_tab:
    uploaded_files = st.file_uploader(
        "Upload one file per CFD case",
        type=["csv", "txt", "dat", "xy", "tsv", "h5", "hdf5"],
        accept_multiple_files=True,
        key="batch_files",
    )

    if uploaded_files:
        cases = {}
        selected_columns = {}
        parse_errors = []

        for uploaded in uploaded_files:
            try:
                dataframe = load_temperature_file(
                    uploaded,
                    uploaded.name,
                )

                cases[uploaded.name] = dataframe

                guessed_column = detect_temperature_column(dataframe)
                names = list(dataframe.columns)

                default_index = (
                    names.index(guessed_column)
                    if guessed_column in names
                    else 0
                )

                selected_columns[uploaded.name] = st.selectbox(
                    f"Temperature column — {uploaded.name}",
                    names,
                    index=default_index,
                    key=f"column_{uploaded.name}",
                )

            except (ValueError, UnicodeError) as exc:
                parse_errors.append(f"{uploaded.name}: {exc}")

        for error in parse_errors:
            st.warning(error)

        if st.button("Analyze all cases", type="primary") and cases:
            try:
                summary = analyze_batch(
                    cases,
                    temperature_columns=selected_columns,
                    unit=unit,
                    include_ratio=include_ratio,
                )

                st.session_state["batch_results"] = summary

            except ValueError as exc:
                st.error(str(exc))

    if "batch_results" in st.session_state:
        summary = st.session_state["batch_results"]

        st.subheader("Ranked case summary")
        st.dataframe(
            summary,
            hide_index=True,
            use_container_width=True,
        )

        tui_figure = px.bar(
            summary,
            x="case",
            y="tui",
            title="Temperature Uniformity Index by case",
            hover_data=["mean_K", "std_K", "delta_T_K", "cv_percent"],
        )

        st.plotly_chart(tui_figure, use_container_width=True)

        spread_figure = px.bar(
            summary,
            x="case",
            y="delta_T_K",
            title="Temperature spread by case",
        )

        st.plotly_chart(spread_figure, use_container_width=True)

        st.download_button(
            "Download batch summary CSV",
            data=summary.to_csv(index=False),
            file_name="tui_batch_summary.csv",
            mime="text/csv",
        )


with guide_tab:
    st.subheader("Preparing CFD data")

    st.markdown("""
    **ANSYS Fluent**
    - Export the intended cell zone or surface temperature data to CSV.
    - Include column headers and verify the temperature units.

    **OpenFOAM / ParaView**
    - Export the selected temperature field to CSV from ParaView.
    - A basic OpenFOAM scalar-field text parser is also available.
    - Confirm the field dimensions and whether values represent Kelvin.

    **For valid comparisons**
    - Use the same physical region and sampling method for each case.
    - Distinguish cell-centred data from point-interpolated data.
    - Review maximum temperature separately from uniformity.
    - Consider volume-weighted metrics for nonuniform meshes.
    """)


st.divider()