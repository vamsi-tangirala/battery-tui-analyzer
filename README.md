# Temperature Uniformity Index (TUI) Analyzer

A Python-based thermal analysis application built with Streamlit for evaluating temperature uniformity in Computational Fluid Dynamics (CFD) simulations.

The application supports temperature-field analysis, comparison of multiple simulation cases, and cell-level thermal evaluation of battery packs using ANSYS Fluent results.

## Features

- **Single-case analysis:** Calculate temperature statistics and TUI from CSV, text, and supported HDF5 exports.
- **Batch comparison:** Compare temperature distributions across multiple CFD simulations.
- **Battery thermal analysis:** Analyze individual battery-cell zones from Fluent `.cas.h5` and `.dat.h5` files.
- **Automatic file discovery:** Identify Fluent case and data files within a local simulation directory.
- **Dynamic cell-zone detection:** Discover and select Fluent cell zones without requiring a predefined battery configuration.
- **Thermal visualization:** Generate temperature distribution plots and per-zone comparisons.
- **Results export:** Download calculated statistics and summaries as CSV files.
- **OpenFOAM support:** Import basic OpenFOAM scalar-field text data.

## Installation

### Requirements

- Python 3.10 or later
- Windows, Linux, or macOS
- Dependencies defined in `pyproject.toml`

### Setup

Clone the repository:

```bash
git clone https://github.com/vamsi-tangirala/battery-tui-analyzer.git
cd battery-tui-analyzer
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and development dependencies:

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Running the Application

Launch Streamlit:

```powershell
streamlit run app.py
```

The application opens in your default web browser.

## Supported Analysis Workflows

### 1. Single-Case Analysis

Upload a supported CFD temperature export, select the temperature column and input units, and calculate the temperature uniformity metrics.

Results include TUI, mean temperature, standard deviation, temperature spread, and coefficient of variation.

### 2. Battery Cell Thermal Analysis

1. Open the **Battery cell analysis** tab.
2. Enter the local directory containing Fluent `.cas.h5` and `.dat.h5` files.
3. Select **Scan simulation folder**.
4. Verify the detected case/data pair.
5. Select **Discover Fluent zones**.
6. Choose the zones corresponding to physical battery cells.
7. Select **Analyze selected zones**.
8. Review the pack-level and per-zone results and export the CSV reports.

**Note:** Zone-name suggestions are heuristic. Users must verify that selected zones correspond to battery cells rather than coolant, enclosure, or other regions.

Each selected Fluent cell zone is analyzed independently. Combining multiple mesh zones into one physical battery cell is not currently supported.

### 3. Batch Comparison

Upload multiple supported temperature datasets and calculate their respective thermal metrics.

Compare the results using tables and plots to identify differences in temperature uniformity between simulation cases.

## Temperature Uniformity Index

The Temperature Uniformity Index is defined as:

\[
TUI = \frac{1}{1+\frac{\sigma_T}{\overline{T}}}
\]

Where:

- \(\sigma_T\) = Standard deviation of temperature
- \(\overline{T}\) = Mean absolute temperature in Kelvin

A TUI closer to 1 indicates a more uniform temperature distribution.

For pack-level analysis, TUI is calculated from the mean temperatures of the selected cell zones, with equal weighting assigned to each zone.

**Important:** TUI evaluates temperature uniformity, not absolute thermal safety. Maximum temperatures and allowable operating limits must be evaluated separately.

## Fluent HDF5 Compatibility

The current direct Fluent reader expects the temperature dataset at:

```text
/results/1/phase-1/cells/SV_T/1
```

And cell-zone metadata at:

```text
/meshes/1/cells/zoneTopology
```

Other Fluent versions or export layouts may require additional parser support.

### Large Simulation Files

The battery analysis workflow reads Fluent files directly from the local filesystem rather than uploading them through the browser.

This workflow requires the files to be accessible to the computer running Streamlit. On hosted deployments, local directory paths on a visitor's computer are not accessible to the remote server.

## Testing

Run the test suite:

```powershell
python -m pytest -q
```

## Current Limitations

- The direct Fluent reader supports specific HDF5 dataset layouts.
- Physical battery cells represented by multiple Fluent zones require additional grouping functionality.
- The current pack-level TUI uses equal weighting of selected zone means.
- Volume-weighted thermal metrics are not yet implemented.
- Local folder scanning requires filesystem access on the machine running the application.

## Authors

- **Vamsi Krishna Tangirala**
- **Asmi Dhar**

## Project Status

Under active development. Future improvements may include broader Fluent HDF5 compatibility, physical cell grouping, and volume-weighted thermal analysis.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Vamsi Krishna Tangirala and Asmi Dhar.
