
"""Input readers for CFD temperature exports."""

import io
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


TEMPERATURE_HINTS = (
    "temperature",
    "temp",
    "static temperature",
    "static-temperature",
    "total temperature",
    "wall temperature",
)


def detect_temperature_column(
    dataframe: pd.DataFrame,
) -> str | None:
    """Guess the temperature column from its name."""
    for column in dataframe.columns:
        name = str(column).strip().lower().replace("_", " ")

        if any(hint in name for hint in TEMPERATURE_HINTS):
            return column

    numeric_columns = [
        column
        for column in dataframe.columns
        if pd.to_numeric(
            dataframe[column], errors="coerce"
        ).notna().any()
    ]

    if len(numeric_columns) == 1:
        return numeric_columns[0]

    return None


def _read_openfoam_scalar(text: str) -> pd.DataFrame | None:
    """Read a basic uniform or nonuniform OpenFOAM scalar field."""
    match = re.search(r"\binternalField\s+", text)

    if not match:
        return None

    field_text = text[match.end():]

    uniform = re.match(
        r"uniform\s+([-+]?(?:\d+\.?\d*|\.\d+)"
        r"(?:[eE][-+]?\d+)?)",
        field_text,
    )

    if uniform:
        return pd.DataFrame({"T": [float(uniform.group(1))]})

    nonuniform = re.match(
        r"nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;",
        field_text,
        flags=re.DOTALL,
    )

    if nonuniform:
        expected_count = int(nonuniform.group(1))
        values = np.fromstring(nonuniform.group(2), sep=" ")

        if values.size != expected_count:
            raise ValueError(
                f"Expected {expected_count} scalar values, "
                f"but parsed {values.size}."
            )

        return pd.DataFrame({"T": values})

    return None


def load_temperature_file(
    file_object,
    filename: str | None = None,
) -> pd.DataFrame:
    """Load a CSV, delimited text export, or basic OpenFOAM field."""
    name = filename or getattr(file_object, "name", "data.csv")

    suffix = Path(name).suffix.lower()

    # Read the Fluent HDF5 temperature field directly.
    if suffix in {".h5", ".hdf5"}:
        if isinstance(file_object, bytes):
            source_file = io.BytesIO(file_object)
        else:
            source_file = file_object
            source_file.seek(0)

        dataset_path = "results/1/phase-1/cells/SV_T/1"

        try:
            with h5py.File(source_file, "r") as h5:
                if dataset_path not in h5:
                    raise ValueError(
                        "The expected Fluent temperature dataset was not "
                        f"found: {dataset_path}. This file may use a "
                        "different HDF5 structure."
                    )

                dataset = h5[dataset_path]

                if dataset.ndim != 1:
                    raise ValueError(
                        "The Fluent temperature dataset must be one-dimensional."
                    )

                # Read in chunks to avoid loading the entire field at once.
                values = []
                chunk_size = 100_000

                for start in range(0, dataset.shape[0], chunk_size):
                    values.extend(
                        dataset[start:start + chunk_size].tolist()
                    )

                temperatures = np.asarray(values, dtype=float)

        except OSError as exc:
            raise ValueError(
                "Could not open this file as a valid HDF5 file."
            ) from exc
        finally:
            if not isinstance(file_object, bytes):
                file_object.seek(0)

        return pd.DataFrame({"Temperature [K]": temperatures})

    if isinstance(file_object, bytes):
        raw = file_object
    else:
        file_object.seek(0)
        raw = file_object.read()
        file_object.seek(0)

    text = raw.decode("utf-8-sig", errors="replace")

    foam_data = _read_openfoam_scalar(text)

    if foam_data is not None:
        return foam_data

    suffix = Path(name).suffix.lower()

    if suffix not in {".csv", ".txt", ".dat", ".xy", ".tsv"}:
        raise ValueError(f"Unsupported file extension: {suffix}")

    if suffix == ".tsv":
        separators = ["\t"]
    elif suffix == ".csv":
        separators = [",", ";", None]
    else:
        separators = [None, ",", "\t", ";"]

    last_error = None

    for separator in separators:
        try:
            dataframe = pd.read_csv(
                io.StringIO(text),
                sep=separator,
                engine="python",
                comment="#",
            )

            dataframe = dataframe.dropna(how="all")
            dataframe = dataframe.dropna(axis=1, how="all")

            if not dataframe.empty and not dataframe.columns.empty:
                return dataframe

        except (ValueError, pd.errors.ParserError) as exc:
            last_error = exc

    raise ValueError(
        f"Could not parse {name}. Check its delimiter and header."
    ) from last_error
