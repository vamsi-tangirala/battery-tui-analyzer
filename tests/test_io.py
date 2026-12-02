
import pandas as pd
import pytest

from tui_analyzer.io import (
    detect_temperature_column,
    load_temperature_file,
)


def test_detect_temperature_column():
    dataframe = pd.DataFrame({
        "x-coordinate": [0, 1],
        "Static Temperature": [300, 310],
    })

    assert detect_temperature_column(dataframe) == "Static Temperature"


def test_load_csv():
    content = (
        "Cell,Temperature [K]\n"
        "1,300\n"
        "2,310\n"
    ).encode()

    dataframe = load_temperature_file(content, "sample.csv")

    assert list(dataframe.columns) == ["Cell", "Temperature [K]"]
    assert dataframe["Temperature [K]"].tolist() == [300, 310]


def test_load_openfoam_nonuniform_scalar():
    content = b"""
    FoamFile { class volScalarField; object T; }
    dimensions [0 0 0 1 0 0 0];
    internalField nonuniform List<scalar>
    3
    (
    300
    301
    302
    );
    boundaryField {}
    """

    dataframe = load_temperature_file(content, "T")

    assert dataframe["T"].tolist() == [300, 301, 302]


def test_temperature_column_is_not_guessed_from_coordinates():
    dataframe = pd.DataFrame({
        "x": [0, 1],
        "y": [0, 1],
        "z": [0, 1],
    })

    assert detect_temperature_column(dataframe) is None
