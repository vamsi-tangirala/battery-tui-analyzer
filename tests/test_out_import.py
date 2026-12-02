"""Regression tests for Fluent report-file .out support."""
from pathlib import Path
import io
import pytest
from tui_analyzer.io import load_temperature_file, detect_temperature_column


def test_fluent_out_report():
    content = ('"max-batt-temp-rfile"\n'
               '"Time Step" "max-batt-temp etc.."\n'
               '("Time Step" "max-batt-temp(cell__1)" "max-batt-temp(cell__2)" "flow-time")\n'
               '0 298.15 298.15 0\n'
               '1 299.1 300.2 0.1\n')
    frame = load_temperature_file(io.BytesIO(content.encode()), 'report.out')
    assert frame.shape == (2, 4)
    assert frame['max-batt-temp(cell__2)'].iloc[-1] == pytest.approx(300.2)
    assert detect_temperature_column(frame) == 'max-batt-temp(cell__1)'


def test_out_rejects_misaligned_rows():
    content = '("Time Step" "max-batt-temp(cell__1)" "flow-time")\n0 298.15\n'
    with pytest.raises(ValueError, match='missing or misaligned'):
        load_temperature_file(io.BytesIO(content.encode()), 'report.out')
