
import numpy as np
import pytest

from tui_analyzer.metrics import calculate_metrics


def test_uniform_field_has_tui_one():
    result = calculate_metrics([300, 300, 300])

    assert result["tui"] == pytest.approx(1.0)
    assert result["std_K"] == pytest.approx(0.0)
    assert result["delta_T_K"] == pytest.approx(0.0)


def test_nonuniform_field_matches_formula():
    temperatures = [300, 310, 320]

    result = calculate_metrics(temperatures)

    mean = np.mean(temperatures)
    standard_deviation = np.std(temperatures, ddof=0)
    expected_tui = 1 / (1 + standard_deviation / mean)

    assert result["mean_K"] == pytest.approx(mean)
    assert result["std_K"] == pytest.approx(standard_deviation)
    assert result["tui"] == pytest.approx(expected_tui)
    assert result["delta_T_K"] == pytest.approx(20.0)


def test_celsius_conversion():
    result = calculate_metrics([20, 20], unit="C")

    assert result["mean_K"] == pytest.approx(293.15)
    assert result["tui"] == pytest.approx(1.0)


def test_invalid_values_are_rejected():
    with pytest.raises(ValueError):
        calculate_metrics([300, float("nan")])

    with pytest.raises(ValueError):
        calculate_metrics([])

    with pytest.raises(ValueError):
        calculate_metrics([-1], unit="K")


def test_ratio_can_be_disabled():
    result = calculate_metrics([300, 310], include_ratio=False)

    assert "min_max_ratio" not in result
