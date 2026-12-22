import matplotlib
import numpy as np
import pandas as pd
import pytest

from scintkit.plotting import individual_summary_plot

matplotlib.use("Agg")


def _lvl3(minutes):
    columns = {f"{name}_{i}": 0.1 for name in ("s4", "sigma_phi") for i in (1, 2)}
    flags = {f"{name}_quality_flag_{i}": 0 for name in ("s4", "sigma_phi") for i in (1, 2)}
    return pd.DataFrame({"datetime": pd.date_range("2024-01-01", periods=minutes, freq="min"), "prn": "G01",
                         "elev": 45.0, "tec_cph12": np.arange(minutes) * 0.1, **columns, **flags})


def test_a_single_4_hour_file_can_be_plotted_with_a_lower_limit():
    with pytest.raises(ValueError, match="min_valid_s4"):
        individual_summary_plot(_lvl3(240))
    fig, axes = individual_summary_plot(_lvl3(240), min_valid_s4=100)
    assert len(axes) == 1
    matplotlib.pyplot.close(fig)
