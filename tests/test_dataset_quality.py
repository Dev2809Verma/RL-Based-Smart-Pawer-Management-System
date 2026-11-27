"""Dataset quality and observation-space contract tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def production_df(project_root: Path):
    path = project_root / "smart_grid_data.csv"
    if not path.exists():
        pytest.skip("smart_grid_data.csv missing")
    return pd.read_csv(path)


@pytest.mark.unit
def test_expected_year_of_hourly_rows(production_df):
    assert len(production_df) == 365 * 24


@pytest.mark.unit
def test_required_columns_present(production_df):
    required = {
        "timestamp",
        "electricity_price",
        "solar_generation",
        "temperature",
        "wind_speed",
        "voltage",
        "frequency",
        "carbon_intensity",
    }
    assert required.issubset(set(production_df.columns))


@pytest.mark.unit
def test_no_nulls(production_df):
    assert production_df.isna().sum().sum() == 0


@pytest.mark.unit
def test_prices_and_solar_non_negative(production_df):
    assert (production_df["electricity_price"] >= 0).all()
    assert (production_df["solar_generation"] >= 0).all()


@pytest.mark.unit
def test_timestamps_parse_and_are_hourly(production_df):
    ts = pd.to_datetime(production_df["timestamp"])
    assert ts.is_monotonic_increasing
    deltas = ts.diff().dropna().dt.total_seconds()
    assert np.allclose(deltas.unique(), 3600.0)


@pytest.mark.known_bug
def test_dataset_violates_gym_observation_bounds(production_df):
    """SmartGridEnv Box high/low are tighter than the CSV actually contains."""
    violations = {
        "wind_speed_neg": int((production_df["wind_speed"] < 0).sum()),
        "carbon_neg": int((production_df["carbon_intensity"] < 0).sum()),
        "voltage_low": int((production_df["voltage"] < 0.9).sum()),
        "voltage_high": int((production_df["voltage"] > 1.1).sum()),
        "freq_low": int((production_df["frequency"] < 49.0).sum()),
        "freq_high": int((production_df["frequency"] > 51.0).sum()),
        "temp_high": int((production_df["temperature"] > 40.0).sum()),
    }
    if any(violations.values()):
        pytest.xfail(f"CSV values fall outside observation_space: {violations}")
