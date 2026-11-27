"""Shared fixtures for SPMS tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_ENV_COLUMNS = [
    "timestamp",
    "electricity_price",
    "solar_generation",
    "temperature",
    "wind_speed",
    "voltage",
    "frequency",
    "carbon_intensity",
]


def make_grid_dataframe(n: int = 96, seed: int = 0, **overrides) -> pd.DataFrame:
    """Build a physically plausible hourly grid dataset."""
    rng = np.random.default_rng(seed)
    hours = np.arange(n)
    solar = np.clip(np.sin((hours % 24 - 6) / 12 * np.pi), 0, None) * 12.0
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
            "electricity_price": 8.0 + 10.0 * np.abs(np.sin(hours / 6.0)),
            "solar_generation": solar,
            "temperature": 22.0 + 4.0 * np.sin(hours / 12.0),
            "wind_speed": 3.0 + rng.random(n) * 4.0,
            "voltage": 0.98 + rng.random(n) * 0.04,
            "frequency": 49.9 + rng.random(n) * 0.2,
            "carbon_intensity": 180.0 + rng.random(n) * 80.0,
        }
    )
    for key, value in overrides.items():
        df[key] = value
    return df


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture
def synthetic_csv(tmp_path: Path) -> Path:
    path = tmp_path / "smart_grid_data.csv"
    make_grid_dataframe(120).to_csv(path, index=False)
    return path


@pytest.fixture
def env_with_csv(synthetic_csv: Path, monkeypatch: pytest.MonkeyPatch):
    """SmartGridEnv bound to a temp CSV (does not mutate production data)."""
    import grid_env

    original_read = pd.read_csv

    def _read(path, *args, **kwargs):
        if Path(str(path)).name == "smart_grid_data.csv":
            return original_read(synthetic_csv, *args, **kwargs)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(grid_env.pd, "read_csv", _read)
    return grid_env.SmartGridEnv()
