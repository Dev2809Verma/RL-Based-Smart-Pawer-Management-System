"""Tests for data_generator.py enrichment pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data_generator
from tests.conftest import make_grid_dataframe


@pytest.mark.unit
def test_main_adds_missing_columns_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    csv_path = tmp_path / "smart_grid_data.csv"
    base = make_grid_dataframe(40).drop(
        columns=["voltage", "frequency", "carbon_intensity"]
    )
    base.to_csv(csv_path, index=False)
    monkeypatch.setattr(data_generator, "CSV_PATH", str(csv_path))
    data_generator.main()
    out = pd.read_csv(csv_path)
    for col in ("voltage", "frequency", "carbon_intensity", "temperature", "wind_speed"):
        assert col in out.columns
    assert len(out) == 40


@pytest.mark.unit
def test_main_does_not_overwrite_existing_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    csv_path = tmp_path / "smart_grid_data.csv"
    df = make_grid_dataframe(20)
    df["voltage"] = 1.234
    df.to_csv(csv_path, index=False)
    monkeypatch.setattr(data_generator, "CSV_PATH", str(csv_path))
    data_generator.main()
    out = pd.read_csv(csv_path)
    assert np.allclose(out["voltage"], 1.234)


@pytest.mark.unit
def test_missing_source_file_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(data_generator, "CSV_PATH", str(tmp_path / "nope.csv"))
    with pytest.raises(FileNotFoundError):
        data_generator.main()


@pytest.mark.known_bug
def test_synthetic_features_are_not_clamped_to_physical_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    csv_path = tmp_path / "smart_grid_data.csv"
    pd.DataFrame({"electricity_price": np.ones(5000), "solar_generation": np.zeros(5000)}).to_csv(
        csv_path, index=False
    )
    monkeypatch.setattr(data_generator, "CSV_PATH", str(csv_path))
    np.random.seed(0)
    data_generator.main()
    out = pd.read_csv(csv_path)
    has_invalid = (
        (out["wind_speed"] < 0).any()
        or (out["voltage"] < 0.9).any()
        or (out["voltage"] > 1.1).any()
        or (out["carbon_intensity"] < 0).any()
    )
    if has_invalid:
        pytest.xfail("synthetic generators use unbounded Gaussians (negative wind/carbon observed)")
