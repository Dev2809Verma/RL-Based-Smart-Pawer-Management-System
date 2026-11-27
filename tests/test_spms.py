"""Tests for SPMS.py accelerated pipeline (FastDataGenerator / FastGridEnv / policy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import SPMS


@pytest.mark.unit
def test_dummy_data_when_csv_missing(tmp_path: Path):
    gen = SPMS.FastDataGenerator(str(tmp_path / "missing.csv"))
    assert gen.total_steps == 1000
    d, s, p = gen.get_scenario(0)
    assert d > 0 and p > 0
    assert s >= 0


@pytest.mark.unit
def test_get_scenario_wraps_with_modulo(tmp_path: Path):
    csv_path = tmp_path / "smart_grid_data.csv"
    pd.DataFrame(
        {"demand": [1, 2, 3], "solar": [0, 1, 2], "price": [0.1, 0.2, 0.3]}
    ).to_csv(csv_path, index=False)
    gen = SPMS.FastDataGenerator(str(csv_path))
    assert gen.get_scenario(0)[0] == pytest.approx(1)
    assert gen.get_scenario(3)[0] == pytest.approx(1)
    assert gen.get_scenario(4)[1] == pytest.approx(1)


@pytest.mark.unit
def test_real_csv_schema_mismatch_falls_back_to_random(project_root: Path):
    """Production CSV uses electricity_price, not demand/price — silent schema drift."""
    csv_path = project_root / "smart_grid_data.csv"
    if not csv_path.exists():
        pytest.skip("production dataset not present")
    gen = SPMS.FastDataGenerator(str(csv_path))
    assert gen.total_steps == 8760
    assert "demand" not in pd.read_csv(csv_path).columns
    d, s, p = gen.get_scenario(0)
    assert np.isfinite([d, s, p]).all()


@pytest.mark.unit
def test_empty_dataframe_modulo_zero(tmp_path: Path):
    csv_path = tmp_path / "empty.csv"
    pd.DataFrame({"demand": [], "solar": [], "price": []}).to_csv(csv_path, index=False)
    gen = SPMS.FastDataGenerator(str(csv_path))
    assert gen.total_steps == 0
    with pytest.raises(ZeroDivisionError):
        gen.get_scenario(0)


@pytest.mark.unit
def test_fast_env_reset_and_step(tmp_path: Path):
    csv_path = tmp_path / "d.csv"
    pd.DataFrame(
        {"demand": np.ones(50) * 20, "solar": np.ones(50) * 5, "price": np.ones(50) * 0.2}
    ).to_csv(csv_path, index=False)
    env = SPMS.FastGridEnv(SPMS.FastDataGenerator(str(csv_path)))
    state = env.reset()
    assert state.shape == (4,)
    assert state[0] == pytest.approx(0.5)
    next_state, reward, done = env.step(0.0)
    assert next_state.shape == (4,)
    assert np.isfinite(reward)
    assert done is False


@pytest.mark.unit
def test_fast_env_episode_done_at_100(tmp_path: Path):
    csv_path = tmp_path / "d.csv"
    pd.DataFrame(
        {"demand": np.ones(200), "solar": np.ones(200), "price": np.ones(200) * 0.1}
    ).to_csv(csv_path, index=False)
    env = SPMS.FastGridEnv(SPMS.FastDataGenerator(str(csv_path)))
    env.reset()
    done = False
    for i in range(100):
        _, _, done = env.step(0.0)
        if i < 99:
            assert done is False
    assert done is True


@pytest.mark.unit
def test_fast_env_clips_soc(tmp_path: Path):
    csv_path = tmp_path / "d.csv"
    pd.DataFrame(
        {"demand": [10], "solar": [1], "price": [0.2]}
    ).to_csv(csv_path, index=False)
    env = SPMS.FastGridEnv(SPMS.FastDataGenerator(str(csv_path)))
    env.reset()
    for _ in range(20):
        env.step(1.0)
        assert 0.0 <= env.battery_soc <= 1.0
    for _ in range(30):
        env.step(-1.0)
        assert 0.0 <= env.battery_soc <= 1.0


@pytest.mark.unit
def test_fast_env_numpy_action_breaks_reward_comparison(tmp_path: Path):
    csv_path = tmp_path / "d.csv"
    pd.DataFrame({"demand": [10], "solar": [1], "price": [0.2]}).to_csv(csv_path, index=False)
    env = SPMS.FastGridEnv(SPMS.FastDataGenerator(str(csv_path)))
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.array([0.5]))


@pytest.mark.unit
def test_policy_tanh_bounds_and_device():
    policy = SPMS.SmartGridPolicy(4, 16, 1)
    x = torch.randn(5, 4)
    y = policy(x)
    assert y.shape == (5, 1)
    assert torch.all(y >= -1.0) and torch.all(y <= 1.0)


@pytest.mark.unit
def test_device_is_valid_torch_device():
    assert isinstance(SPMS.DEVICE, torch.device)
    assert SPMS.DEVICE.type in {"cpu", "cuda", "mps"}
