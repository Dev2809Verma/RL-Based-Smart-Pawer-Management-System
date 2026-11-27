"""Financial and physics helpers mirrored from SPMS1.py dispatch loop."""

from __future__ import annotations

import numpy as np
import pytest


def baseline_cost(house_load: float, solar: float, price_cents: float) -> float:
    net = max(0.0, house_load - solar)
    return net * (price_cents / 100.0)


def ai_cost(house_load: float, solar: float, action: float, price_cents: float, scale: float = 15.0) -> float:
    battery_kw_flow = action * scale
    net = max(0.0, house_load - solar + battery_kw_flow)
    return net * (price_cents / 100.0)


def pct_savings(net_savings: float, baseline: float) -> float:
    return ((net_savings / baseline) * 100) if baseline > 0 else 0.0


@pytest.mark.unit
def test_baseline_ignores_export_when_solar_exceeds_load():
    assert baseline_cost(5.0, 12.0, 20.0) == 0.0


@pytest.mark.unit
def test_baseline_positive_when_load_exceeds_solar():
    assert baseline_cost(5.0, 2.0, 20.0) == pytest.approx(3.0 * 0.20)


@pytest.mark.unit
def test_charging_increases_grid_draw_vs_baseline():
    load, solar, price, act = 5.0, 1.0, 25.0, 1.0
    assert ai_cost(load, solar, act, price) > baseline_cost(load, solar, price)


@pytest.mark.unit
def test_discharging_can_zero_grid_draw():
    # house 5, solar 1, discharge 15 kW -> net draw 0
    assert ai_cost(5.0, 1.0, -1.0, 30.0) == 0.0


@pytest.mark.unit
def test_zero_baseline_avoids_division_by_zero():
    assert pct_savings(0.0, 0.0) == 0.0
    assert pct_savings(1.0, 0.0) == 0.0
    assert pct_savings(2.0, 10.0) == pytest.approx(20.0)


@pytest.mark.unit
def test_negative_house_load_is_not_guarded_by_ui_but_math_still_finite():
    cost = baseline_cost(-5.0, 0.0, 10.0)
    assert cost == 0.0
    assert np.isfinite(cost)


@pytest.mark.known_bug
def test_house_load_widget_is_not_wired_into_environment(project_root):
    src = (project_root / "SPMS1.py").read_text(encoding="utf-8")
    assert "house_load" in src
    env_src = (project_root / "grid_env.py").read_text(encoding="utf-8")
    if "house_load" not in env_src:
        pytest.xfail("sidebar house_load only affects UI cost math, not SmartGridEnv dynamics")


@pytest.mark.known_bug
def test_price_unit_treated_as_cents_in_ui_but_labelled_dollars(project_root):
    src = (project_root / "SPMS1.py").read_text(encoding="utf-8")
    assert "current_price / 100.0" in src
    assert 'value=f"${current_price:.2f}/kWh"' in src
    pytest.xfail("tariff is displayed as $/kWh while cost math divides by 100 (cents vs dollars)")
