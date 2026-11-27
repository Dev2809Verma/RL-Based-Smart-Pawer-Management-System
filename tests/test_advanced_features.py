"""
tests/test_advanced_features.py — Comprehensive tests for all enterprise microgrid upgrades:
  1. Battery Degradation & Thermal Physics
  2. Safe-RL Lagrangian Constraints
  3. Rolling Lookahead Forecaster
  4. Building Thermal TCL & Smart EV Fleet V2G
  5. Enterprise FastAPI Server Endpoints
"""

import pytest
import numpy as np
from fastapi.testclient import TestClient

from battery_degradation import ElectrochemicalBatteryModel
from safe_rl import PPOLagrangianManager
from forecaster import MicrogridForecaster
from smart_loads import BuildingThermalModel, SmartEVFleetCoordinator
from api_server import app


class TestBatteryDegradation:
    def test_battery_thermal_heating(self):
        battery = ElectrochemicalBatteryModel(initial_soh=100.0, nominal_cell_temp_c=25.0)
        # Heavy continuous discharge
        for _ in range(3):
            state = battery.step(power_kw=15.0, dt_hours=1.0, ambient_temp_c=25.0, current_soc=0.5)

        assert state.temperature_c > 25.0
        assert state.health_soh_pct < 100.0
        assert state.internal_resistance_ohm >= 0.045
        assert state.degradation_cost_usd > 0.0

    def test_calendar_vs_cycling_aging(self):
        battery_idle = ElectrochemicalBatteryModel(initial_soh=100.0)
        battery_cycling = ElectrochemicalBatteryModel(initial_soh=100.0)

        # Idle battery over 24h
        idle_state = battery_idle.step(power_kw=0.0, dt_hours=24.0, ambient_temp_c=25.0)
        # Active cycling battery over 24h (24 x 1h at 12kW)
        for _ in range(24):
            cycle_state = battery_cycling.step(power_kw=12.0, dt_hours=1.0, ambient_temp_c=25.0)

        # Cycling should induce significantly higher capacity fade
        assert cycle_state.health_soh_pct < idle_state.health_soh_pct
        assert cycle_state.cumulative_throughput_kwh > idle_state.cumulative_throughput_kwh


class TestSafeRLLagrangian:
    def test_lagrangian_dual_updates(self):
        manager = PPOLagrangianManager(
            cost_limits={"voltage": 0.2, "thermal": 1.0, "aging": 0.5},
            dual_lr=0.1
        )
        init_lambda_v = manager.lambdas["voltage"]

        # Step with heavy violations
        loading = np.array([125.0, 90.0, 80.0, 70.0])
        penalty, metrics = manager.compute_step_penalty(voltage_violations=2, line_loading_pct=loading, degradation_cost=1.2)
        assert penalty > 0.0
        assert metrics.voltage_violations == 2.0
        assert metrics.thermal_overload_pct == 25.0

        # Update multipliers via dual gradient ascent
        updated = manager.update_lagrange_multipliers()
        # Since mean cost (2.0) > limit (0.2), lambda_voltage should increase
        assert updated["voltage"] > init_lambda_v

    def test_lagrange_non_negativity(self):
        manager = PPOLagrangianManager()
        # Step with zero violations
        loading = np.array([50.0, 40.0])
        manager.compute_step_penalty(voltage_violations=0, line_loading_pct=loading, degradation_cost=0.0)
        # Multiple updates with zero costs should not drive lambda below 0
        for _ in range(10):
            updated = manager.update_lagrange_multipliers()
        for k in updated:
            assert updated[k] >= 0.0


class TestForecaster:
    def test_forecast_horizon_validity(self):
        forecaster = MicrogridForecaster()
        h = forecaster.predict_24h(current_step_idx=100)

        assert len(h.hours_ahead) == 24
        assert len(h.solar_mean) == 24
        assert len(h.price_mean) == 24
        assert len(h.load_mean) == 24

        assert np.all(h.solar_mean >= 0.0)
        assert np.all(h.price_mean > 0.0)
        assert np.all(h.load_mean > 0.0)
        # Uncertainty std dev should be positive
        assert np.all(h.solar_std > 0.0)
        assert np.all(h.load_std > 0.0)


class TestSmartLoads:
    def test_building_thermal_cooling(self):
        bldg = BuildingThermalModel(setpoint_c=22.0)
        # Ambient is hot (32°C), HVAC runs at 4 kW
        state = bldg.step(hvac_power_kw=4.0, ambient_temp_c=32.0, dt_hours=2.0)
        assert 18.0 <= state.indoor_temp_c <= 30.0

    def test_smart_ev_mobility_deadline(self):
        fleet = SmartEVFleetCoordinator(fleet_size=3)
        # Simulate overnight charging approaching 07:00 departure
        for h in range(1, 9):
            states = fleet.step(hour_of_day=h, requested_v2g_kw=-5.0)

        # Confirm all EVs retain safe mobility SoC (> 40%)
        for s in states:
            assert s.soc >= 0.40


class TestFastApiEndpoints:
    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_root_and_health(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["status"] == "OPERATIONAL"

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        data = r_health.json()
        assert data["status"] == "HEALTHY"
        assert data["grid_frequency_hz"] == 50.0

    def test_telemetry_endpoint(self, client):
        r = client.get("/api/telemetry")
        assert r.status_code == 200
        data = r.json()
        assert "bus_voltages_pu" in data
        assert len(data["bus_voltages_pu"]) == 5
        assert "battery" in data

    def test_dispatch_endpoint(self, client):
        payload = {
            "bess_kw": 5.0,
            "curtail_ratio": 0.10,
            "v2g_kw": 2.0,
            "peaker_kw": 0.0,
            "volt_var_q": 1.0
        }
        r = client.post("/api/dispatch", json=payload)
        assert r.status_code == 200
        res = r.json()
        assert res["status"] == "DISPATCH_EXECUTED"
        assert res["power_flow"]["converged"] is True

    def test_forecast_endpoint(self, client):
        r = client.get("/api/forecast?step_idx=50")
        assert r.status_code == 200
        data = r.json()
        assert len(data["horizon_hours"]) == 24
        assert len(data["solar_forecast_kw"]) == 24
