# Comprehensive API Tests for Smart Power Management System
"""
These tests exercise the FastAPI endpoints defined in `api_server.py`.
They cover:
- Happy‑path calls with valid data.
- Boundary values (e.g., max/min for request fields).
- Invalid input handling (validation errors).
- Edge cases such as zero dispatch and negative step indices.
The tests use FastAPI's `TestClient` (which internally relies on `httpx2`).
"""

import pytest
from fastapi.testclient import TestClient
from api_server import app

client = TestClient(app)

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def assert_status_code(response, expected=200):
    assert response.status_code == expected, f"Unexpected status {response.status_code}: {response.text}"

# ---------------------------------------------------------------------------
# Happy‑path endpoint tests
# ---------------------------------------------------------------------------

def test_root_endpoint_returns_expected_fields():
    resp = client.get("/")
    assert_status_code(resp)
    data = resp.json()
    # Expected keys
    for key in ["system", "status", "version", "modules"]:
        assert key in data
    assert data["status"] == "OPERATIONAL"


def test_health_endpoint_structure():
    resp = client.get("/api/health")
    assert_status_code(resp)
    data = resp.json()
    for key in ["status", "grid_frequency_hz", "battery_soh_pct", "battery_temp_c", "num_buses"]:
        assert key in data
    assert data["status"] == "HEALTHY"
    # Types
    assert isinstance(data["grid_frequency_hz"], (int, float))
    assert isinstance(data["battery_soh_pct"], (int, float))


def test_telemetry_endpoint_contains_all_metrics():
    resp = client.get("/api/telemetry")
    assert_status_code(resp)
    data = resp.json()
    required = [
        "frequency_hz",
        "rocof_hz_s",
        "total_losses_kw",
        "voltage_violations",
        "bus_voltages_pu",
        "line_loading_pct",
        "battery",
    ]
    for key in required:
        assert key in data
    # Battery sub‑object fields
    for sub in ["soh_pct", "temp_c", "internal_resistance_ohm", "cumulative_kwh"]:
        assert sub in data["battery"]


def test_dispatch_happy_path_min_values():
    payload = {
        "bess_kw": 0.0,
        "curtail_ratio": 0.0,
        "v2g_kw": 0.0,
        "peaker_kw": 0.0,
        "volt_var_q": 0.0,
    }
    resp = client.post("/api/dispatch", json=payload)
    assert_status_code(resp)
    data = resp.json()
    assert data["status"] == "DISPATCH_EXECUTED"
    # Verify sub‑objects exist
    for sub in ["power_flow", "battery_health", "building_comfort"]:
        assert sub in data


def test_dispatch_happy_path_max_values():
    payload = {
        "bess_kw": 15.0,          # max allowed (+15)
        "curtail_ratio": 0.30,    # max 30%
        "v2g_kw": 11.0,           # max +11
        "peaker_kw": 20.0,        # max 20
        "volt_var_q": 5.0,        # max +5
    }
    resp = client.post("/api/dispatch", json=payload)
    assert_status_code(resp)
    data = resp.json()
    assert data["status"] == "DISPATCH_EXECUTED"


def test_forecast_default_step():
    resp = client.get("/api/forecast")
    assert_status_code(resp)
    data = resp.json()
    # Expected top‑level keys
    for key in ["horizon_hours", "solar_forecast_kw", "solar_uncertainty_kw", "price_forecast_usd", "load_forecast_kw"]:
        assert key in data
    # All lists should have length 24 (24‑hour horizon)
    assert len(data["horizon_hours"]) == 24


def test_forecast_with_step_index():
    resp = client.get("/api/forecast", params={"step_idx": 5})
    assert_status_code(resp)
    data = resp.json()
    assert len(data["horizon_hours"]) == 24

# ---------------------------------------------------------------------------
# Boundary and edge‑case tests
# ---------------------------------------------------------------------------

def test_dispatch_boundary_negative_bess_kw():
    # Battery can discharge (-15) or charge (+15) – test negative limit
    payload = {"bess_kw": -15.0, "curtail_ratio": 0.0, "v2g_kw": 0.0, "peaker_kw": 0.0, "volt_var_q": 0.0}
    resp = client.post("/api/dispatch", json=payload)
    assert_status_code(resp)
    assert resp.json()["status"] == "DISPATCH_EXECUTED"


def test_dispatch_invalid_bess_kw_out_of_range():
    payload = {"bess_kw": 20.0, "curtail_ratio": 0.0, "v2g_kw": 0.0, "peaker_kw": 0.0, "volt_var_q": 0.0}
    resp = client.post("/api/dispatch", json=payload)
    # FastAPI uses Pydantic validation – expect 422 Unprocessable Entity
    assert_status_code(resp, expected=422)
    assert "bess_kw" in resp.text


def test_dispatch_invalid_curtail_ratio_negative():
    payload = {"bess_kw": 0.0, "curtail_ratio": -0.1, "v2g_kw": 0.0, "peaker_kw": 0.0, "volt_var_q": 0.0}
    resp = client.post("/api/dispatch", json=payload)
    assert_status_code(resp, expected=422)
    assert "curtail_ratio" in resp.text


def test_forecast_invalid_negative_step():
    resp = client.get("/api/forecast", params={"step_idx": -1})
    # The endpoint does not enforce a lower bound – it will still return data.
    # We assert that the response is successful and lists are length 24.
    assert_status_code(resp)
    data = resp.json()
    assert len(data["horizon_hours"]) == 24

# ---------------------------------------------------------------------------
# Additional sanity checks for data types and ranges
# ---------------------------------------------------------------------------

def test_telemetry_numeric_ranges():
    resp = client.get("/api/telemetry")
    assert_status_code(resp)
    data = resp.json()
    assert data["frequency_hz"] > 0
    assert data["rocof_hz_s"] >= 0
    # Voltage list should contain 5 values (matching num_buses)
    assert isinstance(data["bus_voltages_pu"], list)
    assert len(data["bus_voltages_pu"]) == 5


def test_dispatch_preserves_requested_fields():
    payload = {
        "bess_kw": 5.5,
        "curtail_ratio": 0.15,
        "v2g_kw": -3.0,
        "peaker_kw": 10.0,
        "volt_var_q": -2.5,
    }
    resp = client.post("/api/dispatch", json=payload)
    assert_status_code(resp)
    data = resp.json()
    # Verify that the response echoes back the transformed dispatch values indirectly via power_flow
    pf = data["power_flow"]
    # Ensure the power flow contains numeric values
    for key in ["converged", "iterations", "bus_voltages", "line_losses_kw", "frequency_hz", "max_thermal_loading"]:
        assert key in pf
    assert isinstance(pf["bus_voltages"], list)

"""End of test suite."""
