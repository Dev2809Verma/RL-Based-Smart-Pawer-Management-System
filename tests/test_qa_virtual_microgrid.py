import pytest
from fastapi.testclient import TestClient
from api_server import app

client = TestClient(app)

# ---------- Happy Path Tests ----------

def test_root_endpoint():
    response = client.get('/')
    assert response.status_code == 200
    json = response.json()
    assert json["system"] == "Smart Power Management System (SPMS)"
    assert json["status"] == "OPERATIONAL"

def test_health_endpoint():
    response = client.get('/api/health')
    assert response.status_code == 200
    data = response.json()
    # basic sanity checks
    assert "grid_frequency_hz" in data
    assert isinstance(data["grid_frequency_hz"], (int, float))
    assert isinstance(data["battery_soh_pct"], (int, float))

def test_telemetry_endpoint():
    response = client.get('/api/telemetry')
    assert response.status_code == 200
    data = response.json()
    # ensure required keys exist and have correct types
    required = ["frequency_hz", "rocof_hz_s", "total_losses_kw", "voltage_violations",
                "bus_voltages_pu", "line_loading_pct", "battery"]
    for key in required:
        assert key in data
    assert isinstance(data["battery"]["soh_pct"], (int, float))

def test_forecast_default():
    response = client.get('/api/forecast')
    assert response.status_code == 200
    data = response.json()
    # horizon should be 24 values (0‑23 hours)
    assert len(data["horizon_hours"]) == 24
    for key in ["solar_forecast_kw", "price_forecast_usd", "load_forecast_kw"]:
        assert isinstance(data[key], list)
        assert len(data[key]) == 24

def test_dispatch_valid_payload():
    payload = {
        "bess_kw": 5.0,
        "curtail_ratio": 0.1,
        "v2g_kw": 2.0,
        "peaker_kw": 3.0,
        "volt_var_q": 1.0,
    }
    response = client.post('/api/dispatch', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "DISPATCH_EXECUTED"
    # basic sanity of nested structures
    assert "power_flow" in data and isinstance(data["power_flow"]["bus_voltages"], list)

# ---------- Edge Cases / Invalid Inputs ----------

def test_dispatch_invalid_bess_kw():
    # BESS kw outside the allowed range (-15 to 15)
    payload = {
        "bess_kw": 20.0,  # too high
        "curtail_ratio": 0.0,
        "v2g_kw": 0.0,
        "peaker_kw": 0.0,
        "volt_var_q": 0.0,
    }
    response = client.post('/api/dispatch', json=payload)
    # FastAPI should reject with 422 validation error
    assert response.status_code == 422
    assert "bess_kw" in response.text

def test_dispatch_invalid_curtail_ratio():
    payload = {
        "bess_kw": 0.0,
        "curtail_ratio": 0.5,  # exceeds max 0.30
        "v2g_kw": 0.0,
        "peaker_kw": 0.0,
        "volt_var_q": 0.0,
    }
    response = client.post('/api/dispatch', json=payload)
    assert response.status_code == 422
    assert "curtail_ratio" in response.text

def test_forecast_invalid_step_idx_negative():
    response = client.get('/api/forecast?step_idx=-1')
    # assume the server will coerce or still return a forecast – check for 200
    assert response.status_code == 200
    data = response.json()
    assert len(data["horizon_hours"]) == 24

def test_forecast_invalid_step_idx_large():
    # Very large step index – should still produce a forecast (implementation may wrap)
    response = client.get('/api/forecast?step_idx=100000')
    assert response.status_code == 200
    data = response.json()
    assert len(data["horizon_hours"]) == 24

# ---------- Boundary Conditions ----------

def test_dispatch_boundary_zero_values():
    payload = {
        "bess_kw": 0.0,
        "curtail_ratio": 0.0,
        "v2g_kw": 0.0,
        "peaker_kw": 0.0,
        "volt_var_q": 0.0,
    }
    response = client.post('/api/dispatch', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "DISPATCH_EXECUTED"

def test_dispatch_boundary_limits():
    payload = {
        "bess_kw": -15.0,
        "curtail_ratio": 0.30,
        "v2g_kw": -11.0,
        "peaker_kw": 20.0,
        "volt_var_q": -5.0,
    }
    response = client.post('/api/dispatch', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "DISPATCH_EXECUTED"
