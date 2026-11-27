"""
api_server.py — Enterprise FastAPI Microgrid Dispatch & SCADA Integration Service.

Provides industrial REST API endpoints for:
  - Real-time AC Power Flow & IEEE 5-Bus Telemetry
  - Decentralized Multi-Agent Dispatch Setpoints
  - Electrochemical Battery SOH & Thermal Health Tracking
  - Smart EV Fleet V2G & Building Thermal Demand Response
  - 24-Hour Probabilistic Rolling Forecasts
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import numpy as np

from grid_physics import IEEEMicrogridPhysics
from battery_degradation import ElectrochemicalBatteryModel
from marl_env import MultiAgentMicrogridEnv
from forecaster import MicrogridForecaster
from smart_loads import BuildingThermalModel, SmartEVFleetCoordinator


app = FastAPI(
    title="Smart Power Management System — Enterprise Microgrid API",
    version="2.0.0",
    description="High-fidelity IEEE AC Power Flow, Multi-Agent RL, and SCADA Dispatch Engine"
)

# Core singletons
physics_solver = IEEEMicrogridPhysics()
battery_model = ElectrochemicalBatteryModel()
marl_env = MultiAgentMicrogridEnv()
forecaster = MicrogridForecaster()
building_thermal = BuildingThermalModel()
ev_coordinator = SmartEVFleetCoordinator()


class DispatchRequest(BaseModel):
    bess_kw: float = Field(0.0, ge=-15.0, le=15.0, description="Battery power in kW (+ disch, - chg)")
    curtail_ratio: float = Field(0.0, ge=0.0, le=0.30, description="Demand response curtailment ratio")
    v2g_kw: float = Field(0.0, ge=-11.0, le=11.0, description="EV fleet bidirectional V2G power (kW)")
    peaker_kw: float = Field(0.0, ge=0.0, le=20.0, description="Peaker generation in kW")
    volt_var_q: float = Field(0.0, ge=-5.0, le=5.0, description="Inverter reactive compensation (kVAR)")


@app.get("/")
def root():
    return {
        "system": "Smart Power Management System (SPMS)",
        "status": "OPERATIONAL",
        "version": "2.0.0",
        "modules": ["AC_Power_Flow", "MARL_MAPPO", "Battery_Degradation", "Smart_V2G", "Lookahead_Forecaster"]
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "HEALTHY",
        "grid_frequency_hz": physics_solver.nominal_freq,
        "battery_soh_pct": battery_model.soh_pct,
        "battery_temp_c": battery_model.temperature_c,
        "num_buses": physics_solver.num_buses
    }


@app.get("/api/telemetry")
def get_live_telemetry():
    # Run baseline power flow
    p_net = np.array([0.0, 5.0, 15.0, -10.0, -8.0])
    q_net = np.array([0.0, 1.0, 0.5, -2.5, -2.0])
    pf_res = physics_solver.solve_ac_power_flow(p_net, q_net)

    return {
        "frequency_hz": pf_res.frequency_hz,
        "rocof_hz_s": pf_res.rocof_hz_s,
        "total_losses_kw": pf_res.total_loss_p_kw,
        "voltage_violations": pf_res.voltage_violation_count,
        "bus_voltages_pu": pf_res.bus_voltages.tolist(),
        "line_loading_pct": pf_res.line_loading_pct.tolist(),
        "battery": {
            "soh_pct": battery_model.soh_pct,
            "temp_c": battery_model.temperature_c,
            "internal_resistance_ohm": battery_model.r_int,
            "cumulative_kwh": battery_model.cumulative_throughput_kwh
        }
    }


@app.post("/api/dispatch")
def post_dispatch(request: DispatchRequest):
    # Step battery degradation
    b_state = battery_model.step(power_kw=request.bess_kw, ambient_temp_c=25.0)

    # Step building thermal model
    b_therm = building_thermal.step(hvac_power_kw=3.5 * (1.0 - request.curtail_ratio), ambient_temp_c=28.0)

    # Step EV fleet
    ev_states = ev_coordinator.step(hour_of_day=14, requested_v2g_kw=request.v2g_kw)

    # Solve AC power flow
    p_net = np.array([0.0, request.bess_kw, 15.0 + request.peaker_kw, -12.0 * (1.0 - request.curtail_ratio) + request.v2g_kw, -9.0])
    q_net = np.array([0.0, 0.5, request.volt_var_q, -3.0, -2.5])
    pf = physics_solver.solve_ac_power_flow(p_net, q_net)

    return {
        "status": "DISPATCH_EXECUTED",
        "power_flow": {
            "converged": pf.converged,
            "iterations": pf.iterations,
            "bus_voltages": pf.bus_voltages.tolist(),
            "line_losses_kw": pf.total_loss_p_kw,
            "frequency_hz": pf.frequency_hz,
            "max_thermal_loading": float(np.max(pf.line_loading_pct))
        },
        "battery_health": {
            "soh_pct": b_state.health_soh_pct,
            "temperature_c": b_state.temperature_c,
            "degradation_cost_usd": b_state.degradation_cost_usd
        },
        "building_comfort": {
            "indoor_temp_c": b_therm.indoor_temp_c,
            "comfort_violation_c": b_therm.comfort_violation_c
        },
        "ev_fleet_active": len(ev_states)
    }


@app.get("/api/forecast")
def get_forecast(step_idx: int = 0):
    horizon = forecaster.predict_24h(current_step_idx=step_idx)
    return {
        "horizon_hours": horizon.hours_ahead.tolist(),
        "solar_forecast_kw": horizon.solar_mean.tolist(),
        "solar_uncertainty_kw": horizon.solar_std.tolist(),
        "price_forecast_usd": horizon.price_mean.tolist(),
        "load_forecast_kw": horizon.load_mean.tolist()
    }
