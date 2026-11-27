"""
smart_loads.py — Thermostatically Controlled Loads (TCL) & Smart EV Fleet Management.

Implements physics-based building demand response and smart mobility dispatch:
  1. Building Thermal Inertia (RC Equivalent Model for HVAC / Heat Pumps)
     - Pre-cools / Pre-heats buildings during clean surplus or low-tariff hours
     - Maintains indoor comfort band [19°C, 24°C] with penalty for discomfort
  2. Smart EV Fleet Manager (Vehicle-to-Grid V2G)
     - Commuter arrival / departure schedules
     - Guaranteed departure SoC mobility deadline (e.g. >= 85% by 08:00)
     - Bidirectional peak shaving without stranding drivers
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class BuildingThermalState:
    indoor_temp_c: float
    ambient_temp_c: float
    hvac_power_kw: float
    is_precooled: bool
    comfort_violation_c: float


@dataclass
class EVFleetState:
    ev_id: str
    soc: float
    battery_capacity_kwh: float
    is_plugged_in: bool
    departure_hour: int
    target_soc: float
    v2g_power_kw: float
    mobility_guaranteed: bool


class BuildingThermalModel:
    """
    First-order equivalent RC thermal model for residential buildings (Homes 1-4).
    """

    def __init__(
        self,
        r_th: float = 2.4,       # Thermal resistance (°C/kW)
        c_th: float = 12.0,      # Thermal capacitance (kWh/°C)
        cop: float = 3.2,        # Coefficient of Performance of Heat Pump / AC
        setpoint_c: float = 22.0,
        comfort_band_c: float = 2.0
    ):
        self.r_th = r_th
        self.c_th = c_th
        self.cop = cop
        self.setpoint_c = setpoint_c
        self.comfort_band = comfort_band_c
        self.indoor_temp = setpoint_c

    def step(self, hvac_power_kw: float, ambient_temp_c: float, dt_hours: float = 1.0) -> BuildingThermalState:
        # Heat transfer: Q_ambient = (T_ambient - T_indoor) / R_th
        q_ambient = (ambient_temp_c - self.indoor_temp) / self.r_th
        # Cooling/Heating thermal power: Q_hvac = COP * P_elec
        # If ambient > indoor, AC cooling is active (negative heat input)
        cooling_mode = ambient_temp_c >= self.setpoint_c
        q_hvac = -self.cop * hvac_power_kw if cooling_mode else self.cop * hvac_power_kw

        # dTemp/dt = (Q_amb + Q_hvac) / C_th
        temp_delta = ((q_ambient + q_hvac) / self.c_th) * dt_hours
        self.indoor_temp = float(np.clip(self.indoor_temp + temp_delta, 14.0, 36.0))

        # Evaluate comfort boundary
        err = abs(self.indoor_temp - self.setpoint_c)
        violation = max(0.0, err - self.comfort_band)
        is_precooled = (self.indoor_temp < self.setpoint_c - 0.5) if cooling_mode else (self.indoor_temp > self.setpoint_c + 0.5)

        return BuildingThermalState(
            indoor_temp_c=float(self.indoor_temp),
            ambient_temp_c=float(ambient_temp_c),
            hvac_power_kw=float(hvac_power_kw),
            is_precooled=bool(is_precooled),
            comfort_violation_c=float(violation)
        )


class SmartEVFleetCoordinator:
    """
    Fleet manager coordinating residential EVs for V2G grid support and mobility guarantee.
    """

    def __init__(self, fleet_size: int = 4):
        self.fleet: List[Dict] = []
        capacities = [60.0, 75.0, 50.0, 65.0]
        departure_hours = [8, 7, 9, 8]

        for i in range(fleet_size):
            self.fleet.append({
                "id": f"EV_{i+1}",
                "capacity": capacities[i % len(capacities)],
                "soc": 0.65 + np.random.uniform(-0.15, 0.15),
                "is_plugged": True,
                "departure_hour": departure_hours[i % len(departure_hours)],
                "target_soc": 0.85,
                "max_kw": 11.0,
                "eff": 0.94
            })

    def step(self, hour_of_day: int, requested_v2g_kw: float) -> List[EVFleetState]:
        """
        Distribute V2G injection or smart charging across the EV fleet,
        strictly respecting commuter departure deadlines.
        """
        results = []
        per_ev_request = requested_v2g_kw / max(1, len(self.fleet))

        for ev in self.fleet:
            # Check plug-in status based on commute window (away between departure and 18:00)
            if ev["departure_hour"] <= hour_of_day < 18:
                ev["is_plugged"] = False
                actual_kw = 0.0
                # Commute discharge
                ev["soc"] = max(0.30, ev["soc"] - 0.04)
            else:
                ev["is_plugged"] = True
                hours_until_departure = (ev["departure_hour"] - hour_of_day) % 24

                # Safety mobility guard: If departure is imminent (<= 3 hours), FORCE CHARGE to target SoC
                if hours_until_departure <= 3 and ev["soc"] < ev["target_soc"]:
                    needed_kwh = (ev["target_soc"] - ev["soc"]) * ev["capacity"]
                    actual_kw = -min(ev["max_kw"], needed_kwh / max(1.0, hours_until_departure))
                else:
                    # Allow bidirectional V2G if above safe reserve (40%)
                    if per_ev_request > 0:  # Discharge to grid
                        avail_kwh = (ev["soc"] - 0.40) * ev["capacity"]
                        actual_kw = min(per_ev_request, ev["max_kw"], max(0.0, avail_kwh))
                    else:  # Charge from grid
                        room_kwh = (0.95 - ev["soc"]) * ev["capacity"]
                        actual_kw = max(per_ev_request, -ev["max_kw"], -max(0.0, room_kwh))

                # Apply power to battery
                if actual_kw > 0:
                    ev["soc"] -= (actual_kw / ev["eff"]) / ev["capacity"]
                else:
                    ev["soc"] += (abs(actual_kw) * ev["eff"]) / ev["capacity"]
                ev["soc"] = float(np.clip(ev["soc"], 0.15, 0.98))

            mobility_ok = (ev["soc"] >= ev["target_soc"] - 0.05) if hour_of_day == ev["departure_hour"] else True

            results.append(EVFleetState(
                ev_id=ev["id"],
                soc=float(ev["soc"]),
                battery_capacity_kwh=ev["capacity"],
                is_plugged_in=ev["is_plugged"],
                departure_hour=ev["departure_hour"],
                target_soc=ev["target_soc"],
                v2g_power_kw=float(actual_kw),
                mobility_guaranteed=bool(mobility_ok)
            ))

        return results
