"""
battery_degradation.py — Electrochemical Battery Degradation & Thermal Physics Engine.

Models lithium-ion battery aging mechanisms:
  1. Solid Electrolyte Interphase (SEI) Layer Growth (Calendar Aging)
  2. Cycling Fatigue & Mechanical Cracking (Cycle Aging / Rainflow-equivalent)
  3. Cell Temperature Dynamics (Internal resistance heating vs convective dissipation)
  4. Internal Resistance Growth (R_int) and Capacity Fade (Q_loss)
  5. Economic Degradation Cost ($/kWh faded) for RL dispatch penalties
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class BatteryDegradationState:
    soc: float
    capacity_kwh: float
    nominal_capacity_kwh: float
    health_soh_pct: float
    temperature_c: float
    internal_resistance_ohm: float
    cumulative_throughput_kwh: float
    equivalent_full_cycles: float
    degradation_cost_usd: float


class ElectrochemicalBatteryModel:
    """
    High-fidelity electro-thermal battery model with Arrhenius temperature
    dependence and square-root time SEI layer capacity fade.
    """

    def __init__(
        self,
        nominal_capacity_kwh: float = 50.0,
        initial_soh: float = 100.0,
        nominal_cell_temp_c: float = 25.0,
        replacement_cost_usd: float = 7500.0, # $150/kWh for 50 kWh pack
        nominal_resistance_ohm: float = 0.045
    ):
        self.nominal_capacity_kwh = nominal_capacity_kwh
        self.capacity_kwh = (initial_soh / 100.0) * nominal_capacity_kwh
        self.soh_pct = initial_soh
        self.temperature_c = nominal_cell_temp_c
        self.r_int = nominal_resistance_ohm
        self.replacement_cost_usd = replacement_cost_usd

        # Thermal parameters
        self.heat_capacity_j_k = 18000.0   # Thermal mass (J/K)
        self.r_thermal_k_w = 0.25           # Thermal resistance to ambient (K/W)

        # Aging coefficients
        # Calendar aging rate constant
        self.k_cal = 1.2e-4
        # Cycling aging rate constant (per throughput kWh)
        self.k_cyc = 2.5e-5

        # Tracking metrics
        self.cumulative_throughput_kwh = 0.0
        self.total_degradation_cost = 0.0

    def step(
        self,
        power_kw: float,
        dt_hours: float = 1.0,
        ambient_temp_c: float = 25.0,
        current_soc: float = 0.5
    ) -> BatteryDegradationState:
        """
        Step the battery through one dispatch interval.

        Args:
            power_kw: Charge (<0) or Discharge (>0) power in kW.
            dt_hours: Time interval in hours.
            ambient_temp_c: Ambient temperature in Celsius.
            current_soc: Current State of Charge (0.0 to 1.0).

        Returns:
            BatteryDegradationState with updated physical degradation telemetry.
        """
        abs_power = abs(power_kw)
        energy_transferred_kwh = abs_power * dt_hours
        self.cumulative_throughput_kwh += energy_transferred_kwh

        # 1. Thermal Dynamics: I^2 * R Joule heating vs Convective cooling
        # Pack nominal voltage ~ 400V -> I ~ P / V
        pack_voltage = 380.0 + 40.0 * current_soc
        current_amps = (abs_power * 1000.0) / max(100.0, pack_voltage)
        q_joule_watts = (current_amps ** 2) * self.r_int

        # Convective heat loss to ambient
        q_cooling_watts = (self.temperature_c - ambient_temp_c) / self.r_thermal_k_w
        net_heat_watts = q_joule_watts - q_cooling_watts

        # dTemp = (Q_net * dt_seconds) / C_thermal
        dt_seconds = dt_hours * 3600.0
        temp_delta = (net_heat_watts * dt_seconds) / self.heat_capacity_j_k
        self.temperature_c = float(np.clip(self.temperature_c + temp_delta, ambient_temp_c - 5.0, 65.0))

        # 2. Arrhenius Reaction Factor (aging accelerates exponentially with high temperature)
        t_kelvin = self.temperature_c + 273.15
        arrhenius_factor = np.exp((32000.0 / 8.314) * (1.0 / 298.15 - 1.0 / t_kelvin))

        # 3. Calendar Aging (SEI growth accelerated by high SoC and temp)
        soc_stress = 1.0 + 1.5 * np.maximum(0.0, current_soc - 0.7) ** 2
        calendar_loss_kwh = self.k_cal * np.sqrt(dt_hours) * arrhenius_factor * soc_stress * (self.nominal_capacity_kwh * 0.001)

        # 4. Cycling Aging (Mechanical stress from Li-ion intercalation)
        c_rate = abs_power / max(1.0, self.nominal_capacity_kwh)
        c_rate_stress = 1.0 + 0.8 * (c_rate ** 1.3)
        cycle_loss_kwh = self.k_cyc * energy_transferred_kwh * arrhenius_factor * c_rate_stress

        total_loss_kwh = calendar_loss_kwh + cycle_loss_kwh
        self.capacity_kwh = max(1.0, self.capacity_kwh - total_loss_kwh)
        self.soh_pct = (self.capacity_kwh / self.nominal_capacity_kwh) * 100.0

        # Internal resistance rises as SEI layer thickens: R_growth ~ (100 - SOH)^1.2
        fade_pct = max(0.0, 100.0 - self.soh_pct)
        self.r_int = 0.045 * (1.0 + 0.015 * (fade_pct ** 1.15))

        # Marginal replacement degradation cost ($)
        marginal_cost = total_loss_kwh * (self.replacement_cost_usd / self.nominal_capacity_kwh)
        self.total_degradation_cost += marginal_cost

        efc = self.cumulative_throughput_kwh / (2.0 * self.nominal_capacity_kwh)

        return BatteryDegradationState(
            soc=current_soc,
            capacity_kwh=float(self.capacity_kwh),
            nominal_capacity_kwh=self.nominal_capacity_kwh,
            health_soh_pct=float(self.soh_pct),
            temperature_c=float(self.temperature_c),
            internal_resistance_ohm=float(self.r_int),
            cumulative_throughput_kwh=float(self.cumulative_throughput_kwh),
            equivalent_full_cycles=float(efc),
            degradation_cost_usd=float(marginal_cost)
        )
