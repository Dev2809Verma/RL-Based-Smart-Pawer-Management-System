"""
marl_env.py — Decentralized Multi-Agent Microgrid Environment with AC Power Flow.

Defines a 3-Agent Decentralized Partially Observable Markov Decision Process (Dec-POMDP):
  1. 'bess_agent': Manages Central Battery Storage (arbitrage, cycling wear, voltage support).
  2. 'prosumer_agent': Manages flexible home loads & bidirectional EV V2G dispatch.
  3. 'generator_agent': Manages peaker plant dispatch, renewable curtailment & Volt-VAR support.

Integrates directly with the IEEE 5-Bus AC Power Flow engine (grid_physics.py)
to compute line losses, thermal ampacity, voltage deviations, and frequency stability.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any

from grid_physics import IEEEMicrogridPhysics, PowerFlowResult


class MultiAgentMicrogridEnv:
    """
    Multi-Agent Smart Microgrid Environment conforming to standard MARL conventions.
    """

    agents = ["bess_agent", "prosumer_agent", "generator_agent"]

    def __init__(self, data_path: str = "smart_grid_data.csv"):
        self.data_path = data_path
        self.df = pd.read_csv(data_path)

        # Ensure weather & grid columns exist
        if 'temperature' not in self.df.columns:
            self.df['temperature'] = np.random.normal(loc=25.0, scale=5.0, size=len(self.df))
        if 'wind_speed' not in self.df.columns:
            self.df['wind_speed'] = np.random.normal(loc=5.0, scale=2.0, size=len(self.df))

        # AC Power Flow Physics Solver
        self.physics = IEEEMicrogridPhysics(s_base_kva=100.0, v_base_kv=0.4)

        # Asset Parameters
        self.bess_capacity_kwh = 50.0
        self.bess_max_kw = 15.0
        self.bess_eff = 0.95

        self.ev_capacity_kwh = 60.0
        self.ev_max_kw = 7.0
        self.ev_eff = 0.92

        self.peaker_max_kw = 20.0
        self.peaker_cost_per_kwh = 0.28  # Thermal/Diesel fuel cost

        # Standard base loads for homes 1-4 (kW)
        self.base_home_loads = np.array([7.2, 3.8, 5.5, 6.3], dtype=np.float32)

        # Observation Spaces per Agent
        # bess_agent: [bess_soc, price_now, price_1hr, price_2hr, bus1_voltage, freq]
        self.observation_spaces = {
            "bess_agent": spaces.Box(
                low=np.array([0.0, 0.0, 0.0, 0.0, 0.85, 48.0], dtype=np.float32),
                high=np.array([1.0, 100.0, 100.0, 100.0, 1.15, 52.0], dtype=np.float32),
                dtype=np.float32
            ),
            # prosumer_agent: [ev_soc, current_demand, price_now, price_ahead, bus3_voltage, bus4_voltage]
            "prosumer_agent": spaces.Box(
                low=np.array([0.0, 0.0, 0.0, 0.0, 0.85, 0.85], dtype=np.float32),
                high=np.array([1.0, 50.0, 100.0, 100.0, 1.15, 1.15], dtype=np.float32),
                dtype=np.float32
            ),
            # generator_agent: [solar_avail, wind_speed, net_deficit, carbon_intensity, line_loading_max]
            "generator_agent": spaces.Box(
                low=np.array([0.0, 0.0, -50.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([30.0, 30.0, 50.0, 1000.0, 200.0], dtype=np.float32),
                dtype=np.float32
            )
        }

        # Action Spaces per Agent (continuous normalized [-1.0, 1.0])
        # bess_agent: [bess_power] in [-1.0, 1.0] -> -15 kW to +15 kW
        # prosumer_agent: [demand_curtailment (0 to 1), v2g_power (-1 to 1)]
        # generator_agent: [peaker_power (0 to 1), volt_var_q (-1 to 1)]
        self.action_spaces = {
            "bess_agent": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
            "prosumer_agent": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            "generator_agent": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
        }

        self.max_steps = 24
        self.current_step = 0
        self.episode_start_idx = 0

        # State variables
        self.bess_soc = 0.50
        self.ev_soc = 0.70
        self.last_power_flow: PowerFlowResult = None

    def reset(self, seed: int = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            np.random.seed(seed)

        max_start = len(self.df) - self.max_steps - 5
        self.episode_start_idx = int(np.random.randint(0, max_start))
        self.current_step = 0

        self.bess_soc = 0.50
        self.ev_soc = 0.70

        # Run initial AC power flow
        self._evaluate_power_flow(bess_kw=0.0, prosumer_flex=(0.0, 0.0), generator_act=(0.0, 0.0))

        obs = self._get_observations()
        info = {"step": self.current_step, "episode_start": self.episode_start_idx}
        return obs, info

    def _get_observations(self) -> Dict[str, np.ndarray]:
        idx = self.episode_start_idx + self.current_step
        row = self.df.iloc[idx]
        row_next = self.df.iloc[idx + 1]
        row_next2 = self.df.iloc[idx + 2]

        price_now = float(row['electricity_price'])
        price_1hr = float(row_next['electricity_price'])
        price_2hr = float(row_next2['electricity_price'])

        solar_now = float(row['solar_generation'])
        wind_speed = float(row['wind_speed'])
        carbon = float(row['carbon_intensity'])

        voltages = self.last_power_flow.bus_voltages
        freq = self.last_power_flow.frequency_hz
        max_load_pct = float(np.max(self.last_power_flow.line_loading_pct))

        total_demand = float(np.sum(self.base_home_loads))
        net_deficit = total_demand - (solar_now + wind_speed * 1.5)

        obs = {
            "bess_agent": np.array([
                self.bess_soc, price_now, price_1hr, price_2hr, voltages[1], freq
            ], dtype=np.float32),

            "prosumer_agent": np.array([
                self.ev_soc, total_demand, price_now, price_1hr, voltages[3], voltages[4]
            ], dtype=np.float32),

            "generator_agent": np.array([
                solar_now, wind_speed, net_deficit, carbon, max_load_pct
            ], dtype=np.float32)
        }
        return obs

    def _evaluate_power_flow(
        self,
        bess_kw: float,
        prosumer_flex: Tuple[float, float],
        generator_act: Tuple[float, float]
    ) -> PowerFlowResult:
        idx = self.episode_start_idx + self.current_step
        row = self.df.iloc[idx]

        solar_gen = float(row['solar_generation'])
        wind_gen = float(row['wind_speed']) * 1.5

        curtail_ratio, v2g_kw = prosumer_flex
        peaker_kw, q_comp_kvar = generator_act

        # Compute Net Power at each bus:
        # Bus 0: Grid substation
        # Bus 1: BESS injection (+ = discharge, - = charge)
        # Bus 2: Renewable DER + Peaker
        # Bus 3: Homes 1 & 2 + EV V2G
        # Bus 4: Homes 3 & 4

        # Net load after flex curtailment
        load_homes_12 = (self.base_home_loads[0] + self.base_home_loads[1]) * (1.0 - curtail_ratio)
        load_homes_34 = (self.base_home_loads[2] + self.base_home_loads[3]) * (1.0 - curtail_ratio * 0.5)

        p_net = np.zeros(5, dtype=np.float64)
        q_net = np.zeros(5, dtype=np.float64)

        # Bus 1: BESS
        p_net[1] = bess_kw
        q_net[1] = 0.5 * bess_kw / self.bess_max_kw  # Power factor coupling

        # Bus 2: Renewables + Peakers
        p_net[2] = solar_gen + wind_gen + peaker_kw
        q_net[2] = q_comp_kvar

        # Bus 3: Residential Cluster 1
        p_net[3] = -load_homes_12 + v2g_kw
        q_net[3] = -0.3 * load_homes_12

        # Bus 4: Critical Care Cluster 2
        p_net[4] = -load_homes_34
        q_net[4] = -0.35 * load_homes_34

        # Bus 0 Slack: Net balance drawn from main grid
        p_net[0] = -np.sum(p_net[1:])
        q_net[0] = -np.sum(q_net[1:])

        result = self.physics.solve_ac_power_flow(p_net_kw=p_net, q_net_kvar=q_net)
        self.last_power_flow = result
        return result

    def step(self, actions: Dict[str, np.ndarray]):
        # Unpack actions
        # bess_agent: [-1.0, 1.0] -> charge / discharge
        bess_action = float(actions["bess_agent"][0])
        bess_kw = bess_action * self.bess_max_kw

        # Battery physics
        if bess_kw > 0:
            # Discharging
            actual_bess_kw = min(bess_kw, (self.bess_soc - 0.10) * self.bess_capacity_kwh)
            actual_bess_kw = max(0.0, actual_bess_kw)
            self.bess_soc -= (actual_bess_kw / self.bess_eff) / self.bess_capacity_kwh
        else:
            # Charging
            actual_bess_kw = max(bess_kw, -(0.95 - self.bess_soc) * self.bess_capacity_kwh)
            actual_bess_kw = min(0.0, actual_bess_kw)
            self.bess_soc += (abs(actual_bess_kw) * self.bess_eff) / self.bess_capacity_kwh
        self.bess_soc = float(np.clip(self.bess_soc, 0.05, 0.98))

        # prosumer_agent: [curtail_norm, v2g_norm]
        curtail_norm = float(actions["prosumer_agent"][0])
        curtail_ratio = float(np.clip((curtail_norm + 1.0) / 2.0 * 0.25, 0.0, 0.25))  # 0 to 25% curtailment

        v2g_norm = float(actions["prosumer_agent"][1])
        v2g_kw = v2g_norm * self.ev_max_kw
        if v2g_kw > 0:
            actual_v2g_kw = min(v2g_kw, (self.ev_soc - 0.25) * self.ev_capacity_kwh)
            self.ev_soc -= (actual_v2g_kw / self.ev_eff) / self.ev_capacity_kwh
        else:
            actual_v2g_kw = max(v2g_kw, -(0.95 - self.ev_soc) * self.ev_capacity_kwh)
            self.ev_soc += (abs(actual_v2g_kw) * self.ev_eff) / self.ev_capacity_kwh
        self.ev_soc = float(np.clip(self.ev_soc, 0.15, 0.98))

        # generator_agent: [peaker_norm, volt_var_norm]
        peaker_norm = float(actions["generator_agent"][0])
        peaker_kw = float(np.clip((peaker_norm + 1.0) / 2.0 * self.peaker_max_kw, 0.0, self.peaker_max_kw))

        q_norm = float(actions["generator_agent"][1])
        volt_var_q = q_norm * 5.0  # -5 to +5 kVAR Volt-VAR support

        # Solve AC Power Flow
        pf_res = self._evaluate_power_flow(
            bess_kw=actual_bess_kw,
            prosumer_flex=(curtail_ratio, actual_v2g_kw),
            generator_act=(peaker_kw, volt_var_q)
        )

        # Rewards Computation
        idx = self.episode_start_idx + self.current_step
        price_now = float(self.df.iloc[idx]['electricity_price'])
        carbon_now = float(self.df.iloc[idx]['carbon_intensity'])

        # 1. System Grid Stability Shared Penalty
        v_penalty = -5.0 * pf_res.voltage_violation_count
        loss_penalty = -0.15 * pf_res.total_loss_p_kw
        line_ovld = np.maximum(0.0, pf_res.line_loading_pct - 100.0)
        overload_penalty = -0.5 * float(np.sum(line_ovld))
        freq_penalty = -3.0 * abs(pf_res.frequency_hz - 50.0)

        shared_system_reward = v_penalty + loss_penalty + overload_penalty + freq_penalty

        # 2. BESS Agent Reward: Arbitrage + cycling wear + local bus 1 voltage support
        bess_arbitrage = actual_bess_kw * (price_now / 100.0)  # Positive when discharging during high price
        bess_wear = -0.04 * abs(actual_bess_kw)
        bess_v_support = 1.0 if (0.98 <= pf_res.bus_voltages[1] <= 1.02) else -1.0
        r_bess = bess_arbitrage + bess_wear + bess_v_support + 0.3 * shared_system_reward

        # 3. Prosumer Agent Reward: Bill reduction - Discomfort - EV state preservation
        v2g_revenue = actual_v2g_kw * (price_now / 100.0)
        curtail_discomfort = -3.5 * (curtail_ratio ** 2)
        ev_mobility_penalty = -4.0 if self.ev_soc < 0.40 else 0.5
        r_prosumer = v2g_revenue + curtail_discomfort + ev_mobility_penalty + 0.3 * shared_system_reward

        # 4. Generator Agent Reward: Peaker fuel cost - carbon emissions + voltage stabilization
        peaker_cost = -peaker_kw * (self.peaker_cost_per_kwh / 100.0)
        carbon_penalty = -0.005 * peaker_kw * carbon_now
        q_support = 1.0 if (0.97 <= pf_res.bus_voltages[2] <= 1.03) else -1.0
        r_gen = peaker_cost + carbon_penalty + q_support + 0.4 * shared_system_reward

        rewards = {
            "bess_agent": float(r_bess),
            "prosumer_agent": float(r_prosumer),
            "generator_agent": float(r_gen)
        }

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        dones = {a: terminated for a in self.agents}
        dones["__all__"] = terminated

        obs = self._get_observations()
        info = {
            "power_flow": {
                "bus_voltages": pf_res.bus_voltages.tolist(),
                "losses_kw": pf_res.total_loss_p_kw,
                "freq_hz": pf_res.frequency_hz,
                "max_line_loading": float(np.max(pf_res.line_loading_pct)),
                "voltage_violations": pf_res.voltage_violation_count
            }
        }

        return obs, rewards, dones, info
