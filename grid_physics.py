"""
grid_physics.py — High-Fidelity AC Power Flow & IEEE Feeder Physics Engine.

Implements non-linear AC distribution power flow via Forward-Backward Sweep (FBS)
over an IEEE-compliant multi-bus radial microgrid feeder topology:
  - Bus 0 (Slack): Main Grid Substation (1.000 p.u. @ 0°)
  - Bus 1: Central Microgrid Hub & BESS Battery Energy Storage
  - Bus 2: Renewable DER Generation Fleet (Solar PV + Wind Turbines)
  - Bus 3: Residential Feeder (Home 1 with Smart EV + Home 2 Eco-House)
  - Bus 4: Critical Feeder Lateral (Home 3 Suburban AC + Home 4 Clinic)

Calculates:
  - Non-linear AC bus voltage profiles (|V_i| in p.u., angle delta_i)
  - Branch active/reactive line losses (I^2 * R, I^2 * X)
  - Branch thermal ampacity loading (% of MVA thermal rating)
  - ANSI C84.1 / IEEE 1547 voltage violation metrics (0.95 - 1.05 p.u.)
  - Frequency response & Rate of Change of Frequency (RoCoF) via swing dynamics
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class BusData:
    bus_id: int
    name: str
    base_kv: float = 0.4  # 400V distribution


@dataclass
class BranchData:
    from_bus: int
    to_bus: int
    r_pu: float
    x_pu: float
    s_max_kba: float  # Thermal rating (kVA)


@dataclass
class PowerFlowResult:
    converged: bool
    iterations: int
    bus_voltages: np.ndarray       # |V| in p.u.
    bus_angles_deg: np.ndarray     # voltage angle delta in degrees
    line_loading_pct: np.ndarray   # % thermal loading for each branch
    total_loss_p_kw: float         # Active power losses
    total_loss_q_kvar: float       # Reactive power losses
    voltage_violation_count: int   # Count of buses outside [0.95, 1.05] p.u.
    frequency_hz: float            # System frequency
    rocof_hz_s: float             # df/dt


class IEEEMicrogridPhysics:
    """
    5-Bus Radial Microgrid AC Power Flow & Distribution Physics Solver.
    """

    def __init__(self, s_base_kva: float = 100.0, v_base_kv: float = 0.4):
        self.s_base_kva = s_base_kva
        self.v_base_kv = v_base_kv
        self.z_base_ohm = (v_base_kv ** 2 * 1000.0) / s_base_kva

        # Topology definition
        self.buses = [
            BusData(0, "Substation Intertie (Slack)"),
            BusData(1, "BESS Central Hub"),
            BusData(2, "Renewable DER Fleet"),
            BusData(3, "Residential Feeder A (Homes 1 & 2)"),
            BusData(4, "Critical Feeder B (Homes 3 & 4)"),
        ]
        self.num_buses = len(self.buses)

        # Radial distribution branches (R & X in p.u. on 100 kVA base)
        self.branches = [
            BranchData(from_bus=0, to_bus=1, r_pu=0.025, x_pu=0.035, s_max_kba=80.0),
            BranchData(from_bus=1, to_bus=2, r_pu=0.030, x_pu=0.040, s_max_kba=50.0),
            BranchData(from_bus=1, to_bus=3, r_pu=0.045, x_pu=0.055, s_max_kba=40.0),
            BranchData(from_bus=3, to_bus=4, r_pu=0.050, x_pu=0.060, s_max_kba=30.0),
        ]
        self.num_branches = len(self.branches)

        # Dynamic frequency parameters
        self.nominal_freq = 50.00
        self.h_inertia = 3.5  # Inertia constant H (seconds)
        self.damping_d = 1.8  # Load damping factor D

    def solve_ac_power_flow(
        self,
        p_net_kw: np.ndarray,
        q_net_kvar: np.ndarray,
        slack_voltage_pu: float = 1.000,
        max_iter: int = 40,
        tolerance: float = 1e-5
    ) -> PowerFlowResult:
        """
        Solve non-linear AC power flow using the Forward-Backward Sweep (FBS)
        algorithm tailored for radial distribution systems.

        Args:
            p_net_kw: Net active power injection at each bus (Gen - Load). Shape: (5,)
            q_net_kvar: Net reactive power injection at each bus. Shape: (5,)
            slack_voltage_pu: Voltage magnitude at Slack bus 0 (p.u.)
            max_iter: Max allowable iterations.
            tolerance: Convergence tolerance on voltage magnitude.

        Returns:
            PowerFlowResult with complete electrical solution.
        """
        # Convert kW and kVAR to per-unit injections
        p_net_kw = np.asarray(p_net_kw, dtype=np.float64)
        q_net_kvar = np.asarray(q_net_kvar, dtype=np.float64)
        p_pu = p_net_kw / self.s_base_kva
        q_pu = q_net_kvar / self.s_base_kva

        # Initialize bus voltages: Flat start 1.0 p.u.
        v_complex = np.ones(self.num_buses, dtype=np.complex128) * slack_voltage_pu
        v_complex[0] = slack_voltage_pu + 0.0j

        # Branch complex impedances
        z_branch = np.array([complex(b.r_pu, b.x_pu) for b in self.branches], dtype=np.complex128)

        converged = False
        iteration = 0

        for iteration in range(1, max_iter + 1):
            v_old = np.copy(v_complex)

            # --- Backward Sweep: Compute branch flows from leaf to root ---
            # Node injected complex currents: I_i = conj(S_i / V_i)
            # Net generation is positive, net load is negative: I_inj = (P + jQ)* / V*
            s_inj = p_pu + 1j * q_pu
            i_inj = np.conj(s_inj / v_complex)
            i_inj[0] = 0.0 + 0.0j  # Slack bus injection computed from balances

            # Branch currents using tree topology:
            # Branch 3 (3 -> 4) feeds Bus 4
            i_br3 = -i_inj[4]
            # Branch 2 (1 -> 3) feeds Bus 3 + Branch 3
            i_br2 = -i_inj[3] + i_br3
            # Branch 1 (1 -> 2) feeds Bus 2
            i_br1 = -i_inj[2]
            # Branch 0 (0 -> 1) feeds Bus 1 + Branch 1 + Branch 2
            i_br0 = -i_inj[1] + i_br1 + i_br2

            i_branch = np.array([i_br0, i_br1, i_br2, i_br3], dtype=np.complex128)

            # --- Forward Sweep: Update bus voltages from root to leaves ---
            v_complex[0] = slack_voltage_pu + 0.0j
            # Bus 1: V1 = V0 - I_01 * Z_01
            v_complex[1] = v_complex[0] - i_branch[0] * z_branch[0]
            # Bus 2: V2 = V1 - I_12 * Z_12
            v_complex[2] = v_complex[1] - i_branch[1] * z_branch[1]
            # Bus 3: V3 = V1 - I_13 * Z_13
            v_complex[3] = v_complex[1] - i_branch[2] * z_branch[2]
            # Bus 4: V4 = V3 - I_34 * Z_34
            v_complex[4] = v_complex[3] - i_branch[3] * z_branch[3]

            # Check convergence
            diff = np.max(np.abs(np.abs(v_complex) - np.abs(v_old)))
            if diff < tolerance:
                converged = True
                break

        # Compute branch complex powers & line losses: S_loss = |I|^2 * Z
        branch_current_mag = np.abs(i_branch)
        branch_s_kva = np.abs(v_complex[[b.from_bus for b in self.branches]] * np.conj(i_branch)) * self.s_base_kva
        line_loading_pct = (branch_s_kva / np.array([b.s_max_kba for b in self.branches])) * 100.0

        p_loss_pu = np.sum(branch_current_mag ** 2 * np.array([b.r_pu for b in self.branches]))
        q_loss_pu = np.sum(branch_current_mag ** 2 * np.array([b.x_pu for b in self.branches]))

        total_loss_p_kw = float(p_loss_pu * self.s_base_kva)
        total_loss_q_kvar = float(q_loss_pu * self.s_base_kva)

        bus_v_mag = np.abs(v_complex)
        bus_angles = np.rad2deg(np.angle(v_complex))

        # ANSI C84.1 voltage standard: Normal Range A is [0.95, 1.05] p.u.
        violations = int(np.sum((bus_v_mag < 0.95) | (bus_v_mag > 1.05)))

        # Frequency dynamics (Swing equation)
        # Power imbalance between total generated vs total consumed + losses
        p_gen_total = np.sum(np.maximum(0.0, p_net_kw))
        p_load_total = np.sum(np.maximum(0.0, -p_net_kw)) + total_loss_p_kw
        p_imbalance_pu = (p_gen_total - p_load_total) / self.s_base_kva

        # RoCoF (df/dt)
        rocof = (self.nominal_freq / (2.0 * self.h_inertia)) * p_imbalance_pu
        rocof = float(np.clip(rocof, -2.5, 2.5))

        # Quasi-steady frequency adjustment
        freq = self.nominal_freq + (p_imbalance_pu / self.damping_d)
        freq = float(np.clip(freq, 48.5, 51.5))

        return PowerFlowResult(
            converged=converged,
            iterations=iteration,
            bus_voltages=bus_v_mag,
            bus_angles_deg=bus_angles,
            line_loading_pct=line_loading_pct,
            total_loss_p_kw=total_loss_p_kw,
            total_loss_q_kvar=total_loss_q_kvar,
            voltage_violation_count=violations,
            frequency_hz=freq,
            rocof_hz_s=rocof
        )
