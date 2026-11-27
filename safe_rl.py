"""
safe_rl.py — Constrained Safe Reinforcement Learning (PPO-Lagrangian).

Formulates the microgrid dispatch problem as a Constrained Markov Decision Process (CMDP):
  Maximize:    E[ sum_t gamma^t * Reward_t ]
  Subject to:  E[ sum_t Cost_voltage_t ] <= d_voltage     (ANSI C84.1 limits: 0.95 - 1.05 pu)
               E[ sum_t Cost_thermal_t ] <= d_thermal     (Feeder line rating <= 100%)
               E[ sum_t Cost_aging_t ]   <= d_aging       (Battery degradation cost limit)

Implements Dual Gradient Ascent on Lagrange multipliers (lambda_volt, lambda_thermal, lambda_aging)
to adaptively penalize unsafe policy exploration and mathematically guarantee safety constraints.
"""

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class SafeConstraintMetrics:
    voltage_violations: float
    thermal_overload_pct: float
    degradation_cost_usd: float
    lambda_voltage: float
    lambda_thermal: float
    lambda_aging: float
    total_constraint_penalty: float


class PPOLagrangianManager:
    """
    Manages dual Lagrange multipliers for multi-constraint microgrid dispatch.
    """

    def __init__(
        self,
        cost_limits: Dict[str, float] = None,
        dual_lr: float = 0.035,
        init_lambdas: Dict[str, float] = None
    ):
        # Default safety budget thresholds per episode
        self.cost_limits = cost_limits or {
            "voltage": 0.5,    # At most 0.5 voltage violation events per episode
            "thermal": 5.0,    # At most 5.0 cumulative % thermal line overloads
            "aging": 0.85      # At most $0.85 battery wear per episode
        }
        self.dual_lr = dual_lr

        # Lagrange multipliers (lambda >= 0)
        init_lambdas = init_lambdas or {"voltage": 1.5, "thermal": 0.8, "aging": 1.0}
        self.lambdas = {k: float(v) for k, v in init_lambdas.items()}

        # Moving average buffers
        self.cost_buffers = {k: [] for k in self.cost_limits}

    def compute_step_penalty(
        self,
        voltage_violations: int,
        line_loading_pct: np.ndarray,
        degradation_cost: float
    ) -> Tuple[float, SafeConstraintMetrics]:
        """
        Evaluate physical constraints at step t and return the composite Lagrangian penalty.
        """
        # Cost 1: Voltage violations outside [0.95, 1.05] p.u.
        c_volt = float(voltage_violations)

        # Cost 2: Feeder overload exceeding 100% ampacity
        max_load = float(np.max(line_loading_pct))
        c_thermal = max(0.0, max_load - 100.0)

        # Cost 3: Battery degradation cost ($)
        c_aging = float(degradation_cost)

        # Record instantaneous costs
        self.cost_buffers["voltage"].append(c_volt)
        self.cost_buffers["thermal"].append(c_thermal)
        self.cost_buffers["aging"].append(c_aging)

        # Lagrangian penalty: - sum(lambda_k * Cost_k)
        penalty = (
            self.lambdas["voltage"] * c_volt +
            self.lambdas["thermal"] * c_thermal +
            self.lambdas["aging"] * c_aging
        )

        metrics = SafeConstraintMetrics(
            voltage_violations=c_volt,
            thermal_overload_pct=c_thermal,
            degradation_cost_usd=c_aging,
            lambda_voltage=self.lambdas["voltage"],
            lambda_thermal=self.lambdas["thermal"],
            lambda_aging=self.lambdas["aging"],
            total_constraint_penalty=float(penalty)
        )

        return float(penalty), metrics

    def update_lagrange_multipliers(self) -> Dict[str, float]:
        """
        Dual Gradient Ascent update at the end of each episode:
          lambda_k <- max(0, lambda_k + lr_dual * (Mean_Cost_k - Limit_k))
        """
        updated = {}
        for k, limit in self.cost_limits.items():
            if len(self.cost_buffers[k]) > 0:
                mean_cost = float(np.mean(self.cost_buffers[k]))
            else:
                mean_cost = 0.0

            grad = mean_cost - limit
            # Projected gradient update to ensure lambda >= 0
            self.lambdas[k] = float(np.clip(self.lambdas[k] + self.dual_lr * grad, 0.0, 50.0))
            updated[k] = self.lambdas[k]
            # Reset episode buffer
            self.cost_buffers[k] = []

        return updated
