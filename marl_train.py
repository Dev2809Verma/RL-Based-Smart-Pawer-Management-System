"""
marl_train.py — Multi-Agent Reinforcement Learning (MAPPO / IPPO) Training Script.

Trains decentralized actor-critic agents on the IEEE 5-Bus AC Power Flow microgrid:
  - Agent 1: BESS Storage Operator
  - Agent 2: Prosumer Flexible Load & EV V2G Coordinator
  - Agent 3: Renewable & Peaker Generator Dispatcher

Features:
  - PyTorch Gaussian Actor-Critic policy networks
  - Generalized Advantage Estimation (GAE-Lambda)
  - Clipped surrogate PPO objective with entropy bonus
  - 24-hour evaluation and multi-bus AC voltage & loss telemetry visualization
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

from marl_env import MultiAgentMicrogridEnv


# ─────────────────────────────────────────────────────────────
# Actor-Critic Neural Network Architecture
# ─────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    Gaussian Actor-Critic network for continuous multi-agent action spaces.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64):
        super().__init__()

        # Shared feature representation
        self.shared_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor heads (mean and log_std)
        self.actor_mean = nn.Linear(hidden_dim, act_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(act_dim))

        # Critic head (state value V(s))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        feat = self.shared_net(obs)
        mean = torch.tanh(self.actor_mean(feat))
        std = torch.exp(torch.clamp(self.actor_log_std, -2.0, 0.5))
        dist = Normal(mean, std)
        value = self.critic(feat)
        return dist, value

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist, value = self.forward(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
            action = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action, log_prob, value


# ─────────────────────────────────────────────────────────────
# Multi-Agent PPO Trainer
# ─────────────────────────────────────────────────────────────

class MultiAgentPPOTrainer:
    def __init__(
        self,
        env: MultiAgentMicrogridEnv,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        vf_coef: float = 0.5
    ):
        self.env = env
        self.agents = env.agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef

        self.models: Dict[str, ActorCritic] = {}
        self.optimizers: Dict[str, optim.Optimizer] = {}

        for a in self.agents:
            obs_dim = env.observation_spaces[a].shape[0]
            act_dim = env.action_spaces[a].shape[0]
            model = ActorCritic(obs_dim, act_dim)
            optimizer = optim.Adam(model.parameters(), lr=lr)
            self.models[a] = model
            self.optimizers[a] = optimizer

    def train(self, num_episodes: int = 50, batch_size: int = 64, ppo_epochs: int = 4):
        print(f"\n{'='*70}")
        print(f"  ⚡ Multi-Agent PPO (MAPPO) Microgrid Training with AC Power Flow")
        print(f"  Agents: {self.agents}")
        print(f"  Episodes: {num_episodes} | Steps per Episode: {self.env.max_steps}")
        print(f"{'='*70}\n")

        start_time = time.time()
        episode_rewards = {a: [] for a in self.agents}
        system_losses = []

        for ep in range(1, num_episodes + 1):
            obs, _ = self.env.reset()
            ep_rewards = {a: 0.0 for a in self.agents}
            rollouts = {a: {"obs": [], "act": [], "log_p": [], "val": [], "rew": []} for a in self.agents}

            for t in range(self.env.max_steps):
                actions = {}
                log_probs = {}
                values = {}

                for a in self.agents:
                    o_t = torch.as_tensor(obs[a], dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        action, log_p, val = self.models[a].act(o_t)
                    actions[a] = action.squeeze(0).numpy()
                    log_probs[a] = log_p.item()
                    values[a] = val.item()

                next_obs, rewards, dones, info = self.env.step(actions)

                for a in self.agents:
                    rollouts[a]["obs"].append(obs[a])
                    rollouts[a]["act"].append(actions[a])
                    rollouts[a]["log_p"].append(log_probs[a])
                    rollouts[a]["val"].append(values[a])
                    rollouts[a]["rew"].append(rewards[a])
                    ep_rewards[a] += rewards[a]

                obs = next_obs
                system_losses.append(info["power_flow"]["losses_kw"])

            for a in self.agents:
                episode_rewards[a].append(ep_rewards[a])

            # PPO Updates for each agent
            for a in self.agents:
                self._update_agent(a, rollouts[a], ppo_epochs)

            if ep % 10 == 0 or ep == num_episodes:
                avg_bess = np.mean(episode_rewards["bess_agent"][-10:])
                avg_pros = np.mean(episode_rewards["prosumer_agent"][-10:])
                avg_gen = np.mean(episode_rewards["generator_agent"][-10:])
                avg_loss = np.mean(system_losses[-240:])
                print(f"Episode {ep:3d}/{num_episodes} | "
                      f"R_bess: {avg_bess:6.2f} | R_prosumer: {avg_pros:6.2f} | "
                      f"R_gen: {avg_gen:6.2f} | Avg Line Loss: {avg_loss:.2f} kW")

        elapsed = time.time() - start_time
        print(f"\n✅ MARL Training Complete in {elapsed:.1f}s.")
        return episode_rewards

    def _update_agent(self, agent_name: str, rollout: Dict[str, List], epochs: int):
        model = self.models[agent_name]
        optimizer = self.optimizers[agent_name]

        obs_t = torch.as_tensor(np.array(rollout["obs"]), dtype=torch.float32)
        act_t = torch.as_tensor(np.array(rollout["act"]), dtype=torch.float32)
        old_log_p = torch.as_tensor(np.array(rollout["log_p"]), dtype=torch.float32).unsqueeze(-1)
        rewards = rollout["rew"]
        values = rollout["val"]

        # Compute GAE returns
        returns = []
        advantages = []
        gae = 0.0
        next_value = 0.0

        for r, v in zip(reversed(rewards), reversed(values)):
            delta = r + self.gamma * next_value - v
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + v)
            next_value = v

        adv_t = torch.as_tensor(advantages, dtype=torch.float32).unsqueeze(-1)
        ret_t = torch.as_tensor(returns, dtype=torch.float32).unsqueeze(-1)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # Optimize for K epochs
        for _ in range(epochs):
            dist, value = model(obs_t)
            new_log_p = dist.log_prob(act_t).sum(dim=-1, keepdim=True)
            entropy = dist.entropy().sum(dim=-1, keepdim=True)

            ratio = torch.exp(new_log_p - old_log_p)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = nn.MSELoss()(value, ret_t)
            loss = actor_loss + self.vf_coef * critic_loss - self.entropy_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

    def evaluate_24h_cycle(self, output_plot: str = "marl_evaluation.png"):
        """
        Evaluate trained agents over a 24-hour dispatch cycle and generate
        comprehensive multi-agent telemetry and AC bus voltage profile charts.
        """
        print("\n📊 Evaluating Multi-Agent Dispatch over 24 Hours with IEEE AC Power Flow...\n")
        obs, _ = self.env.reset()

        telemetry = {
            "hour": list(range(24)),
            "bess_soc": [], "bess_kw": [],
            "ev_soc": [], "v2g_kw": [], "curtail_ratio": [],
            "peaker_kw": [], "volt_var_q": [],
            "voltages": {i: [] for i in range(5)},
            "losses_kw": [], "frequency": []
        }

        for t in range(24):
            actions = {}
            for a in self.agents:
                o_t = torch.as_tensor(obs[a], dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action, _, _ = self.models[a].act(o_t, deterministic=True)
                actions[a] = action.squeeze(0).numpy()

            next_obs, rewards, dones, info = self.env.step(actions)

            pf = info["power_flow"]
            telemetry["bess_soc"].append(self.env.bess_soc * 100.0)
            telemetry["bess_kw"].append(actions["bess_agent"][0] * self.env.bess_max_kw)

            telemetry["ev_soc"].append(self.env.ev_soc * 100.0)
            telemetry["v2g_kw"].append(actions["prosumer_agent"][1] * self.env.ev_max_kw)
            curtail_pct = (actions["prosumer_agent"][0] + 1.0) / 2.0 * 25.0
            telemetry["curtail_ratio"].append(curtail_pct)

            peaker_kw = (actions["generator_agent"][0] + 1.0) / 2.0 * self.env.peaker_max_kw
            telemetry["peaker_kw"].append(peaker_kw)
            telemetry["volt_var_q"].append(actions["generator_agent"][1] * 5.0)

            for i in range(5):
                telemetry["voltages"][i].append(pf["bus_voltages"][i])

            telemetry["losses_kw"].append(pf["losses_kw"])
            telemetry["frequency"].append(pf["freq_hz"])

            obs = next_obs

        # ── Multi-Agent Visualization ──
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        fig.suptitle("⚡ Multi-Agent RL (MARL) & IEEE 5-Bus AC Power Flow Telemetry", fontsize=15, fontweight='bold')

        # Chart 1: BESS Dispatch & SoC
        ax = axes[0, 0]
        ax2 = ax.twinx()
        ax.bar(range(24), telemetry["bess_kw"], color=['emerald' if x < 0 else 'royalblue' for x in telemetry["bess_kw"]], alpha=0.6, label='BESS Power (kW)')
        ax2.plot(range(24), telemetry["bess_soc"], color='navy', linewidth=2.5, linestyle='--', label='BESS SoC (%)')
        ax.set_title("1. BESS Agent: Storage State & Dispatch")
        ax.set_ylabel("Power (kW) [+ Disch / - Chg]")
        ax2.set_ylabel("SoC (%)")
        ax.grid(alpha=0.3)

        # Chart 2: Prosumer EV & Demand Response
        ax = axes[0, 1]
        ax.plot(range(24), telemetry["v2g_kw"], color='purple', linewidth=2, label='EV V2G Injection (kW)')
        ax.plot(range(24), telemetry["curtail_ratio"], color='coral', linewidth=2, linestyle=':', label='Demand Response Curtailment (%)')
        ax.set_title("2. Prosumer Agent: EV V2G & Flexible Load Curtailment")
        ax.set_ylabel("kW / %")
        ax.legend()
        ax.grid(alpha=0.3)

        # Chart 3: Generator Agent Peaker & Volt-VAR
        ax = axes[1, 0]
        ax.bar(range(24), telemetry["peaker_kw"], color='darkorange', alpha=0.7, label='Thermal Peaker (kW)')
        ax.plot(range(24), telemetry["volt_var_q"], color='teal', linewidth=2, label='Inverter Volt-VAR Q (kVAR)')
        ax.set_title("3. Generator Agent: Peaker Fleet & Volt-VAR Reactive Support")
        ax.set_ylabel("kW / kVAR")
        ax.legend()
        ax.grid(alpha=0.3)

        # Chart 4: Non-linear AC Bus Voltage Profiles
        ax = axes[1, 1]
        bus_names = ["Bus 0 (Slack)", "Bus 1 (BESS)", "Bus 2 (DER)", "Bus 3 (Res A)", "Bus 4 (Clinic)"]
        colors = ['gray', 'blue', 'gold', 'green', 'red']
        for i in range(5):
            ax.plot(range(24), telemetry["voltages"][i], label=bus_names[i], color=colors[i], linewidth=1.8)
        ax.axhline(1.05, color='crimson', linestyle='--', alpha=0.7, label='ANSI C84.1 High (1.05 pu)')
        ax.axhline(0.95, color='crimson', linestyle='--', alpha=0.7, label='ANSI C84.1 Low (0.95 pu)')
        ax.set_title("4. AC Power Flow: Non-linear Bus Voltage Profiles (|V| p.u.)")
        ax.set_ylabel("Voltage (p.u.)")
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(alpha=0.3)

        # Chart 5: Transmission & Feeder Active Losses
        ax = axes[2, 0]
        ax.fill_between(range(24), telemetry["losses_kw"], color='crimson', alpha=0.35)
        ax.plot(range(24), telemetry["losses_kw"], color='crimson', linewidth=2)
        ax.set_title("5. Feeder Electrical Losses ($I^2 R$) Across All 4 Branches")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Total Active Loss (kW)")
        ax.grid(alpha=0.3)

        # Chart 6: System Frequency & RoCoF Stability
        ax = axes[2, 1]
        ax.plot(range(24), telemetry["frequency"], color='darkgreen', linewidth=2, label='Frequency (Hz)')
        ax.axhline(50.0, color='black', linestyle=':', alpha=0.5)
        ax.set_title("6. Microgrid Frequency Stability Dynamics")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Frequency (Hz)")
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_plot, dpi=180)
        plt.close()
        print(f"📈 Evaluation plot successfully saved to {output_plot}")

    def save_models(self, path: str = "marl_policy_checkpoint.pt"):
        checkpoint = {a: self.models[a].state_dict() for a in self.agents}
        torch.save(checkpoint, path)
        print(f"💾 Multi-Agent policy checkpoint saved to {path}")

    def load_models(self, path: str = "marl_policy_checkpoint.pt"):
        if os.path.exists(path):
            checkpoint = torch.load(path)
            for a in self.agents:
                self.models[a].load_state_dict(checkpoint[a])
            print(f"📂 Loaded Multi-Agent checkpoint from {path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent PPO Microgrid Training with AC Power Flow")
    parser.add_argument("--episodes", type=int, default=30, help="Number of training episodes")
    parser.add_argument("--eval-only", action="store_true", help="Run evaluation using existing checkpoint")
    args = parser.parse_args()

    env = MultiAgentMicrogridEnv()
    trainer = MultiAgentPPOTrainer(env)

    if not args.eval_only:
        trainer.train(num_episodes=args.episodes)
        trainer.save_models()

    trainer.evaluate_24h_cycle()


if __name__ == "__main__":
    main()
