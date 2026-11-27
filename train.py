"""
Training script for the Smart Grid RL Agent.
Supports both the default MLP policy and the Graph Neural Network (GNN) policy.

Usage:
    python train.py              # Train with GNN (default)
    python train.py --mlp        # Train with standard MLP
    python train.py --steps 50000  # Custom timesteps
"""

from stable_baselines3 import PPO
from grid_env import SmartGridEnv
from gnn_policy import get_gnn_policy_kwargs
import matplotlib.pyplot as plt
import numpy as np
import argparse
import time


def train(use_gnn: bool = True, total_timesteps: int = 20000):
    env = SmartGridEnv()

    policy_name = "GNN-GAT" if use_gnn else "MLP"
    print(f"\n{'='*60}")
    print(f"  Smart Grid RL Agent — Training with {policy_name} Policy")
    print(f"  Timesteps: {total_timesteps:,}")
    print(f"{'='*60}\n")

    policy_kwargs = get_gnn_policy_kwargs(features_dim=64) if use_gnn else {}

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        policy_kwargs=policy_kwargs,
    )

    start_time = time.time()
    model.learn(total_timesteps=total_timesteps)
    elapsed = time.time() - start_time

    model_path = "ppo_gnn_model" if use_gnn else "ppo_model"
    model.save(model_path)
    print(f"\n✅ Training complete in {elapsed:.1f}s — saved to {model_path}.zip")

    # ── Evaluation ──
    print("\n📊 Evaluating over a 24-hour dispatch cycle...\n")
    obs, _ = env.reset()
    soc_history, price_history, actions = [], [], []
    solar_history, temp_history, wind_history = [], [], []
    voltage_history, freq_history, carbon_history = [], [], []

    for h in range(24):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        soc_history.append(obs[0] * 100)
        price_history.append(obs[1])
        actions.append(action[0])
        solar_history.append(obs[4])
        temp_history.append(obs[5])
        wind_history.append(obs[6])
        voltage_history.append(obs[7])
        freq_history.append(obs[8])
        carbon_history.append(obs[9])

    # ── Plotting ──
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Smart Grid Agent — {policy_name} Policy Evaluation", fontsize=16, fontweight='bold')

    # Chart 1: Price vs SoC
    ax = axes[0, 0]
    ax.plot(price_history, label='Grid Price ($/kWh)', color='red', linewidth=2)
    ax.plot(soc_history, label='Battery SoC (%)', color='blue', linestyle='--', linewidth=2)
    ax.set_title('Price vs Battery State')
    ax.set_xlabel('Hour')
    ax.legend()
    ax.grid(alpha=0.3)

    # Chart 2: Agent Actions
    ax = axes[0, 1]
    colors = ['green' if a >= 0 else 'red' for a in actions]
    ax.bar(range(24), actions, color=colors, alpha=0.8)
    ax.set_title('Agent Actions (Charge/Discharge)')
    ax.set_xlabel('Hour')
    ax.set_ylabel('Action value')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(alpha=0.3)

    # Chart 3: Solar Generation
    ax = axes[0, 2]
    ax.fill_between(range(24), solar_history, alpha=0.4, color='gold')
    ax.plot(solar_history, color='darkorange', linewidth=2)
    ax.set_title('Solar Generation (kW)')
    ax.set_xlabel('Hour')
    ax.grid(alpha=0.3)

    # Chart 4: Temperature & Wind
    ax = axes[1, 0]
    ax.plot(temp_history, label='Temperature (°C)', color='orangered', linewidth=2)
    ax2 = ax.twinx()
    ax2.plot(wind_history, label='Wind Speed (m/s)', color='cornflowerblue', linewidth=2, linestyle='--')
    ax.set_title('Weather Conditions')
    ax.set_xlabel('Hour')
    ax.set_ylabel('Temperature (°C)')
    ax2.set_ylabel('Wind Speed (m/s)')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    ax.grid(alpha=0.3)

    # Chart 5: Voltage & Frequency
    ax = axes[1, 1]
    ax.plot(voltage_history, label='Voltage (p.u.)', color='mediumpurple', linewidth=2)
    ax.axhline(y=1.0, color='mediumpurple', linestyle=':', alpha=0.5, label='Nominal V')
    ax3 = ax.twinx()
    ax3.plot(freq_history, label='Frequency (Hz)', color='hotpink', linewidth=2, linestyle='--')
    ax3.axhline(y=50.0, color='hotpink', linestyle=':', alpha=0.5, label='Nominal f')
    ax.set_title('Grid Health')
    ax.set_xlabel('Hour')
    ax.set_ylabel('Voltage (p.u.)')
    ax3.set_ylabel('Frequency (Hz)')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    ax.grid(alpha=0.3)

    # Chart 6: Carbon Intensity
    ax = axes[1, 2]
    ax.fill_between(range(24), carbon_history, alpha=0.3, color='green')
    ax.plot(carbon_history, color='darkgreen', linewidth=2)
    ax.set_title('Carbon Intensity (g CO₂/kWh)')
    ax.set_xlabel('Hour')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"evaluation_{policy_name.lower()}.png", dpi=150)
    plt.show()
    print(f"📈 Plot saved to evaluation_{policy_name.lower()}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Smart Grid RL Agent")
    parser.add_argument("--mlp", action="store_true", help="Use standard MLP instead of GNN")
    parser.add_argument("--steps", type=int, default=20000, help="Total training timesteps")
    args = parser.parse_args()

    train(use_gnn=not args.mlp, total_timesteps=args.steps)
