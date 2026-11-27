"""
tests/test_marl_and_physics.py — Test suite for IEEE AC Power Flow and MARL Environment.
"""

import os
import pytest
import numpy as np
import torch

from grid_physics import IEEEMicrogridPhysics, PowerFlowResult
from marl_env import MultiAgentMicrogridEnv
from marl_train import ActorCritic, MultiAgentPPOTrainer


class TestGridPhysics:
    def test_power_flow_convergence_nominal(self):
        solver = IEEEMicrogridPhysics()
        p_net = np.array([0.0, 5.0, 15.0, -10.0, -9.0])
        q_net = np.array([0.0, 1.0, 0.5, -3.0, -2.5])
        res = solver.solve_ac_power_flow(p_net, q_net)

        assert res.converged
        assert res.iterations <= 10
        assert len(res.bus_voltages) == 5
        assert np.all(res.bus_voltages > 0.85)
        assert np.all(res.bus_voltages < 1.15)
        assert res.total_loss_p_kw >= 0.0

    def test_voltage_drops_on_heavy_load(self):
        solver = IEEEMicrogridPhysics()
        # Heavy load on residential branch
        p_net_heavy = np.array([0.0, 0.0, 0.0, -28.0, -25.0])
        q_net_heavy = np.array([0.0, 0.0, 0.0, -8.0, -7.0])
        res = solver.solve_ac_power_flow(p_net_heavy, q_net_heavy)

        # Bus 4 should have lower voltage than Bus 1 due to feeder line impedance
        assert res.bus_voltages[4] < res.bus_voltages[1]
        assert res.total_loss_p_kw > 0.5

    def test_frequency_swing_dynamics(self):
        solver = IEEEMicrogridPhysics()
        # Generation deficit scenario -> frequency dips
        p_deficit = np.array([0.0, -10.0, 0.0, -15.0, -12.0])
        q = np.zeros(5)
        res = solver.solve_ac_power_flow(p_deficit, q)
        assert res.frequency_hz <= 50.0
        assert res.rocof_hz_s <= 0.0


class TestMARLEnvironment:
    @pytest.fixture
    def env(self):
        return MultiAgentMicrogridEnv()

    def test_agent_registration(self, env):
        assert set(env.agents) == {"bess_agent", "prosumer_agent", "generator_agent"}

    def test_reset_structure(self, env):
        obs, info = env.reset(seed=42)
        for a in env.agents:
            assert a in obs
            assert env.observation_spaces[a].contains(obs[a])
        assert "step" in info

    def test_step_execution(self, env):
        obs, _ = env.reset(seed=10)
        random_actions = {a: env.action_spaces[a].sample() for a in env.agents}
        next_obs, rewards, dones, info = env.step(random_actions)

        for a in env.agents:
            assert a in next_obs
            assert a in rewards
            assert isinstance(rewards[a], float)
            assert not np.isnan(rewards[a])
            assert a in dones

        assert "power_flow" in info
        pf = info["power_flow"]
        assert len(pf["bus_voltages"]) == 5
        assert 48.0 <= pf["freq_hz"] <= 52.0
        assert pf["losses_kw"] >= 0.0

    def test_battery_bounds(self, env):
        env.reset()
        # Force aggressive charge for multiple steps
        for _ in range(5):
            env.step({
                "bess_agent": np.array([-1.0], dtype=np.float32),
                "prosumer_agent": np.array([0.0, -1.0], dtype=np.float32),
                "generator_agent": np.array([0.0, 0.0], dtype=np.float32)
            })
        assert 0.05 <= env.bess_soc <= 1.0
        assert 0.15 <= env.ev_soc <= 1.0


class TestMARLTrainer:
    def test_actor_critic_forward(self):
        model = ActorCritic(obs_dim=6, act_dim=2)
        x = torch.randn(4, 6)
        dist, value = model(x)
        action, log_p, val = model.act(x)
        assert action.shape == (4, 2)
        assert log_p.shape == (4, 1)
        assert val.shape == (4, 1)

    def test_short_training_and_checkpoint(self, tmp_path):
        env = MultiAgentMicrogridEnv()
        trainer = MultiAgentPPOTrainer(env)
        # Train for 2 episodes to verify pipeline integrity
        history = trainer.train(num_episodes=2, ppo_epochs=1)
        for a in env.agents:
            assert len(history[a]) == 2

        ckpt_path = str(tmp_path / "test_marl_ckpt.pt")
        trainer.save_models(ckpt_path)
        assert os.path.exists(ckpt_path)
        trainer.load_models(ckpt_path)
