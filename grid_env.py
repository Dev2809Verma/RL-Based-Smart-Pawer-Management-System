import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class SmartGridEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super(SmartGridEnv, self).__init__()

        # Action: Continuous between -1.0 (Full Discharge) and 1.0 (Full Charge)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation Space: [SoC, Current Price, Price+1hr, Price+2hr, Current Solar, Temperature, Wind Speed, Voltage, Frequency, Carbon Intensity]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 49.0, 0.0]),
            high=np.array([1.0, 100.0, 100.0, 100.0, 20.0, 40.0, 30.0, 1.1, 51.0, 1000.0]),
            dtype=np.float32
        )

        # Load CSV Data
        # Load CSV Data and ensure weather columns exist
        self.df = pd.read_csv("smart_grid_data.csv")
        if 'temperature' not in self.df.columns:
            # Generate synthetic temperature (°C) around 25°C with ±5°C variation
            self.df['temperature'] = np.random.normal(loc=25.0, scale=5.0, size=len(self.df))
        if 'wind_speed' not in self.df.columns:
            # Generate synthetic wind speed (m/s) around 5 m/s with ±2 m/s variation
            self.df['wind_speed'] = np.random.normal(loc=5.0, scale=2.0, size=len(self.df))

        self.max_capacity = 50.0       # kWh Battery Capacity
        self.max_charge_rate = 15.0    # kW max charge/discharge power per hour
        self.battery_efficiency = 0.95 # 95% charging efficiency
        self.house_load = 5.0          # kW nominal baseline house load
        
        self.current_step = 0
        self.episode_start_idx = 0
        self.max_steps = 24  # Simulate 24 hours per episode

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Pick a random day from our 365-day dataset to train on
        max_start_idx = len(self.df) - self.max_steps - 5
        self.episode_start_idx = int(self.np_random.integers(0, max_start_idx))
        self.current_step = 0
        
        self.soc = 0.5  # Start battery at 50% charge
        return self._get_obs(), {}

    def _get_obs(self):
        idx = self.episode_start_idx + self.current_step
        
        # Extract current values and look-ahead forecast values
        price_now = float(self.df.iloc[idx]['electricity_price'])
        price_1hr = float(self.df.iloc[idx+1]['electricity_price'])
        price_2hr = float(self.df.iloc[idx+2]['electricity_price'])
        solar_now = float(self.df.iloc[idx]['solar_generation'])
        
        temperature = float(self.df.iloc[idx]['temperature'])
        wind_speed = float(self.df.iloc[idx]['wind_speed'])
        voltage = float(self.df.iloc[idx]['voltage'])
        frequency = float(self.df.iloc[idx]['frequency'])
        carbon_intensity = float(self.df.iloc[idx]['carbon_intensity'])
        raw_obs = np.array([self.soc, price_now, price_1hr, price_2hr, solar_now,
                            temperature, wind_speed, voltage, frequency, carbon_intensity],
                           dtype=np.float32)
        return np.clip(raw_obs, self.observation_space.low, self.observation_space.high)

    def step(self, action):
        obs = self._get_obs()
        price_now = obs[1]
        solar_now = obs[4]
        
        action_val = action[0] * self.max_charge_rate
        
        # Apply battery charging physics and efficiency bounds
        old_soc = self.soc
        if action_val >= 0:
            energy_added = (action_val * self.battery_efficiency) / self.max_capacity
            self.soc = np.clip(self.soc + energy_added, 0.0, 1.0)
        else:
            energy_removed = (action_val / self.battery_efficiency) / self.max_capacity
            self.soc = np.clip(self.soc + energy_removed, 0.0, 1.0)
            
        actual_energy_moved = (self.soc - old_soc) * self.max_capacity

        # Advanced Financial Reward Mapping
        # Positive reward for selling/discharging power during price peaks
        # Penalizes drawing expensive baseline grid power to charge the battery
        cost_saved = -actual_energy_moved * (price_now / 100.0)
        
        # Battery Health Constraint: Minor penalty for aggressive back-and-forth cycling
        battery_wear_penalty = -0.05 * np.abs(action_val)
        
        reward = cost_saved + battery_wear_penalty

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {}
