"""Quick test — step through a race with random actions."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_environment.race_env import F1RaceEnv, ACTION_NAMES

env = F1RaceEnv()
obs, info = env.reset()

print(f"Race: {env.race.race_name} | Driver: {env.driver_code}")
print(f"Total laps: {env.total_laps}")
print(f"Starting obs: {obs}")
print("-" * 60)

total_reward = 0
for step in range(env.total_laps):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if info.get("pit"):
        print(f"Lap {info['lap']:3d} | {ACTION_NAMES[action]:10s} | "
              f"P{info['position']:2d} | {info['tire']:6s} life={info['tire_life']:2d} | "
              f"deg={info['degradation']:.4f} | reward={reward:+.1f}")

    if terminated:
        break

print("-" * 60)
print(f"Race finished | Final position: P{info['position']} | "
      f"Pit stops: {info['pit_count']} | Total reward: {total_reward:.1f}")

env.close()