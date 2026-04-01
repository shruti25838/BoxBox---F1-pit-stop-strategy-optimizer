"""
BoxBox Evaluation — PPO Agent vs Baseline
Runs both agents on the same races and compares results.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import PPO
from rl_environment.race_env import F1RaceEnv, ACTION_NAMES
from rl_environment.baseline_agent import BaselineAgent

NUM_EPISODES = 50

# ─── Load PPO Agent ──────────────────────────────────────

print("Loading PPO agent...")
env = F1RaceEnv()
model = PPO.load("models/best/best_model", env=env)

# ─── Baseline Agent ──────────────────────────────────────

baseline = BaselineAgent()

# ─── Evaluation Function ─────────────────────────────────

def evaluate_agent(agent_type, env, num_episodes):
    """Run an agent for N episodes, collect stats."""
    rewards = []
    positions = []
    pit_counts = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        if agent_type == "baseline":
            baseline.reset()

        total_reward = 0
        done = False

        while not done:
            if agent_type == "ppo":
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = baseline.predict(obs)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        positions.append(info["position"])
        pit_counts.append(info["pit_count"])

    return {
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "mean_position": np.mean(positions),
        "std_position": np.std(positions),
        "mean_pits": np.mean(pit_counts),
    }

# ─── Run Evaluation ──────────────────────────────────────

print(f"\nEvaluating PPO agent over {NUM_EPISODES} episodes...")
ppo_stats = evaluate_agent("ppo", env, NUM_EPISODES)

print(f"Evaluating baseline agent over {NUM_EPISODES} episodes...")
baseline_stats = evaluate_agent("baseline", env, NUM_EPISODES)

# ─── Results ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("BOXBOX EVALUATION RESULTS")
print("=" * 60)

print(f"\n{'Metric':<25} {'PPO Agent':>15} {'Baseline':>15}")
print("-" * 55)
print(f"{'Mean Reward':<25} {ppo_stats['mean_reward']:>15.1f} {baseline_stats['mean_reward']:>15.1f}")
print(f"{'Reward Std':<25} {ppo_stats['std_reward']:>15.1f} {baseline_stats['std_reward']:>15.1f}")
print(f"{'Mean Final Position':<25} {ppo_stats['mean_position']:>15.1f} {baseline_stats['mean_position']:>15.1f}")
print(f"{'Position Std':<25} {ppo_stats['std_position']:>15.1f} {baseline_stats['std_position']:>15.1f}")
print(f"{'Mean Pit Stops':<25} {ppo_stats['mean_pits']:>15.1f} {baseline_stats['mean_pits']:>15.1f}")

print("\n" + "-" * 55)
reward_delta = ppo_stats['mean_reward'] - baseline_stats['mean_reward']
position_delta = baseline_stats['mean_position'] - ppo_stats['mean_position']
print(f"{'Reward Improvement':<25} {reward_delta:>+15.1f}")
print(f"{'Positions Gained':<25} {position_delta:>+15.1f}")
print("=" * 60)

env.close()