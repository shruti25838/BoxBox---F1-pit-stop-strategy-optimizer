"""
BoxBox PPO Training Script
Trains the RL agent on historical race data.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from rl_environment.race_env import F1RaceEnv

# ─── Config ──────────────────────────────────────────────

TOTAL_TIMESTEPS = 500_000  
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99
CLIP_RANGE = 0.2
MODEL_DIR = "models"
LOG_DIR = "logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ─── Environment Setup ───────────────────────────────────

print("Creating training environment...")
env = F1RaceEnv()

print("Creating evaluation environment...")
eval_env = F1RaceEnv()

# ─── PPO Agent ───────────────────────────────────────────

print("Initializing PPO agent...")
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    n_epochs=N_EPOCHS,
    gamma=GAMMA,
    clip_range=CLIP_RANGE,
    verbose=1,
    tensorboard_log=LOG_DIR,
)

# ─── Callbacks ───────────────────────────────────────────

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=f"{MODEL_DIR}/best",
    log_path=LOG_DIR,
    eval_freq=5000,
    n_eval_episodes=10,
    deterministic=True,
)

# ─── Train ───────────────────────────────────────────────

print(f"Training for {TOTAL_TIMESTEPS} timesteps...")
print("This will take a few minutes.")
print("-" * 60)

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=eval_callback,
    progress_bar=True,
)

# ─── Save ────────────────────────────────────────────────

model.save(f"{MODEL_DIR}/boxbox_ppo_v1")
print("-" * 60)
print(f"Training complete. Model saved to {MODEL_DIR}/boxbox_ppo_v1")

env.close()
eval_env.close()
