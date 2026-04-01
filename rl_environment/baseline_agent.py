"""
BoxBox Baseline Agent
Fixed-window pit strategy — pits between laps 20-25 and again at 40-45.
This is the "dumb" strategy that PPO must beat.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_environment.race_env import STAY_OUT, PIT_MEDIUM, PIT_HARD, PIT_SOFT


class BaselineAgent:
    """
    Rule-based strategy:
    - First stint: start on whatever compound, pit between laps 18-22
    - Second stint: pit for hards, pit again between laps 38-42
    - Final stint: pit for softs if enough laps remain
    
    This mimics a conservative real-world 2-stop strategy.
    """

    def __init__(self):
        self.pit_count = 0

    def reset(self):
        self.pit_count = 0

    def predict(self, obs, info=None):
        """
        Decide action based on simple rules.
        obs[0] = lap_progress (0 to 1)
        obs[2] = tire_life_norm (0 to 1, where 1 = 40 laps)
        obs[3] = degradation_norm (0 to 1, where 1 = failure threshold)
        """
        lap_progress = obs[0]
        tire_life_norm = obs[2]
        degradation_norm = obs[3]

        # First pit window: around 35-40% race progress
        if self.pit_count == 0 and lap_progress >= 0.35 and lap_progress <= 0.42:
            self.pit_count += 1
            return PIT_HARD  # Switch to hards for a long second stint

        # Second pit window: around 65-75% race progress
        if self.pit_count == 1 and lap_progress >= 0.65 and lap_progress <= 0.75:
            self.pit_count += 1
            return PIT_SOFT  # Switch to softs for a sprint finish

        # Emergency pit: degradation is dangerously high
        if degradation_norm >= 0.85:
            self.pit_count += 1
            if lap_progress > 0.7:
                return PIT_SOFT
            else:
                return PIT_HARD

        # Emergency pit: tire life way too high
        if tire_life_norm >= 0.85:
            self.pit_count += 1
            return PIT_MEDIUM

        return STAY_OUT