"""
BoxBox F1 Race Environment
Custom Gymnasium environment that simulates an F1 race lap-by-lap
using real telemetry data from PostgreSQL.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from configs.settings import settings
from data_pipeline.models import Race, Lap, Driver, PitStop


# ─── Constants ───────────────────────────────────────────

# Action space
STAY_OUT = 0
PIT_SOFT = 1
PIT_MEDIUM = 2
PIT_HARD = 3

ACTION_NAMES = {
    0: "STAY_OUT",
    1: "PIT_SOFT",
    2: "PIT_MEDIUM",
    3: "PIT_HARD",
}

# Tire compound mapping
COMPOUND_TO_INT = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
}

# Average pit stop time loss in milliseconds
PIT_LOSS_MS = 22000

# Degradation threshold — above this, tire failure risk
TIRE_FAILURE_THRESHOLD = 0.25

# Max tire life before near-certain failure
MAX_TIRE_LIFE = 40

# ─── Environment ─────────────────────────────────────────

class F1RaceEnv(gym.Env):
    """
    Simulates an F1 race lap-by-lap using real telemetry.
    The agent decides each lap: stay out or pit for a specific compound.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, race_id=None):
        super().__init__()

        # Database connection
        engine = create_engine(settings.DATABASE_URL)
        Session = sessionmaker(bind=engine)
        self.session = Session()

        # Action space: 4 discrete actions
        self.action_space = spaces.Discrete(4)

        # Observation space: 9 features, all normalized to [0, 1]
        # [lap_progress, tire_compound, tire_life_norm, degradation_norm,
        #  position_norm, gap_ahead_norm, gap_behind_norm, is_safety_car, track_temp_norm]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(9,), dtype=np.float32
        )

        # Store available race IDs
        if race_id:
            self.race_ids = [race_id]
        else:
            races = self.session.query(Race.id).all()
            self.race_ids = [r.id for r in races]

        if not self.race_ids:
            raise ValueError("No races found in database. Run ingestion first.")

        # Will be set in reset()
        self.race = None
        self.laps_data = None
        self.current_lap = 0
        self.total_laps = 0
        self.driver_id = None
        self.driver_code = None

        # Tire state (agent's simulated state)
        self.tire_compound = None
        self.tire_life = 0
        self.degradation_rate = 0.0
        self.position = 0
        self.pit_count = 0

    def reset(self, seed=None, options=None):
        """Start a new episode — load a random race and driver."""
        super().reset(seed=seed)

        # Pick a random race
        race_id = random.choice(self.race_ids)
        self.race = self.session.query(Race).filter_by(id=race_id).first()
        self.total_laps = self.race.total_laps or 57

        # Load all laps for this race, sorted
        self.laps_data = (
            self.session.query(Lap)
            .filter_by(race_id=race_id)
            .order_by(Lap.lap_number)
            .all()
        )

        # Pick a random driver from this race
        driver_ids = list(set(lap.driver_id for lap in self.laps_data))
        self.driver_id = random.choice(driver_ids)

        # Get driver code for logging
        driver = self.session.query(Driver).filter_by(id=self.driver_id).first()
        self.driver_code = driver.driver_code if driver else "UNK"

        # Get this driver's laps only
        self.driver_laps = [
            lap for lap in self.laps_data if lap.driver_id == self.driver_id
        ]
        self.driver_laps.sort(key=lambda x: x.lap_number)

        # Initialize from first lap
        if self.driver_laps:
            first_lap = self.driver_laps[0]
            self.tire_compound = first_lap.tire_compound.value if first_lap.tire_compound else "MEDIUM"
            self.tire_life = first_lap.tire_life or 1
            self.degradation_rate = first_lap.tire_degradation_rate or 0.0
            self.position = first_lap.position or 10
        else:
            self.tire_compound = "MEDIUM"
            self.tire_life = 1
            self.degradation_rate = 0.0
            self.position = 10

        self.current_lap = 0
        self.pit_count = 0

        return self._get_observation(), {}

    def _get_observation(self):
        """Build the 9-dimensional state vector, normalized to [0, 1]."""
        if self.current_lap < len(self.driver_laps):
            lap = self.driver_laps[self.current_lap]
            gap_ahead = lap.gap_ahead_ms or 0.0
            gap_behind = lap.gap_behind_ms or 0.0
            is_sc = float(lap.is_safety_car or False)
            track_temp = lap.track_temp or 30.0
        else:
            gap_ahead = 0.0
            gap_behind = 0.0
            is_sc = 0.0
            track_temp = 30.0

        obs = np.array([
            # 1. Lap progress: 0.0 = start, 1.0 = end of race
            self.current_lap / max(self.total_laps, 1),

            # 2. Tire compound: normalized to [0, 1]
            COMPOUND_TO_INT.get(self.tire_compound, 1) / 4.0,

            # 3. Tire life: normalized, 40 laps = max
            min(self.tire_life / MAX_TIRE_LIFE, 1.0),

            # 4. Degradation rate: clipped and normalized
            min(abs(self.degradation_rate) / TIRE_FAILURE_THRESHOLD, 1.0),

            # 5. Position: normalized, P1=0.0, P20=1.0
            min((self.position - 1) / 19.0, 1.0),

            # 6. Gap ahead: normalized, cap at 30 seconds
            min(gap_ahead / 30000.0, 1.0),

            # 7. Gap behind: normalized, cap at 30 seconds
            min(gap_behind / 30000.0, 1.0),

            # 8. Safety car: binary
            is_sc,

            # 9. Track temperature: normalized, range 15-55°C
            min(max((track_temp - 15.0) / 40.0, 0.0), 1.0),
          ], dtype=np.float32)

        # Safety: replace any NaN or inf with 0
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
        # Clip to observation space bounds
        obs = np.clip(obs, 0.0, 1.0)

        return obs

    def _simulate_pit_stop(self, new_compound):
        """Simulate a pit stop — reset tires, apply time penalty."""
        self.tire_compound = new_compound
        self.tire_life = 1
        self.degradation_rate = 0.0
        self.pit_count += 1

        # Estimate position loss from pit stop
        # In reality depends on gaps, but ~2-3 positions is average
        if self.current_lap < len(self.driver_laps):
            lap = self.driver_laps[self.current_lap]
            gap_behind = lap.gap_behind_ms if lap.gap_behind_ms is not None and not np.isnan(lap.gap_behind_ms) else 5000.0

            # How many cars pass you during a 22-second stop
            positions_lost = max(1, int(PIT_LOSS_MS / max(gap_behind, 1000.0)))
            positions_lost = min(positions_lost, 5)  # Cap at 5
        else:
            positions_lost = 2

        self.position = min(self.position + positions_lost, 20)
        return positions_lost

    def step(self, action):
        """
        Advance one lap. The agent chooses: stay out or pit.
        Returns: observation, reward, terminated, truncated, info
        """
        reward = 0.0
        info = {}
        terminated = False
        truncated = False

        positions_lost_to_pit = 0

        # ── Execute Action ──
        if action == PIT_SOFT:
            positions_lost_to_pit = self._simulate_pit_stop("SOFT")
            info["pit"] = "SOFT"
        elif action == PIT_MEDIUM:
            positions_lost_to_pit = self._simulate_pit_stop("MEDIUM")
            info["pit"] = "MEDIUM"
        elif action == PIT_HARD:
            positions_lost_to_pit = self._simulate_pit_stop("HARD")
            info["pit"] = "HARD"
        else:
            # Stay out — tires age
            self.tire_life += 1
            info["pit"] = None

        # ── Advance to next lap ──
        self.current_lap += 1

        # ── Update state from real data ──
        if self.current_lap < len(self.driver_laps):
            lap = self.driver_laps[self.current_lap]

            # Update degradation from real data if not freshly pitted
            if action == STAY_OUT and lap.tire_degradation_rate is not None:
                deg = lap.tire_degradation_rate
                self.degradation_rate = deg if not np.isnan(deg) else self.degradation_rate

            # Track real position changes (from other cars pitting, etc.)
            real_position = lap.position or self.position
            if action == STAY_OUT:
                # Gain positions as others pit
                if real_position < self.position:
                    positions_gained = self.position - real_position
                    self.position = max(1, self.position - max(1, positions_gained // 2))

        # ── Reward Calculation ──
        reward = self._calculate_reward(action, positions_lost_to_pit)

        # ── Check if race is over ──
        if self.current_lap >= self.total_laps - 1 or self.current_lap >= len(self.driver_laps) - 1:
            terminated = True
            # Bonus for finishing position
            reward += (20 - self.position) * 0.5

        info["lap"] = self.current_lap
        info["position"] = self.position
        info["tire"] = self.tire_compound
        info["tire_life"] = self.tire_life
        info["degradation"] = self.degradation_rate
        info["pit_count"] = self.pit_count

        return self._get_observation(), reward, terminated, truncated, info

    def _calculate_reward(self, action, positions_lost_to_pit):
        """
        The reward function — this is the heart of the RL system.
        
        The agent must learn to balance:
        - Short-term cost of pitting (lose positions now)
        - Long-term benefit of fresh tires (faster laps, fewer risks)
        - Opportunistic pitting (safety cars = cheap pit stops)
        """
        reward = 0.0

        is_pitting = action != STAY_OUT
        is_safety_car = False
        if self.current_lap < len(self.driver_laps):
            lap = self.driver_laps[self.current_lap]
            is_safety_car = lap.is_safety_car or False

        # ── 1. Position Change Penalty/Reward ──
        # Losing positions from pitting is bad, but sometimes necessary
        if is_pitting:
            reward -= positions_lost_to_pit * 2.0

        # ── 2. Tire Failure Punishment ──
        # If you stay out on dying tires, heavy penalty
        if not is_pitting:
            if self.degradation_rate >= TIRE_FAILURE_THRESHOLD:
                reward -= 10.0  # Catastrophic — tire could explode
            elif self.degradation_rate >= TIRE_FAILURE_THRESHOLD * 0.75:
                reward -= 3.0   # Dangerous — you're gambling
            elif self.tire_life >= MAX_TIRE_LIFE:
                reward -= 15.0  # Way past any reasonable tire life

        # ── 3. Smart Pit Timing Reward ──
        # Pitting under safety car is optimal — you lose less time
        if is_pitting and is_safety_car:
            reward += 8.0  # Great decision

        # Pitting when tires are actually worn is good
        if is_pitting and self.degradation_rate >= TIRE_FAILURE_THRESHOLD * 0.5:
            reward += 3.0  # Tires needed changing

        # Pitting on fresh tires is wasteful
        if is_pitting and self.tire_life < 5:
            reward -= 5.0  # Why are you pitting on new tires?

        # ── 4. Compound Choice Reward ──
        # Reward smart compound selection based on remaining laps
        remaining_laps = self.total_laps - self.current_lap
        if is_pitting:
            if action == PIT_SOFT and remaining_laps <= 15:
                reward += 2.0  # Softs for a short final stint — smart
            elif action == PIT_SOFT and remaining_laps > 25:
                reward -= 2.0  # Softs won't last that long
            elif action == PIT_HARD and remaining_laps <= 10:
                reward -= 2.0  # Hards for 10 laps? Wasted durability
            elif action == PIT_HARD and remaining_laps > 25:
                reward += 2.0  # Hards for a long stint — smart

        # ── 5. Staying Out Reward ──
        # Small positive reward for staying out on healthy tires
        # Prevents the agent from pitting every lap
        if not is_pitting and self.degradation_rate < TIRE_FAILURE_THRESHOLD * 0.5:
            reward += 0.5  # Tires are fine, good call staying out

        # ── 6. Excessive Pitting Penalty ──
        # More than 3 stops in a race is almost never optimal
        if is_pitting and self.pit_count > 3:
            reward -= 5.0  # Too many stops

        return reward

    def close(self):
        """Clean up database session."""
        if self.session:
            self.session.close()