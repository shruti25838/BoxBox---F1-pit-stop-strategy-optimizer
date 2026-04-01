"""
BoxBox Database Models
Stores all race telemetry, predictions, and reward history.
"""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, Float, String, DateTime, Boolean,
    ForeignKey, Enum, Index, UniqueConstraint, Text,
    create_engine
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
import enum

Base = declarative_base()


# ─── Enums ───────────────────────────────────────────────

class TireCompound(str, enum.Enum):
    SOFT = "SOFT"
    MEDIUM = "MEDIUM"
    HARD = "HARD"
    INTERMEDIATE = "INTERMEDIATE"
    WET = "WET"


class WeatherCondition(str, enum.Enum):
    DRY = "DRY"
    DAMP = "DAMP"
    WET = "WET"


class StrategyAction(str, enum.Enum):
    STAY_OUT = "STAY_OUT"
    PIT_SOFT = "PIT_SOFT"
    PIT_MEDIUM = "PIT_MEDIUM"
    PIT_HARD = "PIT_HARD"

# ─── Core Tables ─────────────────────────────────────────

class Race(Base):
    """One row per Grand Prix."""
    __tablename__ = "races"

    id = Column(Integer, primary_key=True, autoincrement=True)
    year = Column(Integer, nullable=False)
    round_number = Column(Integer, nullable=False)
    race_name = Column(String(128), nullable=False)
    circuit_name = Column(String(128), nullable=False)
    country = Column(String(64))
    date = Column(DateTime, nullable=False)
    total_laps = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    laps = relationship("Lap", back_populates="race", cascade="all, delete-orphan")
    pit_stops = relationship("PitStop", back_populates="race", cascade="all, delete-orphan")
    weather_snapshots = relationship("WeatherSnapshot", back_populates="race", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("year", "round_number", name="uq_race_year_round"),
    )

    def __repr__(self):
        return f"<Race {self.year} R{self.round_number}: {self.race_name}>"


class Driver(Base):
    """Driver reference table."""
    __tablename__ = "drivers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    driver_code = Column(String(3), unique=True, nullable=False)
    full_name = Column(String(128), nullable=False)
    team = Column(String(64))
    driver_number = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)

    laps = relationship("Lap", back_populates="driver")
    pit_stops = relationship("PitStop", back_populates="driver")

class Lap(Base):
    """
    One row per driver per lap.
    This is the primary telemetry table — the RL environment reads from here.
    """
    __tablename__ = "laps"

    id = Column(Integer, primary_key=True, autoincrement=True)
    race_id = Column(Integer, ForeignKey("races.id"), nullable=False)
    driver_id = Column(Integer, ForeignKey("drivers.id"), nullable=False)

    lap_number = Column(Integer, nullable=False)
    position = Column(Integer)
    lap_time_ms = Column(Float)
    sector1_ms = Column(Float)
    sector2_ms = Column(Float)
    sector3_ms = Column(Float)

    # Tire state
    tire_compound = Column(Enum(TireCompound))
    tire_life = Column(Integer)
    tire_degradation_rate = Column(Float)

    # Gaps
    gap_ahead_ms = Column(Float)
    gap_behind_ms = Column(Float)

    # Flags
    is_pit_in_lap = Column(Boolean, default=False)
    is_pit_out_lap = Column(Boolean, default=False)
    is_safety_car = Column(Boolean, default=False)
    is_virtual_safety_car = Column(Boolean, default=False)

    # Track conditions
    track_status = Column(String(32))
    air_temp = Column(Float)
    track_temp = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    race = relationship("Race", back_populates="laps")
    driver = relationship("Driver", back_populates="laps")

    __table_args__ = (
        UniqueConstraint("race_id", "driver_id", "lap_number", name="uq_lap"),
        Index("ix_lap_race_driver", "race_id", "driver_id"),
        Index("ix_lap_race_lap", "race_id", "lap_number"),
    )
class PitStop(Base):
    """Records each pit stop event with timing and tire choice."""
    __tablename__ = "pit_stops"

    id = Column(Integer, primary_key=True, autoincrement=True)
    race_id = Column(Integer, ForeignKey("races.id"), nullable=False)
    driver_id = Column(Integer, ForeignKey("drivers.id"), nullable=False)

    lap_number = Column(Integer, nullable=False)
    stop_number = Column(Integer)
    pit_duration_ms = Column(Float)
    total_pit_time_ms = Column(Float)

    old_compound = Column(Enum(TireCompound))
    new_compound = Column(Enum(TireCompound))

    position_before = Column(Integer)
    position_after = Column(Integer)

    created_at = Column(DateTime, default=datetime.utcnow)

    race = relationship("Race", back_populates="pit_stops")
    driver = relationship("Driver", back_populates="pit_stops")


class WeatherSnapshot(Base):
    """Weather conditions at each lap of a race."""
    __tablename__ = "weather_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    race_id = Column(Integer, ForeignKey("races.id"), nullable=False)
    lap_number = Column(Integer)
    air_temp = Column(Float)
    track_temp = Column(Float)
    humidity = Column(Float)
    wind_speed = Column(Float)
    wind_direction = Column(Float)
    rainfall = Column(Boolean, default=False)
    weather_condition = Column(Enum(WeatherCondition))

    created_at = Column(DateTime, default=datetime.utcnow)

    race = relationship("Race", back_populates="weather_snapshots")


# ─── Database Init ───────────────────────────────────────

def init_db(database_url: str):
    """Create all tables."""
    engine = create_engine(database_url, echo=True)
    Base.metadata.create_all(engine)
    return engine


def get_session(database_url: str):
    """Get a database session."""
    engine = create_engine(database_url)
    Session = sessionmaker(bind=engine)
    return Session()