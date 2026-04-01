"""
BoxBox Data Ingestion Pipeline
Pulls race telemetry from FastF1 and loads into PostgreSQL.

Usage:
    python data_pipeline/ingest.py --year 2023
    python data_pipeline/ingest.py --year 2023 --round 1
"""

import argparse
import os
import sys

import fastf1
import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.settings import settings
from data_pipeline.models import (
    Base, Race, Driver, Lap, PitStop, WeatherSnapshot,
    TireCompound, WeatherCondition
)


# ─── FastF1 Setup ────────────────────────────────────────

def setup_fastf1():
    cache_dir = settings.FASTF1_CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)
    logger.info(f"FastF1 cache enabled at: {cache_dir}")


# ─── Tire Compound Mapping ───────────────────────────────

COMPOUND_MAP = {
    "SOFT": TireCompound.SOFT,
    "MEDIUM": TireCompound.MEDIUM,
    "HARD": TireCompound.HARD,
    "INTERMEDIATE": TireCompound.INTERMEDIATE,
    "WET": TireCompound.WET,
}


def map_compound(compound_str):
    if compound_str is None:
        return None
    return COMPOUND_MAP.get(str(compound_str).upper())

# ─── Tire Degradation Calculator ─────────────────────────

def compute_tire_degradation(laps_df, driver):
    """
    Compute degradation rate per lap for a driver.
    Degradation = slope of lap time vs tire life within each stint.
    This is a key feature for the RL state space.
    """
    driver_laps = laps_df[laps_df["Driver"] == driver].copy()
    driver_laps = driver_laps.sort_values("LapNumber")

    degradation = []
    current_stint_start = 0

    for idx, row in driver_laps.iterrows():
        tire_life = row.get("TyreLife", 0)
        lap_time = row.get("LapTime")

        # New stint detected
        if tire_life is not None and tire_life <= 1:
            current_stint_start = row["LapNumber"]

        # Convert lap time to seconds
        if lap_time is not None and hasattr(lap_time, "total_seconds"):
            lap_time_sec = lap_time.total_seconds()
        else:
            lap_time_sec = None

        # Need at least 3 laps in a stint to compute slope
        if tire_life and tire_life > 3 and lap_time_sec:
            stint_laps = driver_laps[
                (driver_laps["LapNumber"] >= current_stint_start) &
                (driver_laps["LapNumber"] <= row["LapNumber"])
            ]
            times = stint_laps["LapTime"].dropna()
            if len(times) >= 3:
                time_secs = [
                    t.total_seconds() for t in times
                    if hasattr(t, "total_seconds")
                ]
                if len(time_secs) >= 3:
                    x = np.arange(len(time_secs))
                    slope = np.polyfit(x, time_secs, 1)[0]
                    degradation.append(round(slope, 4))
                    continue

        degradation.append(None)

    return pd.Series(degradation, index=driver_laps.index)


# ─── Gap Calculator ──────────────────────────────────────

def compute_gaps(laps_df, lap_number):
    """
    Compute gap to car ahead and behind for each driver on a given lap.
    Returns dict: {driver_code: (gap_ahead_ms, gap_behind_ms)}
    """
    lap_data = laps_df[laps_df["LapNumber"] == lap_number].copy()

    if lap_data.empty or "Position" not in lap_data.columns:
        return {}

    lap_data = lap_data.dropna(subset=["Position"])
    lap_data = lap_data.sort_values("Position")

    gaps = {}
    drivers = lap_data["Driver"].tolist()
    times = []

    for _, row in lap_data.iterrows():
        lt = row.get("LapTime")
        if lt is not None and hasattr(lt, "total_seconds"):
            times.append(lt.total_seconds() * 1000)
        else:
            times.append(None)

    for i, driver in enumerate(drivers):
        gap_ahead = None
        gap_behind = None

        if i > 0 and times[i] is not None and times[i - 1] is not None:
            gap_ahead = times[i] - times[i - 1]
        if i < len(drivers) - 1 and times[i] is not None and times[i + 1] is not None:
            gap_behind = times[i + 1] - times[i]

        gaps[driver] = (gap_ahead, gap_behind)

    return gaps

# ─── Main Ingestion Logic ────────────────────────────────

def ingest_race(session, year, round_number):
    """Ingest a single race's data into the database."""
    logger.info(f"Loading {year} Round {round_number}...")

    try:
        event = fastf1.get_event(year, round_number)
        race_session = event.get_race()
        race_session.load()
    except Exception as e:
        logger.error(f"Failed to load {year} R{round_number}: {e}")
        return None

    # ── Create or update Race ──
    race = session.query(Race).filter_by(
        year=year, round_number=round_number
    ).first()

    if race is None:
        laps_df = race_session.laps
        race = Race(
            year=year,
            round_number=round_number,
            race_name=event["EventName"],
            circuit_name=event.get("Location", "Unknown"),
            country=event.get("Country", "Unknown"),
            date=event["EventDate"],
            total_laps=int(laps_df["LapNumber"].max()) if len(laps_df) > 0 else None,
        )
        session.add(race)
        session.flush()
        logger.info(f"Created race: {race}")
    else:
        logger.info(f"Race exists: {race}, clearing old data...")
        session.query(Lap).filter_by(race_id=race.id).delete()
        session.query(PitStop).filter_by(race_id=race.id).delete()
        session.query(WeatherSnapshot).filter_by(race_id=race.id).delete()
        session.flush()

    laps_df = race_session.laps
    if laps_df.empty:
        logger.warning(f"No lap data for {year} R{round_number}")
        return race

    # ── Upsert Drivers ──
    drivers_in_race = laps_df["Driver"].unique()
    driver_map = {}

    for driver_code in drivers_in_race:
        driver = session.query(Driver).filter_by(driver_code=driver_code).first()
        if driver is None:
            try:
                results = race_session.results
                info = results[results["Abbreviation"] == driver_code]
                if len(info) > 0:
                    full_name = f"{info.iloc[0]['FirstName']} {info.iloc[0]['LastName']}"
                    team = info.iloc[0].get("TeamName", "Unknown")
                    number = int(info.iloc[0].get("DriverNumber", 0))
                else:
                    full_name, team, number = driver_code, "Unknown", None
            except Exception:
                full_name, team, number = driver_code, "Unknown", None

            driver = Driver(
                driver_code=driver_code,
                full_name=full_name,
                team=team,
                driver_number=number,
            )
            session.add(driver)
            session.flush()

        driver_map[driver_code] = driver.id

    # ── Compute Degradation ──
    logger.info("Computing tire degradation rates...")
    degradation_map = {}
    for driver_code in drivers_in_race:
        degradation_map[driver_code] = compute_tire_degradation(laps_df, driver_code)

    # ── Ingest Laps ──
    logger.info(f"Ingesting {len(laps_df)} laps...")
    lap_objects = []
    unique_laps = sorted(laps_df["LapNumber"].unique())

    for lap_num in unique_laps:
        gaps = compute_gaps(laps_df, lap_num)
        lap_data = laps_df[laps_df["LapNumber"] == lap_num]

        for _, row in lap_data.iterrows():
            driver_code = row["Driver"]
            gap_ahead, gap_behind = gaps.get(driver_code, (None, None))

            # Lap time
            lap_time = row.get("LapTime")
            lap_time_ms = (
                lap_time.total_seconds() * 1000
                if lap_time is not None and hasattr(lap_time, "total_seconds")
                else None
            )

            # Sector times
            s1, s2, s3 = row.get("Sector1Time"), row.get("Sector2Time"), row.get("Sector3Time")

            # Safety car detection
            track_status = str(row.get("TrackStatus", "")) if pd.notna(row.get("TrackStatus")) else None
            is_sc = "4" in (track_status or "")
            is_vsc = "6" in (track_status or "")

            # Get degradation value for this specific lap
            deg_value = None
            if driver_code in degradation_map:
                deg_series = degradation_map[driver_code]
                matching = deg_series[deg_series.index.isin(
                    laps_df[
                        (laps_df["Driver"] == driver_code) &
                        (laps_df["LapNumber"] == lap_num)
                    ].index
                )]
                if not matching.empty:
                    deg_value = matching.iloc[0]

            lap_obj = Lap(
                race_id=race.id,
                driver_id=driver_map[driver_code],
                lap_number=int(lap_num),
                position=int(row["Position"]) if pd.notna(row.get("Position")) else None,
                lap_time_ms=lap_time_ms,
                sector1_ms=s1.total_seconds() * 1000 if s1 is not None and hasattr(s1, "total_seconds") else None,
                sector2_ms=s2.total_seconds() * 1000 if s2 is not None and hasattr(s2, "total_seconds") else None,
                sector3_ms=s3.total_seconds() * 1000 if s3 is not None and hasattr(s3, "total_seconds") else None,
                tire_compound=map_compound(row.get("Compound")),
                tire_life=int(row["TyreLife"]) if pd.notna(row.get("TyreLife")) else None,
                tire_degradation_rate=float(deg_value) if deg_value is not None and not pd.isna(deg_value) else None,
                gap_ahead_ms=gap_ahead,
                gap_behind_ms=gap_behind,
                is_pit_in_lap=bool(row.get("PitInTime") is not None and pd.notna(row.get("PitInTime"))),
                is_pit_out_lap=bool(row.get("PitOutTime") is not None and pd.notna(row.get("PitOutTime"))),
                is_safety_car=is_sc,
                is_virtual_safety_car=is_vsc,
                track_status=track_status,
            )
            lap_objects.append(lap_obj)

    session.bulk_save_objects(lap_objects)
    logger.info(f"Inserted {len(lap_objects)} laps")

    # ── Ingest Pit Stops ──
    logger.info("Ingesting pit stops...")
    pit_count = 0
    for driver_code in drivers_in_race:
        driver_laps = laps_df[laps_df["Driver"] == driver_code].sort_values("LapNumber")
        pit_laps = driver_laps[driver_laps["PitInTime"].notna()]

        for stop_num, (_, row) in enumerate(pit_laps.iterrows(), 1):
            pit_out = row.get("PitOutTime")
            pit_in = row.get("PitInTime")

            if pit_out is not None and pit_in is not None:
                try:
                    duration_ms = (pit_out - pit_in).total_seconds() * 1000
                except Exception:
                    duration_ms = None
            else:
                duration_ms = None

            next_laps = driver_laps[driver_laps["LapNumber"] > row["LapNumber"]]
            new_compound = map_compound(
                next_laps.iloc[0].get("Compound") if len(next_laps) > 0 else None
            )

            pit = PitStop(
                race_id=race.id,
                driver_id=driver_map[driver_code],
                lap_number=int(row["LapNumber"]),
                stop_number=stop_num,
                pit_duration_ms=duration_ms,
                old_compound=map_compound(row.get("Compound")),
                new_compound=new_compound,
            )
            session.add(pit)
            pit_count += 1

    logger.info(f"Inserted {pit_count} pit stops")

    # ── Ingest Weather ──
    logger.info("Ingesting weather data...")
    try:
        weather_df = race_session.weather_data
        if weather_df is not None and not weather_df.empty:
            weather_count = 0
            for lap_num in unique_laps:
                idx = min(
                    int(lap_num / max(unique_laps) * len(weather_df)),
                    len(weather_df) - 1
                )
                w = weather_df.iloc[idx]
                rainfall = bool(w.get("Rainfall", False))

                ws = WeatherSnapshot(
                    race_id=race.id,
                    lap_number=int(lap_num),
                    air_temp=float(w.get("AirTemp")) if pd.notna(w.get("AirTemp")) else None,
                    track_temp=float(w.get("TrackTemp")) if pd.notna(w.get("TrackTemp")) else None,
                    humidity=float(w.get("Humidity")) if pd.notna(w.get("Humidity")) else None,
                    wind_speed=float(w.get("WindSpeed")) if pd.notna(w.get("WindSpeed")) else None,
                    wind_direction=float(w.get("WindDirection")) if pd.notna(w.get("WindDirection")) else None,
                    rainfall=rainfall,
                    weather_condition=WeatherCondition.WET if rainfall else WeatherCondition.DRY,
                )
                session.add(ws)
                weather_count += 1
            logger.info(f"Inserted {weather_count} weather snapshots")
    except Exception as e:
        logger.warning(f"Weather data unavailable: {e}")

    session.commit()
    logger.info(f"Successfully ingested {year} R{round_number}: {race.race_name}")
    return race

# ─── CLI ─────────────────────────────────────────────────

def ingest_season(session, year, start_round=1, end_round=None):
    """Ingest all races in a season."""
    schedule = fastf1.get_event_schedule(year)
    races = schedule[schedule["EventFormat"] != "testing"]

    if end_round is None:
        end_round = len(races)

    logger.info(f"Ingesting {year} season: rounds {start_round} to {end_round}")

    success, failed = 0, 0
    for _, event in races.iterrows():
        rnd = event["RoundNumber"]
        if rnd < start_round or rnd > end_round:
            continue
        if ingest_race(session, year, rnd):
            success += 1
        else:
            failed += 1

    logger.info(f"Season {year} complete: {success} ingested, {failed} failed")


def main():
    parser = argparse.ArgumentParser(description="BoxBox Data Ingestion")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--round", type=int, help="Specific round number")
    parser.add_argument("--start-round", type=int, default=1)
    parser.add_argument("--end-round", type=int)
    args = parser.parse_args()

    setup_fastf1()

    engine = create_engine(settings.DATABASE_URL, echo=False)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        if args.round:
            ingest_race(session, args.year, args.round)
        else:
            ingest_season(session, args.year, args.start_round, args.end_round)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
