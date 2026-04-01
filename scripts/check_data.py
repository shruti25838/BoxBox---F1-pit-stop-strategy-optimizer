import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.settings import settings
from sqlalchemy import create_engine, text

e = create_engine(settings.DATABASE_URL)
c = e.connect()
print(f"Races: {c.execute(text('SELECT COUNT(*) FROM races')).scalar()}")
print(f"Laps: {c.execute(text('SELECT COUNT(*) FROM laps')).scalar()}")
print(f"Pit stops: {c.execute(text('SELECT COUNT(*) FROM pit_stops')).scalar()}")
print(f"Drivers: {c.execute(text('SELECT COUNT(*) FROM drivers')).scalar()}")