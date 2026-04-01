"""Initialize the BoxBox database — creates all tables."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.settings import settings
from data_pipeline.models import init_db

if __name__ == "__main__":
    print(f"Connecting to: {settings.DATABASE_URL}")
    engine = init_db(settings.DATABASE_URL)
    print("All tables created successfully.")
