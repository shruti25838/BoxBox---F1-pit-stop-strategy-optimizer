import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # Database
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_NAME = os.getenv("DB_NAME", "boxbox")
    DB_USER = os.getenv("DB_USER", "boxbox")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "boxbox_dev")

    # FastF1
    FASTF1_CACHE_DIR = os.getenv("FASTF1_CACHE_DIR", "./cache/fastf1")
        # Auth
    JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-change-me")
    JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")

    @property
    def DATABASE_URL(self):
        return f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"


settings = Settings()