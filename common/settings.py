import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    # Postgres
    pg_user: str = os.getenv("POSTGRES_USER", "marketpulse")
    pg_password: str = os.getenv("POSTGRES_PASSWORD", "marketpulse")
    pg_db: str = os.getenv("POSTGRES_DB", "marketpulse")
    pg_host: str = os.getenv("POSTGRES_HOST", "localhost")
    pg_port: int = int(os.getenv("POSTGRES_PORT", "5432"))

    # Optional external API keys
    fred_api_key: str = os.getenv("FRED_API_KEY", "")

    def pgsql_dsn(self) -> str:
        return f"postgresql+psycopg2://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"

settings = Settings()
