"""Runtime configuration, loaded from environment (docker compose injects from .env)."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- LLM ----
    # "grok" hits the real xAI API; "mock" runs a deterministic local classifier so the
    # stack boots and demos without a funded API key.
    llm_provider: str = "grok"
    xai_api_key: str = ""
    xai_base_url: str = "https://api.x.ai/v1"
    grok_model: str = "grok-4-fast"
    llm_timeout_seconds: float = 30.0

    # ---- Database ----
    database_url: str = "postgresql+psycopg://tsc:tsc@db:5432/tsc"

    # ---- Ingest ----
    ingest_csv_path: str = "/data/twcs.csv"
    ingest_limit: int = 5000  # 0 = whole file
    ingest_rate_limit: float = 100.0  # inbound admission, records/sec
    ingest_batch_size: int = 500

    # ---- Worker ----
    worker_concurrency: int = 8
    outbound_rate_limit: float = 10.0  # Grok calls/sec
    outbound_burst: int = 10
    worker_queue_size: int = 64
    worker_claim_batch: int = 32
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    max_attempts: int = 3

    # Worker exits after this many seconds with nothing to do (0 = run forever).
    worker_idle_exit_seconds: float = 0.0

    @property
    def use_mock_llm(self) -> bool:
        return self.llm_provider.lower() == "mock"


settings = Settings()
