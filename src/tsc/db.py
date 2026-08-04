"""Engine/session plumbing plus a startup wait so services survive a cold `compose up`."""

from __future__ import annotations

import time

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from .config import settings
from .logging_conf import get_logger
from .schema import Base

log = get_logger(__name__)

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_size=max(5, settings.worker_concurrency + 2),
            max_overflow=5,
            future=True,
        )
    return _engine


def get_sessionmaker() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)


def wait_for_db(timeout: float = 60.0, interval: float = 1.0) -> None:
    """Poll until Postgres accepts queries.

    compose healthchecks already gate startup, but a healthy container can still refuse
    the first connection during recovery, so services retry rather than crash-loop.
    """
    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        attempt += 1
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            log.info("db.ready", attempts=attempt)
            return
        except OperationalError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"database unreachable after {timeout}s") from exc
            log.info("db.waiting", attempt=attempt)
            time.sleep(interval)


def init_schema() -> None:
    """Idempotent CREATE TABLE IF NOT EXISTS for every model."""
    Base.metadata.create_all(get_engine())
    log.info("db.schema_ready", tables=sorted(Base.metadata.tables))
