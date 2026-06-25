"""Shared dependencies (DB engine)."""

from __future__ import annotations

from sqlalchemy.engine import Engine

from backend.database import get_engine, init_db
from backend.settings import settings

_engine: Engine | None = None


def get_db_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = get_engine(settings.database_url)
        init_db(_engine)
    return _engine
