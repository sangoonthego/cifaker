"""SQLAlchemy engine and session management with SQLite FK enforcement."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base


def create_db_engine(database_url: str) -> Engine:
    """Create SQLAlchemy engine with SQLite foreign-key pragma enabled."""
    connect_args: dict[str, Any] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(database_url, connect_args=connect_args, future=True)

    if database_url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy session factory."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db_schema(engine: Engine) -> None:
    """Ensure all schema tables exist (used for startup safety and tests alongside Alembic)."""
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def session_dependency(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a database session with guaranteed cleanup."""
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
