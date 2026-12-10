"""SQLAlchemy engine and session management with SQLite FK enforcement."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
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
    """Ensure all schema tables exist and safely add backward-compatible columns on SQLite."""
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    # Non-destructive, idempotent column migration preserving all existing SQLite history rows
    if engine.dialect.name == "sqlite":
        with engine.begin() as conn:
            cols = {
                row[1]
                for row in conn.execute(text("PRAGMA table_info(prediction_results)")).fetchall()
            }
            if "inference_mode" not in cols:
                conn.execute(
                    text(
                        "ALTER TABLE prediction_results "
                        "ADD COLUMN inference_mode VARCHAR(32) NOT NULL DEFAULT 'raw'"
                    )
                )
            if "temperature" not in cols:
                conn.execute(
                    text(
                        "ALTER TABLE prediction_results "
                        "ADD COLUMN temperature FLOAT NOT NULL DEFAULT 1.0"
                    )
                )


def session_dependency(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a database session with guaranteed cleanup."""
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
