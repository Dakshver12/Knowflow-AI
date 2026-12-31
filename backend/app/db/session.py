"""Database engine and session factory."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.settings import settings
from app.db.models import Base


def _get_engine():
    """Create SQLAlchemy engine. Enables WAL mode for SQLite concurrency."""
    connect_args = {}
    if settings.db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(
        settings.db_url,
        connect_args=connect_args,
        echo=False,
    )

    # Enable WAL journal mode for better concurrent reads on SQLite
    if settings.db_url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def set_wal_mode(dbapi_conn, _connection_record):
            dbapi_conn.execute("PRAGMA journal_mode=WAL")
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return engine


engine = _get_engine()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _migrate_sqlite(target_engine=None) -> None:
    """Apply lightweight, idempotent SQLite schema migrations for existing DBs."""
    eng = target_engine or engine
    if not str(eng.url).startswith("sqlite"):
        return

    with eng.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(chat_messages)")).fetchall()
        if rows:
            existing_cols = {row[1] for row in rows}
            if "citations_json" not in existing_cols:
                conn.execute(text("ALTER TABLE chat_messages ADD COLUMN citations_json TEXT"))

        doc_rows = conn.execute(text("PRAGMA table_info(documents)")).fetchall()
        if doc_rows:
            doc_cols = {row[1] for row in doc_rows}
            if "content_hash" not in doc_cols:
                conn.execute(text("ALTER TABLE documents ADD COLUMN content_hash VARCHAR(64)"))


def init_db() -> None:
    """Create all tables and run lightweight migrations. Safe to call multiple times."""
    Base.metadata.create_all(bind=engine)
    _migrate_sqlite(engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a SQLAlchemy session and closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
