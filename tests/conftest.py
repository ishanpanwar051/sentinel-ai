"""Pytest fixtures for isolated FastAPI + DB + Redis integration testing."""

from __future__ import annotations

import os
from pathlib import Path

import pytest_asyncio
from httpx import ASGITransport, AsyncClient


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def api_client(tmp_path_factory: pytest_asyncio.TempPathFactory):
    """Provide an isolated ASGI AsyncClient backed by a fresh temporary SQLite DB."""
    db_dir: Path = tmp_path_factory.mktemp("sentinel_test_db")
    test_db_url = f"sqlite+aiosqlite:///{(db_dir / 'test_sentinel.db').as_posix()}"
    os.environ["DATABASE_URL"] = test_db_url
    os.environ["ENVIRONMENT"] = "test"
    os.environ["SEED_DEMO_USERS"] = "true"
    os.environ["RATE_LIMIT_REQUESTS"] = "500"

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    import backend.app.database.init_db as init_db
    import backend.app.database.session as db_session
    from backend.app.core.config import get_settings

    get_settings.cache_clear()

    # Re-bind engine and session maker to test DB URL
    db_session.engine = db_session.build_async_engine(test_db_url)
    db_session.AsyncSessionLocal = async_sessionmaker(
        bind=db_session.engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )

    init_db.engine = db_session.engine
    init_db.AsyncSessionLocal = db_session.AsyncSessionLocal

    from backend.app.main import app

    await init_db.bootstrap_all()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    await db_session.engine.dispose()
    get_settings.cache_clear()
