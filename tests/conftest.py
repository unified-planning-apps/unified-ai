"""
tests/conftest.py
==================
Configuration globale pytest pour HealthyShield.
"""
import pytest
import os

# Variables d'environnement pour les tests
os.environ.setdefault("APP_ENV",        "development")
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://unicef_user:natacha@localhost:5432/malaria_db")
os.environ.setdefault("REDIS_URL",      "redis://localhost:6379/1")
os.environ.setdefault("APP_SECRET_KEY", "cle_secrete_test_healthyshield_2026")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-key-pour-tests-unitaires")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")

pytest_plugins = ['pytest_asyncio']

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "asyncio: marque un test comme asynchrone (nécessite pytest-asyncio)"
    )

import pytest_asyncio

@pytest_asyncio.fixture(autouse=True)
async def _reset_db_pool():
    """Ferme les connexions du pool après chaque test (chaque test a sa propre boucle)."""
    yield
    from src.database import engine
    await engine.dispose()