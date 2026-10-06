"""
scripts/init_db.py
Initialise la base de données via SQLAlchemy ORM (models.py).
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


async def init_database(drop_all: bool = False) -> None:
    from loguru import logger
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    from config.settings import settings

    # Import de TOUS les modèles pour que SQLAlchemy les connaisse
    from src.database import Base
    import src.database.models  # noqa — enregistre tous les modèles

    logger.info("Connexion à : {}", settings.database.url.split("@")[-1])

    engine = create_async_engine(settings.database.url, echo=False)

    async with engine.begin() as conn:

        # Extensions PostGIS (optionnelles)
        for ext in ["postgis", "pg_trgm", "uuid-ossp"]:
            try:
                await conn.execute(text(
                    f'CREATE EXTENSION IF NOT EXISTS "{ext}" CASCADE;'
                ))
                logger.info("✅ Extension : {}", ext)
            except Exception as e:
                logger.warning("⚠️  Extension {} ignorée : {}", ext, e)

        # Drop si demandé
        if drop_all:
            logger.warning("⚠️  Suppression de toutes les tables...")
            await conn.run_sync(Base.metadata.drop_all)

        # Création de toutes les tables définies dans models.py
        await conn.run_sync(Base.metadata.create_all)
        logger.info("✅ Tables créées depuis models.py")

        # Vérification
        result = await conn.execute(text(
            "SELECT tablename FROM pg_tables "
            "WHERE schemaname='public' ORDER BY tablename"
        ))
        tables = [row[0] for row in result.fetchall()]
        logger.info("Tables dans la base ({}) :", len(tables))
        for t in tables:
            logger.info("   • {}", t)

    await engine.dispose()
    logger.info("✅ Base initialisée avec succès !")


if __name__ == "__main__":
    drop_all = "--drop-all" in sys.argv

    if drop_all:
        confirm = input("⚠️  Supprimer toutes les tables ? (oui/non) : ")
        if confirm.strip().lower() != "oui":
            print("Annulé.")
            sys.exit(0)

    asyncio.run(init_database(drop_all=drop_all))