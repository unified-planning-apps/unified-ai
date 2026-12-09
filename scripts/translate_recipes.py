"""Translate into English what was written in French before v9: the recipes and the history of the SMS sent to the agents.
The French text is kept: it is what the agents receive.

Needs OPENAI_API_KEY (the same key as the recipe generation). Run it once; it is safe to run again.

Usage (from the backend project root):
    python scripts/translate_recipes.py --dry-run    # shows how many recipes would be translated
    python scripts/translate_recipes.py              # translates them
    python scripts/translate_recipes.py --limit 5    # tries five recipes first
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Put the project root first on the import path, so that `src` is this project's package whatever the environment
# (an unset PYTHONPATH, or another package called `src` installed elsewhere), and run from the root so that .env is found.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.database import AsyncSessionLocal  # noqa: E402  (after the path guard)
from src.fieldops.db import ensure_schema  # noqa: E402
from src.fieldops.recipe_migration import translate_messages_pending, translate_pending  # noqa: E402


async def main(dry_run: bool, limit: int | None) -> None:
    if not dry_run:  # counting needs no key: only the translation does
        from config.settings import settings

        if not getattr(settings, "openai_api_key", ""):
            raise SystemExit("OPENAI_API_KEY is not configured: nothing can be translated. Nothing was changed.")
    await ensure_schema()
    async with AsyncSessionLocal() as db:
        recipes = await translate_pending(db, dry_run=dry_run, limit=limit)
        messages = await translate_messages_pending(db, dry_run=dry_run, limit=limit)
    would = "would be " if dry_run else ""
    print(f"Recipes:  {recipes['found']} found, {recipes['translated']} {would}translated, {recipes['failed']} failed.")
    print(f"Messages: {messages['found']} found, {messages['translated']} {would}translated, {messages['failed']} failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(main(args.dry_run, args.limit))
