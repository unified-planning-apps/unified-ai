"""Create the field operations tables: python -m src.fieldops.migrate"""
import asyncio

from .db import DDL, ensure_schema


async def main() -> None:
    await ensure_schema()
    print(f"Field operations schema ready ({len(DDL)} statements applied).")


if __name__ == "__main__":
    asyncio.run(main())
