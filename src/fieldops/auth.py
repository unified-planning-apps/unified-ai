"""Authentication helpers using the project's existing JWT utilities."""
from __future__ import annotations

from typing import Any

from fastapi import Depends, HTTPException, Request, status

WRITE_ROLES = {"admin", "national", "regional"}


async def current_user(request: Request) -> dict[str, Any]:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "MISSING_TOKEN", "message": "Authentication token required."},
        )
    from security.jwt import decode_token

    payload = decode_token(header[7:].strip())
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "INVALID_TOKEN", "message": "Invalid or expired token."},
        )
    return {
        "id": payload.get("sub"),
        "username": payload.get("username") or "unknown",
        "role": str(payload.get("role") or "viewer").lower(),
        "region": payload.get("region"),
    }


async def require_admin(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    if user["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "ACCESS_DENIED", "message": "Administrator role required."},
        )
    return user


async def require_writer(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    if user["role"] not in WRITE_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "ACCESS_DENIED", "message": "Read-only account."},
        )
    return user


async def agent_of(db: Any, user: dict[str, Any]) -> dict[str, Any] | None:
    """Return the field-agent profile linked to this account, if any.

    Agents sign in with a read-only ("viewer") account; the link is the user_id column of fo_agents.
    """
    if user.get("role") != "viewer":
        return None
    try:
        uid = int(user.get("id"))
    except (TypeError, ValueError):
        return None
    from sqlalchemy import text

    row = (
        await db.execute(
            text(
                """SELECT id, full_name, phone, region_id, active, status, origin, facility, district, commune, email
                   FROM fo_agents WHERE user_id = :u"""
            ),
            {"u": uid},
        )
    ).first()
    return dict(row._mapping) if row else None


async def deny_agent(db: Any, user: dict[str, Any]) -> None:
    """Field agents only use the /me endpoints: other people's data is not available to them."""
    if await agent_of(db, user) is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "ACCESS_DENIED", "message": "Field agents can only access their own data."},
        )
