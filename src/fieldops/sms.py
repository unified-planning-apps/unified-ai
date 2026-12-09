"""SMS sending through the MMS Duck HTTP API."""
from __future__ import annotations

import unicodedata
from typing import Any

import httpx
from loguru import logger

SEND_URL = "https://api.mmsduck.com/api/v1/sms/send"
MAX_SMS_CHARS = 320


def ascii_fold(text: str) -> str:
    """Remove accents so the message stays in the GSM 7-bit alphabet."""
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def _api_key() -> str:
    from config.settings import settings

    return getattr(settings, "mmsduck_api_key", "") or ""


async def send_sms(phone: str, message: str) -> dict[str, Any]:
    """Send one SMS. Never raises: returns {'ok': bool, ...}."""
    key = _api_key()
    if not key:
        return {"ok": False, "error": "MMSDUCK_API_KEY is not configured"}
    body = ascii_fold(message)[:MAX_SMS_CHARS]
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                SEND_URL,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"to": phone, "message": body},
            )
    except httpx.HTTPError as exc:
        logger.error("SMS transport error for {}: {}", phone, exc)
        return {"ok": False, "error": f"Transport error: {exc}"}
    if response.is_success:
        data = response.json()
        return {"ok": True, "message_id": data.get("message_id"), "raw": data}
    detail = response.text
    try:
        detail = response.json().get("error", {}).get("message", detail)
    except ValueError:
        pass
    logger.error("SMS rejected for {}: {} {}", phone, response.status_code, detail)
    return {"ok": False, "error": f"{response.status_code}: {detail}"}
