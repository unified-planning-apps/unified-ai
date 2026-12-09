"""Madagascar mobile number normalisation."""
from __future__ import annotations

import re

_MG_MOBILE = re.compile(r"^\+261(3[2-8])\d{7}$")


def normalize_phone(raw: str | None) -> str | None:
    """Return +261XXXXXXXXX for valid Malagasy mobile numbers, otherwise None.

    Accepts '034 12 345 67', '0341234567', '261341234567', '+261 34 12 345 67'
    and the space-for-plus variant produced by form-encoded webhooks.
    """
    if not raw:
        return None
    digits = re.sub(r"[^\d+]", "", str(raw).strip())
    if digits.startswith("00261"):
        digits = "+" + digits[2:]
    elif digits.startswith("261"):
        digits = "+" + digits
    elif digits.startswith("0"):
        digits = "+261" + digits[1:]
    return digits if _MG_MOBILE.match(digits) else None
