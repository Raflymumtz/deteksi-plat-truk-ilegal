"""Kirim notifikasi ke Telegram Bot API (photo + caption)."""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def send_telegram_photo(
    bot_token: str,
    chat_id: str,
    *,
    caption: str,
    jpeg_bytes: bytes,
    filename: str = "snapshot.jpg",
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    files = {"photo": (filename, jpeg_bytes, "image/jpeg")}
    data = {"chat_id": chat_id, "caption": caption[:1024]}
    with httpx.Client(timeout=timeout) as client:
        r = client.post(url, data=data, files=files)
        r.raise_for_status()
        payload = r.json()
    if not payload.get("ok"):
        raise RuntimeError(str(payload))
    return payload
