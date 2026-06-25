"""
Notifikasi WhatsApp: Twilio WhatsApp API atau webhook HTTP generik (WABA proxy).
Rate limiting + retry dengan backoff.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import TYPE_CHECKING

import httpx

from backend.settings import settings

if TYPE_CHECKING:
    from shared.schemas import AlertEvent

logger = logging.getLogger(__name__)


class RateLimiter:
    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max_per_minute
        self._ts: deque[float] = deque()

    def acquire(self) -> bool:
        now = time.monotonic()
        while self._ts and now - self._ts[0] > 60:
            self._ts.popleft()
        if len(self._ts) >= self.max_per_minute:
            return False
        self._ts.append(now)
        return True


def format_alert_message(ev: "AlertEvent") -> str:
    lines = [
        f"[{ev.category.value.upper()}]",
        f"Waktu: {ev.occurred_at.isoformat()}",
        f"Kamera: {ev.camera_name or ev.camera_id}",
        f"Lokasi: {ev.location or '-'}",
        f"Pelat: {ev.plate_normalized} (OCR {ev.ocr_confidence:.2f})",
    ]
    if ev.rule_reasons:
        lines.append("Alasan: " + "; ".join(ev.rule_reasons))
    return "\n".join(lines)


class WhatsAppNotifier:
    def __init__(
        self,
        max_per_minute: int = 30,
        max_retries: int = 3,
        backoff_seconds: float = 5.0,
    ) -> None:
        self.rate = RateLimiter(max_per_minute)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    async def send_for_event(self, ev: "AlertEvent") -> str:
        if not self.rate.acquire():
            logger.warning("WhatsApp rate limit hit, skipping send")
            return "rate_limited"

        body = format_alert_message(ev)
        to = settings.whatsapp_alert_to
        if not to:
            logger.info("No WHATSAPP_ALERT_TO — message would be:\n%s", body)
            return "skipped_no_recipient"

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if settings.whatsapp_provider == "twilio":
                    return await self._send_twilio(body, to, ev)
                if settings.whatsapp_webhook_url:
                    return await self._send_webhook(body, to, ev)
                logger.warning("WhatsApp provider not configured")
                return "skipped_no_provider"
            except Exception as e:
                last_err = e
                logger.warning("WhatsApp send attempt %s failed: %s", attempt + 1, e)
                await asyncio.sleep(self.backoff_seconds * (attempt + 1))
        if last_err:
            raise last_err
        return "failed"

    async def _send_twilio(self, body: str, to: str, ev: "AlertEvent") -> str:
        sid = settings.twilio_account_sid
        token = settings.twilio_auth_token
        from_ = settings.twilio_whatsapp_from
        if not (sid and token and from_):
            logger.info("Twilio not configured — dry run:\n%s", body)
            return "dry_run"

        from twilio.rest import Client

        # Lampiran media: Twilio memerlukan URL publik; unggah ke object storage di produksi.
        _ = ev.evidence_image_base64

        def _send() -> str:
            client = Client(sid, token)
            msg = client.messages.create(from_=from_, to=to, body=body)
            return f"twilio_sid:{msg.sid}"

        return await asyncio.to_thread(_send)

    async def _send_webhook(self, body: str, to: str, ev: "AlertEvent") -> str:
        assert settings.whatsapp_webhook_url
        headers = {}
        if settings.whatsapp_webhook_token:
            headers["Authorization"] = f"Bearer {settings.whatsapp_webhook_token}"
        payload = {
            "to": to,
            "text": body,
            "plate": ev.plate_normalized,
            "category": ev.category.value,
            "camera_id": ev.camera_id,
            "occurred_at": ev.occurred_at.isoformat(),
        }
        if ev.evidence_image_base64:
            payload["image_base64"] = ev.evidence_image_base64[:2000]  # truncate for safety in webhook
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(settings.whatsapp_webhook_url, json=payload, headers=headers)
            r.raise_for_status()
            return f"webhook:{r.status_code}"
