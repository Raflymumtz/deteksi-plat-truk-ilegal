"""
Rule-based filtering: whitelist, expired, jam operasional, dedupe window.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Callable

from shared.schemas import AlertCategory, AlertEvent, OCRResult, WhitelistEntry

logger = logging.getLogger(__name__)


def _parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _within_hours(now_local: datetime, start: time, end: time) -> bool:
    t = now_local.time()
    if start <= end:
        return start <= t <= end
    # overnight window
    return t >= start or t <= end


@dataclass
class RuleEngineConfig:
    ocr_min_confidence_auto: float = 0.85
    dedupe_window_seconds: int = 120
    operating_start: time | None = None
    operating_end: time | None = None
    review_queue_on_low_ocr: bool = True


@dataclass
class DedupeStore:
    """Anti-spam: kunci per (camera_id, plate_normalized)."""

    window_seconds: int
    _last: dict[tuple[str, str], datetime] = field(default_factory=dict)

    def should_emit(self, camera_id: str, plate: str, now: datetime) -> bool:
        key = (camera_id, plate)
        prev = self._last.get(key)
        if prev is not None and (now - prev).total_seconds() < self.window_seconds:
            return False
        self._last[key] = now
        # prune old
        cutoff = now - timedelta(seconds=self.window_seconds * 3)
        self._last = {k: v for k, v in self._last.items() if v >= cutoff}
        return True


class RuleEngine:
    def __init__(
        self,
        config: RuleEngineConfig,
        whitelist_lookup: Callable[[str], WhitelistEntry | None],
    ) -> None:
        self.config = config
        self.whitelist_lookup = whitelist_lookup
        self.dedupe = DedupeStore(window_seconds=config.dedupe_window_seconds)

    def evaluate(
        self,
        *,
        camera_id: str,
        camera_name: str | None,
        location: str | None,
        ocr: OCRResult,
        vehicle_class: str | None,
        track_id: int | None,
        now: datetime | None = None,
    ) -> AlertEvent | None:
        now = now or datetime.now(timezone.utc)
        reasons: list[str] = []

        if ocr.confidence < self.config.ocr_min_confidence_auto:
            if self.config.review_queue_on_low_ocr:
                reasons.append("ocr_below_auto_threshold")
                ev = AlertEvent(
                    occurred_at=now,
                    camera_id=camera_id,
                    camera_name=camera_name,
                    location=location,
                    plate_raw=ocr.raw_text,
                    plate_normalized=ocr.normalized_plate,
                    ocr_confidence=ocr.confidence,
                    category=AlertCategory.review_needed,
                    track_id=track_id,
                    vehicle_class=vehicle_class,
                    rule_reasons=reasons,
                )
                return ev
            return None

        plate = ocr.normalized_plate
        if not self.dedupe.should_emit(camera_id, plate, now):
            logger.debug("Dedupe suppressed alert: %s %s", camera_id, plate)
            return None

        entry = self.whitelist_lookup(plate)
        if entry is None or not entry.authorized:
            reasons.append("not_in_whitelist")
            return AlertEvent(
                occurred_at=now,
                camera_id=camera_id,
                camera_name=camera_name,
                location=location,
                plate_raw=ocr.raw_text,
                plate_normalized=plate,
                ocr_confidence=ocr.confidence,
                category=AlertCategory.unauthorized,
                track_id=track_id,
                vehicle_class=vehicle_class,
                rule_reasons=reasons,
            )

        vu = entry.valid_until
        if vu is not None:
            if vu.tzinfo is None and now.tzinfo is not None:
                vu = vu.replace(tzinfo=now.tzinfo)
            if now > vu:
                reasons.append("whitelist_expired")
                return AlertEvent(
                    occurred_at=now,
                    camera_id=camera_id,
                    camera_name=camera_name,
                    location=location,
                    plate_raw=ocr.raw_text,
                    plate_normalized=plate,
                    ocr_confidence=ocr.confidence,
                    category=AlertCategory.expired,
                    track_id=track_id,
                    vehicle_class=vehicle_class,
                    rule_reasons=reasons,
                )

        oh_s = entry.operating_hours_start or self.config.operating_start
        oh_e = entry.operating_hours_end or self.config.operating_end
        if oh_s is not None and oh_e is not None:
            if not _within_hours(now, oh_s, oh_e):
                reasons.append("outside_operating_hours")
                return AlertEvent(
                    occurred_at=now,
                    camera_id=camera_id,
                    camera_name=camera_name,
                    location=location,
                    plate_raw=ocr.raw_text,
                    plate_normalized=plate,
                    ocr_confidence=ocr.confidence,
                    category=AlertCategory.out_of_time,
                    track_id=track_id,
                    vehicle_class=vehicle_class,
                    rule_reasons=reasons,
                )

        # Authorized dalam jam dan masa berlaku — tidak kirim alert negatif
        return None
