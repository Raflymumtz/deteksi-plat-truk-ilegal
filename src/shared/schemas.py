"""Kontrak data inti: deteksi, track, OCR, event, whitelist."""

from __future__ import annotations

from datetime import datetime, time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class VehicleDetection(BaseModel):
    class_name: str
    confidence: float
    bbox: BoundingBox


class PlateDetection(BaseModel):
    confidence: float
    bbox: BoundingBox


class OCRResult(BaseModel):
    raw_text: str
    normalized_plate: str
    confidence: float
    frame_index: int | None = None


class VehicleTrackState(str, Enum):
    active = "active"
    lost = "lost"


class VehicleTrack(BaseModel):
    track_id: int
    camera_id: str
    state: VehicleTrackState = VehicleTrackState.active
    last_bbox: BoundingBox
    class_name: str
    last_seen_ts: datetime
    crossed_line: bool = False
    best_plate_ocr: OCRResult | None = None


class AlertCategory(str, Enum):
    unauthorized = "unauthorized"
    expired = "expired"
    out_of_time = "out_of_time"
    review_needed = "review_needed"


class WhitelistEntry(BaseModel):
    plate_normalized: str
    authorized: bool = True
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    operating_hours_start: time | None = None
    operating_hours_end: time | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AlertEvent(BaseModel):
    event_id: str | None = None
    occurred_at: datetime
    camera_id: str
    camera_name: str | None = None
    location: str | None = None
    plate_raw: str
    plate_normalized: str
    ocr_confidence: float
    category: AlertCategory
    track_id: int | None = None
    vehicle_class: str | None = None
    rule_reasons: list[str] = Field(default_factory=list)
    evidence_image_base64: str | None = None
    evidence_mime: str = "image/jpeg"
    model_versions: dict[str, str] = Field(default_factory=dict)


class EventIngestRequest(BaseModel):
    """Payload dari inference service ke backend."""

    event: AlertEvent


class WhitelistSyncRequest(BaseModel):
    """Batch sync dari sarpras."""

    entries: list[WhitelistEntry]
    replace_all: bool = False


class CameraConfig(BaseModel):
    id: str
    name: str
    location: str
    rtsp_url: str
    enabled: bool = True
    crossing_line: dict[str, list[float]]  # p1, p2
    vehicle_roi: list[float] | None = None


class CamerasFile(BaseModel):
    cameras: list[CameraConfig]
