"""SQLModel persistence untuk event dan whitelist."""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path

from sqlalchemy import inspect, text
from sqlmodel import Field, SQLModel, create_engine


class EventRecord(SQLModel, table=True):
    __tablename__ = "events"
    id: int | None = Field(default=None, primary_key=True)
    event_id: str | None = Field(default=None, index=True)
    occurred_at: datetime
    camera_id: str = Field(index=True)
    camera_name: str | None = None
    location: str | None = None
    plate_raw: str
    plate_normalized: str = Field(index=True)
    ocr_confidence: float
    category: str
    track_id: int | None = None
    vehicle_class: str | None = None
    rule_reasons: str = "[]"  # JSON list
    evidence_image_base64: str | None = None
    evidence_mime: str = "image/jpeg"
    model_versions: str = "{}"  # JSON dict
    notification_status: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class WhitelistRecord(SQLModel, table=True):
    __tablename__ = "whitelist"
    id: int | None = Field(default=None, primary_key=True)
    plate_normalized: str = Field(index=True, unique=True)
    authorized: bool = True
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    operating_hours_start: str | None = None  # "HH:MM"
    operating_hours_end: str | None = None
    extra_metadata: str = "{}"  # JSON
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class RtspStreamRecord(SQLModel, table=True):
    """Konfigurasi stream RTSP untuk monitoring web."""

    __tablename__ = "rtsp_streams"
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(default="")
    rtsp_url: str
    enabled: bool = Field(default=True, index=True)
    frame_stride: int = Field(default=2)
    vehicle_min_hits: int = Field(default=1)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class RegisteredVehicleRecord(SQLModel, table=True):
    """Pelat terdaftar beserta metadata pemilik (untuk UI monitoring)."""

    __tablename__ = "registered_vehicles"
    id: int | None = Field(default=None, primary_key=True)
    plate_normalized: str = Field(index=True, unique=True)
    owner_name: str = Field(default="")
    vehicle_type: str = Field(default="")
    notes: str = Field(default="")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class PlateObservationRecord(SQLModel, table=True):
    """Log hasil baca pelat + snapshot kendaraan."""

    __tablename__ = "plate_observations"
    id: int | None = Field(default=None, primary_key=True)
    stream_id: int = Field(index=True)
    occurred_at: datetime = Field(index=True)
    track_id: int | None = Field(default=None, index=True)
    plate_raw: str = Field(default="")
    plate_normalized: str = Field(index=True)
    ocr_confidence: float = Field(default=0.0)
    vehicle_class: str | None = None
    vehicle_confidence: float | None = None
    is_registered: bool = Field(default=False, index=True)
    owner_name: str | None = None
    registered_vehicle_type: str | None = None
    vehicle_snapshot_jpeg_b64: str | None = None
    plate_snapshot_jpeg_b64: str | None = None
    summary_snapshot_jpeg_b64: str | None = Field(
        default=None,
        description="Satu JPEG: kendaraan + thumbnail plat + teks plat & waktu (UTC).",
    )
    telegram_message_id: str | None = None
    telegram_status: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class StreamLiveEventRecord(SQLModel, table=True):
    """Ringkasan kejadian live per stream untuk UI (bukan pengganti log lengkap)."""

    __tablename__ = "stream_live_events"
    id: int | None = Field(default=None, primary_key=True)
    stream_id: int = Field(index=True)
    occurred_at: datetime = Field(index=True)
    track_id: int | None = None
    plate_normalized: str = Field(default="", index=True)
    plate_raw: str = Field(default="")
    ocr_confidence: float = Field(default=0.0)
    vehicle_class: str | None = None
    vehicle_confidence: float | None = None
    is_registered: bool = Field(default=False, index=True)
    owner_name: str | None = None
    registered_vehicle_type: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


def get_engine(database_url: str):
    if database_url.startswith("sqlite:///"):
        raw = database_url.replace("sqlite:///", "", 1)
        p = Path(raw).resolve()
        if not raw.startswith(":memory:"):
            p.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{p}", echo=False)
    return create_engine(database_url, echo=False)


def _sqlite_add_column_if_missing(engine, table: str, column: str, col_type_sql: str) -> None:
    if not str(engine.url).startswith("sqlite"):
        return
    insp = inspect(engine)
    if not insp.has_table(table):
        return
    cols = {c["name"] for c in insp.get_columns(table)}
    if column in cols:
        return
    with engine.begin() as conn:
        conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {col_type_sql}'))


def init_db(engine) -> None:
    SQLModel.metadata.create_all(engine)
    _sqlite_add_column_if_missing(engine, "plate_observations", "summary_snapshot_jpeg_b64", "TEXT")


def parse_time_str(s: str | None) -> time | None:
    if not s:
        return None
    h, m = s.split(":")
    return time(int(h), int(m))
