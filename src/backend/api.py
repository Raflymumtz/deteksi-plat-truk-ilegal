"""REST API: ingest event, whitelist, kamera."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import APIRouter, BackgroundTasks, Depends, Request
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from backend.database import EventRecord, WhitelistRecord, parse_time_str
from backend.deps import get_db_engine
from backend.whatsapp_notifier import WhatsAppNotifier
from shared.schemas import EventIngestRequest, WhitelistEntry, WhitelistSyncRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


def get_engine_dep(request: Request) -> Engine:
    eng = getattr(request.app.state, "engine", None)
    if eng is not None:
        return eng
    return get_db_engine()


def get_session(engine: Annotated[Engine, Depends(get_engine_dep)]):
    with Session(engine) as session:
        yield session


def _load_alert_rules() -> dict[str, Any]:
    p = CONFIG_DIR / "alert_rules.yaml"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _whitelist_to_entry(row: WhitelistRecord) -> WhitelistEntry:
    meta = json.loads(row.extra_metadata or "{}")
    return WhitelistEntry(
        plate_normalized=row.plate_normalized,
        authorized=row.authorized,
        valid_from=row.valid_from,
        valid_until=row.valid_until,
        operating_hours_start=parse_time_str(row.operating_hours_start),
        operating_hours_end=parse_time_str(row.operating_hours_end),
        metadata=meta,
    )


def _entry_to_record(e: WhitelistEntry) -> WhitelistRecord:
    oh_s = e.operating_hours_start.strftime("%H:%M") if e.operating_hours_start else None
    oh_e = e.operating_hours_end.strftime("%H:%M") if e.operating_hours_end else None
    return WhitelistRecord(
        plate_normalized=e.plate_normalized,
        authorized=e.authorized,
        valid_from=e.valid_from,
        valid_until=e.valid_until,
        operating_hours_start=oh_s,
        operating_hours_end=oh_e,
        extra_metadata=json.dumps(e.metadata),
        updated_at=datetime.utcnow(),
    )


@router.post("/events/ingest")
async def ingest_event(
    body: EventIngestRequest,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
):
    ev = body.event
    eid = ev.event_id or str(uuid.uuid4())
    rec = EventRecord(
        event_id=eid,
        occurred_at=ev.occurred_at,
        camera_id=ev.camera_id,
        camera_name=ev.camera_name,
        location=ev.location,
        plate_raw=ev.plate_raw,
        plate_normalized=ev.plate_normalized,
        ocr_confidence=ev.ocr_confidence,
        category=ev.category.value,
        track_id=ev.track_id,
        vehicle_class=ev.vehicle_class,
        rule_reasons=json.dumps(ev.rule_reasons),
        evidence_image_base64=ev.evidence_image_base64,
        evidence_mime=ev.evidence_mime,
        model_versions=json.dumps(ev.model_versions),
    )
    session.add(rec)
    session.commit()
    session.refresh(rec)

    rules = _load_alert_rules()
    notifier = WhatsAppNotifier(
        max_per_minute=int(rules.get("whatsapp_max_messages_per_minute", 30)),
        max_retries=int(rules.get("notification_max_retries", 3)),
        backoff_seconds=float(rules.get("notification_retry_backoff_seconds", 5)),
    )
    ev.event_id = eid

    async def _notify():
        try:
            status = await notifier.send_for_event(ev)
            with Session(get_db_engine()) as s2:
                row = s2.exec(select(EventRecord).where(EventRecord.id == rec.id)).first()
                if row:
                    row.notification_status = status
                    s2.add(row)
                    s2.commit()
        except Exception as ex:
            logger.exception("Notification failed: %s", ex)
            with Session(get_db_engine()) as s2:
                row = s2.exec(select(EventRecord).where(EventRecord.id == rec.id)).first()
                if row:
                    row.notification_status = f"error:{ex!s}"
                    s2.add(row)
                    s2.commit()

    background.add_task(_notify)
    return {"ok": True, "event_id": eid, "db_id": rec.id}


@router.get("/events")
def list_events(limit: int = 50, session: Session = Depends(get_session)):
    stmt = select(EventRecord).order_by(EventRecord.id.desc()).limit(min(limit, 500))
    rows = session.exec(stmt).all()
    return {"events": [r.model_dump(mode="json") for r in rows]}


@router.post("/whitelist/sync")
def sync_whitelist(body: WhitelistSyncRequest, session: Session = Depends(get_session)):
    if body.replace_all:
        rows = list(session.exec(select(WhitelistRecord)).all())
        for row in rows:
            session.delete(row)
        session.commit()
    for e in body.entries:
        existing = session.exec(
            select(WhitelistRecord).where(WhitelistRecord.plate_normalized == e.plate_normalized)
        ).first()
        rec = _entry_to_record(e)
        if existing:
            rec.id = existing.id
            session.merge(rec)
        else:
            session.add(rec)
    session.commit()
    return {"ok": True, "count": len(body.entries)}


@router.get("/whitelist/lookup")
def lookup_whitelist(plate: str, session: Session = Depends(get_session)):
    from shared.plate_normalize import normalize_plate

    key = normalize_plate(plate)
    row = session.exec(select(WhitelistRecord).where(WhitelistRecord.plate_normalized == key)).first()
    if not row:
        return {"found": False, "entry": None}
    entry = _whitelist_to_entry(row)
    return {
        "found": True,
        "entry": json.loads(entry.model_dump_json()),
    }


@router.get("/cameras")
def list_cameras():
    p = CONFIG_DIR / "cameras.yaml"
    if not p.exists():
        return {"cameras": []}
    with p.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {"cameras": data.get("cameras", [])}
