"""Web + API monitoring RTSP: deteksi kendaraan/pelat, simpan DB, notifikasi Telegram."""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from backend.database import (
    PlateObservationRecord,
    RegisteredVehicleRecord,
    RtspStreamRecord,
    StreamLiveEventRecord,
)
from backend.deps import get_db_engine
from backend.settings import settings
from backend.telegram_notifier import send_telegram_photo
from inference.config_loader import REPO_ROOT, load_yaml
from inference.ocr_service import OCRProcessor
from inference.tracker import IoUTracker
from inference.yolo_predict import YoloRunner
from shared.plate_normalize import normalize_plate
from shared.schemas import BoundingBox

logger = logging.getLogger(__name__)

router = APIRouter(tags=["monitor"])

_COOLDOWN_SEC = 120.0
_LOG_DEDUP_SEC = 2.5


def _encode_jpeg_b64(frame_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _expand_bbox(b: BoundingBox, pad: float, w: int, h: int) -> BoundingBox:
    pw = (b.x2 - b.x1) * pad
    ph = (b.y2 - b.y1) * pad
    x1 = max(0.0, b.x1 - pw)
    y1 = max(0.0, b.y1 - ph)
    x2 = min(float(w - 1), b.x2 + pw)
    y2 = min(float(h - 1), b.y2 + ph)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _jpeg_bytes(frame_bgr: np.ndarray, quality: int = 78) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buf.tobytes()


def _draw_multiline(
    img: np.ndarray,
    lines: list[str],
    org: tuple[int, int],
    *,
    fg: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int] = (0, 0, 0),
    scale: float = 0.55,
    thickness: int = 1,
    pad: int = 4,
    line_gap: int = 2,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    x0, y0 = org
    sizes = [cv2.getTextSize(t, font, scale, thickness)[0] for t in lines]
    tw = max(w for (w, _) in sizes) if sizes else 0
    th = sum(h for (_, h) in sizes) + line_gap * max(0, len(lines) - 1)
    x1 = min(img.shape[1] - 1, x0 + tw + pad * 2)
    y1 = min(img.shape[0] - 1, y0 + th + pad * 2)
    cv2.rectangle(img, (x0, y0), (x1, y1), bg, thickness=-1)
    yy = y0 + pad + (sizes[0][1] if sizes else 12)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x0 + pad, yy), font, scale, fg, thickness, cv2.LINE_AA)
        if i + 1 < len(lines):
            yy += sizes[i][1] + line_gap


def _compose_summary_snapshot(
    crop_v: np.ndarray,
    crop_p: np.ndarray,
    *,
    plate_normalized: str,
    plate_raw: str,
    time_utc_line: str,
    vehicle_line: str,
    stream_line: str,
    max_w: int = 960,
) -> np.ndarray:
    """Satu gambar: crop kendaraan + thumbnail pelat + baris teks (plat, waktu, kelas)."""
    pad = 10
    bands: list[np.ndarray] = []

    if crop_v.size > 0:
        hv, wv = crop_v.shape[:2]
        tw = min(max_w - 2 * pad, wv)
        if tw < 1:
            tw = 1
        th = max(1, int(hv * tw / wv))
        interp = cv2.INTER_AREA if tw < wv else cv2.INTER_LINEAR
        veh = cv2.resize(crop_v, (tw, th), interpolation=interp)
        canvas_v = np.zeros((th, max_w, 3), dtype=np.uint8)
        x0 = (max_w - tw) // 2
        canvas_v[:, x0 : x0 + tw] = veh
        bands.append(canvas_v)

    if crop_p.size > 0:
        hp, wp = crop_p.shape[:2]
        max_pw = max(1, max_w - 2 * pad)
        max_ph = 120
        scale = min(max_pw / max(wp, 1), max_ph / max(hp, 1))
        tpw = max(1, int(wp * scale))
        tph = max(1, int(hp * scale))
        pl = cv2.resize(crop_p, (tpw, tph), interpolation=cv2.INTER_LINEAR)
        canvas_p = np.zeros((tph + 2 * pad, max_w, 3), dtype=np.uint8)
        x0 = (max_w - tpw) // 2
        canvas_p[pad : pad + tph, x0 : x0 + tpw] = pl
        bands.append(canvas_p)

    text_h = 120
    text_canvas = np.zeros((text_h, max_w, 3), dtype=np.uint8)
    text_canvas[:] = (40, 40, 40)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 26
    lines = [
        f"PLAT: {plate_normalized}",
        f"OCR: {plate_raw}" if plate_raw else "",
        time_utc_line,
        vehicle_line,
        stream_line,
    ]
    for line in lines:
        if not line:
            continue
        if len(line) > 95:
            line = line[:92] + "..."
        cv2.putText(text_canvas, line, (12, y), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    bands.append(text_canvas)

    if not bands:
        return text_canvas
    return np.vstack(bands)


def _resolve_vehicle_weights_path(cfg_weights: str | None) -> Path:
    rel = cfg_weights or "models/vehicle/best.pt"
    p = Path(rel)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if p.is_file():
        return p
    if p.is_dir():
        pts = [x for x in p.rglob("*.pt") if x.is_file()]
        preferred = [x for x in pts if x.name == "best.pt"]
        cand = preferred or pts
        if cand:
            return max(cand, key=lambda x: x.stat().st_mtime)
    runs_dir = REPO_ROOT / "runs"
    if runs_dir.exists():
        found = [x for x in runs_dir.rglob("weights/best.pt") if x.is_file()]
        if found:
            alt = max(found, key=lambda x: x.stat().st_mtime)
            logger.warning("Vehicle weight not found at %s — using newest run weight: %s", p, alt)
            return alt
    raise FileNotFoundError(str(p))


def _load_yolo_pair(device: str | None) -> tuple[YoloRunner, YoloRunner, list[str], OCRProcessor]:
    cfg = load_yaml("model.yaml")
    v = cfg.get("vehicle_model", {}) or {}
    p = cfg.get("plate_model", {}) or {}
    ocr_cfg = cfg.get("ocr", {}) or {}

    vw = _resolve_vehicle_weights_path(v.get("weights"))
    pw = Path(p.get("weights", "models/plate/best.pt"))
    if not pw.is_absolute():
        pw = REPO_ROOT / pw

    vehicle = YoloRunner(
        weights=str(vw),
        imgsz=int(v.get("imgsz", 960)),
        conf=float(v.get("conf_threshold", 0.35)),
        iou=float(v.get("iou_threshold", 0.45)),
        device=device,
    )
    plate = YoloRunner(
        weights=str(pw),
        imgsz=int(p.get("imgsz", 1280)),
        conf=float(p.get("conf_threshold", 0.25)),
        iou=float(p.get("iou_threshold", 0.45)),
        device=device,
    )
    targets = [str(x).lower() for x in v.get("target_classes", [])]
    ocr_engine = str(ocr_cfg.get("engine", "mock"))
    ocr = OCRProcessor(engine=ocr_engine)  # type: ignore[arg-type]
    return vehicle, plate, targets, ocr


class RtspStreamCreate(BaseModel):
    name: str = ""
    rtsp_url: str
    enabled: bool = True
    frame_stride: int = Field(default=2, ge=1, le=30)
    vehicle_min_hits: int = Field(default=1, ge=1, le=10)


class RtspStreamUpdate(BaseModel):
    name: str | None = None
    rtsp_url: str | None = None
    enabled: bool | None = None
    frame_stride: int | None = Field(default=None, ge=1, le=30)
    vehicle_min_hits: int | None = Field(default=None, ge=1, le=10)


class RegisteredVehicleCreate(BaseModel):
    plate: str
    owner_name: str = ""
    vehicle_type: str = ""
    notes: str = ""


def get_engine_dep(request: Request) -> Engine:
    eng = getattr(request.app.state, "engine", None)
    if eng is not None:
        return eng
    return get_db_engine()


def get_session(engine: Annotated[Engine, Depends(get_engine_dep)]):
    with Session(engine) as session:
        yield session


class RtspMonitorManager:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self._threads: dict[int, threading.Thread] = {}
        self._stop_flags: dict[int, threading.Event] = {}
        self._preview_threads: dict[int, threading.Thread] = {}
        self._preview_stop: dict[int, threading.Event] = {}
        self._latest_jpeg: dict[int, bytes] = {}
        self._cooldown: dict[int, dict[str, float]] = defaultdict(dict)
        self._last_disp_bgr: dict[int, np.ndarray] = {}
        self._log_dedup: dict[int, dict[int, tuple[str, float]]] = defaultdict(dict)

    def is_running(self, stream_id: int) -> bool:
        t = self._threads.get(stream_id)
        return t is not None and t.is_alive()

    def _publish_jpeg(self, stream_id: int, frame_bgr: np.ndarray) -> None:
        buf = _jpeg_bytes(frame_bgr)
        if not buf:
            return
        with self._lock:
            self._latest_jpeg[stream_id] = buf

    def start_stream(self, stream_id: int) -> None:
        with self._lock:
            existing = self._threads.get(stream_id)
            if existing is not None and existing.is_alive():
                return
            if existing is not None and not existing.is_alive():
                self._threads.pop(stream_id, None)
                self._stop_flags.pop(stream_id, None)
            stop = threading.Event()
            self._stop_flags[stream_id] = stop
            th = threading.Thread(target=self._worker, args=(stream_id, stop), daemon=True)
            self._threads[stream_id] = th
            th.start()
            logger.info("RTSP worker started for stream_id=%s", stream_id)

    def stop_stream(self, stream_id: int, *, stop_preview: bool = True) -> None:
        if stop_preview:
            self.stop_preview(stream_id)
        with self._lock:
            stop = self._stop_flags.get(stream_id)
            if stop is not None:
                stop.set()
            th = self._threads.pop(stream_id, None)
        if th is not None:
            th.join(timeout=5.0)
        with self._lock:
            self._stop_flags.pop(stream_id, None)
            self._last_disp_bgr.pop(stream_id, None)
            self._log_dedup.pop(stream_id, None)
        logger.info("RTSP worker stopped for stream_id=%s", stream_id)

    def restart_stream(self, stream_id: int) -> None:
        self.stop_stream(stream_id, stop_preview=False)
        self.start_stream(stream_id)

    def _finalize_worker(self, stream_id: int) -> None:
        with self._lock:
            self._threads.pop(stream_id, None)
            self._stop_flags.pop(stream_id, None)

    def start_preview(self, stream_id: int) -> None:
        """Fallback MJPEG: thread terpisah jika belum ada frame dari worker analitik."""
        with self._lock:
            t = self._preview_threads.get(stream_id)
            if t is not None and t.is_alive():
                return
            if t is not None and not t.is_alive():
                self._preview_threads.pop(stream_id, None)
                self._preview_stop.pop(stream_id, None)
            stop = threading.Event()
            self._preview_stop[stream_id] = stop
            th = threading.Thread(target=self._preview_worker, args=(stream_id, stop), daemon=True)
            self._preview_threads[stream_id] = th
            th.start()
            logger.info("RTSP preview started for stream_id=%s", stream_id)

    def restart_preview(self, stream_id: int) -> None:
        self.stop_preview(stream_id)
        self.start_preview(stream_id)

    def stop_preview(self, stream_id: int) -> None:
        with self._lock:
            stop = self._preview_stop.get(stream_id)
            if stop is not None:
                stop.set()
            th = self._preview_threads.pop(stream_id, None)
        if th is not None:
            th.join(timeout=5.0)
        with self._lock:
            self._preview_stop.pop(stream_id, None)
            worker_alive = stream_id in self._threads and self._threads[stream_id].is_alive()
            if not worker_alive:
                self._latest_jpeg.pop(stream_id, None)
                self._last_disp_bgr.pop(stream_id, None)
        logger.info("RTSP preview stopped for stream_id=%s", stream_id)

    def get_latest_jpeg(self, stream_id: int) -> bytes | None:
        with self._lock:
            return self._latest_jpeg.get(stream_id)

    def ensure_mjpeg_source(self, stream_id: int) -> None:
        """Pastikan ada sumber frame untuk MJPEG: worker (utama) atau preview fallback."""
        if self.is_running(stream_id):
            return
        self.start_preview(stream_id)

    def _preview_worker(self, stream_id: int, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                with Session(self.engine) as session:
                    row = session.get(RtspStreamRecord, stream_id)
                    if row is None:
                        with self._lock:
                            self._latest_jpeg.pop(stream_id, None)
                        return
                    url = row.rtsp_url

                cap = cv2.VideoCapture(url)
                if not cap.isOpened():
                    logger.warning("Preview: RTSP open failed stream_id=%s, retry", stream_id)
                    time.sleep(2.0)
                    continue

                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if self.is_running(stream_id):
                        time.sleep(0.2)
                        continue
                    ok_j, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if ok_j:
                        with self._lock:
                            self._latest_jpeg[stream_id] = buf.tobytes()
                    time.sleep(0.04)  # ~25 fps max; sesuaikan beban

                try:
                    cap.release()
                except Exception:
                    pass
                time.sleep(0.5)
        finally:
            with self._lock:
                self._preview_threads.pop(stream_id, None)
                self._preview_stop.pop(stream_id, None)

    def _worker(self, stream_id: int, stop: threading.Event) -> None:
        device = None
        cap = None
        try:
            vehicle, plate, targets, ocr = _load_yolo_pair(device=device)

            cfg = load_yaml("model.yaml")
            ocr_engine = str((cfg.get("ocr") or {}).get("engine", "mock"))
            if ocr_engine == "mock":
                logger.warning(
                    "stream_id=%s: `ocr.engine` = `mock` — OCR akan memakai placeholder. "
                    "Untuk pelat nyata, set ke `paddleocr` dan install PaddleOCR.",
                    stream_id,
                )

            while not stop.is_set():
                with Session(self.engine) as session:
                    row = session.get(RtspStreamRecord, stream_id)
                    if row is None or not row.enabled:
                        break
                    url = row.rtsp_url
                    stride = int(row.frame_stride or 1)
                    min_hits = int(row.vehicle_min_hits or 1)
                    stream_name = row.name or f"stream-{stream_id}"

                self._log_dedup.pop(stream_id, None)

                cap = cv2.VideoCapture(url)
                if not cap.isOpened():
                    logger.warning("RTSP open failed for stream_id=%s, retry in 5s", stream_id)
                    time.sleep(5.0)
                    continue

                tracker = IoUTracker(min_hits=min_hits)
                frame_index = 0
                logger.info("RTSP connected stream_id=%s url=%s", stream_id, url)

                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        logger.warning("RTSP read failed stream_id=%s, reconnect", stream_id)
                        break

                    frame_index += 1

                    with Session(self.engine) as session:
                        row = session.get(RtspStreamRecord, stream_id)
                        if row is None or not row.enabled:
                            break
                        stride = int(row.frame_stride or 1)
                        stream_name = row.name or f"stream-{stream_id}"

                    if stride > 1 and (frame_index % stride) != 0:
                        preview = self._last_disp_bgr.get(stream_id)
                        self._publish_jpeg(stream_id, preview if preview is not None else frame)
                        continue

                    now = datetime.now(timezone.utc)
                    h, w = frame.shape[:2]
                    dets = vehicle.predict_vehicle(frame, targets if targets else None)
                    tracked = tracker.update(dets)

                    disp = frame.copy()

                    for tid, vd in tracked:
                        vb = _expand_bbox(vd.bbox, 0.08, w, h)
                        xi1, yi1, xi2, yi2 = int(vb.x1), int(vb.y1), int(vb.x2), int(vb.y2)
                        crop_v = frame[yi1:yi2, xi1:xi2]
                        if crop_v.size == 0:
                            continue

                        plates = plate.predict_plates(crop_v)
                        plate_line = "PLAT: (belum terbaca)"
                        status_line = "STATUS: —"
                        owner_line = ""
                        vlabel = f"{vd.class_name or 'kendaraan'} ({float(vd.confidence):.2f}) id={int(tid)}"

                        if plates:
                            best_p = max(plates, key=lambda p: p.confidence)
                            pb = best_p.bbox
                            px1 = int(max(0, min(w - 1, xi1 + pb.x1)))
                            py1 = int(max(0, min(h - 1, yi1 + pb.y1)))
                            px2 = int(max(0, min(w - 1, xi1 + pb.x2)))
                            py2 = int(max(0, min(h - 1, yi1 + pb.y2)))
                            crop_p = frame[py1:py2, px1:px2]
                            if crop_p.size != 0:
                                ocr_res = ocr.run(crop_p, frame_index=frame_index)
                                key = normalize_plate(ocr_res.normalized_plate or "")
                                if key:
                                    plate_line = f"PLAT: {key}  (OCR {float(ocr_res.confidence):.2f})"

                                    with Session(self.engine) as session:
                                        reg = session.exec(
                                            select(RegisteredVehicleRecord).where(
                                                RegisteredVehicleRecord.plate_normalized == key
                                            )
                                        ).first()
                                        is_reg = reg is not None
                                        owner = reg.owner_name if reg else None
                                        vtype = reg.vehicle_type if reg else None

                                    status_line = "STATUS: terdaftar" if is_reg else "STATUS: tidak terdaftar"
                                    if is_reg and owner:
                                        owner_line = f"PEMILIK: {owner}"
                                    if is_reg and vtype:
                                        owner_line = (owner_line + f"  |  JENIS DB: {vtype}").strip()

                                    vclr = (0, 200, 0) if is_reg else (0, 165, 255)
                                    cv2.rectangle(disp, (xi1, yi1), (xi2, yi2), vclr, 2)
                                    cv2.rectangle(disp, (px1, py1), (px2, py2), (255, 200, 0), 2)

                                    lines = [
                                        vlabel,
                                        plate_line,
                                        f"WAKTU (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')}",
                                        status_line,
                                    ]
                                    if owner_line:
                                        lines.append(owner_line)
                                    _draw_multiline(disp, lines, (xi1, max(0, yi1 - 120)))

                                    prev = self._log_dedup[stream_id].get(int(tid))
                                    should_log = True
                                    if prev is not None:
                                        prev_key, prev_ts = prev
                                        if prev_key == key and (now.timestamp() - prev_ts) < _LOG_DEDUP_SEC:
                                            should_log = False

                                    if should_log:
                                        veh_b64 = _encode_jpeg_b64(crop_v)
                                        plate_b64 = _encode_jpeg_b64(crop_p)
                                        time_line = f"WAKTU (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')}"
                                        veh_line = f"KENDARAAN: {vd.class_name or '-'} ({float(vd.confidence):.2f})"
                                        stream_line = f"STREAM: {stream_name} (id={stream_id})"
                                        summary_img = _compose_summary_snapshot(
                                            crop_v,
                                            crop_p,
                                            plate_normalized=key,
                                            plate_raw=ocr_res.raw_text or "",
                                            time_utc_line=time_line,
                                            vehicle_line=veh_line,
                                            stream_line=stream_line,
                                        )
                                        summary_b64 = _encode_jpeg_b64(summary_img, quality=88)

                                        with Session(self.engine) as session:
                                            obs = PlateObservationRecord(
                                                stream_id=stream_id,
                                                occurred_at=now,
                                                track_id=int(tid),
                                                plate_raw=ocr_res.raw_text,
                                                plate_normalized=key,
                                                ocr_confidence=float(ocr_res.confidence),
                                                vehicle_class=vd.class_name,
                                                vehicle_confidence=float(vd.confidence),
                                                is_registered=is_reg,
                                                owner_name=owner,
                                                registered_vehicle_type=vtype,
                                                vehicle_snapshot_jpeg_b64=veh_b64,
                                                plate_snapshot_jpeg_b64=plate_b64,
                                                summary_snapshot_jpeg_b64=summary_b64 or None,
                                            )
                                            session.add(obs)

                                            live = StreamLiveEventRecord(
                                                stream_id=stream_id,
                                                occurred_at=now,
                                                track_id=int(tid),
                                                plate_normalized=key,
                                                plate_raw=ocr_res.raw_text,
                                                ocr_confidence=float(ocr_res.confidence),
                                                vehicle_class=vd.class_name,
                                                vehicle_confidence=float(vd.confidence),
                                                is_registered=is_reg,
                                                owner_name=owner,
                                                registered_vehicle_type=vtype,
                                            )
                                            session.add(live)
                                            session.commit()
                                            session.refresh(obs)

                                        self._log_dedup[stream_id][int(tid)] = (key, now.timestamp())

                                        if (not is_reg) and settings.telegram_bot_token and settings.telegram_chat_id:
                                            cd = self._cooldown[stream_id]
                                            last_t = cd.get(key, 0.0)
                                            if (now.timestamp() - last_t) >= _COOLDOWN_SEC:
                                                caption = (
                                                    f"Pelat tidak terdaftar\n"
                                                    f"Stream: {stream_name} (id={stream_id})\n"
                                                    f"Plat: {ocr_res.raw_text} → {key}\n"
                                                    f"OCR conf: {ocr_res.confidence:.2f}\n"
                                                    f"Kendaraan: {vd.class_name} ({vd.confidence:.2f})\n"
                                                    f"Waktu (UTC): {now.isoformat()}"
                                                )
                                                try:
                                                    jpeg = (
                                                        base64.b64decode(summary_b64)
                                                        if summary_b64
                                                        else (base64.b64decode(veh_b64) if veh_b64 else b"")
                                                    )
                                                    payload = send_telegram_photo(
                                                        settings.telegram_bot_token,
                                                        settings.telegram_chat_id,
                                                        caption=caption,
                                                        jpeg_bytes=jpeg,
                                                        filename=f"{key}.jpg",
                                                    )
                                                    msg_id = str((payload.get("result") or {}).get("message_id") or "")
                                                    with Session(self.engine) as session:
                                                        rowo = session.get(PlateObservationRecord, obs.id)
                                                        if rowo:
                                                            rowo.telegram_message_id = msg_id
                                                            rowo.telegram_status = "sent"
                                                            session.add(rowo)
                                                            session.commit()
                                                    cd[key] = now.timestamp()
                                                except Exception as ex:
                                                    logger.exception("Telegram send failed: %s", ex)
                                                    with Session(self.engine) as session:
                                                        rowo = session.get(PlateObservationRecord, obs.id)
                                                        if rowo:
                                                            rowo.telegram_status = f"error:{ex!s}"
                                                            session.add(rowo)
                                                            session.commit()
                                            else:
                                                with Session(self.engine) as session:
                                                    rowo = session.get(PlateObservationRecord, obs.id)
                                                    if rowo:
                                                        rowo.telegram_status = "skipped:cooldown"
                                                        session.add(rowo)
                                                        session.commit()
                                        elif not is_reg:
                                            with Session(self.engine) as session:
                                                rowo = session.get(PlateObservationRecord, obs.id)
                                                if rowo:
                                                    rowo.telegram_status = "skipped:no_telegram_config"
                                                    session.add(rowo)
                                                    session.commit()
                                else:
                                    cv2.rectangle(disp, (xi1, yi1), (xi2, yi2), (180, 180, 180), 2)
                                    _draw_multiline(
                                        disp,
                                        [vlabel, plate_line, f"WAKTU (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')}"],
                                        (xi1, max(0, yi1 - 80)),
                                        fg=(255, 255, 255),
                                        bg=(40, 40, 40),
                                    )
                        else:
                            cv2.rectangle(disp, (xi1, yi1), (xi2, yi2), (180, 180, 180), 2)
                            _draw_multiline(
                                disp,
                                [vlabel, plate_line, f"WAKTU (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')}"],
                                (xi1, max(0, yi1 - 80)),
                                fg=(255, 255, 255),
                                bg=(40, 40, 40),
                            )

                    self._last_disp_bgr[stream_id] = disp
                    self._publish_jpeg(stream_id, disp)

                with Session(self.engine) as session:
                    row = session.get(RtspStreamRecord, stream_id)
                    if row is None or not row.enabled:
                        break

                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                time.sleep(1.0)
        except Exception as ex:
            logger.exception("RTSP worker crashed stream_id=%s: %s", stream_id, ex)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self._finalize_worker(stream_id)


def get_manager(request: Request) -> RtspMonitorManager:
    mgr = getattr(request.app.state, "monitor_manager", None)
    if mgr is None:
        eng = getattr(request.app.state, "engine", None) or get_db_engine()
        mgr = RtspMonitorManager(eng)
        request.app.state.monitor_manager = mgr
    return mgr


def startup_autostart_streams(app) -> None:
    eng = getattr(app.state, "engine", None) or get_db_engine()
    mgr = RtspMonitorManager(eng)
    app.state.monitor_manager = mgr
    with Session(eng) as session:
        rows = session.exec(select(RtspStreamRecord).where(RtspStreamRecord.enabled == True)).all()
    for r in rows:
        if r.id is not None:
            mgr.start_stream(int(r.id))


@router.get("/monitor", response_class=HTMLResponse)
def monitor_page():
    return HTMLResponse(
        content="""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Monitor RTSP</title>
  <style>
    :root { color-scheme: light dark; }
    body { font-family: system-ui, sans-serif; margin: 0; padding: 16px; max-width: min(1680px, 96vw); margin: 0 auto; }
    h1 { font-size: 1.25rem; }
    h2 { font-size: 1.05rem; margin-top: 1.5rem; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card { border: 1px solid #8884; border-radius: 10px; padding: 12px; }
    label { display: block; font-weight: 600; margin: 8px 0 4px; }
    input, textarea { width: 100%; box-sizing: border-box; padding: 8px; border-radius: 8px; border: 1px solid #8886; }
    button { margin-top: 8px; padding: 8px 12px; border-radius: 8px; border: 1px solid #8886; cursor: pointer; }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    th, td { border-bottom: 1px solid #8884; padding: 6px; vertical-align: top; }
    .muted { opacity: 0.75; font-size: 0.85rem; }
    .thumb { max-width: 120px; max-height: 80px; border-radius: 6px; }
    .snap-full { max-width: min(520px, 100%); max-height: 420px; width: 100%; height: auto; object-fit: contain; border-radius: 8px; border: 1px solid #8884; }
    code { font-size: 0.85rem; }
    .live-card { margin-top: 16px; }
    #liveWrap { margin-top: 8px; }
    #live {
      display: block;
      width: 100%;
      height: auto;
      max-height: min(88vh, 960px);
      min-height: 320px;
      object-fit: contain;
      background: #1118;
      border-radius: 12px;
    }
  </style>
</head>
<body>
  <h1>Monitor RTSP + pelat terdaftar + log DB + Telegram</h1>
  <p class="muted">Isi <code>TELEGRAM_BOT_TOKEN</code> dan <code>TELEGRAM_CHAT_ID</code> di file <code>.env</code>, lalu restart server.</p>

  <div class="grid">
    <div class="card">
      <h2>Stream RTSP</h2>
      <form id="streamForm">
        <label>Nama</label>
        <input id="s_name" placeholder="Gerbang A"/>
        <label>URL RTSP</label>
        <input id="s_url" placeholder="rtsp://user:pass@ip:554/..."/>
        <label>Frame stride</label>
        <input id="s_stride" type="number" min="1" value="2"/>
        <label>Vehicle min hits</label>
        <input id="s_hits" type="number" min="1" value="1"/>
        <button type="submit">Simpan & jalankan</button>
      </form>
      <div id="streamMsg" class="muted"></div>
      <h2>Daftar stream</h2>
      <div id="streams"></div>
    </div>

    <div class="card">
      <h2>Pendaftaran pelat</h2>
      <form id="regForm">
        <label>Nomor pelat</label>
        <input id="p_plate" placeholder="B 1234 XYZ"/>
        <label>Pemilik</label>
        <input id="p_owner" placeholder="Nama pemilik"/>
        <label>Jenis kendaraan</label>
        <input id="p_type" placeholder="Dump truck / Pickup"/>
        <label>Catatan</label>
        <textarea id="p_notes" rows="2"></textarea>
        <button type="submit">Daftarkan</button>
      </form>
      <div id="regMsg" class="muted"></div>
      <h2>Pelat terdaftar</h2>
      <div id="regs"></div>
    </div>
  </div>

  <div class="card live-card">
    <h2>Live preview</h2>
    <p class="muted">Klik <b>Live</b> pada baris stream di atas. Video diperbesar; MJPEG menampilkan <b>anotasi</b> (bbox + plat/waktu) saat worker analitik aktif.</p>
    <div id="liveWrap">
      <img id="live" alt="live stream" style="display:none"/>
    </div>
  </div>

  <div class="card" style="margin-top:16px;">
    <h2>Ringkasan live (teks)</h2>
    <p class="muted">Diperbarui otomatis setiap ~2 detik.</p>
    <div id="liveText"></div>
  </div>

  <div class="card" style="margin-top:16px;">
    <h2>Log observasi (snapshot)</h2>
    <button type="button" id="refreshLog">Refresh log</button>
    <div id="log"></div>
  </div>

  <p class="muted"><a href="/">API ringkas</a> · <a href="/docs">Swagger</a></p>

  <script>
    async function j(url, opt) {
      const res = await fetch(url, opt);
      const text = await res.text();
      let data = null;
      try { data = JSON.parse(text); } catch { data = text; }
      if (!res.ok) throw new Error(typeof data === "string" ? data : JSON.stringify(data));
      return data;
    }

    async function loadStreams() {
      const data = await j("/api/v1/monitor/streams");
      const el = document.getElementById("streams");
      if (!data.streams.length) { el.textContent = "(kosong)"; return; }
      el.innerHTML = "<table><thead><tr><th>ID</th><th>Nama</th><th>URL</th><th>Stride</th><th>Hits</th><th>Enabled</th><th>Aksi</th></tr></thead><tbody></tbody></table>";
      const tb = el.querySelector("tbody");
      for (const s of data.streams) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${s.id}</td><td>${escapeHtml(s.name||"")}</td><td style="word-break:break-all">${escapeHtml(s.rtsp_url)}</td>`+
          `<td>${s.frame_stride}</td><td>${s.vehicle_min_hits}</td><td>${s.enabled?"ya":"tidak"}</td><td></td>`;
        const td = tr.lastElementChild;
        const b0 = document.createElement("button"); b0.textContent = "Live";
        b0.onclick = async () => {
          const img = document.getElementById("live");
          img.style.display = "block";
          img.src = `/api/v1/monitor/streams/${s.id}/mjpeg?ts=${Date.now()}`;
        };
        const b1 = document.createElement("button"); b1.textContent = s.enabled?"Stop":"Start";
        b1.onclick = async () => {
          await j(`/api/v1/monitor/streams/${s.id}/${s.enabled?"stop":"start"}`, {method:"POST"});
          await loadStreams();
        };
        const b2 = document.createElement("button"); b2.textContent = "Hapus";
        b2.onclick = async () => {
          if (!confirm("Hapus stream?")) return;
          await j(`/api/v1/monitor/streams/${s.id}`, {method:"DELETE"});
          await loadStreams();
        };
        td.appendChild(b0); td.appendChild(document.createTextNode(" "));
        td.appendChild(b1); td.appendChild(document.createTextNode(" "));
        td.appendChild(b2);
        tb.appendChild(tr);
      }
    }

    async function loadRegs() {
      const data = await j("/api/v1/monitor/registered-vehicles");
      const el = document.getElementById("regs");
      if (!data.items.length) { el.textContent = "(kosong)"; return; }
      el.innerHTML = "<table><thead><tr><th>Plat</th><th>Pemilik</th><th>Jenis</th><th>Catatan</th><th></th></tr></thead><tbody></tbody></table>";
      const tb = el.querySelector("tbody");
      for (const r of data.items) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><b>${escapeHtml(r.plate_normalized)}</b></td><td>${escapeHtml(r.owner_name||"")}</td><td>${escapeHtml(r.vehicle_type||"")}</td><td>${escapeHtml(r.notes||"")}</td><td></td>`;
        const b = document.createElement("button"); b.textContent="Hapus";
        b.onclick = async () => {
          if (!confirm("Hapus pendaftaran?")) return;
          await j(`/api/v1/monitor/registered-vehicles/${r.id}`, {method:"DELETE"});
          await loadRegs();
        };
        tr.lastElementChild.appendChild(b);
        tb.appendChild(tr);
      }
    }

    async function loadLog() {
      const data = await j("/api/v1/monitor/observations?limit=30");
      const el = document.getElementById("log");
      if (!data.items.length) { el.textContent = "(kosong)"; return; }
      el.innerHTML = "<table><thead><tr><th>Waktu</th><th>Stream</th><th>Plat</th><th>Terdaftar</th><th>Kendaraan</th><th>Telegram</th><th>Snapshot (foto+plat+waktu)</th></tr></thead><tbody></tbody></table>";
      const tb = el.querySelector("tbody");
      for (const o of data.items) {
        const tr = document.createElement("tr");
        const snap = o.summary_snapshot_jpeg_b64 || o.vehicle_snapshot_jpeg_b64;
        const img = snap
          ? `<img class="snap-full" alt="snapshot" src="data:image/jpeg;base64,${snap}"/>`
          : "";
        tr.innerHTML = `<td style="white-space:nowrap">${escapeHtml(o.occurred_at)}</td><td>${o.stream_id}</td>`+
          `<td><b>${escapeHtml(o.plate_normalized)}</b><div class="muted">${escapeHtml(o.plate_raw||"")} (${Number(o.ocr_confidence).toFixed(2)})</div></td>`+
          `<td>${o.is_registered?"ya":"tidak"}<div class="muted">${escapeHtml(o.owner_name||"")}</div></td>`+
          `<td>${escapeHtml(o.vehicle_class||"")}</td>`+
          `<td class="muted">${escapeHtml(o.telegram_status||"")}</td>`+
          `<td>${img}</td>`;
        tb.appendChild(tr);
      }
    }

    async function loadLiveText() {
      const data = await j("/api/v1/monitor/live-events?limit=25");
      const el = document.getElementById("liveText");
      if (!data.items.length) { el.textContent = "(kosong)"; return; }
      el.innerHTML = "<table><thead><tr><th>Waktu</th><th>Stream</th><th>Plat</th><th>Terdaftar</th><th>Kendaraan</th><th>Pemilik</th></tr></thead><tbody></tbody></table>";
      const tb = el.querySelector("tbody");
      for (const o of data.items) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td style="white-space:nowrap">${escapeHtml(o.occurred_at)}</td><td>${o.stream_id}</td>`+
          `<td><b>${escapeHtml(o.plate_normalized)}</b><div class="muted">${escapeHtml(o.plate_raw||"")} (${Number(o.ocr_confidence).toFixed(2)})</div></td>`+
          `<td>${o.is_registered?"ya":"tidak"}</td>`+
          `<td>${escapeHtml(o.vehicle_class||"")}</td>`+
          `<td class="muted">${escapeHtml(o.owner_name||"")}</td>`;
        tb.appendChild(tr);
      }
    }

    function escapeHtml(s) {
      return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    document.getElementById("streamForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const msg = document.getElementById("streamMsg");
      msg.textContent = "Menyimpan…";
      try {
        const body = {
          name: document.getElementById("s_name").value.trim(),
          rtsp_url: document.getElementById("s_url").value.trim(),
          enabled: true,
          frame_stride: parseInt(document.getElementById("s_stride").value || "2", 10),
          vehicle_min_hits: parseInt(document.getElementById("s_hits").value || "1", 10),
        };
        const created = await j("/api/v1/monitor/streams", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
        await j(`/api/v1/monitor/streams/${created.id}/start`, {method:"POST"});
        const img = document.getElementById("live");
        img.style.display = "block";
        img.src = `/api/v1/monitor/streams/${created.id}/mjpeg?ts=${Date.now()}`;
        msg.textContent = "Stream disimpan & worker dimulai.";
        await loadStreams();
      } catch (err) { msg.textContent = "Gagal: " + err.message; }
    });

    document.getElementById("regForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const msg = document.getElementById("regMsg");
      msg.textContent = "Menyimpan…";
      try {
        const body = {
          plate: document.getElementById("p_plate").value.trim(),
          owner_name: document.getElementById("p_owner").value.trim(),
          vehicle_type: document.getElementById("p_type").value.trim(),
          notes: document.getElementById("p_notes").value.trim(),
        };
        await j("/api/v1/monitor/registered-vehicles", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
        msg.textContent = "Tersimpan.";
        document.getElementById("regForm").reset();
        await loadRegs();
      } catch (err) { msg.textContent = "Gagal: " + err.message; }
    });

    document.getElementById("refreshLog").onclick = async () => {
      try { await loadLog(); } catch (e) { alert(e.message); }
    };

    (async () => {
      try {
        await loadStreams();
        await loadRegs();
        await loadLog();
        await loadLiveText();
        setInterval(async () => {
          try { await loadLiveText(); } catch (e) { /* ignore */ }
        }, 2000);
      } catch (e) {
        console.error(e);
      }
    })();
  </script>
</body>
</html>"""
    )


@router.get("/api/v1/monitor/streams")
def list_streams(session: Session = Depends(get_session)):
    rows = session.exec(select(RtspStreamRecord).order_by(RtspStreamRecord.id.desc())).all()
    return {"streams": [r.model_dump(mode="json") for r in rows]}


@router.post("/api/v1/monitor/streams")
def create_stream(
    body: RtspStreamCreate,
    session: Session = Depends(get_session),
    mgr: RtspMonitorManager = Depends(get_manager),
):
    row = RtspStreamRecord(
        name=body.name,
        rtsp_url=body.rtsp_url,
        enabled=body.enabled,
        frame_stride=body.frame_stride,
        vehicle_min_hits=body.vehicle_min_hits,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    if row.id is None:
        raise HTTPException(status_code=500, detail="Failed to create stream")
    if body.enabled:
        mgr.start_stream(int(row.id))
    return row.model_dump(mode="json")


@router.put("/api/v1/monitor/streams/{stream_id}")
def update_stream(
    stream_id: int,
    body: RtspStreamUpdate,
    session: Session = Depends(get_session),
    mgr: RtspMonitorManager = Depends(get_manager),
):
    row = session.get(RtspStreamRecord, stream_id)
    if not row:
        raise HTTPException(status_code=404, detail="Stream not found")
    if body.name is not None:
        row.name = body.name
    if body.rtsp_url is not None:
        row.rtsp_url = body.rtsp_url
    if body.frame_stride is not None:
        row.frame_stride = body.frame_stride
    if body.vehicle_min_hits is not None:
        row.vehicle_min_hits = body.vehicle_min_hits
    prev_enabled = row.enabled
    prev_url = row.rtsp_url
    if body.enabled is not None:
        row.enabled = body.enabled
    session.add(row)
    session.commit()

    if body.rtsp_url is not None and body.rtsp_url != prev_url and row.enabled:
        mgr.restart_stream(stream_id)

    if prev_enabled and not row.enabled:
        mgr.stop_stream(stream_id)
    elif (not prev_enabled) and row.enabled:
        mgr.start_stream(stream_id)
    elif row.enabled and (body.rtsp_url is not None or body.frame_stride is not None or body.vehicle_min_hits is not None):
        mgr.restart_stream(stream_id)

    return row.model_dump(mode="json")


@router.delete("/api/v1/monitor/streams/{stream_id}")
def delete_stream(
    stream_id: int,
    session: Session = Depends(get_session),
    mgr: RtspMonitorManager = Depends(get_manager),
):
    row = session.get(RtspStreamRecord, stream_id)
    if not row:
        raise HTTPException(status_code=404, detail="Stream not found")
    mgr.stop_stream(stream_id)
    session.delete(row)
    session.commit()
    return {"ok": True}


@router.post("/api/v1/monitor/streams/{stream_id}/start")
def start_stream_endpoint(stream_id: int, session: Session = Depends(get_session), mgr: RtspMonitorManager = Depends(get_manager)):
    row = session.get(RtspStreamRecord, stream_id)
    if not row:
        raise HTTPException(status_code=404, detail="Stream not found")
    row.enabled = True
    session.add(row)
    session.commit()
    mgr.start_stream(stream_id)
    return {"ok": True}


@router.post("/api/v1/monitor/streams/{stream_id}/stop")
def stop_stream_endpoint(stream_id: int, session: Session = Depends(get_session), mgr: RtspMonitorManager = Depends(get_manager)):
    row = session.get(RtspStreamRecord, stream_id)
    if not row:
        raise HTTPException(status_code=404, detail="Stream not found")
    row.enabled = False
    session.add(row)
    session.commit()
    mgr.stop_stream(stream_id, stop_preview=False)
    return {"ok": True}


def _mjpeg_generator(mgr: RtspMonitorManager, stream_id: int):
    while True:
        jpg = mgr.get_latest_jpeg(stream_id)
        if not jpg:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(0.06)


@router.post("/api/v1/monitor/streams/{stream_id}/preview/start")
def start_preview_endpoint(stream_id: int, session: Session = Depends(get_session), mgr: RtspMonitorManager = Depends(get_manager)):
    row = session.get(RtspStreamRecord, stream_id)
    if not row:
        raise HTTPException(status_code=404, detail="Stream not found")
    mgr.start_preview(stream_id)
    return {"ok": True}


@router.post("/api/v1/monitor/streams/{stream_id}/preview/stop")
def stop_preview_endpoint(stream_id: int, mgr: RtspMonitorManager = Depends(get_manager)):
    mgr.stop_preview(stream_id)
    return {"ok": True}


@router.get("/api/v1/monitor/streams/{stream_id}/mjpeg")
def stream_mjpeg(stream_id: int, mgr: RtspMonitorManager = Depends(get_manager)):
    mgr.ensure_mjpeg_source(stream_id)
    return StreamingResponse(
        _mjpeg_generator(mgr, stream_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/api/v1/monitor/registered-vehicles")
def list_registered(session: Session = Depends(get_session)):
    rows = session.exec(select(RegisteredVehicleRecord).order_by(RegisteredVehicleRecord.id.desc())).all()
    return {"items": [r.model_dump(mode="json") for r in rows]}


@router.post("/api/v1/monitor/registered-vehicles")
def create_registered(body: RegisteredVehicleCreate, session: Session = Depends(get_session)):
    key = normalize_plate(body.plate)
    if not key:
        raise HTTPException(status_code=400, detail="Nomor pelat tidak valid")
    existing = session.exec(select(RegisteredVehicleRecord).where(RegisteredVehicleRecord.plate_normalized == key)).first()
    if existing:
        raise HTTPException(status_code=409, detail="Pelat sudah terdaftar")
    row = RegisteredVehicleRecord(
        plate_normalized=key,
        owner_name=body.owner_name,
        vehicle_type=body.vehicle_type,
        notes=body.notes,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row.model_dump(mode="json")


@router.delete("/api/v1/monitor/registered-vehicles/{reg_id}")
def delete_registered(reg_id: int, session: Session = Depends(get_session)):
    row = session.get(RegisteredVehicleRecord, reg_id)
    if not row:
        raise HTTPException(status_code=404, detail="Not found")
    session.delete(row)
    session.commit()
    return {"ok": True}


@router.get("/api/v1/monitor/observations")
def list_observations(limit: int = 50, stream_id: int | None = None, session: Session = Depends(get_session)):
    lim = max(1, min(limit, 200))
    stmt = select(PlateObservationRecord)
    if stream_id is not None:
        stmt = stmt.where(PlateObservationRecord.stream_id == stream_id)
    stmt = stmt.order_by(PlateObservationRecord.id.desc()).limit(lim)
    rows = session.exec(stmt).all()
    return {"items": [r.model_dump(mode="json") for r in rows]}


@router.get("/api/v1/monitor/live-events")
def list_live_events(limit: int = 50, stream_id: int | None = None, session: Session = Depends(get_session)):
    lim = max(1, min(limit, 200))
    stmt = select(StreamLiveEventRecord)
    if stream_id is not None:
        stmt = stmt.where(StreamLiveEventRecord.stream_id == stream_id)
    stmt = stmt.order_by(StreamLiveEventRecord.id.desc()).limit(lim)
    rows = session.exec(stmt).all()
    return {"items": [r.model_dump(mode="json") for r in rows]}
