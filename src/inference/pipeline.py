"""
Orkestrasi frame → deteksi kendaraan → tracking → line crossing →
ROI pelat → OCR agregasi → rule engine → POST event ke backend.
"""

from __future__ import annotations

import base64
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np

from inference.config_loader import REPO_ROOT, load_yaml
from inference.capture import frame_stream
from inference.ocr_service import OCRProcessor
from inference.rule_engine import RuleEngine, RuleEngineConfig
from inference.tracker import IoUTracker, crossing_side
from inference.yolo_predict import YoloRunner
from shared.plate_normalize import normalize_plate
from shared.schemas import AlertEvent, OCRResult, VehicleDetection, WhitelistEntry

logger = logging.getLogger(__name__)


def _encode_jpeg_b64(frame_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass
class TrackLineState:
    prev_side: float | None = None


@dataclass
class PipelineConfig:
    backend_url: str = "http://127.0.0.1:8000"
    frame_stride: int = 1  # proses setiap N frame untuk latency
    vehicle_min_hits: int = 2


class InferencePipeline:
    def __init__(
        self,
        pipeline_cfg: PipelineConfig | None = None,
        whitelist_client: Callable[[str], WhitelistEntry | None] | None = None,
    ) -> None:
        self.pipeline_cfg = pipeline_cfg or PipelineConfig()
        self.cameras = load_yaml("cameras.yaml").get("cameras", [])
        model_cfg = load_yaml("model.yaml")
        rules_cfg = load_yaml("alert_rules.yaml")

        v = model_cfg.get("vehicle_model", {})
        p = model_cfg.get("plate_model", {})
        ocr_cfg = model_cfg.get("ocr", {})

        self.vehicle_runner = YoloRunner(
            weights=str(REPO_ROOT / v.get("weights", "models/vehicle/best.pt")),
            imgsz=int(v.get("imgsz", 960)),
            conf=float(v.get("conf_threshold", 0.35)),
            iou=float(v.get("iou_threshold", 0.45)),
        )
        self.plate_runner = YoloRunner(
            weights=str(REPO_ROOT / p.get("weights", "models/plate/best.pt")),
            imgsz=int(p.get("imgsz", 1280)),
            conf=float(p.get("conf_threshold", 0.25)),
            iou=float(p.get("iou_threshold", 0.45)),
        )
        self.target_classes = [str(x).lower() for x in v.get("target_classes", [])]

        self.ocr = OCRProcessor(engine=str(ocr_cfg.get("engine", "mock")))
        self.ocr_min = float(ocr_cfg.get("min_confidence", 0.85))
        self.ocr_agg_frames = int(ocr_cfg.get("aggregation_frames", 8))

        oh = rules_cfg.get("default_operating_hours", {}) or {}
        from inference.rule_engine import _parse_hhmm

        rs = oh.get("start")
        re = oh.get("end")
        op_start = _parse_hhmm(rs) if rs else None
        op_end = _parse_hhmm(re) if re else None

        self.rule_engine = RuleEngine(
            RuleEngineConfig(
                ocr_min_confidence_auto=float(rules_cfg.get("ocr_min_confidence_auto", 0.85)),
                dedupe_window_seconds=int(rules_cfg.get("dedupe_window_seconds", 120)),
                operating_start=op_start,
                operating_end=op_end,
                review_queue_on_low_ocr=bool(rules_cfg.get("review_queue_on_low_ocr", True)),
            ),
            whitelist_lookup=whitelist_client or self._default_whitelist_lookup,
        )

        self._http = httpx.Client(timeout=10.0)
        self._frame_index = 0
        self._trackers: dict[str, IoUTracker] = {}
        self._line_state: dict[tuple[str, int], TrackLineState] = defaultdict(TrackLineState)
        self._ocr_buffer: dict[tuple[str, int], list[OCRResult]] = defaultdict(list)
        self._emitted_cross: set[tuple[str, int]] = set()

    def _default_whitelist_lookup(self, plate: str) -> WhitelistEntry | None:
        try:
            r = self._http.get(
                f"{self.pipeline_cfg.backend_url.rstrip('/')}/api/v1/whitelist/lookup",
                params={"plate": plate},
            )
            if r.status_code != 200:
                return None
            data = r.json()
            if not data.get("found"):
                return None
            return WhitelistEntry.model_validate(data["entry"])
        except Exception as e:
            logger.warning("Whitelist lookup failed: %s", e)
            return None

    def _get_tracker(self, camera_id: str) -> IoUTracker:
        if camera_id not in self._trackers:
            self._trackers[camera_id] = IoUTracker(
                min_hits=self.pipeline_cfg.vehicle_min_hits,
            )
        return self._trackers[camera_id]

    def _roi_crop(self, frame: np.ndarray, bbox: Any, pad: float = 0.1) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        px, py = int(bw * pad), int(bh * pad)
        x1, y1 = max(0, x1 - px), max(0, y1 - py)
        x2, y2 = min(w, x2 + px), min(h, y2 + py)
        return frame[y1:y2, x1:x2]

    def _line_crossed(
        self,
        camera_id: str,
        track_id: int,
        center: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
    ) -> bool:
        side = crossing_side(center, p1, p2)
        key = (camera_id, track_id)
        st = self._line_state[key]
        crossed = False
        if st.prev_side is not None and st.prev_side != 0 and side != 0:
            if (st.prev_side > 0) != (side > 0):
                crossed = True
        st.prev_side = side
        return crossed

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        camera: dict[str, Any],
    ) -> list[AlertEvent]:
        self._frame_index += 1
        camera_id = str(camera["id"])
        p1 = tuple(camera["crossing_line"]["p1"])  # type: ignore[index]
        p2 = tuple(camera["crossing_line"]["p2"])  # type: ignore[index]

        dets = self.vehicle_runner.predict_vehicle(frame_bgr, self.target_classes)
        tracker = self._get_tracker(camera_id)
        tracked = tracker.update(dets)

        events: list[AlertEvent] = []
        now = datetime.now(timezone.utc)

        for track_id, vd in tracked:
            cx, cy = vd.bbox.center
            if not self._line_crossed(camera_id, track_id, (cx, cy), p1, p2):
                continue
            if (camera_id, track_id) in self._emitted_cross:
                continue

            crop = self._roi_crop(frame_bgr, vd.bbox)
            plates = self.plate_runner.predict_plates(crop)
            if not plates:
                continue
            best_plate = max(plates, key=lambda p: p.confidence)
            px1, py1, px2, py2 = map(int, [best_plate.bbox.x1, best_plate.bbox.y1, best_plate.bbox.x2, best_plate.bbox.y2])
            plate_crop = crop[max(0, py1) : max(0, py2), max(0, px1) : max(0, px2)]
            if plate_crop.size == 0:
                continue

            ocr_res = self.ocr.run(plate_crop, frame_index=self._frame_index)
            ocr_res.normalized_plate = normalize_plate(ocr_res.raw_text)
            buf_key = (camera_id, track_id)
            self._ocr_buffer[buf_key].append(ocr_res)
            if len(self._ocr_buffer[buf_key]) > self.ocr_agg_frames:
                self._ocr_buffer[buf_key].pop(0)
            best_ocr = self.ocr.aggregate_best(self._ocr_buffer[buf_key])
            if best_ocr is None:
                continue

            evidence = _encode_jpeg_b64(plate_crop)
            ev = self.rule_engine.evaluate(
                camera_id=camera_id,
                camera_name=camera.get("name"),
                location=camera.get("location"),
                ocr=best_ocr,
                vehicle_class=vd.class_name,
                track_id=track_id,
                now=now,
            )
            if ev is None:
                continue
            ev.evidence_image_base64 = evidence
            ev.model_versions = {
                "vehicle": Path(self.vehicle_runner.weights).name,
                "plate": Path(self.plate_runner.weights).name,
            }
            events.append(ev)
            self._emitted_cross.add((camera_id, track_id))

        return events

    def post_events(self, events: list[AlertEvent]) -> None:
        for ev in events:
            try:
                r = self._http.post(
                    f"{self.pipeline_cfg.backend_url.rstrip('/')}/api/v1/events/ingest",
                    json={"event": ev.model_dump(mode="json")},
                )
                r.raise_for_status()
            except Exception as e:
                logger.error("Failed to ingest event: %s", e)

    def run_camera(self, camera: dict[str, Any], max_frames: int | None = None) -> None:
        source = str(camera["rtsp_url"])
        logger.info("Starting camera %s: %s", camera.get("id"), source)
        n = 0
        for frame in frame_stream(source):
            n += 1
            if max_frames is not None and n > max_frames:
                break
            if n % self.pipeline_cfg.frame_stride != 0:
                continue
            events = self.process_frame(frame, camera)
            if events:
                self.post_events(events)

    def run_all_enabled(self, max_frames_per_camera: int | None = None) -> None:
        for cam in self.cameras:
            if not cam.get("enabled", True):
                continue
            self.run_camera(cam, max_frames=max_frames_per_camera)

    def close(self) -> None:
        self._http.close()
