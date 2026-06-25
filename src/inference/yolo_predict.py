"""Wrapper Ultralytics YOLO untuk kendaraan dan pelat."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from shared.schemas import BoundingBox, PlateDetection, VehicleDetection

logger = logging.getLogger(__name__)


def _boxes_to_vehicle_detections(
    results: Any,
    target_classes: set[str] | None,
    min_conf: float,
) -> list[VehicleDetection]:
    out: list[VehicleDetection] = []
    if results is None or len(results) == 0:
        return out
    r0 = results[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return out
    names = r0.names or {}
    xyxy = r0.boxes.xyxy.cpu().numpy()
    confs = r0.boxes.conf.cpu().numpy()
    clss = r0.boxes.cls.cpu().numpy().astype(int)
    for i in range(len(xyxy)):
        c = float(confs[i])
        if c < min_conf:
            continue
        cls_id = int(clss[i])
        cname = str(names.get(cls_id, str(cls_id))).lower()
        if target_classes is not None and cname not in target_classes:
            continue
        x1, y1, x2, y2 = map(float, xyxy[i])
        out.append(
            VehicleDetection(
                class_name=cname,
                confidence=c,
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            )
        )
    return out


def _boxes_to_plate_detections(results: Any, min_conf: float) -> list[PlateDetection]:
    out: list[PlateDetection] = []
    if results is None or len(results) == 0:
        return out
    r0 = results[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return out
    xyxy = r0.boxes.xyxy.cpu().numpy()
    confs = r0.boxes.conf.cpu().numpy()
    for i in range(len(xyxy)):
        c = float(confs[i])
        if c < min_conf:
            continue
        x1, y1, x2, y2 = map(float, xyxy[i])
        out.append(PlateDetection(confidence=c, bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)))
    return out


class YoloRunner:
    def __init__(
        self,
        weights: str,
        imgsz: int,
        conf: float,
        iou: float,
        device: str | None = None,
    ) -> None:
        self.weights = weights
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        w = Path(self.weights)
        if not w.exists():
            logger.warning("YOLO weights not found: %s — predictions disabled", self.weights)
            self._model = False
            return
        from ultralytics import YOLO

        self._model = YOLO(str(w))

    def predict_vehicle(
        self,
        frame_bgr: np.ndarray,
        target_class_names: list[str] | None,
    ) -> list[VehicleDetection]:
        self._ensure_model()
        if self._model is False or self._model is None:
            return []
        targets = {x.lower() for x in target_class_names} if target_class_names else None
        results = self._model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device=self.device,
        )
        return _boxes_to_vehicle_detections(results, targets, self.conf)

    def predict_plates(self, crop_bgr: np.ndarray) -> list[PlateDetection]:
        self._ensure_model()
        if self._model is False or self._model is None:
            return []
        results = self._model.predict(
            source=crop_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device=self.device,
        )
        return _boxes_to_plate_detections(results, self.conf)
