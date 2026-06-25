"""
Multi-object tracking sederhana berbasis IoU (SORT-like).
Cukup untuk deduplikasi antar frame dan stabilisasi track_id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from shared.schemas import BoundingBox, VehicleDetection


def iou(a: BoundingBox, b: BoundingBox) -> float:
    ax1, ay1, ax2, ay2 = a.x1, a.y1, a.x2, a.y2
    bx1, by1, bx2, by2 = b.x1, b.y1, b.x2, b.y2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union


@dataclass
class Track:
    track_id: int
    bbox: BoundingBox
    class_name: str
    confidence: float
    frames_since_update: int = 0
    hit_streak: int = 1
    last_center: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        self.last_center = self.bbox.center


class IoUTracker:
    def __init__(
        self,
        max_age: int = 15,
        min_hits: int = 2,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: list[VehicleDetection]) -> list[tuple[int, VehicleDetection]]:
        """
        Returns list of (track_id, detection) untuk deteksi yang ter-match.
        """
        dets = list(detections)
        if not self._tracks:
            out: list[tuple[int, VehicleDetection]] = []
            for d in dets:
                tid = self._next_id
                self._next_id += 1
                self._tracks.append(
                    Track(
                        track_id=tid,
                        bbox=d.bbox,
                        class_name=d.class_name,
                        confidence=d.confidence,
                    )
                )
                if self._tracks[-1].hit_streak >= self.min_hits:
                    out.append((tid, d))
            return out

        unmatched_dets = set(range(len(dets)))
        unmatched_tracks = set(range(len(self._tracks)))
        iou_mat = np.zeros((len(dets), len(self._tracks)), dtype=np.float64)
        for i, d in enumerate(dets):
            for j, t in enumerate(self._tracks):
                iou_mat[i, j] = iou(d.bbox, t.bbox)

        pairs: list[tuple[int, int]] = []
        while iou_mat.size and iou_mat.max() >= self.iou_threshold:
            i, j = np.unravel_index(int(iou_mat.argmax()), iou_mat.shape)
            pairs.append((int(i), int(j)))
            iou_mat[i, :] = 0
            iou_mat[:, j] = 0

        matched_dets = {p[0] for p in pairs}
        matched_tracks = {p[1] for p in pairs}
        for di, tj in pairs:
            t = self._tracks[tj]
            d = dets[di]
            t.bbox = d.bbox
            t.class_name = d.class_name
            t.confidence = d.confidence
            t.frames_since_update = 0
            t.hit_streak += 1
            t.last_center = d.bbox.center
            unmatched_dets.discard(di)
            unmatched_tracks.discard(tj)

        for tj in unmatched_tracks:
            self._tracks[tj].frames_since_update += 1

        for di in unmatched_dets:
            d = dets[di]
            tid = self._next_id
            self._next_id += 1
            self._tracks.append(
                Track(
                    track_id=tid,
                    bbox=d.bbox,
                    class_name=d.class_name,
                    confidence=d.confidence,
                )
            )

        self._tracks = [t for t in self._tracks if t.frames_since_update <= self.max_age]

        out = []
        for t in self._tracks:
            if t.frames_since_update != 0:
                continue
            vd = VehicleDetection(class_name=t.class_name, confidence=t.confidence, bbox=t.bbox)
            if t.hit_streak >= self.min_hits:
                out.append((t.track_id, vd))
        return out


def crossing_side(p: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Sign positif/negatif menunjukkan sisi garis p1→p2."""
    return (p2[0] - p1[0]) * (p[1] - p1[1]) - (p2[1] - p1[1]) * (p[0] - p1[0])
