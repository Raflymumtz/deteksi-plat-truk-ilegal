"""OCR pelat: PaddleOCR jika tersedia, fallback mock untuk dev."""

from __future__ import annotations

import logging
import re
from typing import Literal

import numpy as np

from shared.plate_normalize import normalize_plate
from shared.schemas import OCRResult

logger = logging.getLogger(__name__)

OCREngine = Literal["paddleocr", "mock"]


class OCRProcessor:
    def __init__(self, engine: OCREngine = "mock") -> None:
        self.engine = engine
        self._paddle = None

    def _lazy_paddle(self) -> bool:
        if self._paddle is not None:
            return self._paddle is not False
        try:
            from paddleocr import PaddleOCR

            self._paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            return True
        except Exception as e:
            logger.warning("PaddleOCR unavailable (%s), using mock OCR", e)
            self._paddle = False
            return False

    def run(self, crop_bgr: np.ndarray, frame_index: int | None = None) -> OCRResult:
        if self.engine == "paddleocr" and self._lazy_paddle():
            return self._run_paddle(crop_bgr, frame_index)
        return self._run_mock(crop_bgr, frame_index)

    def _run_paddle(self, crop_bgr: np.ndarray, frame_index: int | None) -> OCRResult:
        assert self._paddle is not None and self._paddle is not False
        result = self._paddle.ocr(crop_bgr, cls=True)
        texts: list[str] = []
        scores: list[float] = []
        if result and result[0]:
            for line in result[0]:
                if line and len(line) >= 2:
                    txt, sc = line[1]
                    texts.append(txt)
                    scores.append(float(sc))
        raw = "".join(texts)
        conf = float(sum(scores) / max(len(scores), 1)) if scores else 0.0
        return OCRResult(
            raw_text=raw,
            normalized_plate=normalize_plate(raw),
            confidence=conf,
            frame_index=frame_index,
        )

    def _run_mock(self, crop_bgr: np.ndarray, frame_index: int | None) -> OCRResult:
        """Heuristik sangat lemah: hanya untuk smoke test tanpa model."""
        _ = crop_bgr.shape
        raw = "B1234XYZ"
        return OCRResult(
            raw_text=raw,
            normalized_plate=normalize_plate(raw),
            confidence=0.9,
            frame_index=frame_index,
        )

    def aggregate_best(self, results: list[OCRResult]) -> OCRResult | None:
        if not results:
            return None
        return max(results, key=lambda r: r.confidence)


def confidence_from_text_heuristic(text: str) -> float:
    """Estimasi kasar confidence untuk logging (bukan ground truth)."""
    t = re.sub(r"[^A-Z0-9]", "", text.upper())
    if 4 <= len(t) <= 12:
        return 0.88
    return 0.5
