"""Ambil frame dari RTSP/file video."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def frame_stream(source: str, reconnect_delay_s: float = 2.0) -> Iterator[np.ndarray]:
    """
    Yield BGR frames. `source` dapat RTSP URL atau path file video.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open source: %s", source)
        return
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("Frame read failed, stopping stream: %s", source)
                break
            yield frame
    finally:
        cap.release()
