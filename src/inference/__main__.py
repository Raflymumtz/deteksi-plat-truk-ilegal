"""CLI: python -m inference (dengan cwd atau PYTHONPATH menyertakan `src`)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Pastikan `src` di sys.path saat dijalankan dari root repo
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from inference.pipeline import InferencePipeline, PipelineConfig


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Inference pipeline CCTV → YOLO → OCR → backend")
    p.add_argument("--backend", default="http://127.0.0.1:8000", help="Base URL backend")
    p.add_argument("--max-frames", type=int, default=None, help="Batasi frame per kamera (debug)")
    p.add_argument("--stride", type=int, default=1, help="Proses setiap N frame")
    args = p.parse_args()

    pipe = InferencePipeline(
        PipelineConfig(backend_url=args.backend, frame_stride=args.stride),
    )
    try:
        pipe.run_all_enabled(max_frames_per_camera=args.max_frames)
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
