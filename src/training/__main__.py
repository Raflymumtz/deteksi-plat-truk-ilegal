"""CLI: python -m training untuk melatih model kendaraan."""

from __future__ import annotations

import argparse
import logging
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from ultralytics import YOLO

# Pastikan `src` di sys.path saat dijalankan dari root repo
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "dataset_kendaraan" / "data.yaml"
DEFAULT_PROJECT = REPO_ROOT / "runs" / "vehicle"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLO vehicle detector using dataset_kendaraan")
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATASET),
        help="Path ke file dataset YAML",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Checkpoint awal Ultralytics, mis. yolov8n.pt atau yolov8s.pt",
    )
    parser.add_argument("--imgsz", type=int, default=960, help="Ukuran input training")
    parser.add_argument("--epochs", type=int, default=100, help="Jumlah epoch training")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--device",
        default=None,
        help='Device Ultralytics, mis. "0", "cpu", atau biarkan kosong untuk auto',
    )
    parser.add_argument("--workers", type=int, default=4, help="Jumlah data loader workers")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument(
        "--project",
        default=str(DEFAULT_PROJECT),
        help="Folder output run training",
    )
    parser.add_argument("--name", default="dataset_kendaraan", help="Nama run training")
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Izinkan output run ditimpa jika folder sudah ada",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed reproduksibilitas Ultralytics",
    )
    parser.add_argument(
        "--cctv-aug",
        action="store_true",
        help="Preset augmentasi mirip CCTV (flipud=0, variasi HSV/geometri ringan, mixup/copy_paste rendah)",
    )
    parser.add_argument("--hsv-h", type=float, default=None, dest="hsv_h")
    parser.add_argument("--hsv-s", type=float, default=None, dest="hsv_s")
    parser.add_argument("--hsv-v", type=float, default=None, dest="hsv_v")
    parser.add_argument("--degrees", type=float, default=None)
    parser.add_argument("--translate", type=float, default=None)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--shear", type=float, default=None)
    parser.add_argument("--perspective", type=float, default=None)
    parser.add_argument("--fliplr", type=float, default=None, help="Probabilitas flip horizontal (0–1)")
    parser.add_argument("--flipud", type=float, default=None, help="Probabilitas flip vertikal (0–1); CCTV: 0")
    parser.add_argument("--mosaic", type=float, default=None)
    parser.add_argument("--mixup", type=float, default=None)
    parser.add_argument("--copy-paste", type=float, default=None, dest="copy_paste")
    return parser


def _cctv_aug_defaults() -> dict[str, float]:
    """Nilai awal moderat; sesuaikan setelah eksperimen di video lapangan."""
    return {
        "hsv_h": 0.015,
        "hsv_s": 0.65,
        "hsv_v": 0.45,
        "degrees": 3.0,
        "translate": 0.08,
        "scale": 0.45,
        "shear": 0.0,
        "perspective": 0.0002,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.05,
        "copy_paste": 0.05,
    }


def _merge_augment_kwargs(args: Namespace) -> dict[str, Any]:
    aug_keys = (
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "fliplr",
        "flipud",
        "mosaic",
        "mixup",
        "copy_paste",
    )
    merged: dict[str, Any] = {}
    if args.cctv_aug:
        merged.update(_cctv_aug_defaults())
    for k in aug_keys:
        v = getattr(args, k, None)
        if v is not None:
            merged[k] = v
    return merged


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise SystemExit(f"Dataset config not found: {data_path}")

    project_dir = Path(args.project).resolve()
    logging.info("Using dataset config: %s", data_path)
    logging.info("Training output will be saved to: %s", project_dir)

    model = YOLO(args.model)
    train_kwargs: dict[str, Any] = {
        "data": str(data_path),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "patience": args.patience,
        "project": str(project_dir),
        "name": args.name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        train_kwargs["device"] = args.device
    if args.seed is not None:
        train_kwargs["seed"] = args.seed
    aug = _merge_augment_kwargs(args)
    if aug:
        train_kwargs.update(aug)
        logging.info("Augmentasi training: %s", aug)

    model.train(**train_kwargs)

    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    if save_dir:
        logging.info("Training selesai. Cek weight terbaik di: %s", Path(save_dir) / "weights" / "best.pt")


if __name__ == "__main__":
    main()
