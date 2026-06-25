#!/usr/bin/env python3
"""
Validasi layout YOLO: pasangan image/label, ID kelas, bbox ter-normalisasi, duplikat nama antar split.

  python scripts/validate_yolo_dataset.py --data dataset_archive/data.yaml

Opsional evaluasi pada split test (butuh weight):

  python scripts/validate_yolo_dataset.py --data dataset_archive/data.yaml --weights runs/vehicle/.../best.pt --val-split test
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _resolve(p: Path, root: Path) -> Path:
    return p if p.is_absolute() else (root / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Validasi dataset YOLO (train/val/test)")
    parser.add_argument("--data", type=Path, required=True, help="Path ke data.yaml")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Jika diisi, jalankan Ultralytics val() pada split dari --val-split",
    )
    parser.add_argument(
        "--val-split",
        choices=("train", "val", "test"),
        default="test",
        help="Split untuk model.val (Ultralytics: train | val | test)",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    data_yaml = args.data.resolve() if args.data.is_absolute() else (REPO_ROOT / args.data).resolve()
    if not data_yaml.is_file():
        raise SystemExit(f"data.yaml tidak ditemukan: {data_yaml}")

    root = data_yaml.parent
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    nc = int(cfg.get("nc", 0))
    names = cfg.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if len(names) != nc:
        logging.warning("Jumlah names (%s) != nc (%s)", len(names), nc)

    splits_cfg = [
        ("train", cfg.get("train")),
        ("val", cfg.get("val")),
        ("test", cfg.get("test")),
    ]

    errors = 0
    stems_seen: dict[str, str] = {}
    class_counts: dict[str, defaultdict] = {}

    for split_key, rel in splits_cfg:
        if not rel:
            if split_key == "test":
                logging.warning("Key 'test' kosong di YAML — dilewati.")
            continue
        class_counts[split_key] = defaultdict(int)
        img_dir = _resolve(Path(rel), root)
        # train/images -> train/labels
        lab_dir = img_dir.parent / "labels"
        if not img_dir.is_dir():
            logging.error("[%s] Folder gambar tidak ada: %s", split_key, img_dir)
            errors += 1
            continue

        images = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        for img in images:
            stem = img.stem
            dup_of = stems_seen.get(stem)
            if dup_of and dup_of != split_key:
                logging.warning("Stem '%s' muncul di %s dan %s", stem, dup_of, split_key)
            stems_seen.setdefault(stem, split_key)

            lab = lab_dir / f"{stem}.txt"
            if not lab.is_file():
                logging.error("[%s] Label hilang untuk %s (harap %s)", split_key, img.name, lab)
                errors += 1
                continue

            for li, line in enumerate(lab.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    logging.error("[%s] %s baris %s: harus 5 kolom", split_key, lab.name, li + 1)
                    errors += 1
                    continue
                cid = int(float(parts[0]))
                if cid < 0 or cid >= nc:
                    logging.error("[%s] %s: class id %s di luar [0, %s)", split_key, lab.name, cid, nc)
                    errors += 1
                try:
                    vals = tuple(float(x) for x in parts[1:])
                except ValueError:
                    logging.error("[%s] %s: koordinat bukan angka", split_key, lab.name)
                    errors += 1
                    continue
                for v in vals:
                    if v < 0 or v > 1:
                        logging.error("[%s] %s: nilai %s di luar [0,1]", split_key, lab.name, vals)
                        errors += 1
                        break
                else:
                    class_counts[split_key][cid] += 1

        logging.info("[%s] %s gambar di %s", split_key, len(images), img_dir)

    for sk, counts in class_counts.items():
        if not counts:
            continue
        parts = [f"{names[i] if i < len(names) else i}={counts[i]}" for i in sorted(counts)]
        logging.info("[%s] distribusi kelas: %s", sk, ", ".join(parts))

    if errors:
        raise SystemExit(f"Validasi gagal dengan {errors} error.")

    logging.info("Validasi struktur OK.")

    if args.weights:
        from ultralytics import YOLO

        wpath = Path(args.weights)
        if not wpath.is_file():
            wpath = REPO_ROOT / args.weights
        if not wpath.is_file():
            raise SystemExit(f"Weights tidak ditemukan: {args.weights}")

        model = YOLO(str(wpath))
        kwargs = {"data": str(data_yaml), "split": args.val_split, "verbose": True}
        if args.device:
            kwargs["device"] = args.device
        model.val(**kwargs)


if __name__ == "__main__":
    main()
