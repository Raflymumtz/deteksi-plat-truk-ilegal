#!/usr/bin/env python3
"""
Split dataset YOLO dari folder clean + labels (mis. hasil preprocessing):
80% train / 10% valid / 10% test — stratified PER KELAS (setiap gambar masuk tepat satu split).

Tidak membaca ulang archive; tidak menjalankan resize/pseudo-label.

Contoh:
  python scripts/split_dataset_yolo.py --clean dataset_archive/.build/clean --labels dataset_archive/.build/labels --out dataset_archive
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _under_repo(p: Path) -> Path:
    return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()


def _load_prepare_module():
    path = REPO_ROOT / "scripts" / "prepare_archive_dataset.py"
    spec = importlib.util.spec_from_file_location("prepare_archive_dataset", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Tidak bisa memuat modul: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Split YOLO 80/10/10 stratified per kelas dari clean+labels")
    parser.add_argument(
        "--clean",
        type=Path,
        default=REPO_ROOT / "dataset_archive" / ".build" / "clean",
        help="Folder dengan subfolder kelas berisi .jpg",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "dataset_archive" / ".build" / "labels",
        help="Folder dengan struktur paralel clean (kelas/*.txt)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "dataset_archive",
        help="Output dataset (train/valid/test + data.yaml)",
    )
    parser.add_argument(
        "--class-order",
        nargs=4,
        default=["mobil", "motor", "truk", "bis"],
        help="Nama subfolder kelas (urutan id 0..3)",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--yaml-note", type=str, default="", help="Komentar tambahan di data.yaml")
    args = parser.parse_args()

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-5:
        raise SystemExit("train + val + test harus berjumlah 1.0")

    out = _under_repo(args.out)
    clean = _under_repo(args.clean)
    labels = _under_repo(args.labels)

    fb_clean = out / ".build" / "clean"
    fb_labels = out / ".build" / "labels"
    if not clean.is_dir() and fb_clean.is_dir():
        print(f"INFO: --clean tidak ditemukan, memakai {fb_clean}")
        clean = fb_clean
    if not labels.is_dir() and fb_labels.is_dir():
        print(f"INFO: --labels tidak ditemukan, memakai {fb_labels}")
        labels = fb_labels

    if not clean.is_dir():
        raise SystemExit(
            f"Folder clean tidak ada: {clean}\n"
            f"Folder ini dibuat oleh scripts/prepare_archive_dataset.py (tahap clean).\n"
            f"Jalankan preprocess dulu, contoh:\n"
            f'  .\\.venv\\Scripts\\python.exe scripts\\prepare_archive_dataset.py --archive archive --dataset-out "{out.name}" --device 0\n'
            f"Atau set --clean ke path penuh folder yang berisi subfolder mobil/, motor/, … berisi .jpg."
        )
    if not labels.is_dir():
        raise SystemExit(
            f"Folder labels tidak ada: {labels}\n"
            "Isinya harus paralel dengan clean (mis. mobil/nama.txt). "
            "Dibuat setelah tahap pseudo-label pada prepare_archive_dataset."
        )

    mod = _load_prepare_module()
    note = (
        f"Split-only script. Stratified {args.train_ratio:.0%}/{args.val_ratio:.0%}/{args.test_ratio:.0%} per kelas. "
        f"clean={clean}. {args.yaml_note}".strip()
    )
    mod.step_split_and_write_yaml(
        clean,
        labels,
        out,
        list(args.class_order),
        (args.train_ratio, args.val_ratio, args.test_ratio),
        args.seed,
        yaml_resize_note=note,
    )
    print(f"Selesai. Output: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
