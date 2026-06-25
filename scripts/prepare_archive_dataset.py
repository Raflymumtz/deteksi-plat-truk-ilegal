#!/usr/bin/env python3
"""
Pipeline: archive/ (4 subfolder kelas, gambar saja) -> inventaris -> pembersihan ->
resize seragam (opsional, default letterbox 960x960) -> pseudo-label YOLO (COCO) ->
split train/valid/test -> data.yaml.

Jalankan dari root repo:
  python scripts/prepare_archive_dataset.py --archive archive --dataset-out dataset_archive
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# COCO 80-class ids (Ultralytics) -> indeks kelas proyek [mobil, motor, truk, bis]
COCO_TO_PROJECT = {
    2: 0,  # car -> mobil
    3: 1,  # motorcycle -> motor
    7: 2,  # truck -> truk
    5: 3,  # bus -> bis
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _iter_images_in_class(
    class_dir: Path,
    *,
    recursive: bool,
    max_per_class: int | None = None,
) -> Iterator[Path]:
    """Gambar langsung di folder kelas; gunakan recursive=True untuk menyertakan subfolder."""
    if not class_dir.is_dir():
        return
    n = 0
    if recursive:
        gen = sorted(class_dir.rglob("*"))
    else:
        gen = sorted(class_dir.iterdir())
    for p in gen:
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        yield p
        n += 1
        if max_per_class is not None and n >= max_per_class:
            break


def _safe_stem(rel: Path) -> str:
    s = str(rel).replace("\\", "_").replace("/", "_")
    for c in ' <>:\"|?*':
        s = s.replace(c, "_")
    return s


@dataclass
class Inventory:
    archive_root: str
    class_dirs: dict[str, int]  # folder name -> class id 0..3
    counts: dict[str, int] = field(default_factory=dict)
    total_images: int = 0


def step_inventory(
    archive: Path,
    class_order: list[str],
    *,
    recursive: bool,
    max_per_class: int | None,
) -> Inventory:
    if not archive.is_dir():
        raise FileNotFoundError(f"Folder archive tidak ada: {archive}")

    found: dict[str, Path] = {}
    for name in class_order:
        p = archive / name
        if not p.is_dir():
            alt = archive / name.capitalize()
            if alt.is_dir():
                p = alt
        if not p.is_dir():
            raise FileNotFoundError(
                f"Subfolder kelas '{name}' tidak ditemukan di {archive}. "
                f"Gunakan --class-order untuk nama folder yang ada."
            )
        found[name] = p

    counts: dict[str, int] = {}
    total = 0
    for name, p in found.items():
        n_all = sum(1 for _ in _iter_images_in_class(p, recursive=recursive, max_per_class=None))
        n = min(n_all, max_per_class) if max_per_class is not None else n_all
        counts[name] = n
        total += n

    class_dirs = {name: i for i, name in enumerate(class_order)}
    inv = Inventory(
        archive_root=str(archive.resolve()),
        class_dirs=class_dirs,
        counts=counts,
        total_images=total,
    )
    return inv


def step_inventory_from_clean(clean_root: Path, class_order: list[str]) -> Inventory:
    """Hitung gambar per kelas di pohon clean (mobil/*.jpg, ...) tanpa membaca archive."""
    if not clean_root.is_dir():
        raise FileNotFoundError(f"Folder clean tidak ada: {clean_root}")
    counts: dict[str, int] = {}
    total = 0
    for name in class_order:
        p = clean_root / name
        if not p.is_dir():
            raise FileNotFoundError(
                f"Subfolder '{name}' tidak ada di {clean_root}. "
                "Struktur harus: <clean>/mobil/*.jpg, ... sesuai --class-order."
            )
        n = sum(1 for _ in _iter_images_in_class(p, recursive=False, max_per_class=None))
        counts[name] = n
        total += n
    class_dirs = {name: i for i, name in enumerate(class_order)}
    return Inventory(
        archive_root=str(clean_root.resolve()),
        class_dirs=class_dirs,
        counts=counts,
        total_images=total,
    )


def step_labels_from_clean_only(
    clean_root: Path,
    class_order: list[str],
    build_dir: Path,
) -> Path:
    """
    Tanpa model COCO: satu bbox hampir penuh per gambar, kelas = folder asal.
    Cocok untuk latihan cepat dari gambar yang sudah seragam; kualitas bbox lemah.
    """
    labels_root = build_dir / "labels"
    if labels_root.exists():
        shutil.rmtree(labels_root)
    labels_root.mkdir(parents=True)
    class_to_id = {name: i for i, name in enumerate(class_order)}
    n = 0
    for cls_name in class_order:
        hint_id = class_to_id[cls_name]
        img_dir = clean_root / cls_name
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            rel = Path(cls_name) / img_path.name
            lab_path = labels_root / rel.with_suffix(".txt")
            lab_path.parent.mkdir(parents=True, exist_ok=True)
            lab_path.write_text(f"{hint_id} 0.5 0.5 0.98 0.98\n", encoding="utf-8")
            n += 1
    logging.info("Label dari clean saja (tanpa pseudo-label): %s file .txt", n)
    return labels_root


def _load_image_bgr(path: Path):
    import numpy as np

    try:
        from PIL import Image, ImageOps

        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        rgb = np.array(im)
        bgr = rgb[:, :, ::-1].copy()
        return bgr
    except Exception:
        import cv2

        return cv2.imread(str(path), cv2.IMREAD_COLOR)


def _resize_uniform(
    bgr: Any,
    out_w: int,
    out_h: int,
    mode: str,
) -> Any:
    """Samakan ukuran canvas ke (out_w, out_h). mode: letterbox | stretch."""
    import cv2

    if out_w <= 0 or out_h <= 0:
        raise ValueError("resize width/height harus positif")
    ih, iw = bgr.shape[:2]
    if mode == "stretch":
        return cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA if iw > out_w else cv2.INTER_LINEAR)
    if mode != "letterbox":
        raise ValueError("resize-mode harus letterbox atau stretch")
    # Letterbox: pertahankan aspek, pad (warna abu YOLO)
    color = (114, 114, 114)
    r = min(out_w / iw, out_h / ih)
    nw, nh = int(round(iw * r)), int(round(ih * r))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR)
    pad_w, pad_h = out_w - nw, out_h - nh
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def step_clean(
    archive: Path,
    class_order: list[str],
    build_dir: Path,
    dedupe: bool,
    *,
    recursive: bool,
    max_per_class: int | None,
    resize_wh: tuple[int, int] | None,
    resize_mode: str,
) -> Path:
    """Salin gambar ke build_dir/clean: EXIF transpose, resize seragam (opsional), dedup konten."""
    import cv2

    clean_root = build_dir / "clean"
    if clean_root.exists():
        shutil.rmtree(clean_root)
    clean_root.mkdir(parents=True)

    seen_hashes: dict[str, Path] = {}
    skipped_dup = 0
    failed = 0

    for cls_name in class_order:
        src_dir = archive / cls_name
        if not src_dir.is_dir():
            src_dir = archive / cls_name.capitalize()
        out_cls = clean_root / cls_name
        out_cls.mkdir(parents=True, exist_ok=True)

        for img_path in _iter_images_in_class(src_dir, recursive=recursive, max_per_class=max_per_class):
            bgr = _load_image_bgr(img_path)
            if bgr is None or bgr.size == 0:
                logging.warning("Gagal baca (dilewati): %s", img_path)
                failed += 1
                continue
            if resize_wh is not None:
                rw, rh = resize_wh
                bgr = _resize_uniform(bgr, rw, rh, resize_mode)
            data = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
            h = hashlib.md5(data).hexdigest()
            if dedupe and h in seen_hashes:
                skipped_dup += 1
                logging.debug("Duplikat konten (dilewati): %s (sama dengan %s)", img_path, seen_hashes[h])
                continue
            if dedupe:
                seen_hashes[h] = img_path

            out_name = _safe_stem(Path(cls_name) / img_path.name)
            if not out_name.lower().endswith(".jpg"):
                out_name += ".jpg"
            dst = out_cls / out_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)

    extra = ""
    if resize_wh is not None:
        extra = f", resize={resize_wh[0]}x{resize_wh[1]} ({resize_mode})"
    logging.info(
        "Clean selesai -> %s (duplikat dilewati: %s, gagal baca: %s%s)",
        clean_root,
        skipped_dup,
        failed,
        extra,
    )
    return clean_root


def _yolo_lines_from_result(r0) -> list[str]:
    """Satu hasil predict -> baris label YOLO (kelas proyek) dari deteksi COCO yang dipetakan."""
    lines: list[str] = []
    if r0 is None or r0.boxes is None or len(r0.boxes) == 0:
        return lines
    boxes = r0.boxes
    xyxyn = boxes.xyxyn.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    for i in range(len(clss)):
        coco_id = int(clss[i])
        if coco_id not in COCO_TO_PROJECT:
            continue
        pid = COCO_TO_PROJECT[coco_id]
        x1, y1, x2, y2 = map(float, xyxyn[i])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = max(x2 - x1, 1e-6)
        bh = max(y2 - y1, 1e-6)
        lines.append(f"{pid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def step_pseudolabel(
    clean_root: Path,
    class_order: list[str],
    build_dir: Path,
    weights: str,
    conf: float,
    device: str | None,
    full_image_fallback: bool,
    *,
    predict_batch: int,
    pseudolabel_imgsz: int,
) -> tuple[Path, Path]:
    """Prediksi YOLO COCO; tulis label YOLO di build_dir/labels (struktur paralel clean)."""
    from ultralytics import YOLO

    labels_root = build_dir / "labels"
    if labels_root.exists():
        shutil.rmtree(labels_root)
    labels_root.mkdir(parents=True)

    model = YOLO(weights)
    class_to_id = {name: i for i, name in enumerate(class_order)}

    n_labeled = 0
    n_fallback = 0
    n_empty_skip = 0
    bs = max(1, int(predict_batch))

    for cls_name in class_order:
        hint_id = class_to_id[cls_name]
        img_dir = clean_root / cls_name
        if not img_dir.is_dir():
            continue
        paths = sorted(img_dir.glob("*.jpg"))
        for i in range(0, len(paths), bs):
            chunk = paths[i : i + bs]
            batch_imgs: list = []
            valid_paths: list[Path] = []
            for img_path in chunk:
                bgr = _load_image_bgr(img_path)
                if bgr is None:
                    continue
                batch_imgs.append(bgr)
                valid_paths.append(img_path)
            if not batch_imgs:
                continue
            results = model.predict(
                source=batch_imgs,
                conf=conf,
                verbose=False,
                device=device,
                imgsz=pseudolabel_imgsz,
            )
            for img_path, r0 in zip(valid_paths, results):
                lines = _yolo_lines_from_result(r0)
                if not lines and full_image_fallback:
                    lines.append(f"{hint_id} 0.5 0.5 0.98 0.98")
                    n_fallback += 1
                elif not lines:
                    n_empty_skip += 1
                    logging.warning("Tanpa deteksi COCO dan tanpa fallback: %s", img_path)
                    continue

                rel = Path(cls_name) / img_path.name
                lab_path = labels_root / rel.with_suffix(".txt")
                lab_path.parent.mkdir(parents=True, exist_ok=True)
                lab_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                n_labeled += 1

    logging.info(
        "Pseudo-label: %s gambar berlabel, fallback full-frame: %s, dilewati kosong: %s",
        n_labeled,
        n_fallback,
        n_empty_skip,
    )
    return clean_root, labels_root


def step_split_and_write_yaml(
    clean_root: Path,
    labels_root: Path,
    dataset_out: Path,
    class_order: list[str],
    ratios: tuple[float, float, float],
    seed: int,
    *,
    yaml_resize_note: str | None = None,
) -> None:
    """
    Split 80/10/10 (atau rasio lain) **per kelas** lalu digabung:
    setiap gambar masuk tepat satu split; tidak ada yang terbuang.
    """
    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError("ratio train+val+test harus 1.0")

    rng = random.Random(seed)
    train_pairs: list[tuple[Path, Path]] = []
    val_pairs: list[tuple[Path, Path]] = []
    test_pairs: list[tuple[Path, Path]] = []
    total = 0

    for cls_name in class_order:
        cdir = clean_root / cls_name
        if not cdir.is_dir():
            continue
        pairs_c: list[tuple[Path, Path]] = []
        for img_path in sorted(cdir.glob("*.jpg")):
            rel = Path(cls_name) / img_path.name
            lab = labels_root / rel.with_suffix(".txt")
            if not lab.is_file():
                continue
            pairs_c.append((img_path, lab))
        if not pairs_c:
            continue
        rng.shuffle(pairs_c)
        n = len(pairs_c)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        n_test = n - n_train - n_val
        train_pairs.extend(pairs_c[:n_train])
        val_pairs.extend(pairs_c[n_train : n_train + n_val])
        test_pairs.extend(pairs_c[n_train + n_val :])
        total += n

    if total == 0:
        raise RuntimeError("Tidak ada pasangan gambar-label untuk di-split.")

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)
    rng.shuffle(test_pairs)

    splits = {
        "train": train_pairs,
        "valid": val_pairs,
        "test": test_pairs,
    }

    for split_name, items in splits.items():
        split_root = dataset_out / split_name
        if split_root.exists():
            shutil.rmtree(split_root)
        img_out = split_root / "images"
        lab_out = split_root / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lab_out.mkdir(parents=True, exist_ok=True)
        for ip, lp in items:
            stem = ip.stem
            dst_i = img_out / f"{stem}.jpg"
            dst_l = lab_out / f"{stem}.txt"
            shutil.copy2(ip, dst_i)
            shutil.copy2(lp, dst_l)

    logging.info(
        "Split stratified per kelas -> train=%s valid=%s test=%s (total=%s, semua masuk)",
        len(splits["train"]),
        len(splits["valid"]),
        len(splits["test"]),
        total,
    )

    yaml_path = dataset_out / "data.yaml"
    names_yaml = ", ".join(f"'{x}'" for x in class_order)
    resize_line = f"\n# {yaml_resize_note}\n" if yaml_resize_note else "\n"
    content = f"""# Dataset 4 kelas (mobil, motor, truk, bis) — dihasilkan scripts/prepare_archive_dataset.py{resize_line}train: train/images
val: valid/images
test: test/images

nc: {len(class_order)}
names: [{names_yaml}]

path: {dataset_out.resolve().as_posix()}
"""
    yaml_path.write_text(content, encoding="utf-8")
    logging.info("Menulis %s", yaml_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocessing archive -> YOLO dataset_archive")
    parser.add_argument("--archive", type=Path, default=REPO_ROOT / "archive", help="Folder berisi 4 subfolder kelas")
    parser.add_argument(
        "--dataset-out",
        type=Path,
        default=REPO_ROOT / "dataset_archive",
        help="Output dataset YOLO (train/valid/test + data.yaml)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Folder kerja sementara (default: <dataset-out>/.build)",
    )
    parser.add_argument(
        "--class-order",
        nargs=4,
        default=["mobil", "motor", "truk", "bis"],
        metavar=("C0", "C1", "C2", "C3"),
        help="Nama subfolder = urutan id kelas 0..3",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Proporsi train (default 0.8)")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Proporsi validasi (default 0.1)")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Proporsi test (default 0.1)")
    parser.add_argument("--no-dedupe", action="store_true", help="Matikan deduplikasi hash konten")
    parser.add_argument("--pseudolabel-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--pseudolabel-conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default=None, help='Mis. "0" atau "cpu"')
    parser.add_argument(
        "--no-full-image-fallback",
        action="store_true",
        help="Jangan buat bbox penuh jika COCO tidak mendeteksi apa pun",
    )
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Hanya inventaris + tulis inventory.json lalu keluar",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Sertakan gambar di subfolder dalam setiap folder kelas (default: hanya file langsung di folder kelas)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        metavar="N",
        help="Opsional: batasi gambar per kelas (uji cepat). Untuk SEMUA gambar dari archive, jangan set argumen ini.",
    )
    parser.add_argument(
        "--predict-batch",
        type=int,
        default=16,
        metavar="N",
        help="Jumlah gambar per batch saat pseudo-label (GPU lebih cepat dengan nilai lebih besar jika VRAM cukup)",
    )
    parser.add_argument(
        "--pseudolabel-imgsz",
        type=int,
        default=640,
        help="Ukuran inferensi pseudo-label (lebih kecil = lebih cepat; tidak mengubah ukuran file clean)",
    )
    parser.add_argument(
        "--no-resize",
        action="store_true",
        help="Jangan ubah ukuran; pertahankan resolusi asli setelah EXIF (default: resize aktif)",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=960,
        help="Lebar target (pixel) setelah resize — semua gambar di clean/train/val/test ukuran ini",
    )
    parser.add_argument(
        "--resize-height",
        type=int,
        default=960,
        help="Tinggi target (pixel) setelah resize",
    )
    parser.add_argument(
        "--resize-mode",
        choices=("letterbox", "stretch"),
        default="letterbox",
        help="letterbox = jaga aspek + pad; stretch = isi penuh (bisa menciutkan/melebar)",
    )
    parser.add_argument(
        "--skip-pseudolabel",
        action="store_true",
        help="Lewati inferensi COCO; buat label bbox penuh per gambar dari kelas folder (latihan dari clean saja, kualitas bbox lemah)",
    )
    parser.add_argument(
        "--reuse-clean-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="Lewati baca archive & tahap clean; pakai folder ini (struktur mobil/*.jpg, ...) lalu label+split",
    )
    args = parser.parse_args()
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-5:
        raise SystemExit("train-ratio + val-ratio + test-ratio harus berjumlah 1.0")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    archive = args.archive.resolve() if args.archive.is_absolute() else (REPO_ROOT / args.archive).resolve()
    dataset_out = (
        args.dataset_out.resolve() if args.dataset_out.is_absolute() else (REPO_ROOT / args.dataset_out).resolve()
    )
    if args.build_dir is None:
        build_dir = dataset_out / ".build"
    else:
        build_dir = Path(args.build_dir).resolve() if Path(args.build_dir).is_absolute() else (REPO_ROOT / args.build_dir).resolve()

    class_order = list(args.class_order)
    reuse_clean = args.reuse_clean_dir
    if reuse_clean is not None:
        clean_in = reuse_clean.resolve() if reuse_clean.is_absolute() else (REPO_ROOT / reuse_clean).resolve()
        inv = step_inventory_from_clean(clean_in, class_order)
    else:
        inv = step_inventory(archive, class_order, recursive=args.recursive, max_per_class=args.max_per_class)
    dataset_out.mkdir(parents=True, exist_ok=True)
    inv_path = dataset_out / "inventory.json"
    inv_payload: dict = {
        "archive_root": inv.archive_root,
        "class_dirs": inv.class_dirs,
        "counts": inv.counts,
        "total_images": inv.total_images,
        "recursive_image_scan": args.recursive,
        "train_val_test_ratio": [args.train_ratio, args.val_ratio, args.test_ratio],
    }
    if reuse_clean is not None:
        inv_payload["reuse_clean_dir"] = str(clean_in)
    if args.max_per_class is not None:
        inv_payload["max_per_class"] = args.max_per_class
        inv_payload["subset_note"] = (
            "Jumlah di atas dibatasi per kelas. Untuk memasukkan SEMUA gambar, jalankan ulang "
            "tanpa --max-per-class."
        )
    if args.no_resize:
        inv_payload["resize"] = None
    else:
        inv_payload["resize"] = {
            "width": args.resize_width,
            "height": args.resize_height,
            "mode": args.resize_mode,
        }
    if args.skip_pseudolabel:
        inv_payload["skip_pseudolabel"] = True
    inv_path.write_text(json.dumps(inv_payload, indent=2), encoding="utf-8")
    logging.info("Inventaris: %s gambar -> %s", inv.total_images, inv_path)
    if args.max_per_class is not None:
        logging.warning(
            "Mode subset: --max-per-class=%s (hapus flag ini agar seluruh isi folder archive diproses).",
            args.max_per_class,
        )
    elif reuse_clean is None:
        logging.info("Mode penuh: semua gambar yang terdeteksi di folder kelas akan diproses (bukan subset).")
    else:
        logging.info("Sumber gambar: folder reuse-clean (bukan archive).")

    resize_wh: tuple[int, int] | None = None
    if not args.no_resize:
        resize_wh = (args.resize_width, args.resize_height)
        if reuse_clean is None:
            logging.info(
                "Resize seragam: %sx%s (%s) pada tahap clean",
                resize_wh[0],
                resize_wh[1],
                args.resize_mode,
            )
        else:
            logging.info(
                "Reuse clean: opsi --resize-* tidak diterapkan ulang; gambar di folder reuse dipakai apa adanya."
            )
    else:
        logging.info("Resize dinonaktifkan (--no-resize); ukuran gambar mengikuti sumber.")

    if args.inventory_only:
        return

    if inv.total_images == 0:
        logging.error("Tidak ada gambar — henti.")
        raise SystemExit(1)

    build_dir.mkdir(parents=True, exist_ok=True)
    if reuse_clean is not None:
        clean_root = clean_in
        logging.info("Menggunakan clean yang sudah ada (tanpa ulang dari archive): %s", clean_root)
    else:
        clean_root = step_clean(
            archive,
            class_order,
            build_dir,
            dedupe=not args.no_dedupe,
            recursive=args.recursive,
            max_per_class=args.max_per_class,
            resize_wh=resize_wh,
            resize_mode=args.resize_mode,
        )
    if args.skip_pseudolabel:
        logging.warning(
            "--skip-pseudolabel: label hanya bbox penuh per kelas folder (buruk untuk deteksi presisi); "
            "disarankan pseudo-label COCO kecuali Anda hanya bereksperimen."
        )
        labels_root = step_labels_from_clean_only(clean_root, class_order, build_dir)
    else:
        step_pseudolabel(
            clean_root,
            class_order,
            build_dir,
            weights=args.pseudolabel_weights,
            conf=args.pseudolabel_conf,
            device=args.device,
            full_image_fallback=not args.no_full_image_fallback,
            predict_batch=args.predict_batch,
            pseudolabel_imgsz=args.pseudolabel_imgsz,
        )
        labels_root = build_dir / "labels"
    yaml_parts: list[str] = []
    if reuse_clean is not None:
        yaml_parts.append(f"Sumber clean reuse: {clean_root}.")
    elif resize_wh is not None:
        yaml_parts.append(
            f"Ukuran gambar seragam {resize_wh[0]}x{resize_wh[1]} px, mode={args.resize_mode} (preprocessing archive)."
        )
    yaml_parts.append(
        f"Split train/val/test {args.train_ratio:.0%}/{args.val_ratio:.0%}/{args.test_ratio:.0%}."
    )
    if args.skip_pseudolabel:
        yaml_parts.append("Label: skip-pseudolabel (bbox penuh per kelas folder).")
    yaml_resize_note = " ".join(yaml_parts)
    step_split_and_write_yaml(
        clean_root,
        labels_root,
        dataset_out,
        class_order,
        (args.train_ratio, args.val_ratio, args.test_ratio),
        args.seed,
        yaml_resize_note=yaml_resize_note,
    )


if __name__ == "__main__":
    main()
