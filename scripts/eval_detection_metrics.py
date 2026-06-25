#!/usr/bin/env python3
"""
Evaluasi model deteksi YOLO (Ultralytics): presisi/recall/F1 dari validator,
mAP50 / mAP50-95, dan opsional R² regresi luas bbox (pasangan GT–pred terikat IoU).

Catatan:
  - Pada deteksi objek, "akurasi" sering diwakili mAP50 / mAP50-95 (bukan akurasi klasifikasi 1 gambar = 1 label).
  - R² bukan metrik standar COCO/YOLO; opsi --area-r2 menghitung R² antara luas bbox GT vs pred untuk pasangan yang cocok (IoU ≥ ambang).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.size < 2:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def _xywhn_to_xyxy(box: np.ndarray, w: int, h: int) -> np.ndarray:
    cx, cy, bw, bh = box
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bbox_area_xyxy(box: np.ndarray) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _load_yolo_labels(path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cls (N,), boxes xyxy (N,4)."""
    if not path.is_file():
        return np.zeros((0,), dtype=int), np.zeros((0, 4), dtype=np.float64)
    cls_list: list[int] = []
    box_list: list[np.ndarray] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = line.split()
        if len(p) != 5:
            continue
        c = int(float(p[0]))
        v = np.array([float(x) for x in p[1:5]], dtype=np.float64)
        cls_list.append(c)
        box_list.append(_xywhn_to_xyxy(v, img_w, img_h))
    if not cls_list:
        return np.zeros((0,), dtype=int), np.zeros((0, 4), dtype=np.float64)
    return np.array(cls_list, dtype=int), np.vstack(box_list)


def compute_area_r2(
    model,
    images_dir: Path,
    labels_dir: Path,
    *,
    iou_min: float,
    conf_min: float,
    device: str | None,
) -> tuple[float, int]:
    """Greedy match pred→GT (kelas sama, IoU max); R² luas bbox pred vs GT."""
    areas_gt: list[float] = []
    areas_pr: list[float] = []
    import cv2

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        lab_path = labels_dir / f"{img_path.stem}.txt"
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt_c, gt_b = _load_yolo_labels(lab_path, w, h)
        if len(gt_c) == 0:
            continue
        res = model.predict(source=im, conf=conf_min, verbose=False, device=device)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        order = np.argsort(-confs)
        used_gt = np.zeros(len(gt_c), dtype=bool)
        for i in order:
            pb = xyxy[i]
            pc = int(clss[i])
            best_j = -1
            best_iou = 0.0
            for j in range(len(gt_c)):
                if used_gt[j] or gt_c[j] != pc:
                    continue
                iou = _iou_xyxy(pb, gt_b[j])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0 and best_iou >= iou_min:
                used_gt[best_j] = True
                areas_gt.append(_bbox_area_xyxy(gt_b[best_j]))
                areas_pr.append(_bbox_area_xyxy(pb))
    if len(areas_gt) < 2:
        return float("nan"), len(areas_gt)
    return _r2_score(np.array(areas_gt), np.array(areas_pr)), len(areas_gt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Metrik deteksi YOLO: P, R, F1, mAP, opsional R² luas bbox")
    parser.add_argument("--weights", type=str, required=True, help="Path ke best.pt")
    parser.add_argument("--data", type=str, required=True, help="Path ke data.yaml")
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
        help="Split Ultralytics (train | val | test)",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--json-out", type=Path, default=None, help="Simpan ringkasan JSON")
    parser.add_argument(
        "--area-r2",
        action="store_true",
        help="Hitung R² regresi luas bbox (GT vs pred) pada pasangan cocok IoU≥--area-iou",
    )
    parser.add_argument("--area-iou", type=float, default=0.5)
    parser.add_argument("--area-conf", type=float, default=0.25)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    wpath = Path(args.weights)
    if not wpath.is_file():
        wpath = REPO_ROOT / args.weights
    if not wpath.is_file():
        raise SystemExit(f"Weights tidak ditemukan: {args.weights}")

    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        data_yaml = REPO_ROOT / args.data
    if not data_yaml.is_file():
        raise SystemExit(f"data.yaml tidak ditemukan: {args.data}")

    from ultralytics import YOLO

    model = YOLO(str(wpath))
    metrics = model.val(data=str(data_yaml.resolve()), split=args.split, device=args.device, verbose=False)
    box = metrics.box

    mp = float(box.mp)
    mr = float(box.mr)
    f1_per_class = np.asarray(box.f1, dtype=np.float64)
    f1_macro = float(np.nanmean(f1_per_class)) if f1_per_class.size else float("nan")
    denom = mp + mr
    f1_from_pr = float(2.0 * mp * mr / denom) if denom > 1e-12 else float("nan")
    map50 = float(box.map50)
    map5095 = float(box.map)

    out: dict = {
        "split": args.split,
        "weights": str(wpath.resolve()),
        "data": str(data_yaml.resolve()),
        "precision_mean": mp,
        "recall_mean": mr,
        "f1_macro_mean_of_class_f1": f1_macro,
        "f1_from_mean_precision_recall": f1_from_pr,
        "map50_accuracy_proxy": map50,
        "map50_95": map5095,
        "notes": {
            "map50": "Proxy 'akurasi' deteksi umum = mAP @ IoU 0.5 (COCO-style).",
            "f1_macro": "Rata F1 per kelas dari validator Ultralytics.",
            "f1_from_pr": "F1 dari (mean precision) dan (mean recall) baris 'all'.",
            "r2": "Hanya diisi jika --area-r2: R² luas bbox (eksperimental, bukan standar COCO).",
        },
    }

    logging.info("=== Metrik deteksi (Ultralytics val, split=%s) ===", args.split)
    logging.info("Presisi (mean):     %.6f", mp)
    logging.info("Recall (mean):      %.6f", mr)
    logging.info("F1 (macro kelas):   %.6f", f1_macro)
    logging.info("F1 (dari mean P,R): %.6f", f1_from_pr)
    logging.info("mAP50 (proxy akurasi deteksi): %.6f", map50)
    logging.info("mAP50-95:           %.6f", map5095)

    if args.area_r2:
        root = data_yaml.parent
        split_dir = {"train": "train", "val": "valid", "test": "test"}[args.split]
        img_dir = root / split_dir / "images"
        lab_dir = root / split_dir / "labels"
        r2, n_pairs = compute_area_r2(
            model,
            img_dir,
            lab_dir,
            iou_min=args.area_iou,
            conf_min=args.area_conf,
            device=args.device,
        )
        out["r2_bbox_area_matched"] = r2
        out["r2_bbox_area_pairs"] = n_pairs
        logging.info("R2 luas bbox (matched, n=%s): %s", n_pairs, r2)
    else:
        out["r2_bbox_area_matched"] = None
        logging.info("R2: lewati (tambahkan --area-r2 untuk R2 regresi luas bbox GT vs pred).")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        logging.info("JSON -> %s", args.json_out)


if __name__ == "__main__":
    main()
