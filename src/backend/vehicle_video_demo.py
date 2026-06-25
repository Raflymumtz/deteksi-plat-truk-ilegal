"""Demo web lokal: unggah video MP4, deteksi kendaraan, unduh hasil anotasi."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import cv2
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from inference.config_loader import REPO_ROOT, load_yaml
from inference.yolo_predict import YoloRunner

logger = logging.getLogger(__name__)

router = APIRouter(tags=["demo"])

_TMP_ROOT = REPO_ROOT / "data" / "tmp" / "vehicle_demo"


def _candidate_pt_files_in_dir(d: Path) -> list[Path]:
    if not d.exists() or not d.is_dir():
        return []
    pts = [p for p in d.rglob("*.pt") if p.is_file()]
    preferred = [p for p in pts if p.name == "best.pt"]
    if preferred:
        return sorted(preferred, key=lambda p: p.stat().st_mtime, reverse=True)
    return sorted(pts, key=lambda p: p.stat().st_mtime, reverse=True)


def _newest_run_best() -> Path | None:
    runs_dir = REPO_ROOT / "runs"
    if not runs_dir.exists():
        return None
    candidates = [p for p in runs_dir.rglob("weights/best.pt") if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _resolve_vehicle_weights_path(cfg_weights: str | None) -> Path:
    rel = cfg_weights or "models/vehicle/best.pt"
    p = Path(rel)
    if not p.is_absolute():
        p = REPO_ROOT / p

    if p.is_file():
        return p
    if p.is_dir():
        found = _candidate_pt_files_in_dir(p)
        if found:
            return found[0]

    alt = _newest_run_best()
    if alt is not None:
        logger.warning("Vehicle weight not found at %s — using newest run weight: %s", p, alt)
        return alt

    raise FileNotFoundError(str(p))


def _load_vehicle_runner(device: str | None = None) -> tuple[YoloRunner, list[str]]:
    cfg = load_yaml("model.yaml")
    v = cfg.get("vehicle_model", {}) or {}
    weights_path = _resolve_vehicle_weights_path(v.get("weights"))
    weights = str(weights_path)
    runner = YoloRunner(
        weights=weights,
        imgsz=int(v.get("imgsz", 960)),
        conf=float(v.get("conf_threshold", 0.35)),
        iou=float(v.get("iou_threshold", 0.45)),
        device=device,
    )
    targets = [str(x).lower() for x in v.get("target_classes", [])]
    return runner, targets


def _cleanup_dir(path: Path) -> None:
    try:
        shutil.rmtree(path, ignore_errors=True)
    except Exception as ex:
        logger.warning("Cleanup failed for %s: %s", path, ex)


@router.get("/demo/vehicle", response_class=HTMLResponse)
def vehicle_demo_page():
    return """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Demo deteksi kendaraan (video)</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
    h1 { font-size: 1.25rem; }
    .box { border: 1px solid #ccc; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
    label { display: block; margin: 0.5rem 0 0.25rem; font-weight: 600; }
    input[type="number"] { width: 6rem; }
    button { margin-top: 1rem; padding: 0.5rem 1rem; cursor: pointer; }
    #status { margin-top: 1rem; color: #333; }
    a { word-break: break-all; }
    code { background: #f4f4f4; padding: 0.1rem 0.3rem; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>Demo deteksi kendaraan dari video (MP4)</h1>
  <p>Unggah potongan video MP4. Server akan menjalankan model kendaraan sesuai <code>config/model.yaml</code> lalu mengembalikan video hasil anotasi.</p>
  <div class="box">
    <form id="f">
      <label for="file">File video (.mp4)</label>
      <input id="file" name="file" type="file" accept="video/mp4,.mp4" required />

      <label for="stride">Deteksi tiap N frame (hemat GPU)</label>
      <input id="stride" name="stride" type="number" min="1" value="1" />

      <label for="device">Device (opsional)</label>
      <input id="device" name="device" type="text" placeholder="mis. 0 atau cpu — kosong = auto" />

      <div><button type="submit" id="go">Proses</button></div>
    </form>
    <div id="status"></div>
  </div>
  <p><a href="/">Kembali ke ringkasan API</a> · <a href="/docs">Swagger</a></p>
  <script>
    const statusEl = document.getElementById("status");
    document.getElementById("f").addEventListener("submit", async (e) => {
      e.preventDefault();
      const file = document.getElementById("file").files[0];
      if (!file) return;
      const stride = document.getElementById("stride").value || "1";
      const device = document.getElementById("device").value.trim();
      const go = document.getElementById("go");
      go.disabled = true;
      statusEl.textContent = "Memproses… mohon tunggu.";
      try {
        const fd = new FormData();
        fd.append("file", file);
        const q = new URLSearchParams({ frame_stride: stride });
        if (device) q.append("device", device);
        const res = await fetch("/demo/vehicle/process?" + q.toString(), { method: "POST", body: fd });
        if (!res.ok) {
          const t = await res.text();
          throw new Error(t || res.statusText);
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "vehicle_annotated.mp4";
        a.textContent = "Unduh video hasil";
        statusEl.innerHTML = "";
        statusEl.appendChild(a);
      } catch (err) {
        statusEl.textContent = "Gagal: " + err.message;
      } finally {
        go.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@router.post("/demo/vehicle/process")
def process_vehicle_video(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    frame_stride: int = 1,
    device: str | None = None,
):
    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Hanya file .mp4 yang didukung.")
    if frame_stride < 1:
        raise HTTPException(status_code=400, detail="frame_stride harus >= 1.")

    job_dir = _TMP_ROOT / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=True)
    in_path = job_dir / "input.mp4"
    out_path = job_dir / "output.mp4"

    try:
        with in_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    finally:
        file.file.close()

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        background.add_task(_cleanup_dir, job_dir)
        raise HTTPException(status_code=400, detail="Video tidak bisa dibaca (bukan MP4 valid?).")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if width <= 0 or height <= 0:
        cap.release()
        background.add_task(_cleanup_dir, job_dir)
        raise HTTPException(status_code=400, detail="Resolusi video tidak valid.")
    if fps <= 1e-3:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        background.add_task(_cleanup_dir, job_dir)
        raise HTTPException(status_code=500, detail="Gagal membuka VideoWriter (codec mp4v).")

    try:
        runner, target_classes = _load_vehicle_runner(device=device or None)
    except FileNotFoundError as ex:
        cap.release()
        writer.release()
        background.add_task(_cleanup_dir, job_dir)
        missing = str(ex)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Weight kendaraan tidak ditemukan: {missing}. "
                "Salin file hasil training (file .pt, bukan folder) ke models/vehicle/best.pt "
                "atau sesuaikan vehicle_model.weights di config/model.yaml."
            ),
        ) from ex

    wpath = Path(runner.weights)
    if not wpath.is_file():
        cap.release()
        writer.release()
        background.add_task(_cleanup_dir, job_dir)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Path weight kendaraan bukan file .pt: {runner.weights}. "
                "Pastikan itu file checkpoint Ultralytics, bukan folder."
            ),
        )

    last_dets: list = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_stride <= 1 or frame_idx % frame_stride == 0:
                last_dets = runner.predict_vehicle(frame, target_classes)
            for det in last_dets:
                b = det.bbox
                x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{det.class_name} {det.confidence:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 6, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        background.add_task(_cleanup_dir, job_dir)
        raise HTTPException(status_code=500, detail="Output video kosong.")

    background.add_task(_cleanup_dir, job_dir)
    return FileResponse(
        path=str(out_path),
        media_type="video/mp4",
        filename="vehicle_annotated.mp4",
    )
