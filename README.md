# 🚛 Deteksi Truk Tidak Berwenang (Area PSSI)

> Sistem keamanan otomatis berbasis **Computer Vision** untuk memantau dan memblokir akses truk yang tidak terdaftar di area terbatas — real-time, tanpa operator manual.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![YOLO](https://img.shields.io/badge/Model-YOLOv8%2F11-00FFFF?logo=yolo)](https://github.com/ultralytics/ultralytics)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](#lisensi)

Pernah kebayang CCTV yang bisa "mikir"? Sistem ini menonton stream RTSP 24/7, mendeteksi kendaraan yang melintasi garis virtual, mengenali pelat nomornya lewat OCR, mencocokkan ke daftar putih (whitelist), dan langsung mengirim notifikasi WhatsApp/Telegram begitu ada truk asing yang melintas — semuanya otomatis, dalam hitungan detik.

---

## ✨ Fitur Utama

- 🎥 **Live CCTV ingestion** — tarik stream RTSP langsung dari kamera lapangan
- 🧠 **Deteksi 2 tahap** — YOLO kendaraan → tracking → YOLO pelat nomor
- 🔠 **OCR pelat otomatis** — PaddleOCR (atau mode mock untuk testing tanpa GPU)
- ✅ **Whitelist & rule engine** — hanya kendaraan terdaftar yang lolos, sisanya jadi alert
- 📲 **Notifikasi instan** — WhatsApp (Twilio) & Telegram
- ⚡ **Backend FastAPI** — REST API untuk ingest event, sinkronisasi whitelist, dan manajemen kamera
- 🏋️ **Pipeline training sendiri** — latih ulang model dengan dataset kendaraan Anda sendiri (YOLOv8/YOLO11)

## 🧩 Arsitektur Sistem

```mermaid
flowchart LR
    cctv[📷 CCTV RTSP] --> vehicleDet[🚙 YOLO Kendaraan]
    vehicleDet --> tracker[🎯 IoU Tracker]
    tracker --> plateDet[🔍 YOLO Pelat]
    plateDet --> ocr[🔠 OCR Processor]
    ocr --> rules[⚖️ Rule Engine]
    whitelist[📋 Whitelist API] --> rules
    rules --> eventApi[🗄️ Backend Ingest]
    eventApi --> wa[📲 WhatsApp / Telegram]
```

| Komponen | Peran |
|----------|--------|
| `src/inference/` | Ambil RTSP, inferensi dua tahap, OCR, rule, kirim event ke backend |
| `src/backend/` | FastAPI: ingest event, whitelist sarpras, notifikasi |
| `src/shared/` | Schema Pydantic + normalisasi pelat |
| `src/training/` | Pipeline training model YOLO kendaraan/pelat |
| `config/` | `cameras.yaml`, `model.yaml`, `alert_rules.yaml` |

---

## 🚀 Mulai Cepat

### Prasyarat

- Python **3.10+**
- (Opsional, untuk performa maksimal) GPU + PyTorch CUDA
- Weight YOLO hasil training (letakkan path-nya di `config/model.yaml`)

### Instalasi

```powershell
git clone https://github.com/<username-anda>/deteksi-plat-truk-ilegal.git
cd deteksi-plat-truk-ilegal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Salin `.env.example` → `.env`, lalu isi token Twilio/Telegram sesuai kebutuhan:

```powershell
copy .env.example .env
```

### Menjalankan Backend

```powershell
$env:PYTHONPATH="src"
uvicorn backend.main:app --reload --app-dir src
```

| Endpoint | Fungsi |
|---|---|
| `GET /health` | Cek status server |
| `POST /api/v1/events/ingest` | Terima event deteksi dari pipeline inference |
| `POST /api/v1/whitelist/sync` | Sinkronisasi daftar pelat terdaftar |
| `GET /api/v1/whitelist/lookup?plate=...` | Cek apakah pelat terdaftar |
| `GET /api/v1/cameras` | Daftar kamera (read-only dari YAML) |

### Menjalankan Pipeline Inference

> Pastikan backend sudah berjalan jika menggunakan whitelist via HTTP.

```powershell
$env:PYTHONPATH="src"
python -m inference --backend http://127.0.0.1:8000 --stride 2
```

💡 Tanpa weight YOLO yang valid, deteksi akan kosong (aman, tidak error). Dengan `ocr.engine: mock` di `config/model.yaml`, OCR mengembalikan nilai uji untuk keperluan testing end-to-end.

---

## 🏋️ Melatih Model Sendiri

Modul training ada di `src/training/`. Pastikan `PYTHONPATH` mengarah ke `src` di setiap sesi terminal baru, atau Python akan memunculkan error `No module named training`.

### 1. Siapkan dataset

Letakkan dataset mentah di `archive/`, lalu proses jadi dataset YOLO terstruktur:

```powershell
python scripts/prepare_archive_dataset.py
```

> Jangan gunakan flag `--max-per-class` kecuali untuk uji cepat — tanpa flag itu, seluruh gambar akan ikut diproses. Split default: **80% train / 10% val / 10% test** (ubah dengan `--train-ratio`, `--val-ratio`, `--test-ratio`). Detail lengkap di [`archive/README.txt`](archive/README.txt).

Hanya ingin melakukan split ulang dari data yang sudah bersih?

```powershell
.\.venv\Scripts\python.exe scripts\split_dataset_yolo.py --clean dataset_archive/.build/clean --labels dataset_archive/.build/labels --out dataset_archive
```

### 2. Jalankan training

```powershell
$env:PYTHONPATH="src"
python -m training --model yolov8n.pt --epochs 100 --batch 8
```

**Contoh dengan GPU + augmentasi khusus CCTV:**

```powershell
$env:PYTHONPATH="src"
python -m training --data dataset_archive/data.yaml --device 0 --cctv-aug --seed 42 --epochs 100 --batch 8 --imgsz 960
```

**Contoh dengan YOLO11m** (checkpoint diunduh otomatis oleh Ultralytics):

```powershell
$env:PYTHONPATH="src"
python -m training --model yolo11m.pt --data dataset_archive/data.yaml --device 0 --cctv-aug --seed 42 --epochs 100 --batch 4 --imgsz 960
```

| Parameter | Keterangan |
|---|---|
| `--model` | Checkpoint awal Ultralytics, mis. `yolov8n.pt`, `yolo11m.pt`, `yolov8s.pt` |
| `--imgsz` | Default `960`, sesuai rekomendasi proyek |
| `--device` | `0` untuk GPU pertama, `cpu` jika tanpa GPU |
| `--project` / `--name` | Lokasi output run training |

### 3. Evaluasi hasil

```powershell
.\.venv\Scripts\python.exe scripts\eval_detection_metrics.py --weights runs\vehicle\<nama_run>\weights\best.pt --data dataset_archive\data.yaml --split val --device 0 --area-r2 --json-out runs\vehicle\<nama_run>\metrics_summary.json
```

Setelah training selesai, salin weight terbaik (biasanya di `runs/vehicle/<nama_run>/weights/best.pt`) ke `models/vehicle/best.pt` agar otomatis dipakai pipeline inferensi.

---

## ⚙️ Konfigurasi

| File | Fungsi |
|---|---|
| [`config/cameras.yaml`](config/cameras.yaml) | Daftar kamera & garis crossing |
| [`config/model.yaml`](config/model.yaml) | Path model & engine OCR |
| [`config/alert_rules.yaml`](config/alert_rules.yaml) | Threshold OCR, dedupe, aturan notifikasi |

## 📚 Dokumentasi Tambahan

- 📦 Dataset & training detail: [`docs/DATASET.md`](docs/DATASET.md)
- 🧪 Uji lapangan, logging, alerting: [`docs/FIELD_TESTING.md`](docs/FIELD_TESTING.md)

## 📝 Catatan Produksi

- **Bukti gambar ke WhatsApp**: Twilio memerlukan **URL publik** untuk `media_url` — simpan snapshot ke object storage (S3/GCS) lalu lampirkan URL-nya.
- **Latency < 2 detik** bergantung pada resolusi stream, frame stride, GPU, dan ukuran model — sesuaikan `frame_stride` dan `imgsz` sesuai kebutuhan lapangan.

---

## 🤝 Kontribusi

Pull request dan issue sangat terbuka! Jika menemukan bug atau punya ide peningkatan akurasi deteksi, silakan buka issue baru.

## 📄 Lisensi

Proyek ini dirilis untuk keperluan internal/edukasi. Sesuaikan lisensi sesuai kebutuhan organisasi Anda.
