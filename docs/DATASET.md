# Dataset & Pelatihan (YOLO kendaraan + YOLO pelat + OCR)

## Tujuan

Model harus **robust** terhadap debu, malam hari, sudut kamera, dan variasi jenis kendaraan berat di lokasi nyata (area PSSI).

## Skala data (target)

| Modul | Target jumlah | Catatan |
|--------|-----------------|---------|
| Kendaraan (full frame / scene) | 8.000 – 15.000 gambar | Termasuk hard negative (mobil penumpang, motor, bus) |
| Pelat (crop / plate-focused) | 10.000 – 20.000 | Variasi blur, kotor, refleksi lampu |

## Kelas kendaraan (contoh)

`truck`, `pickup`, `dump_truck`, dan kelas relevan lain sesuai kebijakan operasional. Hindari terlalu banyak kelas yang tidak dipakai rule engine.

## Standar anotasi

- Format bounding box: **xyxy** pixel, koordinat relatif frame asli.
- **Kualitas**: minimal bbox rapat pada objek; untuk pelat, bbox mencakup seluruh plat termasuk border.
- **Occlusion**: anotasi partial dengan flag opsional (metadata) jika tool mendukung.
- **Night / dust**: pastikan proporsi subset cukup di **val** dan **test** (bukan hanya train).

## Split dataset (disarankan)

- **Train / Val / Test** — misalnya **70 / 15 / 15** berdasarkan **sumber kamera + tanggal** (bukan random penuh), agar generalisasi antar lokasi/waktu terukur.
- **Val lapangan**: hold-out penuh untuk 1–2 posisi kamera atau 1–2 minggu rekaman yang tidak pernah masuk train.

## Hyperparameter awal (sesuai brief)

| Model | imgsz | batch | epoch | augmentasi |
|--------|-------|-------|-------|------------|
| Kendaraan | 960 | 8–16 | 100–120 | Moderat (mosaic, hsv, scale) — hindari over-augment yang merusak objek kecil jauh |
| Pelat | 1280 | 8–16 | 100–120 | Fokus small object + motion blur ringan + noise |

Fine-tune `conf` / `iou` pada **video validasi lapangan**, bukan hanya mAP statik.

## Metrik acceptance (awal)

- **Vehicle**: recall tinggi pada kelas target di malam + debu (prioritas operasional).
- **Plate detector**: recall stabil pada sudut kamera nyata; pantau false positive pada refleksi/aspal.
- **OCR**: exact-match / edit-distance terhadap ground truth pelat setelah normalisasi; korelasi dengan **confidence OCR** untuk men-set threshold `0.85`.

## Artefak yang wajib disimpan

- `best.pt` per model + log training (Ultralytics).
- Kurva PR / confusion untuk analisis false alert.
- Katalog **false positive / false negative** dengan cuplikan frame untuk iterasi dataset.

## OCR (PaddleOCR)

- Latih/validasi dengan **crop pelat** hasil detector (bukan hanya crop manual sempurna), agar distribusi mirip produksi.
- Engine diatur di `config/model.yaml` (`paddleocr` vs `mock`).
