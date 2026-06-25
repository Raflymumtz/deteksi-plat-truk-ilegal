# Operasi, Alerting WhatsApp, dan Uji Lapangan

## Format alert (ringkas)

Isi pesan minimal (teks):

1. Waktu kejadian (ISO / lokal konsisten)
2. ID / nama kamera + lokasi
3. Pelat (normalized) + confidence OCR
4. Kategori: `unauthorized` | `expired` | `out_of_time` | `review_needed`
5. Alasan rule (singkat)

**Bukti gambar**: untuk Twilio, unggah ke storage publik dan lampirkan `media_url`. Webhook generik (`WHATSAPP_WEBHOOK_URL`) dapat menerima payload JSON termasuk cuplikan base64 (lihat implementasi; di produksi gunakan URL + TTL).

## Rate limiting & retry

Diatur di `config/alert_rules.yaml`:

- `whatsapp_max_messages_per_minute`
- `notification_max_retries`
- `notification_retry_backoff_seconds`

Implementasi: `src/backend/whatsapp_notifier.py` (`RateLimiter` + backoff pada kegagalan kirim).

## Observability & logging

Disarankan mencatat per tahap (bisa diteruskan ke stdout / file / ELK):

| Tahap | Metrik / log |
|--------|----------------|
| Capture | FPS, drop frame, reconnect RTSP |
| Vehicle YOLO | latency, jumlah deteksi, kelas |
| Tracker | jumlah track aktif, ID switch |
| Line crossing | event crossing per track |
| Plate YOLO | latency, jumlah kandidat |
| OCR | confidence, teks raw vs normalized |
| Rule engine | kategori keputusan, alasan, dedupe hit |
| Backend ingest | status HTTP, `event_id` |
| WhatsApp | `notification_status` di DB |

Kolom `notification_status` pada `EventRecord` menyimpan hasil pengiriman terakhir.

## Uji lapangan (fase pilot)

1. **Siang cerah** — baseline akurasi & latency.
2. **Malam** — cek exposure NVR, noise, lampu lawan arah.
3. **Hujan / debu** — penurunan OCR; verifikasi threshold & `review_needed`.
4. **Antrian rapat** — occlusion, ID track, false crossing.
5. **Sudut ekstrem** — recall plate detector.

Untuk setiap fase, catat: jumlah alert, false alert yang dikonfirmasi operator, dan penyesuaian `conf`, `ocr_min_confidence`, `dedupe_window_seconds`, geometri `crossing_line`.

## Kalibrasi false alert

- Naikkan `ocr_min_confidence_auto` jika false alert dominan dari OCR.
- Perketat **line crossing** (posisi garis / ROI kendaraan).
- Panjangkan `dedupe_window_seconds` jika spam dari kendaraan yang sama berputar.
- Sesuaikan jam operasional default vs per-pelat di whitelist sarpras.

## Checklist go-live

- [ ] Weight YOLO ter-deploy sesuai `config/model.yaml`
- [ ] Whitelist sync dari sarpras terjadwal / ter-trigger
- [ ] Twilio atau webhook teruji ke nomor operasional
- [ ] Snapshot bukti tersimpan di DB + (opsional) object storage
- [ ] Runbook: kontak IT NVR, restart inference, rollback model
