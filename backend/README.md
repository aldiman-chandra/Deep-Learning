# RT-DETR Real-Time Object Detection FastAPI Backend

Backend berbasis **FastAPI** untuk menjalankan deteksi objek secara real-time menggunakan model **RT-DETR** (`best.pt`) dengan input kamera komputer (webcam) melalui **OpenCV** dan streaming **MJPEG**.

## Struktur Project

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py           # Entrypoint FastAPI, lifespan (load model & cleanup), CORS, root & health endpoints
│   ├── config.py         # Konfigurasi aplikasi via environment variables / .env
│   ├── model_loader.py   # Loader model RT-DETR (sekali saat startup, auto CUDA/CPU)
│   ├── camera.py         # Thread-safe webcam manager (OpenCV VideoCapture)
│   ├── detector.py       # Inferensi RT-DETR, menggambar bounding box/label/confidence, encode JPEG
│   └── routes/
│       ├── __init__.py
│       ├── camera.py     # Endpoint /camera/start dan /camera/stop
│       └── detection.py  # Endpoint /video_feed (MJPEG streaming)
├── models/
│   └── best.pt           # File weights RT-DETR (letakkan file model Anda di sini)
├── tests/
│   └── test_api.py       # Unit & API tests (menggunakan mock untuk model & webcam)
├── .env.example
├── requirements.txt
└── README.md
```

## Prasyarat & Instalasi

1. Pastikan **Python 3.10 – 3.13** sudah terinstal (rekomendasi: buat virtual environment).
2. Masuk ke folder `backend`:
   ```bash
   cd backend
   ```
3. Buat dan aktifkan virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. Instal seluruh dependency:
   ```bash
   pip install -r requirements.txt
   ```
   *(Opsional untuk GPU NVIDIA)*: Instal PyTorch versi CUDA sesuai versi CUDA di sistem Anda dari [pytorch.org](https://pytorch.org/get-started/locally/) agar inferensi berjalan di GPU.

5. Letakkan file model RT-DETR Anda ke:
   ```text
   backend/models/best.pt
   ```

## Konfigurasi

Salin `.env.example` menjadi `.env` jika ingin menyesuaikan konfigurasi:

```bash
cp .env.example .env
```

Variabel yang tersedia:
- `MODEL_PATH`: Path ke file weights `best.pt` (default: `models/best.pt`).
- `DEVICE`: `auto` (gunakan CUDA jika tersedia, fallback ke CPU), `cuda`, atau `cpu`.
- `CONFIDENCE_THRESHOLD`: Ambang batas confidence deteksi `0.0` – `1.0` (default: `0.5`).
- `IMAGE_SIZE`: Ukuran input inferensi model (default: `640`).
- `CAMERA_INDEX`: Index webcam OpenCV (default: `0`).
- `CAMERA_WIDTH`, `CAMERA_HEIGHT`, `CAMERA_FPS`: Resolusi dan FPS target kamera.
- `JPEG_QUALITY`: Kualitas kompresi JPEG streaming MJPEG `10` – `100` (default: `80`).
- `STREAM_FPS_LIMIT`: Batas maksimum FPS pengiriman frame streaming (default: `30`).

## Menjalankan Backend

Jalankan server Uvicorn dari dalam folder `backend/`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Atau dengan auto-reload saat development:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Dokumentasi interaktif Swagger UI tersedia di: `http://localhost:8000/docs`

## Daftar Endpoint

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/` | Status dasar service dan daftar endpoint |
| `GET` | `/health` | Status server, status load model `best.pt`, device (`cuda`/`cpu`), dan status kamera (`200` jika model siap, `503` jika belum/gagal dimuat) |
| `POST` | `/camera/start` | Menginisialisasi dan memulai capture webcam |
| `POST` | `/camera/stop` | Menghentikan capture dan melepaskan resource webcam |
| `GET` | `/video_feed` | Streaming MJPEG (`multipart/x-mixed-replace; boundary=frame`) dengan bounding box, label kelas, dan confidence score. Mendukung query opsional `?conf=0.6`. |

### Contoh Penggunaan di Frontend (HTML)

```html
<img src="http://localhost:8000/video_feed" alt="RT-DETR Live Stream" />
```

## Pengujian

Jalankan test suite (menggunakan mock sehingga tidak memerlukan webcam fisik atau file `best.pt` saat CI/testing):

```bash
pytest -v
```
