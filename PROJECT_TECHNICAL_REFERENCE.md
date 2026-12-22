# Project Technical Reference

**Repository:** https://github.com/gow1n-d/camera-project-.git (`main`, latest code commit `2d775d0`)  
**Workspace:** `c:\Users\gowin\Desktop\camera`  
**Updated:** `2026-12-22`

---

## 1. Technology Stack & Environment

### Dependencies (`requirements.txt` — Vercel Python 3.12 Compatible)
```text
opencv-python-headless==4.8.1.78
flask==2.3.3
numpy==1.26.4
flask-cors==6.0.2
```
- `numpy==1.26.4` fixes Python 3.12 `distutils` source-build errors caused by `numpy==1.24.3`.
- `opencv-python-headless==4.8.1.78` uses `cp37-abi3-manylinux` wheels and avoids missing `libGL.so.1` on headless Linux.
- Unused `pillow==10.0.1` was removed.
- Local `.venv`: Python `3.13.14`, `Flask 2.3.3`, `flask-cors 6.0.2`, `opencv-python 4.8.1.78`, `numpy 1.26.4`, `cmake 4.2.1`.
- Supabase client (`supabase_db.py`) uses **Python stdlib `urllib.request` only** (zero extra pip packages).

### Pretrained Models (`models/`)
| File | Size | OpenCV API | Source |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 232,589 B | `cv2.FaceDetectorYN` | `opencv/opencv_zoo` |
| `face_recognition_sface_2021dec.onnx` | 38,696,353 B | `cv2.FaceRecognizerSF` | `opencv/opencv_zoo` |

Resolved relative to `os.path.dirname(os.path.abspath(__file__))` so loading works from any working directory (including Vercel serverless).

---

## 2. Architecture & Storage Modes

- **Pattern:** Monolithic Flask app (`app.py`, threaded locally) supporting:
  1. **Browser Webcam Mode (`/` → `getUserMedia()` → `POST /recognize_frame`)**: Stateless, works on Vercel HTTPS, phones (`Flip Camera`), laptops, and localhost.
  2. **Local USB Webcam Mode (`/video_feed`)**: DirectShow `1280×720` via `CameraGrabber`.
  3. **Real-Time IP / RTSP CCTV Mode (`/cameras` → `cctv_manager.py`)**: Per-camera auto-reconnecting `CameraGrabber` threads + FFmpeg TCP (`5s` timeout) + live telemetry.
- **Writable Storage Paths (`app.py`):**
  - `IS_VERCEL = bool(os.environ.get('VERCEL'))`
  - `BASE_STORAGE_DIR = '/tmp' if IS_VERCEL else os.path.dirname(os.path.abspath(__file__))`
  - `UPLOAD_FOLDER = <BASE>/uploads`, `DETECTED_FOLDER = <BASE>/detected_images`
- **Synchronization Primitives:** `camera_lock` (`app.py`), `evidence_lock` (`app.py`), `FaceRecognition._lock` (`face_recognition_module.py`), `CCTVManager._lock` (`cctv_manager.py`), `_sb_status_lock` (`app.py`).
- **Stream Encoding:** `_encode_stream_frame()` resizes live MJPEG previews to `≤960px` wide at JPEG quality `75` (`12.6 ms`). Saved evidence uses untouched full **`1280×720` HD** at JPEG quality **`95`**.

---

## 3. Supabase Schema & Storage (`supabase_db.py`, `supabase_schema.sql`)

- **Authentication Header:** New opaque `sb_secret_...` key is sent **only** in the `apikey` header (never `Authorization: Bearer`, which causes `Invalid JWT`). Credentials load from `os.environ` or local gitignored `.env` (never exposed to clients).
- **Private Storage Bucket:** `camera-evidence` (`public: false`, created via API `2026-12-22`). Stores `uploads/<filename>` and `evidence/<filename>`. Served via batch-signed URLs (`POST /storage/v1/object/sign/camera-evidence`, 1 hr expiry).
- **Sync Behavior:** Async daemon thread locally (zero stream stall); **synchronous** when `IS_VERCEL=True` (so serverless does not kill the upload before finishing). Status cached for `30s` on `/status`.
- **SQL Table (`public.recognition_records`, RLS enabled — run `supabase_schema.sql` once in SQL Editor):**
```sql
create table if not exists public.recognition_records (
    id uuid primary key default gen_random_uuid(),
    session_id text not null,
    status text not null default 'scanning' check (status in ('scanning', 'matched', 'reset')),
    uploaded_filename text not null,
    uploaded_storage_path text,
    reference_images jsonb not null default '[]'::jsonb,
    evidence_filename text,
    evidence_storage_path text,
    evidence_camera text,
    evidence_location text,
    match_score double precision,
    detected_faces integer default 0,
    mode text default 'balanced',
    created_at timestamptz not null default now(),
    matched_at timestamptz
);
alter table public.recognition_records
    add column if not exists evidence_location text;
create index if not exists idx_recognition_records_created_at
    on public.recognition_records (created_at desc);
alter table public.recognition_records enable row level security;
```
- **Legacy Local SQLite (`database.py` / `people.db`):** Decoupled from `app.py` (contains `people` and `detections`, 1 test row each from `2026-01-04`).

---

## 4. Complete API Reference (19 Custom Routes + `/static`)

| Endpoint | Method | Purpose | Auth |
|---|---|---|---|
| `/` | `GET` | Simple dashboard (`templates/index.html`) | None |
| `/cameras` | `GET` | IP Camera & Real-Time CCTV setup page (`templates/cameras.html`) | None |
| `/upload` | `POST` | Upload 1+ target photos; returns `reference_embeddings` (`4×128`), `session_id`, `record_id`, `uploaded_storage_path`, `serverless`; uploads to Supabase & starts session | None |
| `/add_reference` | `POST` | Append angle/lighting photo(s); returns `added_embeddings`, updates Supabase `reference_images` | None |
| `/recognize_frame` | `POST` | Stateless single-frame browser recognition (`frame`, validated `reference_embeddings`, `mode`, `deep_scan`, `frame_index`, `consecutive_matches`, `evidence_saved`, context); returns `faces`, `confirmed`, `latency_ms`, optional `evidence` (w/ `evidence_data_url` on Vercel) | None |
| `/set_settings` | `POST` | Set `mode` (`strict`\|`balanced`\|`high_recall`) & `crowd_deep_scan` | None |
| `/test_camera` | `POST` | Validate & probe RTSP/RTSPS/HTTP/HTTPS stream (1 frame); returns `{ok, width, height, connect_ms, masked_url}` | None |
| `/set_ip_camera` | `POST` | Validate & switch primary stream (empty string reverts to local USB webcam); returns `masked_url` | None |
| `/add_camera` | `POST` | Add auto-reconnecting CCTV feed via `CCTVManager`; returns `cam_id`, `masked_url` | None |
| `/remove_camera/<cam_id>` | `POST` | Stop grabber thread & remove CCTV camera | None |
| `/list_cameras` | `GET` | List CCTV feeds w/ `masked_url`, `status`, `fps`, `latency_ms`, `detected_faces`, `matched`, `last_error`, `last_frame_age_sec` | None |
| `/video_feed` | `GET` | MJPEG stream for primary camera (`≤960px` q75) | None |
| `/video_feed/<cam_id>` | `GET` | MJPEG stream for specific CCTV feed (shows `Reconnecting...` when dropped) | None |
| `/status` | `GET` | Cached state JSON (`active`, `image_found`, `detected_faces`, `fps`, `latency_ms`, `mode`, `threshold`, `crowd_deep_scan`, `reference_images`, `evidence_*`, `session_id`, `record_id`, `supabase`, `serverless`, `multi_camera_count`) | None |
| `/records` | `GET` | Supabase `recognition_records` w/ signed URLs (or local `detected_images/` fallback) | None |
| `/evidence` | `GET` | Local `detected_images/` listing sorted newest first | None |
| `/detected_images/<filename>` | `GET` | Serve local evidence JPEG via `send_from_directory` | None |
| `/uploads/<filename>` | `GET` | Serve local upload via `send_from_directory` | None |
| `/reset` | `POST` | Release primary camera grabber, clear state, mark unmatched Supabase row `reset` | None |

---

## 5. Low-Latency Crowd AI Pipeline (`face_recognition_module.py`)

- **Fast Base Pass (every frame):** Downscales frame to `≤640px` wide (`640×360` for 720p), runs LAB CLAHE + YuNet (`score_threshold=0.55`, `min_px=10` scaled → `20` px at 720p), maps boxes & 5 landmarks back to full `1280×720` for crisp SFace `alignCrop()` + cheap per-crop `aligned_clahe` embedding.
- **Staggered Deep Passes (18-frame cycle, only when `deep_scan=True` and evidence not yet saved; never stacked):**
  - Slots `3, 9, 15`: Full-resolution `1280×720` CLAHE pass (catches small distant crowd faces).
  - Slot `6`: Overlapping 2×2 `60%×60%` tiles on full-res CLAHE.
  - Slot `12`: `±20°` rotation pass on fast `640px` CLAHE (maps boxes back via inverse affine matrix).
- **Deduplication:** Cross-pass NMS (`iou > 0.42` or `inter_over_min > 0.68`).
- **Measured Latency (`.venv`, CPU, `1280×720`):**
  - Fast pass: **`31.9 ms` (`31.3 FPS`)** (was `179.9 ms`)
  - Full-res slot: **`93.0 ms`** | Tile slot: **`86.0 ms`** (was `285.9 ms`) | `±20°` rot slot: **`80.3 ms`** (was `556.4 ms`)
  - Stream encode (`960×540` q75): **`12.6 ms`** (was `24.8 ms`)
  - 18-frame cycle avg (+ encode): **`60.4 ms` (`16.6 FPS`)** — matches full hardware `15.0 FPS` webcam!
  - Post-match frame (+ encode): **`44.5 ms` (`22.5 FPS`)**
  - Stateless `/recognize_frame` round-trip (`800px` q78 frame `37,567 B`, rounded embeddings `4,820 B`): **`38.2–52.3 ms`** on Vercel slots `1/10/20`, **`96.6 ms`** on match + evidence render (`0.869`); JS syntax check (`node --check`) passed for `clearOverlay()` (`800 ms` flash then clear, also clears on fatal / `2+` transient errors).
- **Accuracy Checks:** Backlit `0.863`, 40% dark `0.788`, flipped `0.783`, `+20°` tilt `0.918`, 3-target distant synthetic crowd `3/3` matched.

---

## 6. Source File Map (Live Verified)

| File | Lines | Bytes | Purpose |
|---|---|---|---|
| `app.py` | 1,325 | 56,727 | Main Flask app, routes, instant capture (`CONFIRM_FRAMES_REQUIRED=1`), camera locator, stateless `/recognize_frame`, evidence & Supabase orchestration |
| `face_recognition_module.py` | 344 | 15,195 | Thread-safe low-latency YuNet + SFace crowd detection/matching engine |
| `cctv_manager.py` | 331 | 11,475 | URL validation, password masking, FFmpeg TCP RTSP, auto-reconnecting `CameraGrabber`, `CCTVManager` w/ `location` |
| `supabase_db.py` | 314 | 12,009 | Stdlib Supabase REST (`6s` timeout, `PGRST204` location fallback) + private Storage (`8s` upload timeout) client & `.env` loader |
| `templates/index.html` | 935 | 44,679 | Simple dashboard w/ browser `getUserMedia()`, `<canvas>` overlay, `clearOverlay()`, green locator banner, timeout/backoff, Uploaded vs Evidence viewer, Saved Records |
| `templates/cameras.html` | 505 | 25,607 | Brand-preset IP/RTSP CCTV setup w/ `Camera Location`, locator highlight & in-place live telemetry grid |
| `supabase_schema.sql` | 30 | 1,216 | One-time SQL schema + RLS + `evidence_location` upgrade for `public.recognition_records` |
| `CCTV_SETUP.md` | 52 | 3,505 | Brand RTSP URL table, setup & security guide |
| `.env.example` | 5 | 206 | Secret-free env template |
| `.gitignore` | 17 | 258 | Excludes `.env`, `.env.*`, `.venv/`, `__pycache__/`, `uploads/`, `detected_images/` |
| `requirements.txt` | 4 | 80 | Vercel Python 3.12-compatible pins |
| `database.py` | 87 | 3,234 | Legacy standalone SQLite helper (decoupled) |
| `video_processor.py` | 131 | 4,951 | Broken legacy processor (`ImportError: FACE_RECOGNITION_AVAILABLE`) |
| `test.py` | 71 | 2,187 | Stale legacy test script |
| `download_models.py` | 23 | 814 | OpenCV Zoo ONNX downloader |
| `check_cv2.py` | 9 | 296 | OpenCV `FaceDetectorYN` / `FaceRecognizerSF` check |
| `README.md` | 125 | 3,692 | Original docs (outdated) |
| `.github/copilot-instructions.md` | 30 | 1,258 | Copilot scaffolding checklist |

---

## 7. Security Posture (Updated)

- **Fixed / Added:**
  - Secrets isolated in gitignored `.env` (`.env.example` committed with blank keys); zero `sb_secret_` / `sb_publishable_` keys in Git or client responses.
  - CCTV URL allowlist (`rtsp`/`rtsps`/`http`/`https` only) + password masking (`user:***@host`) in logs and APIs; no CCTV passwords persisted to disk.
  - `innerHTML` XSS vector in `/cameras` **eliminated** (safe DOM APIs throughout both `index.html` and `cameras.html`).
  - Supabase Storage bucket is private (`public: false`, short-lived signed URLs) and `recognition_records` schema enables RLS.
- **Still Open:**
  - Rotate `SUPABASE_SECRET_KEY` (previously pasted in chat).
  - No user authentication/RBAC on Flask endpoints; `CORS(app)` allows all origins; `app.py` defaults to `debug=True` locally when run directly via `python app.py`; no upload size cap (`MAX_CONTENT_LENGTH`).
  - Local disk `uploads/` and `detected_images/` are unencrypted.
