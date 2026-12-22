# Project Technical Reference

**Workspace:** `c:\Users\gowin\Desktop\camera`  
**Verified:** `2026-12-22` (not a Git repository; no commit SHA available)

---

## 1. Technology Stack & Environment

### Runtime Environment (`.venv`)
- **Python:** `3.13.14` (system Python `3.14` with OpenCV `5.0.0` also exists, but `.venv` is used to match `requirements.txt` and avoid OpenCV 5 DNN target warnings)
- **Installed Packages (`pip list`):** `Flask 2.3.3`, `flask-cors 6.0.2`, `opencv-python 4.8.1.78`, `numpy 1.26.4`, `Werkzeug 3.1.4`, `Jinja2 3.1.6`, `MarkupSafe 3.0.3`, `itsdangerous 2.2.0`, `click 8.3.1`, `blinker 1.9.0`, `colorama 0.4.6`, `cmake 4.2.1`
- **`requirements.txt` Drift:** Pins `numpy==1.24.3` (`.venv` has `1.26.4`), `flask-cors==4.0.0` (`.venv` has `6.0.2`), and `pillow==10.0.1` (**not installed** and unused in `app.py`).

### Pretrained Models (`models/`)
| File | Size | OpenCV API | Source (`download_models.py`) |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 232,589 B | `cv2.FaceDetectorYN` | `opencv/opencv_zoo` GitHub raw |
| `face_recognition_sface_2021dec.onnx` | 38,696,353 B | `cv2.FaceRecognizerSF` | `opencv/opencv_zoo` GitHub raw |

---

## 2. Architecture & Concurrency Model

- **Pattern:** Monolithic single-process threaded Flask server (`threaded=True`).
- **Global Mutable State (`app.py`):**
  - `camera_state` dict: `active`, `image_found`, `uploaded_image`, `ip_camera_url`, `using_ip_camera`, `reference_embedding`, `reference_embeddings` (list replaced atomically), `reference_images` (list replaced atomically), `mode`, `threshold`, `crowd_deep_scan`, `detected_faces`, `match_score`, `evidence_image`, `evidence_time`, `evidence_date`, `evidence_camera`, `evidence_score`.
  - `camera`: shared `cv2.VideoCapture` handle for primary webcam / IP camera.
  - `multi_cameras`: `{ cam_id: { 'url', 'name', 'cap', 'active' } }`.
- **Synchronization Primitives:**
  - `camera_lock` (`app.py`): protects `get_camera()`, `cap.read()`, `set_ip_camera()` swap/release, and `reset()` release.
  - `evidence_lock` (`app.py`): enforces check-and-set single-shot capture (`if camera_state['evidence_image'] is not None: return None`) and atomic clearing.
  - `FaceRecognition._lock` (`face_recognition_module.py`): serializes `setInputSize()`, `detect()`, `alignCrop()`, `feature()`, and `match()` across all Flask threads.
- **Port Configuration:** `app.py` `__main__` runs `debug=True, host='0.0.0.0', port=5000, threaded=True`. During `2026-12-22` verification, port `5000` was occupied by an external copy (`C:\Users\gowin\Desktop\camera - Copy - Copy - Copy\app.py`), so this workspace ran with `debug=False` on port `5001`.

```mermaid
flowchart LR
    B["Browser (templates/index.html)"] -->|REST + FormData| A["Flask Routes (app.py)"]
    B -->|MJPEG /video_feed| G["generate_frames / generate_multi_frames"]
    A --> S["camera_state + multi_cameras"]
    G --> CL["camera_lock -> cv2.VideoCapture"]
    G --> FR["FaceRecognition._lock -> YuNet / SFace"]
    G --> EL["evidence_lock -> save_evidence_image()"]
    EL --> D["detected_images/*.jpg (q95)"]
    A --> U["uploads/*"]
```

---

## 3. Database Schema (Decoupled Legacy Module)

`app.py` does **not** connect to SQLite. `database.py` manages `people.db` (16,384 bytes):

```sql
CREATE TABLE people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    photo_path TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER,
    camera_location TEXT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (person_id) REFERENCES people (id)
);
```

- **Current contents:** `people` has `1` row (`Test Person`, `test_photo.jpg`, `2026-01-04 15:56:59`); `detections` has `1` row (`person_id=1`, `Test Camera`, `2026-01-04 15:56:59`).
- **Indexes:** Implicit primary keys only.
- **Caveats:** `PRAGMA foreign_keys = ON` is not executed, so FK constraints are not enforced at runtime. No migration tool is present.
- **Methods (`Database` in `database.py`):** `init_db()`, `add_person(name, photo_path)`, `get_person(person_id)`, `get_all_people()`, `add_detection(person_id, camera_location)`, `get_last_seen_location(person_id)`, `get_recent_detections(person_id, limit=10)`.

---

## 4. API Reference (`app.py`, verified via `url_map`)

| Endpoint | Method | Request | Response | Auth |
|---|---|---|---|---|
| `/` | `GET` | — | Rendered `templates/index.html` (`200`) | None |
| `/upload` | `POST` | `multipart/form-data`, field `photo` (1+ files) | `200` `{status, message, filename, reference_images, skipped}` or `400`/`500` `{error}`. Replaces target bank, clears session evidence, activates camera | None |
| `/add_reference` | `POST` | `multipart/form-data`, field `photo` (1+ files) | `200` `{status, message, reference_images, skipped}` or `400`/`500` `{error}`. Appends to target bank without resetting camera | None |
| `/set_settings` | `POST` | JSON `{mode?, crowd_deep_scan?}` (`strict`\|`balanced`\|`high_recall`) | `200` `{status, mode, threshold, crowd_deep_scan}` or `400` `{error}` | None |
| `/set_ip_camera` | `POST` | JSON `{url}` (empty string reverts to webcam) | `200` `{status, message}` or `400` `{error}` | None |
| `/add_camera` | `POST` | JSON `{url, name?}` | `200` `{status, message, cam_id}` or `400` `{error}` | None |
| `/remove_camera/<cam_id>` | `POST` | Path `cam_id` | `200` `{status, message}` or `404` `{error}` | None |
| `/list_cameras` | `GET` | — | `200` `{cameras: [{id, name, url, active}]}` | None |
| `/video_feed` | `GET` | Optional cache-buster query | `multipart/x-mixed-replace; boundary=frame` JPEG stream | None |
| `/video_feed/<cam_id>` | `GET` | Path `cam_id` | `multipart/x-mixed-replace` JPEG stream or `404` | None |
| `/status` | `GET` | — | `200` JSON with `active`, `image_found`, `uploaded_image`, `reference_images`, `reference_count`, `mode`, `threshold`, `crowd_deep_scan`, `detected_faces`, `using_ip_camera`, `match_score`, `evidence_image`, `evidence_date`, `evidence_time`, `evidence_camera`, `evidence_score`, `multi_camera_count` | None |
| `/evidence` | `GET` | — | `200` `{evidence: [{filename, url, timestamp, captured_at, size_bytes}]}` sorted newest first | None |
| `/detected_images/<filename>` | `GET` | Path `filename` | Image file via `send_from_directory` | None |
| `/uploads/<filename>` | `GET` | Path `filename` | Image file via `send_from_directory` | None |
| `/reset` | `POST` | — | `200` `{status: "reset"}`; clears target bank & evidence state, releases `camera` | None |

---

## 5. AI / Computer Vision Pipeline (`face_recognition_module.py`)

### Configuration Constants
- YuNet init: `input_size=(320, 320)` (dynamically updated per image via `setInputSize`), `score_threshold=0.55`, `nms_threshold=0.3`, `top_k=5000`, `min_face_size=20` px.
- SFace: `cv2.FaceRecognizerSF_FR_COSINE`, default `cosine_threshold=0.38` (`l2_threshold=1.128` unused).
- `MATCH_MODES` (`app.py`): `strict=0.45`, `balanced=0.38`, `high_recall=0.33`.
- Temporal confirmation (`app.py`): `CONFIRM_FRAMES_REQUIRED = 2`, bypassed for instant confirm if `best_match_score >= threshold + 0.10`.
- `enhance_clahe(bgr)`: `BGR → LAB`, `cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))` on `L` channel, `LAB → BGR`.

### Reference Enrollment (`get_reference_embeddings(image)`)
1. Searches candidate sources in order: raw image, CLAHE image, CLAHE rotated by `-20°`, `20°`, `90°`, `-90°`, `180°`.
2. Selects face maximizing `width * height * det_score`.
3. Aligns crop via `recognizer.alignCrop()` and generates **4** embeddings: `[orig, flip_h, clahe, clahe_flip_h]`.

### Live Crowd Detection (`detect_crowd_faces(image, deep_scan=True, include_tiles=False, include_rotation=False)`)
1. **Pass 1:** Raw frame (`frame`).
2. **Pass 2 (`deep_scan=True`):** Full CLAHE-enhanced frame.
3. **Pass 3 (`include_tiles=True`, every 3rd frame):** Four overlapping `60%×60%` tiles of CLAHE frame `(0,0)`, `(w-tw,0)`, `(0,h-th)`, `(w-tw,h-th)`.
4. **Pass 4 (`include_rotation=True`, every 6th frame):** `-20°` and `+20°` rotated CLAHE frames; boxes mapped back via `_map_box_back()` (inverse affine matrix); det score scaled by `0.96` to prefer upright detections on ties.
5. **Cross-pass NMS:** Sort descending by score; discard candidate if `iou > 0.42` or `inter_over_min > 0.68`.
6. **Embedding extraction:** Run `alignCrop()` + `feature()` on the exact source image of the winning detection (preserving native tile/rotated landmarks). For raw-pass detections when `deep_scan=True`, also extract a CLAHE-aligned embedding.

### Matching (`match_against_bank(face_embeddings, reference_embeddings, threshold)`)
- Computes max cosine similarity across all `(face_emb × ref_emb)` pairs under `self._lock`. Returns `(best_score >= threshold, best_score)`.

### Evidence Rendering (`app.py`)
- Copies untouched `raw_frame` before live stream overlays are drawn.
- Draws a single green rectangle (`thickness=2`) + `MATCH (score)` label on the matched face.
- Calls `draw_face_inset()`: square crop (`1.7 × max(bw, bh)`, min `60` px), resized to `180×180` (`130×130` for `<700px` height) with `INTER_CUBIC` upscale / `INTER_AREA` downscale, placed top-right (or top-left if target box overlaps top-right), bordered in green with `MATCHED FACE` header.
- Adds bottom metadata bar: `{camera_name} | {YYYY-MM-DD HH:MM:SS} | Score: {score:.2f} | Faces: {face_count}`.
- Encodes to `detected_images/detected_<8-hex>_<unix-ts>.jpg` with `IMWRITE_JPEG_QUALITY = 95`.

---

## 6. Source File Map

| File | Lines | Bytes | Key Symbols / Notes |
|---|---|---|---|
| `app.py` | 768 | 31,309 | Flask server, camera locks, crowd loop, evidence capture, 15 custom routes |
| `face_recognition_module.py` | 312 | 13,253 | `enhance_clahe`, `_rotate_image_with_matrix`, `_map_box_back`, `_box_overlap`, `FaceRecognition` |
| `templates/index.html` | 963 | 35,917 | Single-page UI, CSS grid, JS handlers, `300 ms` `/status` poller |
| `database.py` | 87 | 3,234 | `Database` SQLite wrapper (decoupled from `app.py`) |
| `video_processor.py` | 131 | 4,951 | **Broken:** `ImportError` on `FACE_RECOGNITION_AVAILABLE` |
| `test.py` | 71 | 2,187 | **Broken/stale:** imports `video_processor`, calls removed `extract_faces_from_image` |
| `download_models.py` | 23 | 814 | Downloads YuNet & SFace ONNX from OpenCV Zoo |
| `check_cv2.py` | 9 | 296 | Verifies `FaceDetectorYN` and `FaceRecognizerSF` |
| `README.md` | 125 | 3,692 | Outdated docs referencing `dlib`/`face_recognition`, `/extract_faces`, `/add_person` |
| `requirements.txt` | 5 | 87 | Drifted from `.venv` versions |
| `.github/copilot-instructions.md` | 30 | 1,258 | Copilot scaffolding checklist |

---

## 7. Security & Hygiene Notes

- **Hardcoded secrets:** None found (regex scan returned `0` hits).
- **Path traversal:** Mitigated via `os.path.basename()` on upload filenames and Flask `send_from_directory()`.
- **Known security gaps:** No auth/RBAC; `CORS(app)` open to all origins; `app.py` defaults to `debug=True` on `0.0.0.0`; `refreshMultiCameras()` uses `innerHTML` with unescaped `cam.name` (stored XSS risk); camera URLs passed straight to `cv2.VideoCapture` (SSRF/local file probe risk); no `MAX_CONTENT_LENGTH` upload cap or extension allowlist; unencrypted biometric storage and plain HTTP transport.
