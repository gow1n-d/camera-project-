# INNOVATION LAB
# COMPLETE PROJECT KNOWLEDGE DOSSIER

**Purpose:** Complete technical documentation, independent innovation assessment, and presentation preparation.

**Documentation Status:** Completed from repository inspection & live verification (`2026-12-22`); **Part 8 (Individual Contribution)** and select administrative fields in **Part 1** remain marked `Needs Verification` / `Not Available` pending project owner confirmation.

---

# PART 1: PROJECT IDENTITY & OVERVIEW

## 1.1 Basic Information

- **Project Name:** Person Finder System (displayed in UI as `Face Detection System`)
- **Project Full Name:** Real-Time Crowd-Aware Face Detection, Recognition & Evidence Capture System (`README.md` title: *Person Finder System*)
- **Project Type:** Full-stack local web application with real-time computer vision / deep learning inference
- **Project Category:** Computer Vision / Applied Deep Learning / Video Surveillance & Public Safety Prototype
- **Project Status:** Prototype (working live web app with verified webcam/crowd recognition pipeline; legacy database & background processor modules remain decoupled/incomplete)
- **Project Start Date:** Needs Verification (earliest file modification timestamp in workspace is `2026-01-04`; no `.git` commit history exists)
- **Project Version:** Not Available (no version tag, `pyproject.toml`, or `setup.py` exists)
- **GitHub Repository:** Not Available (workspace is not a Git repository)
- **Live Deployment URL:** Not Available (runs locally only; tested on `http://127.0.0.1:5001` and LAN `http://192.168.2.144:5001`; `app.py` defaults to port `5000`)
- **Demo URL:** `http://127.0.0.1:5001` (active local development server during verification session; default configured URL in `app.py` is `http://localhost:5000`)
- **Documentation URL:** Not Available (local Markdown docs only: `README.md` and this dossier package)
- **Individual / Team Project:** Needs Verification (requires project owner confirmation)
- **Team Members (if applicable):** Not Available (requires project owner confirmation)
- **My Role:** Needs Verification (requires project owner confirmation)

## 1.2 Project Description

- **What is this project?**
  A local Python/Flask web application that accepts one or more reference photos of a target individual, opens a live webcam or IP/RTSP/HTTP camera feed (or multiple IP camera feeds simultaneously), performs real-time multi-face detection and deep-learning face recognition using OpenCV's YuNet detector and SFace recognizer (ONNX), and automatically captures **one** clear, high-resolution (`1280×720`) evidence image with a zoomed face close-up inset when a confirmed match occurs.
- **What is its primary purpose?**
  To locate a specific person across live single- or multi-camera video streams—including crowded, backlit, dim, angled, or distant scenes—and preserve a single clean visual evidence record showing when, where (which camera), and how confidently the match occurred.
- **What problem does it solve?**
  Manually watching live CCTV or camera streams to spot a specific person in a crowd is slow, error-prone, and tiring, and basic face detectors often fail under real-world lighting (backlighting/shadows), head tilt, distance, or multiple overlapping subjects, or spam duplicate snapshots during a continuous match.
- **Why was this project initiated?**
  Needs Verification (personal motivation requires confirmation from the project owner; `README.md` describes it as a computer vision system for finding individuals across CCTV video feeds by uploading photos).
- **Who are the intended users?**
  Security operators, event organizers, campus/venue staff, or researchers needing a lightweight local person-search prototype across webcams or IP cameras.
- **What industries can benefit?** *(Potential applications — not deployed in production)*
  Public event management, campus/office security, retail loss prevention, transportation hubs, and missing-person assistance workflows (subject to legal/privacy compliance).

## 1.3 Problem Statement

- **Existing problem:**
  Locating a single target individual across live video streams—especially in crowded environments with varying lighting, camera distances, head angles, and partial occlusion—requires continuous manual monitoring and reliable visual evidence logging.
- **Current industry limitations:** *(General domain context; no external citations stored in repository)*
  - Traditional Haar cascade detectors struggle with pose variation, occlusion, and uneven illumination.
  - Heavy cloud-based face recognition APIs introduce recurring costs, latency, internet dependency, and privacy exposure from uploading live video externally.
  - Naive frame-by-frame capture saves hundreds of duplicate images per match or degrades image clarity with cluttered overlays.
- **Problems with existing solutions:**
  - `dlib`/`face_recognition`-based setups are difficult to install on Windows (often requiring C++ build tools/CMake compilation; `README.md` explicitly notes Windows CMake friction and fallback limitations).
  - Single-pass detection at default `640×480` resolution misses small/distant faces and backlit faces (demonstrated in this workspace when raw YuNet detection missed the user's backlit frame that CLAHE recovered at `0.917` confidence).
- **Why is a new solution required?**
  A self-contained, CPU-runnable, zero-cloud-API prototype using OpenCV Zoo ONNX models (`YuNet` + `SFace`), augmented with multi-condition preprocessing (CLAHE, overlapping tiling, rotation fallback, multi-photo embedding banks), temporal confirmation, thread-safe inference, and single-shot HD evidence capture directly addresses these practical failure modes.
- **Evidence supporting the problem:**
  Observed directly within this workspace during testing (`2026-12-22`):
  - Backlit capture `detected_images/detected_a5f62860_1797947565.jpg`: raw YuNet pass detected `0` faces at `0.55`/`0.70` threshold, whereas CLAHE preprocessing detected the face at `0.917` confidence.
  - Concurrent un-locked stream test `detected_images/detected_4a4f0eff_1797947294.jpg`: running two `/video_feed` streams without locks caused an MSMF error (`-1072873821`) and corrupted YuNet output into hundreds of overlapping false `No Match` boxes.
  - Cooldown-based capture test (`19:16:02`–`19:16:32`): a 5-second cooldown produced `6` duplicate snapshots in `30` seconds, motivating single-shot per-session capture.

## 1.4 Project Objectives

1. **Accurate Real-Time Face Detection & Recognition (Implemented):** Detect multiple faces and match a target identity in real time on CPU using pretrained OpenCV ONNX models (`YuNet` + `SFace`) without requiring external cloud APIs or GPU hardware.
2. **Robust Crowd-Condition Recognition (Implemented):** Improve recall across backlighting/low light (CLAHE), small/distant faces (2×2 overlapping tile scan, `20` px min face size), head tilt (`±20°` periodic scan and `±20°/±90°/180°` upload fallback), mirror symmetry (horizontal flip embeddings), and multiple target reference photos while curbing false alarms with selectable thresholds and 2-frame confirmation.
3. **Clear Single-Shot Evidence Capture (Implemented):** Capture **strictly one** clean `1280×720` HD JPEG evidence image (quality `95`) per recognition session, showing the matched target highlighted in green, a zoomed `MATCHED FACE` close-up inset, and a metadata footer (camera name, date, time, score, face count), plus a browsable/downloadable evidence history UI.
4. **Multi-Camera Live Support (Implemented, Live RTSP Unverified):** Support switching between local device camera and an IP/RTSP/HTTP camera, as well as connecting multiple independent IP camera feeds in a grid.
5. **Persistent Person Database & Location History (Partially Implemented / Decoupled):** Provide an SQLite layer (`database.py`, `people.db`) and background video processor (`video_processor.py`) — currently **not integrated** into `app.py`, and `video_processor.py` has a broken import.

---

# PART 2: SYSTEM ARCHITECTURE

## 2.1 Overall Architecture

- **Architecture Type:** Single-process monolithic client–server web application (threaded Flask server serving HTML/JS frontend, REST JSON endpoints, and MJPEG multipart video streams).
- **Frontend Architecture:** Single-page server-rendered template (`templates/index.html`) using vanilla HTML5, CSS3 (dark gradient glassmorphism grid layout), and vanilla JavaScript (`fetch` API, `FormData`, DOM manipulation, `300 ms` polling interval on `/status`). External dependency: Google Fonts (`Inter`).
- **Backend Architecture:** Python Flask application (`app.py`, 768 lines) with `flask-cors`, module-level global state (`camera_state`, `camera`, `multi_cameras`), two `threading.Lock` objects (`evidence_lock`, `camera_lock`), MJPEG generator functions (`generate_frames`, `generate_multi_frames`), and direct local filesystem persistence (`uploads/`, `detected_images/`).
- **Database Architecture:**
  - **Runtime Web App (`app.py`):** **No database** — uses in-memory Python dicts (`camera_state`, `multi_cameras`) and local directories (`uploads/`, `detected_images/`).
  - **Standalone/Legacy Module (`database.py` + `people.db`):** SQLite 3 database with two tables (`people`, `detections`), currently **not imported or called** by `app.py`.
- **AI Architecture:** Local CPU-based two-stage deep learning inference pipeline wrapped in `FaceRecognition` (`face_recognition_module.py`, 312 lines), guarded by a `threading.Lock`:
  - Stage 1: `cv2.FaceDetectorYN` loading `models/face_detection_yunet_2023mar.onnx` (face boxes + 5 facial landmarks).
  - Stage 2: `cv2.FaceRecognizerSF` loading `models/face_recognition_sface_2021dec.onnx` (landmark-aligned 128-D embeddings + cosine similarity matching).
  - Preprocessing/Postprocessing: LAB-channel CLAHE, horizontal flip augmentation, overlapping 2×2 tiling, affine rotation (`±20°`, `±90°`, `180°`), IoU/IoMin NMS deduplication, 2-frame temporal confirmation.
  - Fallback: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) when `face_rec` is unavailable or raises an exception.
- **Cloud / Infrastructure:** None (100% local execution; models downloaded once via `download_models.py` from OpenCV Zoo GitHub raw URLs).
- **External Integrations:**
  - Local webcam via OpenCV VideoCapture (`cv2.CAP_DSHOW` on Windows with fallback to default index `0`, configured for `1280×720`, `BUFFERSIZE=1`).
  - User-supplied IP/RTSP/HTTP camera streams via `cv2.VideoCapture(url)`.
  - Model weight download script (`download_models.py`) fetching from `github.com/opencv/opencv_zoo`.
  - Google Fonts CSS stylesheet loaded by the browser (`fonts.googleapis.com`).

## 2.2 Application Architecture

- **Frontend components (`templates/index.html`):**
  1. Header (`Face Detection System`)
  2. Upload Image & Crowd Controls card (drag-and-drop multi-file uploader, target thumbnail strip, `+ Add Angle / Lighting Photo`, `Match Mode` dropdown, `Crowd Deep Scan` checkbox)
  3. IP Camera card (URL input + `Connect` button)
  4. Camera Feed card (`<img src="/video_feed">` MJPEG viewer, `Reset` button, camera type & live `Faces in view` badge)
  5. Output Status card (live state icon/text: `Waiting`, `Scanning...`, `IMAGE FOUND`)
  6. Collected Evidence card (latest captured evidence preview with metadata & `Open Full Image` / `Download`, plus `detected_images/` history grid with `Refresh` and per-item `Save`)
  7. Multi-Camera Server card (name + URL form, `+ Add Camera`, responsive camera grid with per-camera MJPEG feed and `Remove`)
- **Backend services (`app.py`):**
  - Camera lifecycle manager (`open_device_camera`, `get_camera`, `set_ip_camera`, `add_camera`, `remove_camera`, `list_cameras`)
  - Target enrollment service (`_process_uploaded_photos`, `upload`, `add_reference`)
  - Crowd detection/recognition streaming generators (`generate_frames`, `generate_multi_frames`)
  - Evidence capture & serving service (`draw_face_inset`, `save_evidence_image`, `clear_evidence_state`, `list_evidence`, `serve_detected`)
  - Settings & status endpoints (`set_settings`, `status`, `reset`)
- **API communication:** HTTP/1.1 JSON REST endpoints (`GET`/`POST`), `multipart/form-data` for photo uploads, `multipart/x-mixed-replace; boundary=frame` for live MJPEG video streams, static file responses for `/uploads/<filename>` and `/detected_images/<filename>`.
- **Authentication mechanism:** None (`Not Implemented`).
- **Authorization mechanism:** None (`Not Implemented`).
- **State management:**
  - Server: Global Python dict `camera_state`, global `camera` (`cv2.VideoCapture`), global `multi_cameras` dict. State is ephemeral and lost on server restart (except saved image files in `uploads/` and `detected_images/`).
  - Client: DOM state + `lastDisplayedEvidence` JS variable, synchronized via `setInterval(..., 300)` polling `/status`.
- **Data processing:** In-memory NumPy arrays (`uint8` BGR frames), LAB color-space CLAHE transforms, affine rotations, 2×2 tile slicing, OpenCV DNN inference, JPEG encoding (`cv2.imencode` for streams, `cv2.imwrite` with quality `95` for evidence).
- **Error handling:**
  - Guarded module import for `face_recognition_module` (`FACE_REC_AVAILABLE` flag in `app.py`).
  - Try/except around video loop inference with Haar Cascade fallback in `generate_frames()`.
  - Validation of missing/empty uploads, unreadable images, zero-face photos, invalid mode strings, empty/unopenable camera URLs, and missing `cam_id` (400/404/500 JSON responses).
  - `os.path.basename()` applied to uploaded filenames; `send_from_directory()` used for static serving.
  - Camera read failures pause briefly (`0.05s` main, `0.1s` multi) to prevent CPU busy-spinning.

## 2.3 Architecture Diagrams

### High-Level System Architecture

```mermaid
flowchart LR
    U["Browser UI (templates/index.html)"] -->|HTTP REST / Multipart Upload| F["Flask App (app.py)"]
    U -->|MJPEG Stream GET /video_feed| F
    U -->|MJPEG Stream GET /video_feed/cam_id| F
    U -->|Poll 300ms GET /status| F

    F --> CAM["Local Webcam (DSHOW 1280x720) / IP Camera (RTSP/HTTP)"]
    F --> FR["FaceRecognition (face_recognition_module.py)"]
    FR --> YN["YuNet ONNX (Face Detection + 5 Landmarks)"]
    FR --> SF["SFace ONNX (128-D Embedding + Cosine Match)"]
    FR -.->|Fallback on error/missing model| HC["Haar Cascade (OpenCV)"]

    F --> UP["uploads/ (Reference Photos)"]
    F --> DE["detected_images/ (Single HD Evidence JPEGs)"]

    subgraph Legacy["Decoupled / Legacy Modules (Not Wired to app.py)"]
        VP["video_processor.py (Broken Import)"] --> DB["database.py"]
        DB --> SQL["people.db (SQLite 3)"]
    end
```

### Component Architecture

```mermaid
flowchart TD
    subgraph Frontend["Presentation Layer (templates/index.html)"]
        UP_UI["Upload & Multi-Photo Controls"]
        SET_UI["Match Mode & Deep Scan Controls"]
        CAM_UI["Single & Multi-Camera Feed Views"]
        ST_UI["Output Status Panel"]
        EV_UI["Collected Evidence & History Grid"]
    end

    subgraph Backend["Application Layer (app.py)"]
        ROUTES["Flask Routes (15 custom endpoints)"]
        STATE["Global camera_state + multi_cameras"]
        LOCKS["camera_lock & evidence_lock"]
        GEN["generate_frames / generate_multi_frames"]
        EVC["save_evidence_image + draw_face_inset"]
    end

    subgraph AI["Inference Layer (face_recognition_module.py)"]
        LOCK_AI["self._lock"]
        REF["get_reference_embeddings()"]
        CROWD["detect_crowd_faces()"]
        MATCH["match_against_bank()"]
        PREP["enhance_clahe / _rotate_image_with_matrix / _box_overlap"]
    end

    UP_UI --> ROUTES
    SET_UI --> ROUTES
    CAM_UI --> GEN
    ST_UI --> ROUTES
    EV_UI --> ROUTES
    ROUTES --> STATE
    GEN --> LOCKS
    GEN --> CROWD
    GEN --> MATCH
    GEN --> EVC
    ROUTES --> REF
    REF --> LOCK_AI
    CROWD --> LOCK_AI
    MATCH --> LOCK_AI
    CROWD --> PREP
    REF --> PREP
```

### Data Flow Diagram

```mermaid
flowchart LR
    P["User Target Photo(s)"] -->|POST /upload or /add_reference| SAVE_UP["Save to uploads/"]
    SAVE_UP --> REF_EMB["YuNet + Fallback Rotations + CLAHE + Flip"]
    REF_EMB --> BANK["In-Memory reference_embeddings (4 per photo)"]

    LIVE["Camera Frame (1280x720 BGR)"] -->|raw_frame copy| EVC_SRC["Clean Evidence Source"]
    LIVE --> DET["Multi-Pass Detection + NMS Deduplication"]
    DET --> FACE_EMB["SFace Face Embedding(s)"]
    FACE_EMB --> CMP["Cosine Similarity vs reference_embeddings"]
    BANK --> CMP

    CMP -->|score >= threshold| CONF["2-Frame Confirmation (or immediate if >= thr+0.10)"]
    CONF -->|First match in session only| SAVE_EV["draw_face_inset + Footer -> JPEG q95 -> detected_images/"]
    CMP --> STREAM["Annotated MJPEG Frame -> Browser"]
    SAVE_EV --> META["camera_state.evidence_* -> /status -> Evidence UI"]
```

### Application Workflow

```mermaid
flowchart TD
    S["Start Flask Server"] --> W["Show 'Upload User Image to Start' frame"]
    W --> UP["User uploads 1+ target photo(s)"]
    UP --> CHK{"Face detected in >= 1 photo?"}
    CHK -- No --> ERR["Return HTTP 400 error JSON"]
    CHK -- Yes --> REG["Store 4-variant embedding bank, clear session evidence, activate camera"]
    REG --> LOOP["Read camera frame under camera_lock"]
    LOOP --> SCAN["Run crowd detection (raw + CLAHE + periodic tiles & +-20 deg)"]
    SCAN --> M{"Match >= threshold?"}
    M -- No --> RST["consecutive_matches = 0; stream annotated frame"]
    M -- Yes --> INC["consecutive_matches += 1"]
    INC --> C{"consecutive_matches >= 2 OR score >= thr + 0.10?"}
    C -- No --> RST2["Stream candidate green box; keep scanning"]
    C -- Yes --> EV{"evidence_image already saved?"}
    EV -- No --> CAP["Save 1 HD evidence JPEG w/ face inset to detected_images/"]
    EV -- Yes --> SKIP["Skip duplicate save; keep streaming verified badge"]
    CAP --> SKIP
    SKIP --> LOOP
    RST --> LOOP
    RST2 --> LOOP
```

### Deployment Architecture

```mermaid
flowchart LR
    subgraph Host["Local Windows Host (No Docker / No Cloud)"]
        VENV[".venv (Python 3.13.14, OpenCV 4.8.1.78, Flask 2.3.3)"]
        APP["Flask Dev Server (0.0.0.0:5001 tested / 5000 default)"]
        FS["Local Disk: models/, uploads/, detected_images/, people.db"]
        CAM_HW["USB Webcam: HP Wide Vision HD Camera"]
        VENV --> APP
        APP <--> FS
        CAM_HW --> APP
    end
    BR["User Browser (127.0.0.1 / LAN)"] <-->|HTTP / MJPEG| APP
    IP["Optional IP Camera(s) (RTSP / HTTP)"] -->|Network Video Stream| APP
```

### AI Processing Workflow

```mermaid
flowchart TD
    IN["Input BGR Frame (1280x720)"] --> P1["Pass 1: YuNet on Raw Frame (score >= 0.55, size >= 20px)"]
    IN --> DS{"Crowd Deep Scan ON?"}
    DS -- Yes --> CL["LAB CLAHE Enhancement (clip=2.2, grid=8x8)"]
    CL --> P2["Pass 2: YuNet on CLAHE Frame"]
    CL --> T{"frame_index % 3 == 0?"}
    T -- Yes --> P3["Pass 3: 2x2 Overlapping Tiles (60%x60%) on CLAHE"]
    CL --> R{"frame_index % 6 == 0?"}
    R -- Yes --> P4["Pass 4: Rotated -20 deg & +20 deg CLAHE + Inverse Box Mapping"]

    P1 --> NMS["Cross-Pass NMS (IoU > 0.42 or IoMin > 0.68)"]
    P2 --> NMS
    P3 --> NMS
    P4 --> NMS
    T -- No --> NMS
    R -- No --> NMS
    DS -- No --> NMS

    NMS --> ALIGN["SFace alignCrop() on Source Image & Landmarks"]
    ALIGN --> FEAT["SFace feature() -> 128-D Embedding (+CLAHE crop if raw pass)"]
    FEAT --> COS["Max Cosine Similarity vs All Reference Embeddings"]
    COS --> OUT["Box + Best Score + Match Flag"]
```

## 2.4 Technology Interaction

- **Browser ↔ Flask (`templates/index.html` ↔ `app.py`):** On load, the browser opens an `<img src="/video_feed">` MJPEG stream, fetches `/list_cameras` and `/evidence`, and polls `/status` every `300 ms`. File uploads post `FormData` with field name `photo` to `/upload` or `/add_reference`; settings changes post JSON to `/set_settings`; camera changes post JSON to `/set_ip_camera`, `/add_camera`, or `/remove_camera/<cam_id>`.
- **Flask ↔ OpenCV VideoCapture (`app.py` ↔ `cv2.VideoCapture`):** `open_device_camera()` uses `cv2.CAP_DSHOW` on Windows (falling back to default index `0`), sets `1280×720` and `BUFFERSIZE=1`. `camera_lock` serializes `get_camera()`, `cap.read()`, `set_ip_camera()` camera swaps, and `reset()` releases so concurrent `/video_feed` clients do not corrupt capture handles.
- **Flask ↔ FaceRecognition (`app.py` ↔ `face_recognition_module.py`):** Upload routes invoke `face_rec.get_reference_embeddings(img_bgr)` and atomically replace `camera_state['reference_embeddings']`. Streaming generators pass each frame to `face_rec.detect_crowd_faces(...)` and each detected face's embeddings to `face_rec.match_against_bank(...)`. Inside `FaceRecognition`, `self._lock` serializes all `setInputSize()`, `detect()`, `alignCrop()`, `feature()`, and `match()` calls across all Flask threads.
- **Flask ↔ Evidence Storage (`app.py` ↔ `detected_images/`):** Under `evidence_lock`, `save_evidence_image()` checks `camera_state['evidence_image'] is not None` and writes exactly one annotated HD JPEG (`IMWRITE_JPEG_QUALITY = 95`) built from the untouched `raw_frame`. The UI detects the new filename on the next `/status` poll, displays `/detected_images/<filename>`, and reloads `/evidence`.
- **Legacy Modules (`video_processor.py` ↔ `database.py` ↔ `people.db`):** Disconnected from `app.py`. `video_processor.py` attempts to import `FACE_RECOGNITION_AVAILABLE` from `face_recognition_module.py`, which no longer exists, causing `ImportError`.

---

# PART 3: AI TOOLS & TECHNOLOGIES

## 3.1 Artificial Intelligence

| Technology / Model | Purpose | Implementation | Status |
|---|---|---|---|
| **YuNet** (`face_detection_yunet_2023mar.onnx`, 232,589 bytes) | Real-time face detection and 5-point facial landmark localization | `cv2.FaceDetectorYN.create(...)` in `face_recognition_module.py` (`score_threshold=0.55`, `nms_threshold=0.3`, `top_k=5000`, `min_face_size=20`) | **IMPLEMENTED** & verified |
| **SFace** (`face_recognition_sface_2021dec.onnx`, 38,696,353 bytes) | Face alignment, 128-D feature embedding extraction, and cosine similarity matching | `cv2.FaceRecognizerSF.create(...)` in `face_recognition_module.py` (`cv2.FaceRecognizerSF_FR_COSINE`) | **IMPLEMENTED** & verified |
| **OpenCV Haar Cascade** (`haarcascade_frontalface_default.xml`) | Non-deep-learning fallback face detector (no identity recognition) | `cv2.CascadeClassifier(...)` in `app.py` (`generate_frames` fallback and `generate_multi_frames` pre-upload preview) | **IMPLEMENTED** (fallback only) |
| **dlib / `face_recognition` library** | Referenced in `README.md` and legacy `video_processor.py` | **Not installed** in `.venv` and **not imported** by `app.py` | **NOT IMPLEMENTED** (legacy docs/code reference) |

## 3.2 Generative AI

- **LLMs utilised:** None (`Not Implemented`)
- **Model providers:** None
- **Model versions:** None
- **Prompt engineering:** None
- **Structured output:** None
- **Function calling:** None
- **Multimodal capabilities:** None (vision models are discriminative CNN-based YuNet/SFace only, not multimodal LLMs)
- **Context management:** None

## 3.3 Machine Learning / Deep Learning

- **Algorithms:** Deep convolutional neural network inference (single-shot anchor-free face detection via YuNet; deep metric-learning face embeddings with cosine similarity via SFace). Classical Viola–Jones Haar Cascade fallback.
- **Model architectures:** Pretrained OpenCV Zoo ONNX models:
  - `face_detection_yunet_2023mar.onnx` (YuNet architecture; downloaded from OpenCV Zoo via `download_models.py`).
  - `face_recognition_sface_2021dec.onnx` (SFace architecture; downloaded from OpenCV Zoo via `download_models.py`).
  - Internal layer definitions were not retrained or altered in this repo.
- **Training methodology:** None — pretrained inference only (no training scripts, loss functions, or optimizer code exist in the repository).
- **Dataset:** No custom training dataset exists in the repository. Local `uploads/` (19 files) and `detected_images/` (20 files) contain test/runtime images only. Original model training datasets are external to this repo (`Needs Verification` against upstream OpenCV Zoo model cards).
- **Preprocessing:**
  - Color space conversion (`BGR → LAB` for CLAHE `clipLimit=2.2`, `tileGridSize=(8,8)` on luminance channel; `BGR → GRAY` for Haar fallback).
  - Horizontal flip (`cv2.flip(aligned, 1)`) for reference embedding mirror invariance.
  - Overlapping 2×2 tiling (`60%×60%` of frame dimensions) on CLAHE frames every 3rd frame.
  - Affine rotation (`-20°`, `+20°` every 6th live frame; `-20°`, `+20°`, `90°`, `-90°`, `180°` fallback on target uploads).
  - 5-point landmark alignment and crop via `FaceRecognizerSF.alignCrop()`.
- **Feature engineering:** 4-variant embedding bank per target photo (`original`, `flipped`, `CLAHE`, `CLAHE flipped`), plus dual raw + CLAHE face embeddings for raw-pass live detections when Deep Scan is active. No handcrafted tabular features.
- **Evaluation metrics:** Cosine similarity score (`cv2.FaceRecognizerSF_FR_COSINE`) compared against configurable thresholds: `strict=0.45`, `balanced=0.38`, `high_recall=0.33` (SFace reference default noted in code: `0.363`, L2 default constant stored but unused: `1.128`). **No formal benchmark metrics (FAR/FRR/ROC/mAP/F1) have been measured on a labeled multi-person dataset.**
- **Model performance (measured in this workspace on `2026-12-22`, CPU, `.venv` OpenCV 4.8.1):**
  - 720p single-pass empty frame avg: `62.6 ms` (`~16 FPS`).
  - Backlit real frame (`detected_a5f62860_1797947565.jpg`): raw `0` faces, CLAHE `1` face (`0.917` detection score).
  - Synthetic 3-target distant crowd (`1280×720`, `~40×48` px faces) with tiles enabled: `224.6 ms` (`~4.5 FPS`), `3/3` targets matched (`4` detections total including a tiny background wall photo inside the source crop).
  - Live backlit match scores on transformed self-comparisons: `0.896` (backlit), `0.846` (40% brightness), `0.903` (flipped), `0.861` (`+20°` tilted); live webcam match with phone occlusion (`detected_d895e6bb_1797948014.jpg`): `0.44`.

## 3.4 AI Agents

- **Agent framework:** None (`Not Implemented`)
- **Agent architecture:** None — this is a deterministic computer vision pipeline, **not** an AI agent.
- **Tools available to agents:** None
- **Memory mechanism:** None (in-memory session dict `camera_state` only; no agent memory)
- **Planning mechanism:** None
- **Tool calling:** None
- **Multi-agent implementation:** None
- **Human-in-the-loop:** User manually uploads target photo(s), selects match mode/deep scan, switches cameras, reviews/downloads evidence, and clicks Reset.

## 3.5 AI Development Tools

| Tool | Purpose | How It Was Used |
|---|---|---|
| **GitHub Copilot** *(evidenced by `.github/copilot-instructions.md`)* | Project scaffolding & task checklist guidance | `.github/copilot-instructions.md` contains a checked scaffolding checklist for Flask app, face recognition, database, and video processor (`Needs Verification` for exact original owner usage) |
| **Antigravity AI Assistant** *(evidenced by `2026-12-22` session)* | Camera verification, evidence capture, thread-safety/HD fixes, crowd recognition upgrades, verification testing, and dossier generation | Verified webcam/OpenCV, added single-shot HD evidence capture with zoomed face inset, fixed YuNet/camera thread-safety race, added multi-photo/CLAHE/tiled/rotation crowd pipeline, ran test scripts, and produced this documentation |

## 3.6 Reason for Technology Selection

- **OpenCV YuNet + SFace (ONNX) instead of `dlib`/`face_recognition`:** No C++ compilation required on Windows (`opencv-python` ships prebuilt wheels with `FaceDetectorYN` and `FaceRecognizerSF`), small disk footprint (~`0.23 MB` detector + ~`38.7 MB` recognizer), fast CPU inference, and 100% offline/local execution. (`README.md` explicitly notes Windows CMake/installation failure risk for `face-recognition`.)
- **OpenCV 4.8.1 (`.venv`) instead of system Python OpenCV 5.0.0:** Matches `requirements.txt` (`opencv-python==4.8.1.78`) and runs cleanly without OpenCV 5.0 DNN target warnings observed during environment checks (`cv::dnn::dnn5_v20260605 ... Targets are not supported`).
- **DirectShow (`cv2.CAP_DSHOW`) on Windows instead of default MSMF:** Observed MSMF failing to open index `0` in one check and throwing `-1072873821` async read errors under concurrent load; `DSHOW` opened `1280×720 @ 30 FPS` reliably with zero errors.
- **Flask + MJPEG streaming instead of WebRTC/heavy frontend frameworks:** Lightweight, minimal dependencies, direct browser `<img>` rendering without JavaScript video codecs or signaling servers — suitable for a local prototype (trade-off: no adaptive bitrate, higher bandwidth, weaker concurrency scaling).
- **LAB-channel CLAHE instead of global histogram equalization or plain gamma:** Empirical test in this workspace showed global gamma (`1.5`) still yielded `0` detections on the backlit test image, while LAB CLAHE yielded `0.917` detection confidence while preserving natural color channels.
- **SQLite (`database.py`) instead of external RDBMS:** Zero-setup embedded file database appropriate for local prototypes (though currently decoupled from `app.py`).

---

# PART 4: SOFTWARE DEVELOPMENT

## 4.1 Software Information

- **Application Name:** Person Finder System (`Face Detection System` in web UI)
- **Application Type:** Local web application (monolithic Flask backend + single-page HTML/JS frontend)
- **Platform:** Windows (verified on Windows with `HP Wide Vision HD Camera`); cross-platform Python code except `os.name == 'nt'` DirectShow preference
- **Software Version:** Not Available
- **Development Framework:** Flask `2.3.3` + OpenCV `4.8.1.78`
- **Programming Languages:** Python (`3.13.14` in `.venv`), HTML5, CSS3, JavaScript (ES6+), SQL (SQLite schema in `database.py`)

## 4.2 Frontend Development

- **Framework:** Vanilla HTML5 / CSS3 / JavaScript (no React, Vue, Angular, or build step); Google Fonts `Inter`.
- **UI Components (`templates/index.html`, 963 lines):**
  - Drag-and-drop multi-file target uploader (`#uploadArea`, `#file-input`, `#add-ref-input`)
  - Target reference thumbnail gallery (`#uploadedInfo`, `#refThumbs`, `#refSummary`)
  - Crowd recognition controls (`#matchMode` dropdown, `#deepScanToggle` checkbox)
  - IP camera connection form (`#ipInput`, `#ipStatus`)
  - Main video stream card (`#videoFeed`, `Reset` button, `#cameraType` badge with `Faces in view`)
  - Output Status card (`#statusBox`, `#statusIcon`, `#statusText`, `#statusDetail`)
  - Collected Evidence card (`#latestEvidence`, `#evidenceGrid`, `Refresh`, `Open Full Image`, `Download`/`Save`)
  - Multi-Camera Server card (`#multiCamName`, `#multiCamUrl`, `#multiCamStatus`, `#cameraGrid`)
- **Pages:** Single page (`/`)
- **Routing:** Client-side routing not used; server serves `/` via Flask `render_template('index.html')`.
- **State Management:** DOM elements + `lastDisplayedEvidence` string; synced every `300 ms` via `fetch('/status')`.
- **Responsive Design:** CSS Grid (`grid-template-columns: 1fr 1fr` collapsing to `1fr` below `700px`; `auto-fill, minmax(...)` for multi-camera and evidence history grids).
- **User Interaction:** Click/drag-drop upload, live angle-photo append, mode dropdown, Deep Scan toggle, IP camera connect/disconnect, add/remove multi-cameras (with `confirm()` prompt), reset button, evidence full-image open & download.

## 4.3 Backend Development

- **Backend Framework:** Flask `2.3.3` with `flask-cors` `6.0.2` (`CORS(app)`).
- **API Architecture:** RESTful JSON endpoints + multipart upload endpoints + MJPEG streaming endpoints + static file serving routes.
- **Business Logic:** Implemented directly inside route handlers and helper functions in `app.py` (`open_device_camera`, `get_camera`, `draw_face_inset`, `save_evidence_image`, `clear_evidence_state`, `_process_uploaded_photos`, `generate_frames`, `generate_multi_frames`, `create_waiting_frame`, `create_no_camera_frame`).
- **Service Layer:** Vision inference is separated into `face_recognition_module.py`. Database helper exists in `database.py` (unused by `app.py`). Background feed monitor exists in `video_processor.py` (unused & broken import).
- **Background Jobs:** None in `app.py` (each connected MJPEG client runs in a Werkzeug request thread because `threaded=True`). `video_processor.py` defines `start_continuous_monitoring()` using a daemon thread, currently unusable.
- **Authentication:** Not Implemented.
- **Authorization:** Not Implemented.
- **Validation:** Checks missing/empty files, image decodability (`cv2.imread`), presence of a detectable face, valid mode (`strict`/`balanced`/`high_recall`), non-empty camera URLs, live camera open + frame read before switching, and camera ID existence. Filename sanitized via `os.path.basename()`. Missing: file size cap, MIME/extension allowlist, URL scheme allowlist.
- **Error Handling:** Returns JSON `{'error': ...}` with HTTP `400`, `404`, or `500`. Video loop catches exceptions and falls back to Haar Cascade. Stream generators pause briefly on failed reads.

## 4.4 Database

- **Database Type:** Relational embedded file database (SQLite 3) — **decoupled from `app.py`**, used only by `database.py` / `test.py` / `video_processor.py`.
- **Database Engine:** Python stdlib `sqlite3` (`people.db`, 16,384 bytes).
- **Database Schema (verified directly from `people.db` via `sqlite_master`):**
  - `people`:
    ```sql
    CREATE TABLE people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        photo_path TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ```
  - `detections`:
    ```sql
    CREATE TABLE detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id INTEGER,
        camera_location TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (person_id) REFERENCES people (id)
    )
    ```
  - Internal: `sqlite_sequence(name, seq)`
- **Tables & Current Row Counts:** `people` (`1` row: `(1, 'Test Person', 'test_photo.jpg', '2026-01-04 15:56:59')`), `detections` (`1` row: `(1, 1, 'Test Camera', '2026-01-04 15:56:59')`).
- **Relationships:** One-to-many logical foreign key `detections.person_id → people.id` (note: `PRAGMA foreign_keys = ON` is not set in `database.py`, so SQLite does not enforce FK constraints by default).
- **Indexes:** Primary key implicit indexes only; no explicit secondary indexes (e.g., on `detections.person_id` or `detections.timestamp`).
- **Stored Procedures:** None (SQLite does not support stored procedures).
- **Migrations:** None (`CREATE TABLE IF NOT EXISTS` in `Database.init_db()`).
- **Data Security:** Plaintext unencrypted SQLite file; parameterized SQL queries (`?` placeholders) prevent SQL injection.

## 4.5 API Documentation

All routes verified directly from `app.app.url_map`:

| API Endpoint | Method | Purpose | Authentication | Status |
|---|---|---|---|---|
| `/` | `GET` | Serve `templates/index.html` web UI | None | **IMPLEMENTED** (tested `200`) |
| `/upload` | `POST` | Upload 1+ target photo(s), build 4-variant embedding bank, clear session evidence, activate camera | None | **IMPLEMENTED** (tested `200` live) |
| `/add_reference` | `POST` | Append additional angle/lighting photo(s) to current target bank without resetting camera | None | **IMPLEMENTED** (untested live via HTTP) |
| `/set_settings` | `POST` | Set `mode` (`strict`/`balanced`/`high_recall`) and `crowd_deep_scan` (`bool`) | None | **IMPLEMENTED** (tested `200` live) |
| `/set_ip_camera` | `POST` | Validate and switch main stream to IP/RTSP/HTTP URL, or clear URL to return to local webcam | None | **IMPLEMENTED** (untested live w/ RTSP) |
| `/add_camera` | `POST` | Connect and register an additional camera stream in `multi_cameras` | None | **IMPLEMENTED** (untested live w/ RTSP) |
| `/remove_camera/<cam_id>` | `POST` | Release and delete a registered multi-camera stream | None | **IMPLEMENTED** (untested live) |
| `/list_cameras` | `GET` | Return JSON list of connected multi-cameras | None | **IMPLEMENTED** (tested `200` live) |
| `/video_feed` | `GET` | MJPEG multipart live stream for primary camera with crowd detection overlay | None | **IMPLEMENTED** (tested `200` live) |
| `/video_feed/<cam_id>` | `GET` | MJPEG multipart live stream for specific registered multi-camera | None | **IMPLEMENTED** (untested live w/ RTSP) |
| `/status` | `GET` | Return JSON state (`active`, `image_found`, `detected_faces`, `mode`, `threshold`, `crowd_deep_scan`, `reference_images`, `evidence_*`, `using_ip_camera`, `match_score`, `multi_camera_count`) | None | **IMPLEMENTED** (tested `200` live) |
| `/evidence` | `GET` | Return JSON list of saved images in `detected_images/` sorted newest first | None | **IMPLEMENTED** (tested `200` live) |
| `/detected_images/<filename>` | `GET` | Serve saved evidence image via `send_from_directory` | None | **IMPLEMENTED** (tested `200` live) |
| `/uploads/<filename>` | `GET` | Serve uploaded reference photo via `send_from_directory` | None | **IMPLEMENTED** (tested `200` live) |
| `/reset` | `POST` | Stop camera, clear reference bank & session evidence state, release `cv2.VideoCapture` | None | **IMPLEMENTED** (untested post-upgrade) |
| `/static/<path:filename>` | `GET` | Flask default static file endpoint (no `static/` folder currently exists) | None | Flask built-in |

## 4.6 Third-Party Integrations

| Service | Purpose | Integration Method | Status |
|---|---|---|---|
| **OpenCV Zoo (GitHub)** | Pretrained YuNet & SFace ONNX model downloads | `urllib.request.urlretrieve` in `download_models.py` | **IMPLEMENTED** (models already present locally) |
| **Google Fonts (`Inter`)** | UI typography | `<link href="https://fonts.googleapis.com/css2?...">` in `templates/index.html` | **IMPLEMENTED** (requires internet; falls back gracefully offline) |
| **Local / IP Cameras (RTSP/HTTP/USB)** | Live video capture source | `cv2.VideoCapture` (`CAP_DSHOW` for local Windows webcam, default for URLs) | **IMPLEMENTED** (USB webcam verified; RTSP unverified) |

## 4.7 Software Features

| Feature | Description | Implementation Details | Status |
|---|---|---|---|
| Multi-photo target upload | Accepts 1 or more photos of target person and registers them | `POST /upload` + `FaceRecognition.get_reference_embeddings()` | **IMPLEMENTED** |
| Live angle/lighting photo append | Adds extra target photos without stopping camera | `POST /add_reference` + UI button `+ Add Angle / Lighting Photo` | **IMPLEMENTED** (code complete; HTTP untested) |
| Multi-condition crowd detection | Raw + CLAHE + 2×2 overlapping tiles + `±20°` rotation + NMS deduplication | `FaceRecognition.detect_crowd_faces()` | **IMPLEMENTED** (verified on transformed frames) |
| Selectable match threshold mode | Live switch between Strict (`0.45`), Balanced (`0.38`), High Recall (`0.33`) | `MATCH_MODES`, `POST /set_settings`, `#matchMode` | **IMPLEMENTED** (verified live) |
| 2-frame temporal confirmation | Reduces 1-frame false alarms in crowds (instant if `score >= thr + 0.10`) | `CONFIRM_FRAMES_REQUIRED = 2` in stream generators | **IMPLEMENTED** |
| Single-shot HD evidence capture | Saves strictly 1 clean `1280×720` JPEG (q95) per session with zoomed `MATCHED FACE` inset | `save_evidence_image()` + `draw_face_inset()` under `evidence_lock` | **IMPLEMENTED** (verified live: `detected_d895e6bb_1797948014.jpg`) |
| Evidence history & download UI | Displays latest match metadata, full-image view, download link, and saved history grid | `GET /evidence`, `GET /detected_images/<filename>`, `templates/index.html` | **IMPLEMENTED** (verified live) |
| Thread-safe camera & AI inference | Prevents MSMF/YuNet multi-stream race corruption | `camera_lock`, `evidence_lock`, `FaceRecognition._lock` | **IMPLEMENTED** (verified w/ 4-thread stress test) |
| Local HD webcam capture (`1280×720`) | Opens Windows webcam via DirectShow at 720p, `BUFFERSIZE=1` | `open_device_camera()` | **IMPLEMENTED** (verified live) |
| IP camera switching | Switches primary feed to RTSP/HTTP camera with validation & fallback | `POST /set_ip_camera` | **UNVERIFIED** (no RTSP camera tested) |
| Multi-camera server grid | Connects multiple IP streams concurrently with independent MJPEG feeds | `/add_camera`, `/remove_camera/<cam_id>`, `/list_cameras`, `/video_feed/<cam_id>` | **UNVERIFIED** (no RTSP streams tested) |
| Haar Cascade fallback | Basic face detection if `FaceRecognition` fails to load or errors | `cv2.CascadeClassifier` in `app.py` | **IMPLEMENTED** (untested failure path) |
| SQLite person & detection tracking | Stores named people and last-seen detections | `database.py` + `people.db` | **PARTIALLY IMPLEMENTED** (decoupled from `app.py`) |
| Continuous background monitoring | Periodic threaded scanning of registered feeds | `video_processor.py` | **NOT IMPLEMENTED / BROKEN** (`ImportError` on `FACE_RECOGNITION_AVAILABLE`) |
| Authentication / multi-user access | Login, roles, session control | Not present | **NOT IMPLEMENTED** |

---

# PART 5: COMPLETE REPOSITORY ANALYSIS

## 5.1 Repository Information

- **Repository Name:** `camera` (local workspace directory: `c:\Users\gowin\Desktop\camera`)
- **Repository URL:** Not Available (not a Git repository)
- **Default Branch:** Not Available (not a Git repository)
- **Total Modules:** `7` Python files (`app.py`, `face_recognition_module.py`, `database.py`, `video_processor.py`, `download_models.py`, `check_cv2.py`, `test.py`) + `1` HTML template (`templates/index.html`)
- **Main Entry Point:** `app.py` (`python app.py` runs port `5000` with `debug=True`; verified in this session with `debug=False` on port `5001` due to an external copy occupying port `5000`)
- **Project Structure:** Flat root-level Python modules with subdirectories for models, templates, uploads, detected evidence, extracted faces, virtual environment, and Copilot instructions.

## 5.2 Folder Structure

```text
camera/
├── .github/
│   └── copilot-instructions.md       # Workspace instructions / scaffolding checklist (30 lines)
├── .venv/                            # Local Python 3.13.14 virtual environment (excluded from inspection)
├── __pycache__/                      # Python bytecode cache (excluded from inspection)
├── detected_images/                  # 20 saved JPEG evidence captures (~2.14 MB total)
├── extracted_faces/                  # Empty folder (0 files); legacy/planned face crop output
├── models/
│   ├── face_detection_yunet_2023mar.onnx   # YuNet ONNX face detector (232,589 bytes)
│   └── face_recognition_sface_2021dec.onnx # SFace ONNX face recognizer (38,696,353 bytes)
├── templates/
│   └── index.html                    # Single-page web UI (963 lines)
├── uploads/                          # 19 uploaded target/test photos (~2.35 MB total)
├── app.py                            # Main Flask web server & streaming pipeline (768 lines)
├── check_cv2.py                      # Quick OpenCV FaceDetectorYN/FaceRecognizerSF check (9 lines)
├── database.py                       # Standalone SQLite helper class (87 lines; unused by app.py)
├── download_models.py                # OpenCV Zoo ONNX downloader script (23 lines)
├── face_recognition_module.py        # Thread-safe YuNet+SFace crowd recognition engine (312 lines)
├── people.db                         # SQLite 3 database (16,384 bytes; 1 test person, 1 test detection)
├── README.md                         # Project documentation (125 lines; partly outdated)
├── requirements.txt                  # Pinned Python dependencies (5 lines; drifted from .venv)
├── test.py                           # Legacy test script (71 lines; currently broken)
└── video_processor.py                # Legacy multi-feed processor (131 lines; broken import)
```

*(Supporting dossier documents generated in this task are also saved in the repository root — see summary after completion.)*

## 5.3 Important Source Files

| File Path | Purpose | Main Functions / Classes |
|---|---|---|
| `app.py` | Main Flask server, camera manager, MJPEG generators, crowd settings, single-shot HD evidence capture, REST APIs | `draw_face_inset`, `save_evidence_image`, `clear_evidence_state`, `open_device_camera`, `get_camera`, `generate_frames`, `generate_multi_frames`, `create_waiting_frame`, `create_no_camera_frame`, `_process_uploaded_photos`, Flask routes (`index`, `upload`, `add_reference`, `set_settings`, `set_ip_camera`, `add_camera`, `remove_camera`, `list_cameras`, `video_feed_multi`, `status`, `list_evidence`, `serve_detected`, `video_feed`, `reset`, `serve_upload`) |
| `face_recognition_module.py` | Thread-safe YuNet + SFace crowd-aware detection, preprocessing, augmentation, deduplication, and matching | `enhance_clahe`, `_rotate_image_with_matrix`, `_map_box_back`, `_box_overlap`, `FaceRecognition` (`_is_valid_face`, `_detect_raw_locked`, `_extract_feature_locked`, `_find_best_reference_face`, `get_reference_embeddings`, `get_embedding`, `get_all_embeddings`, `detect_crowd_faces`, `match_against_bank`, `compare`) |
| `templates/index.html` | Single-page UI with multi-photo upload, match mode & Deep Scan controls, live stream, evidence viewer/history, and multi-camera grid | JS functions: `renderRefThumbs`, `handleFiles`, `updateSettings`, `setIpCamera`, `addCamera`, `removeCamera`, `refreshMultiCameras`, `renderLatestEvidence`, `loadEvidenceHistory`, `resetSystem`, plus `300 ms` `/status` poller |
| `database.py` | Standalone SQLite persistence layer (decoupled from `app.py`) | `Database` (`init_db`, `add_person`, `get_person`, `get_all_people`, `add_detection`, `get_last_seen_location`, `get_recent_detections`) |
| `video_processor.py` | Legacy multi-feed threaded processor (broken import) | `VideoProcessor` (`add_camera_feed`, `process_live_feeds`, `_process_single_feed`, `_process_frame`, `check_live_cameras`, `start_continuous_monitoring`) |
| `download_models.py` | Downloads YuNet & SFace ONNX models from OpenCV Zoo | Top-level script using `urllib.request.urlretrieve` |
| `check_cv2.py` | Checks OpenCV version and availability of `FaceDetectorYN` & `FaceRecognizerSF` | Top-level script |
| `test.py` | Legacy smoke test (broken against current `face_recognition_module.py`) | `test_database`, `test_face_recognition`, `test_video_processor` |

## 5.4 Dependencies

- **Frontend Dependencies:** None installed (vanilla HTML/CSS/JS; external stylesheet link to Google Fonts `Inter`).
- **Backend Dependencies:**
  - `requirements.txt`: `flask==2.3.3`, `flask-cors==4.0.0`, `pillow==10.0.1`
  - Actual `.venv` (`pip list`, Python `3.13.14`): `Flask 2.3.3`, `flask-cors 6.0.2`, `Werkzeug 3.1.4`, `Jinja2 3.1.6`, `blinker 1.9.0`, `click 8.3.1`, `colorama 0.4.6`, `itsdangerous 2.2.0`, `MarkupSafe 3.0.3` (`pillow` is **not installed** in `.venv` and unused in `app.py`)
- **AI/ML Dependencies:**
  - `requirements.txt`: `opencv-python==4.8.1.78`, `numpy==1.24.3`
  - Actual `.venv`: `opencv-python 4.8.1.78`, `numpy 1.26.4`, `cmake 4.2.1` (likely installed while exploring `dlib`/`face_recognition` per `README.md`)
- **Database Dependencies:** Python standard library `sqlite3` (no external DB server or ORM).
- **Infrastructure Dependencies:** None (no Docker, Compose, Terraform, Gunicorn, Redis, Celery, or CI/CD files).

## 5.5 Configuration

- `requirements.txt`: Declares 5 pinned Python packages (**drifted** from `.venv` versions for `numpy` and `flask-cors`; `pillow` absent).
- `.github/copilot-instructions.md`: Workspace checklist for Copilot (no runtime configuration).
- **In-code constants (no `.env` or external config file):**
  - `app.py`: `UPLOAD_FOLDER = 'uploads'`, `DETECTED_FOLDER = 'detected_images'`, `MATCH_MODES = {'strict': 0.45, 'balanced': 0.38, 'high_recall': 0.33}`, `CONFIRM_FRAMES_REQUIRED = 2`, capture size `1280×720`, `BUFFERSIZE = 1`, `IMWRITE_JPEG_QUALITY = 95`, `host='0.0.0.0'`, `port=5000`, `debug=True`.
  - `face_recognition_module.py`: `detector_path`, `recognizer_path`, `score_threshold=0.55`, `nms_threshold=0.3`, `top_k=5000`, `min_face_size=20`, `cosine_threshold=0.38`, `l2_threshold=1.128`, CLAHE `clipLimit=2.2`, `tileGridSize=(8,8)`, rotation angles `(-20, 20)` live and `(-20, 20, 90, -90, 180)` reference fallback.
- **Secrets check:** Regex scan across all source files and `templates/index.html` returned **0 matches** for API keys, passwords, tokens, bearer strings, or private keys.

---

# PART 6: INNOVATION & UNIQUENESS

## 6.1 Innovation

- **What is technically innovative (practical engineering innovation, not new neural architecture):**
  1. **Multi-condition crowd detection & fusion on CPU:** Combines raw detection, LAB-channel CLAHE recovery, periodic 2×2 overlapping tile scanning (`60%×60%`), and periodic `±20°` rotation passes with inverse affine projection and IoU/IoMin cross-pass NMS deduplication — running purely on CPU using lightweight OpenCV ONNX models.
  2. **4-variant reference embedding bank + multi-photo enrollment:** Automatically expands each target photo into `original`, `flipped`, `CLAHE`, and `CLAHE flipped` embeddings, with rotation fallbacks (`±20°`, `±90°`, `180°`) and live `/add_reference` appending so a single user can add angles/lighting variants mid-scan without dropping the stream.
  3. **False-positive-resistant single-shot HD evidence capture with zoomed face inset:** Saves strictly **one** uncluttered `1280×720` JPEG (quality `95`) per confirmed match session, built from an untouched `raw_frame` copy, automatically embedding a smart-positioned square `MATCHED FACE` close-up inset (auto-relocating to top-left if the face is in top-right) plus full camera/time/score/face-count footer.
  4. **Concurrent OpenCV DNN thread-safety hardening:** Explicitly locks both `VideoCapture` and YuNet/SFace DNN objects across Flask request threads, resolving real-world corruption observed when overlapping MJPEG requests hit the server.
- **What makes the solution different?**
  Instead of relying on a single-pass cloud API or brittle `dlib` installation, it integrates offline ONNX inference, lighting/pose/scale robustness, single-shot dual-context evidence (full scene + close-up inset), and live threshold control in a compact zero-cost local app.
- **What original ideas were introduced?**
  Needs Verification regarding which ideas originated independently with the project owner versus collaborative AI assistance (documented clearly: the `2026-12-22` enhancements were implemented collaboratively during this session at the user's request).
- **What existing processes are improved?**
  Manual CCTV review, brittle backlit/distant face detection, duplicate snapshot flooding, and cluttered/low-res evidence frames.
- **What is the core technical differentiator?**
  Practical **crowd-resilient preprocessing + multi-variant matching + single-shot HD inset evidence** packaged for local CPU execution with zero external API fees.

## 6.2 Comparison with Existing Solutions

| Existing Solution | Limitation | Our Approach | Advantage |
|---|---|---|---|
| **Basic Haar Cascade detector** | Poor accuracy on tilted, backlit, occluded, or small faces; no identity matching | Pretrained YuNet + SFace ONNX with CLAHE, tiling, rotation & embedding bank (Haar kept only as fallback) | True identity verification with much stronger real-world tolerance |
| **`dlib` / `face_recognition` setups** | Hard to compile on Windows (CMake/Visual C++ issues noted in `README.md`) | Pure `opencv-python` ONNX inference (`FaceDetectorYN` + `FaceRecognizerSF`) | Plug-and-play install on Windows with zero C++ build step |
| **Cloud face-recognition APIs** *(general industry category)* | Recurring per-frame cost, network latency, internet dependency, external biometric privacy risk | 100% local CPU inference on downloaded ONNX weights | Zero API cost, offline capable, video stays on local machine |
| **Continuous/interval snapshot loggers** | Flood disk with near-duplicate images (e.g., 6 files in 30 s with 5 s cooldown) | Strictly single-shot lock-guarded session capture (`evidence_image is not None`) | One clean, verifiable record per search session |
| **Raw-overlay screenshot saving** | Low `640×480` frames cluttered with red `No Match` boxes and banners | Clean `raw_frame` copy at `1280×720` (JPEG q95) + single green box + zoomed `MATCHED FACE` inset + footer | Preserves both crowd context and crisp face detail |

## 6.3 Research & Exploration

- **Technologies independently explored:** Needs Verification (project owner confirmation required). Technologies evidenced in the workspace include OpenCV Zoo YuNet & SFace ONNX, Flask MJPEG streaming, RTSP multi-camera handling, SQLite, LAB CLAHE, and `cmake` (suggesting prior exploration of `dlib`/`face_recognition`!).
- **Research papers studied:** Not Available (no papers or bibliography exist in the repository).
- **Existing solutions investigated:** `README.md` references `face-recognition` (`dlib`) and Haar Cascade fallback; `.venv` contains `cmake`, consistent with attempted/explored CMake-based builds.
- **Experiments conducted (verified in `2026-12-22` session):**
  - OpenCV backend comparison (`ANY` vs `DSHOW` vs `MSMF` on index `0`, `1`, `2`).
  - Webcam resolution probe (`640×480`, `1280×720`, `1920×1080` → hardware capped at `1280×720 @ 30 FPS`).
  - Backlit frame detection comparison: RAW (`0` faces) vs GAMMA 1.5 (`0` faces) vs CLAHE (`1` face at `0.917`).
  - Cooldown (`5 s`) vs single-shot capture comparison.
  - 8-part crowd recognition test suite (backlit, 40% dark, flipped, `+20°` tilt, 3 small distant faces in `1280×720`, 90° rotated upload, zoom inset evidence, 4-thread concurrency).
- **Technical discoveries:**
  1. `cv2.FaceDetectorYN` and `cv2.VideoCapture` shared across Flask MJPEG threads produce severe output corruption and MSMF `-1072873821` errors unless explicitly locked.
  2. LAB-channel CLAHE drastically restores backlit face detection where raw and gamma-corrected frames failed.
  3. On Windows, DirectShow (`CAP_DSHOW`) opened the HP Wide Vision HD Camera cleanly at `1280×720`, while MSMF showed instability.
- **New concepts explored:** Multi-pass NMS fusion (IoU + IoMin), inverse affine bounding-box projection, flip/CLAHE test-time augmentation, temporal confirmation gating.

---

# PART 7: REAL-WORLD IMPACT

## 7.1 Practical Applications

- **Target Industry:** Campus/venue security, event management, public safety prototyping, retail analytics, academic computer vision research.
- **Target Audience:** Security personnel, event coordinators, small organizations needing low-cost local search prototypes without cloud subscriptions.
- **Real-world Use Cases:** *(Potential — not deployed in production)*
  - Searching live entrance/corridor cameras for a reported missing child or attendee at a crowded event.
  - Multi-camera IP/RTSP monitoring for authorized/watchlisted individuals (subject to law and consent).
  - Academic demonstration of real-time face detection, lighting normalization, and multi-thread video serving.
- **Business Applications:** *(Potential)* Local-first security monitoring tool with no ongoing API fees.
- **Social Applications:** *(Potential)* Assisting reunification of lost individuals in crowded public venues (events, stations, campuses) when used ethically with explicit legal authorization.

## 7.2 Impact Analysis

- **Time saved:** Potential benefit (unmeasured — no controlled comparison against manual human review was conducted).
- **Cost reduction:** Potential benefit — avoids cloud per-request face API fees by running pretrained ONNX models locally on existing CPU hardware. (Exact dollar savings: `Not Available`.)
- **Productivity improvement:** Potential benefit — single-shot evidence capture with metadata bar eliminates manually sorting through duplicate snapshots or scanning continuous live video.
- **Accuracy improvement (measured within limited single-subject workspace experiments only):**
  - On backlit test capture `detected_a5f62860_1797947565.jpg`: face detection improved from `0` faces (raw YuNet at `0.55`/`0.70`) to `1` face at `0.917` confidence (CLAHE).
  - Evidence clutter reduced from hundreds of corrupted red boxes (`detected_4a4f0eff_1797947294.jpg`) to `1` clean target box + `MATCHED FACE` inset (`detected_d895e6bb_1797948014.jpg`).
  - Duplicate saves dropped from `6` files in `30 s` (with 5 s cooldown) to `1` file per session.
  - **Important caveat:** Formal multi-identity FAR/FRR/precision/recall metrics have **not** been measured.
- **Accessibility improvement:** Potential benefit — runs in any browser on local hardware without GPU, cloud accounts, or C++ compilation.
- **Operational benefits:** Offline-capable inference, instant photo download from UI, live threshold tuning (`Strict`/`Balanced`/`High Recall`).

## 7.3 Scalability

- **Expected user capacity:** Designed for `1` local operator (single-process Flask dev server with global `camera_state`). Not designed for concurrent multi-user searches.
- **Infrastructure requirements:** Standard x86-64 PC with CPU, ~40 MB model storage, webcam or network IP camera(s), Python 3.13 + OpenCV 4.8.1.
- **Performance considerations (measured):**
  - Single-pass `1280×720` detection: `~62.6 ms/frame` (`~16 FPS` on blank/simple frame).
  - Tiled 4-pass `1280×720` crowd scan (3 small targets): `~224.6 ms/frame` (`~4.5 FPS`).
  - Because `self._lock` serializes all inference across every camera stream, adding `N` active cameras divides per-camera FPS roughly by `N`.
- **Horizontal scalability:** Not currently supported (in-memory global `camera_state`, `multi_cameras`, and local filesystem storage prevent multi-worker / multi-instance sharing without external Redis/DB/object storage).
- **Vertical scalability:** Moderate — faster CPU cores help single-camera latency, though GPU execution (`CUDA`/`OpenVINO`/ONNX Runtime) is not configured.
- **Future expansion:** Decouple inference into per-camera worker processes with GPU/ONNX Runtime, persist state in PostgreSQL/SQLite + Redis, and add WebRTC streaming.

---

# PART 8: INDIVIDUAL CONTRIBUTION

**Important: This section requires personal confirmation by the project owner. No personal achievements are inferred or fabricated from repository contents.**

## 8.1 Independent Initiative

- **How did I identify the problem?** Needs Verification (project owner confirmation required).
- **What motivated me to build this project?** Needs Verification.
- **Did I initiate the idea independently?** Needs Verification.
- **What did I explore beyond my academic curriculum?** Needs Verification.

## 8.2 Personal Technical Contribution

| Component | My Contribution | Evidence | Ownership |
|---|---|---|---|
| `app.py` (original Flask web app & multi-camera skeleton) | Needs Verification | File timestamps (`2026-01-04` to `2026-01-27`) | Needs Verification |
| `face_recognition_module.py` (original YuNet/SFace wrapper) | Needs Verification | File created/modified `2026-01-27`; ONNX models downloaded `2026-01-27` | Needs Verification |
| `database.py`, `video_processor.py`, `test.py`, `README.md` | Needs Verification | File timestamps `2026-01-04`; `.github/copilot-instructions.md` checklist present | Needs Verification |
| `templates/index.html` (original UI) | Needs Verification | File timestamp `2026-01-04` / `2026-01-27` | Needs Verification |
| `2026-12-22` upgrades (evidence capture, single-shot lock, HD DSHOW, YuNet thread lock, CLAHE/tiling/rotation crowd mode, zoomed face inset, dossier) | Prompted/directed by user; implemented with Antigravity AI coding assistant during `2026-12-22` session | Workspace files & verified test logs (`2026-12-22`) | Collaborative (User direction + AI assistant implementation) |

## 8.3 Independent Learning

- **Programming languages independently learned:** Needs Verification.
- **AI technologies explored:** Needs Verification.
- **Frameworks independently studied:** Needs Verification.
- **New tools explored:** Needs Verification.
- **Technical concepts learned:** Needs Verification.
- **Research undertaken:** Needs Verification.

## 8.4 Problem-Solving

*(Only repository- and session-verified technical problems are documented; personal attribution requires owner confirmation.)*

- **Major technical challenges:**
  1. Corrupted overlapping red `No Match` boxes and MSMF read error (`-1072873821`) during live video upload/reload (`detected_4a4f0eff_1797947294.jpg`).
  2. Duplicate evidence images (`6` saved in `30 s`) under the initial 5-second cooldown.
  3. Blurry/low-res `640×480` frames with cluttered live overlays baked into evidence.
  4. Backlit face missed completely (`0` detections) by raw YuNet at `0.55`/`0.70`.
  5. Small/distant and tilted faces in crowded scenes.
- **Root causes:**
  1. Shared un-locked `cv2.VideoCapture` and `cv2.FaceDetectorYN` accessed concurrently across two `/video_feed` threads and `/upload`.
  2. Time-based cooldown rather than session-level single-shot locking.
  3. Default OpenCV camera resolution (`640×480`) and copying frame after drawing live overlays.
  4. Strong background lighting collapsing facial luminance contrast in raw BGR input.
  5. `40` px minimum face size and single upright full-frame inference pass.
- **Solutions implemented:**
  1. Added `camera_lock`, `FaceRecognition._lock`, copied output arrays, and switched local Windows webcam to `cv2.CAP_DSHOW`.
  2. Replaced cooldown with `if camera_state['evidence_image'] is not None: return None` under `evidence_lock`.
  3. Upgraded local webcam to `1280×720` (`BUFFERSIZE=1`), saved untouched `raw_frame` with JPEG quality `95`, clean single green box + zoomed `MATCHED FACE` inset.
  4. Added LAB-channel CLAHE (`clipLimit=2.2`, `tileGridSize=(8,8)`) detection & embedding pass.
  5. Lowered `min_face_size` to `20`, added 2×2 overlapping tile scan (every 3rd frame), `±20°` rotation scan (every 6th frame), IoU/IoMin NMS, 4-variant embedding bank, multi-photo upload, and 2-frame confirmation.
- **Alternative approaches evaluated:**
  - Global gamma brightening (`gamma=1.5`) — tested on backlit frame and produced `0` detections (rejected in favor of CLAHE).
  - 5-second cooldown for evidence capture — tested live, produced duplicates (rejected in favor of single-shot capture).
  - System Python `3.14` / OpenCV `5.0.0` — emitted DNN target warnings (`.venv` OpenCV `4.8.1` used instead).
- **Lessons learned:** Needs Verification from project owner (engineering takeaway from testing: thread safety on OpenCV DNN/VideoCapture handles and lighting preprocessing are critical for reliable real-time video apps).

## 8.5 Individual Achievements

- **Independently developed modules:** Needs Verification.
- **Original implementations:** Needs Verification.
- **Research contributions:** Needs Verification.
- **Technical improvements:** Needs Verification (note `2026-12-22` upgrades were co-developed with Antigravity assistant).
- **Experiments:** Needs Verification (session experiments listed in Section 6.3).
- **Demonstrable achievements:** Working local prototype running on `http://127.0.0.1:5001` with verified HD single-shot evidence capture (`detected_d895e6bb_1797948014.jpg`).

---

# PART 9: TESTING & VALIDATION

## 9.1 Testing

- **Unit Testing:** Ad-hoc inline Python verification scripts executed in `.venv` (no `pytest`/`unittest` suite committed to the repo). Note: existing `test.py` is **broken/stale** (fails importing `FACE_RECOGNITION_AVAILABLE` via `video_processor.py` and calls removed `extract_faces_from_image()`).
- **Integration Testing:** Verified end-to-end camera open (`DSHOW` `1280×720`), single-shot evidence saving + `detected_images/` persistence, multi-thread `FaceRecognition` safety, and live user upload → webcam match → single HD evidence capture with zoomed inset (`detected_d895e6bb_1797948014.jpg`).
- **API Testing:** Live HTTP requests verified against `http://127.0.0.1:5001`: `GET /`, `GET /status`, `GET /evidence`, `GET /detected_images/<file>`, `POST /set_settings`, and user-triggered `POST /upload`, `GET /uploads/<file>`, `GET /list_cameras`, `GET /video_feed`.
- **Functional Testing:** Tested live camera recognition with partial phone occlusion and strong backlighting (`detected_d895e6bb_1797948014.jpg`, score `0.44`).
- **Performance Testing:** Benchmarked YuNet/SFace inference latencies on `1280×720` frames (single pass & 4-tile pass) and camera resolution/FPS negotiation.
- **Security Testing:** Static regex scan for hardcoded secrets (`0` findings). Static code review identified missing auth, open CORS, `debug=True` default, `innerHTML` XSS vector in `refreshMultiCameras()`, unvalidated camera URLs, and lack of upload size limit. No dynamic penetration testing performed.
- **User Acceptance Testing:** Informal interactive testing by the user during `2026-12-22` session (flagged duplicate captures, image clarity, and crowd requirements; final acceptance after crowd upgrade: `Needs Verification`).

## 9.2 Results

| Test / Metric | Methodology | Expected Result | Actual Result |
|---|---|---|---|
| Hardware camera check | `Get-PnpDevice` + OpenCV capture (`index=0..2`, `ANY`/`DSHOW`/`MSMF`) | Camera opens and reads non-black live frame | **PASS**: `HP Wide Vision HD Camera` (`OK`), `DSHOW` opened `index=0`, initial `480×640×3` mean BGR `[109.4, 114.0, 123.5]`, std `67.34`; `MSMF` failed on `index=0` in initial probe; indices `1,2` closed |
| Webcam HD resolution probe | `cap.set(width, height)` for 480p, 720p, 1080p | Identify max supported hardware resolution | `640×480` → `640×480`; `1280×720` → **`1280×720 @ 30 FPS`** (`buf=1`); `1920×1080` → capped at `1280×720` |
| Backlit detection (RAW vs GAMMA vs CLAHE) | Ran YuNet (`0.55`, `min=20`) on `detected_a5f62860_1797947565.jpg` | Find best lighting recovery method | RAW: `0` faces (`91.1 ms`); GAMMA 1.5: `0` faces (`76.5 ms`); **CLAHE: `1` face, score `0.917` (`135.6 ms`)** |
| Single-shot evidence logic | `save_evidence_image()` called twice + `clear_evidence_state()` + save again | First call saves 1 JPEG; repeats return `None`; clear re-enables | **PASS**: Cam A saved `1`, repeat Cam A/B returned `None`, post-clear saved `1` (temp files removed) |
| 4-thread YuNet concurrency test | 4 threads × 5 calls on mixed sizes (`640×480`, `1280×720`, `800×600`, `960×540`) | Zero errors, no corrupted box explosion | **PASS**: `errors=[]`, face counts `{0, 1}` |
| Reference bank + `90°` upload | `get_reference_embeddings()` on normal and 90°-rotated frame | Return 4 embeddings in both orientations | **PASS**: 4 embeddings returned for both |
| Transformed crowd test suite (same subject) | `detect_crowd_faces()` + `match_against_bank()` (`thr=0.38`) on backlit, 40% dark, flipped, `+20°` tilt | Match target under every condition | **PASS**: backlit `0.896`, 40% dark `0.846`, flipped `0.903`, `+20°` tilt `0.861` |
| Distant 3-person synthetic crowd | Three `260×146` copies (`~40×48` px faces) on `1280×720` canvas w/ tiles | Detect & match all 3 distant target faces | **PASS**: `dets=4`, `matched=3`, `224.6 ms` (4th det = tiny background wall photo inside source crop) |
| Evidence zoomed inset test | `save_evidence_image()` on `1280×720` frame w/ box | Valid `1280×720` JPEG, single save | **PASS** (temp file removed) |
| Live HTTP endpoints (`:5001`) | `Invoke-WebRequest` / `Invoke-RestMethod` | `200 OK` and valid JSON schemas | **PASS**: `GET /` `200` (`34,944 B`), `GET /status` `200`, `GET /evidence` `200`, `GET /detected_images/...` `200` (`image/jpeg`), `POST /set_settings` switched `strict (0.45)` ↔ `balanced (0.38)` |
| Live user webcam match post-upgrade | User uploaded photo at `19:30:08` and appeared in front of webcam w/ phone occlusion | Single clean `1280×720` evidence w/ face inset | **PASS**: 1 file created ([detected_d895e6bb_1797948014.jpg](file:///c:/Users/gowin/Desktop/camera/detected_images/detected_d895e6bb_1797948014.jpg)), score `0.44`, `Faces: 1`, clean inset & footer |
| `video_processor.py` import check | `import video_processor` in `.venv` | Import cleanly | **FAIL (known bug)**: `ImportError: cannot import name 'FACE_RECOGNITION_AVAILABLE' from 'face_recognition_module'` |
| `GET /favicon.ico` | Observed in `task-127.log` | Optional icon | `404` (cosmetic only) |
| Multi-identity FAR/FRR crowd test | Not yet run | Measure false positive rate on diverse strangers | **NOT TESTED** |
| Real RTSP / multi-camera test | Not yet run | Verify IP camera switching & grid | **NOT TESTED** |

## 9.3 Limitations

- **Current limitations:**
  - Extreme side profiles (`~90°`), heavy facial occlusion (masks/hands covering eyes + nose), and severe motion blur still degrade 2D YuNet/SFace accuracy.
  - Only **one** target identity can be searched at a time in `app.py` (though multiple photos of that same target are supported).
  - Running `Crowd Deep Scan` with tiling + rotation on CPU reduces throughput (`~4.5 FPS` with tiles) and shares one global lock across all cameras.
  - Single-shot capture stops saving further matches until `Reset` or a new `/upload` (by design per user requirement; does not automatically re-capture if the target leaves and re-enters later).
  - No persistent search history database in `app.py` (restarting the server clears active target embeddings and metadata, leaving raw JPEGs only).
  - No formal multi-person false-positive benchmark (4-variant reference bank + lowered `high_recall=0.33` threshold can raise false positives in very large crowds if not tuned to `strict=0.45` with multiple target photos).
- **Known bugs:**
  1. `video_processor.py` fails to import (`ImportError: cannot import name 'FACE_RECOGNITION_AVAILABLE' from 'face_recognition_module'`).
  2. `test.py` fails (imports broken `video_processor.py` and calls non-existent `FaceRecognition.extract_faces_from_image`).
  3. `templates/index.html` (`refreshMultiCameras`) inserts `cam.name` via `innerHTML` without HTML escaping (potential stored XSS).
  4. `app.py` defaults to `debug=True` on `0.0.0.0:5000` (unsafe outside local trusted testing).
  5. `requirements.txt` has drifted from `.venv` (`numpy==1.24.3` vs `1.26.4`, `flask-cors==4.0.0` vs `6.0.2`, `pillow==10.0.1` missing from `.venv`).
  6. `README.md` is outdated (documents `dlib`/`face_recognition`, `/extract_faces`, `/add_person`).
  7. Minor: `GET /favicon.ico` returns `404`.
  8. External port conflict noticed during session: another folder copy (`C:\Users\gowin\Desktop\camera - Copy - Copy - Copy\app.py`) was already running on port `5000`.
- **Incomplete modules:** `database.py` (unconnected), `video_processor.py` (broken), `extracted_faces/` (empty), multi-camera RTSP testing (unverified).
- **Performance constraints:** CPU-only inference, single shared `self._lock`, MJPEG streaming (no H.264/WebRTC compression).
- **Unresolved challenges:** Multi-target simultaneous search, long-term re-identification across clothes/back-view (no person Re-ID model), real-world crowded venue calibration.

---

# PART 10: DEPLOYMENT & INFRASTRUCTURE

## 10.1 Deployment

- **Hosting Platform:** Local Windows machine only (not hosted externally).
- **Cloud Provider:** None.
- **Docker:** Not Implemented (no `Dockerfile` or `docker-compose.yml`).
- **Kubernetes:** Not Implemented.
- **CI/CD:** Not Implemented (no GitHub Actions workflows in `.github/`).
- **Domain:** Not Available (`127.0.0.1` / LAN IP `192.168.2.144`).
- **SSL:** Not Implemented (plain HTTP).
- **Production Status:** **Prototype / Local Development Only** (uses Flask development server).

## 10.2 Infrastructure

- **Compute:** Local Windows host CPU (no GPU acceleration configured).
- **Storage:** Local filesystem (`models/` ~38.9 MB, `uploads/` ~2.35 MB, `detected_images/` ~2.14 MB, `people.db` 16 KB).
- **Database Hosting:** Local file (`people.db`, unused by `app.py`).
- **Networking:** Bound to `0.0.0.0:5001` in verification session (`0.0.0.0:5000` default in `app.py`). Accessible on localhost and local Wi-Fi/LAN.
- **Monitoring:** None (stdout/stderr logs only).
- **Logging:** Python `print()` statements to stdout (e.g., `[INIT]`, `[CAMERA]`, `[RECOGNITION]`, `[EVIDENCE]`, `[MULTI-CAM]`) + Werkzeug HTTP access log.
- **Backup:** None.

## 10.3 Security

- **Authentication security:** **None** — all endpoints are open without login.
- **Data protection:** Uploaded face photos (`uploads/`) and captured evidence (`detected_images/`) are stored unencrypted on local disk with no automatic retention/deletion policy.
- **API security:**
  - `CORS(app)` permits all origins.
  - No rate limiting, CSRF protection, or `MAX_CONTENT_LENGTH` upload cap.
  - `os.path.basename()` and `send_from_directory()` protect file paths against path traversal.
  - `cam.name` rendered via `innerHTML` in `refreshMultiCameras()` poses a stored XSS risk if untrusted names are submitted to `/add_camera`.
  - `/set_ip_camera` and `/add_camera` pass raw user-supplied URLs to `cv2.VideoCapture(url)` without protocol/host allowlisting (potential SSRF / local file probe risk).
  - `app.py` runs `debug=True` by default, exposing Werkzeug's interactive debugger if reachable on a network.
- **Encryption:** None (HTTP plaintext transport, unencrypted disk storage).
- **Access control:** None.
- **Privacy considerations:** Processes biometric facial data. Before any real-world/public deployment, legal authorization, consent/notice signage, strict access control, TLS, retention limits, and audit logging are mandatory. No hardcoded secrets/credentials exist in the codebase.

---

# PART 11: FUTURE SCOPE

## 11.1 Planned Enhancements

1. **Fix & integrate legacy modules (`database.py` + `video_processor.py` + `test.py`):** Repair `video_processor.py` imports, wire SQLite logging into `app.py` so matches persist across restarts, and replace stale `test.py` with automated `pytest` tests.
2. **Hardening & security:** Add authentication/RBAC, disable `debug=True` by default, add `MAX_CONTENT_LENGTH` + extension allowlist, escape `cam.name` (use DOM APIs), restrict CORS & camera URL schemes, and enable HTTPS for LAN/deployment.
3. **Performance & true multi-camera scaling:** Run per-camera worker threads/processes, skip redundant embedding extraction via lightweight face tracking (e.g., ByteTrack/KCF between YuNet passes), and enable ONNX Runtime / OpenVINO / CUDA acceleration.
4. **Multi-target watchlist search:** Support searching for multiple distinct named persons simultaneously (backed by `people.db`).
5. **Re-appearance capture mode (optional toggle) & alerts:** Allow toggling between single-shot per session vs once per separate appearance (re-arming after N seconds absent), plus optional audit notifications/webhooks.

## 11.2 Research Opportunities

- **Advanced AI integration:** Evaluate higher-accuracy face recognition backbones (e.g., ArcFace/InsightFace/AdaFace) and full-body Person Re-Identification (Re-ID) models to locate targets even when their face is turned away or masked.
- **New model exploration:** Benchmark lightweight face-quality assessment models (blur, illumination, yaw/pitch estimation) to automatically select the sharpest evidence frame rather than simply the first confirmed frame.
- **Performance improvements:** Quantized INT8 ONNX models, batched GPU inference, and WebRTC/H.264 video transport instead of MJPEG.
- **Additional use cases:** Crowded festival lost-and-found desk assistant, campus gate verification, retrospective search across recorded MP4/CCTV archives.
- **Product expansion:** Containerized Docker deployment, persistent audit trail with evidence hashes (SHA-256) for tamper-evident logging, and role-based web dashboard.

## 11.3 Long-Term Vision

Evolve from a single-operator local webcam prototype into a privacy-first, offline-capable, multi-camera search platform combining face recognition, full-body Re-ID, quality-aware single-shot evidence logging, tamper-evident audit trails, and strict access governance — suitable for authorized public-safety and venue-assistance deployments.

---

# PART 12: EVIDENCE & SUPPORTING MATERIALS

## 12.1 Screenshots

- **Homepage / Dashboard / Core Features / Results / Mobile Interface:** `Not Available` as saved UI screenshot files in the workspace (live UI is served at `http://127.0.0.1:5001` — capture browser screenshots manually before the presentation).
- **AI Interaction:** No LLM/chat AI interface exists.
- **Admin Interface:** Not Implemented.
- **Captured Evidence Output Images (actually saved in `detected_images/`):**
  - Latest upgraded crowd-mode capture: `detected_images/detected_d895e6bb_1797948014.jpg` (`1280×720`, 228,968 bytes, zoomed `MATCHED FACE` inset, score `0.44`, `Faces: 1`, partial phone occlusion + backlight).
  - Pre-upgrade clean 720p capture: `detected_images/detected_a5f62860_1797947565.jpg` (`1280×720`, 194,398 bytes, score `0.44`).
  - Historical before-fix bug artifact: `detected_images/detected_4a4f0eff_1797947294.jpg` (`640×480`, corrupted red-box race condition).
  - Historical cooldown duplicates: `detected_65375dad_1797947162.jpg` through `detected_98d698e3_1797947192.jpg` (`6` files in `30 s`).

## 12.2 Technical Evidence

- **GitHub Repository:** Not Available (local workspace only).
- **Source Code:** `app.py`, `face_recognition_module.py`, `templates/index.html`, `database.py`, `video_processor.py`, `download_models.py`, `check_cv2.py`, `test.py`.
- **Architecture Diagrams:** Embedded Mermaid diagrams in **Section 2.3** of this dossier.
- **API Documentation:** **Section 4.5** of this dossier (verified from `app.app.url_map`).
- **Database Schema:** **Section 4.4** of this dossier (verified from `people.db`).
- **Research Papers:** Not Available.
- **Demo Videos:** Not Available.
- **Deployment Links:** Local only (`http://127.0.0.1:5001`).

## 12.3 Demonstration

- **Demo Workflow:**
  1. Open `http://127.0.0.1:5001` in a browser (camera stays idle showing `Upload User Image to Start`).
  2. Upload 1 or more target photos (front/side/different lighting) via drag-and-drop or file picker.
  3. Optionally click **`+ Add Angle / Lighting Photo`** to expand the reference bank.
  4. Verify **`Match Mode`** (`Balanced (0.38)` default, switchable to `Strict (0.45)` or `High Recall (0.33)`) and **`Crowd Deep Scan`** (enabled).
  5. Stand/move in front of the camera (or test with multiple people, backlight, tilt, or distance).
  6. Observe live bounding boxes, similarity scores, `Faces in view` count, and **`IMAGE FOUND`** status after 2-frame confirmation (or instant strong match).
  7. Show the **Collected Evidence** panel displaying **exactly one** clean `1280×720` JPEG with the zoomed `MATCHED FACE` close-up inset, camera name, date, time, score, and face count — plus **Open Full Image** / **Download** and the history grid.
  8. Click **Reset** to clear session state and re-arm for a new search.
- **Main Use Case:** Locating a target person from uploaded photo(s) in a live multi-person camera feed and collecting one clear evidence photo.
- **Expected Output:** `IMAGE FOUND`, clean green box around target, `1` saved `1280×720` JPEG in `detected_images/` with zoomed inset and metadata footer.
- **Actual Output (verified live `2026-12-22 19:30:14`):** `detected_images/detected_d895e6bb_1797948014.jpg` created once, showing crisp `1280×720` backlit frame with partial phone occlusion, green target box `MATCH (0.44)`, top-right `MATCHED FACE` zoom inset, and footer `Device Camera | 2026-12-22 19:30:14 | Score: 0.44 | Faces: 1`.

---

# PART 13: INNOVATION LAB EVALUATION MAPPING

| Evaluation Requirement | Supporting Section |
|---|---|
| Project Overview | Part 1 |
| AI Tools & Technologies | Part 3 |
| Software Development | Part 4 |
| Innovation & Impact | Parts 6 and 7 |
| Individual Contribution | Part 8 (and `INDIVIDUAL_CONTRIBUTION_QUESTIONS.md`) |
| Technical Capabilities | Parts 2, 3, 4 and 9 |
| Problem-Solving | Part 8.4 & Part 9.2 |
| Independent Exploration | Parts 6.3 and 8.3 |
| Future Potential | Part 11 |

---

# PART 14: PRESENTATION PREPARATION

## 14.1 Project Summary

Person Finder System is a local, zero-cloud-API web application built with Python, Flask, OpenCV (`4.8.1`), YuNet, and SFace that finds a target individual across live webcam or IP/RTSP camera feeds under real-world crowd conditions (multiple people, backlighting, low light, small distant faces, tilt, and partial occlusion). Users upload one or more target photos, select sensitivity (`Strict`/`Balanced`/`High Recall`), and monitor live annotated streams; once confirmed, the system captures **strictly one** clean `1280×720` HD evidence image featuring a zoomed `MATCHED FACE` close-up inset and metadata footer, viewable and downloadable right in the browser.

## 14.2 Key Technical Highlights

1. **Offline CPU Deep Learning:** Pretrained OpenCV Zoo ONNX models (`YuNet` + `SFace`) with zero cloud API fees and zero C++ build hurdles on Windows.
2. **Crowd-Resilient Multi-Pass Pipeline:** Raw + LAB CLAHE lighting recovery + periodic 2×2 overlapping tiles + `±20°` rotation passes fused via IoU/IoMin NMS.
3. **Multi-Angle Reference Bank:** 4 embeddings per target photo (`orig`, `flip`, `CLAHE`, `CLAHE flip`) plus live multi-photo enrollment (`/add_reference`).
4. **Thread-Safe HD Streaming & Inference:** `camera_lock`, `evidence_lock`, and `FaceRecognition._lock` driving `1280×720` DirectShow capture.
5. **Single-Shot Dual-Context Evidence:** One crisp HD JPEG (quality `95`) per session with full crowd scene + smart-placed zoomed `MATCHED FACE` inset + footer metadata.

## 14.3 Top 5 Innovations

1. **CLAHE + Tiled + Rotation Multi-Pass Fusion on CPU** (recovers backlit, small/distant, and tilted faces without a GPU; proved on real backlit frame `0` → `0.917` detection score).
2. **4-Variant Reference Embedding Bank + Live Angle Enrollment** (expands every uploaded photo across mirror and lighting variants, with rotation fallback for sideways uploads).
3. **Single-Shot HD Evidence Image with Smart Zoomed Face Inset** (eliminates duplicate flooding and preserves both wide crowd context and close-up facial clarity in a single file).
4. **Thread-Safe Multi-Stream OpenCV DNN Locking** (solves real-world YuNet/MSMF concurrency corruption observed in testing).
5. **Adaptive Threshold + 2-Frame Temporal Confirmation** (lets operators tune precision vs recall live for varying crowd densities).

## 14.4 Top 5 Individual Contributions

**Requires personal confirmation by the project owner — do not present AI-generated entries here without verifying ownership (see `INDIVIDUAL_CONTRIBUTION_QUESTIONS.md`).**

## 14.5 Presentation Questions & Answers

*(See `INNOVATION_LAB_QA.md` for 32 detailed Q&As; concise versions for the 15 required questions are below.)*

1. **What is your project?** A local Flask + OpenCV deep-learning web app that locates a target person from uploaded photo(s) across live webcam/IP camera feeds under crowd conditions and saves one clear `1280×720` evidence image with a zoomed face inset.
2. **Why did you choose this problem?** Manually scanning crowded video feeds is slow and error-prone, while naive detectors fail on backlighting, distance, and tilt or flood storage with blurry duplicates. *(Personal motivation: Needs Verification.)*
3. **What makes your project innovative?** It pairs zero-cloud ONNX models with multi-pass crowd preprocessing (CLAHE, overlapping tiles, `±20°` rotation, IoU/IoMin NMS), a 4-variant target embedding bank, live threshold + 2-frame confirmation, thread-safe capture, and single-shot HD inset evidence.
4. **What AI technologies did you use?** Pretrained CNN models from OpenCV Zoo: **YuNet** (`face_detection_yunet_2023mar.onnx`) for face detection/5-point landmarks and **SFace** (`face_recognition_sface_2021dec.onnx`) for 128-D embeddings and cosine matching, plus Haar Cascade fallback. No LLMs or AI agents are used.
5. **Why did you choose these technologies?** No Windows CMake/C++ build pain (unlike `dlib`), tiny footprint (~39 MB), offline CPU speed (`~62.6 ms` single-pass 720p), zero cloud API cost, and local biometric privacy.
6. **Explain your system architecture.** Three-tier local monolith: vanilla HTML/JS browser UI (`templates/index.html`) ↔ Flask REST & MJPEG server (`app.py`) ↔ thread-locked `FaceRecognition` module (`face_recognition_module.py`), persisting photos/evidence in `uploads/` and `detected_images/`. (`database.py`/`people.db` and `video_processor.py` are legacy/decoupled.)
7. **What exactly did you develop?** Evidence in this repo covers `app.py`, `face_recognition_module.py`, `templates/index.html`, `database.py`, `video_processor.py`, `download_models.py`, `check_cv2.py`, and `test.py`. *(Exact human vs AI-tool authorship requires owner confirmation.)*
8. **What was your individual contribution?** **Needs Verification** — fill in after answering `INDIVIDUAL_CONTRIBUTION_QUESTIONS.md`. Explicitly disclose any AI coding assistant usage (Copilot checklist in `.github/copilot-instructions.md` and Antigravity session on `2026-12-22`).
9. **What technical challenges did you face?** Concurrent YuNet/MSMF corruption producing hundreds of bogus boxes, 6 duplicate snapshots in 30 s under cooldown, low-res `640×480` cluttered captures, backlit face misses (`0` detections raw), and distant/tilted crowd faces.
10. **How did you solve them?** Added `camera_lock`/`_lock`/`evidence_lock`, switched Windows capture to `CAP_DSHOW` at `1280×720`, changed cooldown to single-shot session capture on raw frame copies with zoomed face inset, added LAB CLAHE (recovered backlit face to `0.917`), and implemented tiled + `±20°` multi-pass NMS and 2-frame confirmation.
11. **What are the limitations?** Extreme `90°` profiles/heavy occlusion/motion blur limit 2D models; CPU lock limits multi-camera FPS; single target search per session; no auth/TLS/encryption; `video_processor.py` and `test.py` are broken; `database.py` isn't wired into `app.py`; no formal multi-identity FAR/FRR benchmark yet.
12. **How is this useful in the real world?** Potential uses include locating lost individuals at crowded events, campus/venue monitoring prototypes, and offline academic demonstrations without recurring cloud API charges (requires legal/privacy safeguards before real deployment).
13. **How is it different from existing solutions?** Compared to Haar cascades it adds identity recognition; vs `dlib` it avoids Windows build failures; vs cloud APIs it runs locally/offline at zero API fee; vs interval loggers it saves one clean dual-context HD evidence image.
14. **What would you improve next?** Wire SQLite persistence & fix `video_processor.py`/`test.py`, add authentication/HTTPS/XSS hardening, add multi-target watchlist search, integrate GPU/ONNX Runtime + face tracking, and evaluate full-body Re-ID and quality-based frame selection.
15. **What did you independently learn beyond academics?** **Needs Verification** — must be answered directly by the project owner.

---

# PART 15: DOCUMENTATION COMPLETION STATUS

| Section | Status | Missing Information |
|---|---|---|
| Project Overview | Partially Complete | Start date, version, team/individual status, role, GitHub URL, personal motivation |
| System Architecture | Complete | None (matches live code; legacy gaps documented) |
| AI Technologies | Complete | Upstream OpenCV Zoo training datasets not verified inside repo |
| Software Development | Complete | None |
| Repository Analysis | Complete | Git commit history unavailable (not a Git repo) |
| Innovation | Complete | Original human ideation vs AI assistance attribution |
| Real-world Impact | Complete | No formal field/multi-identity quantitative impact study yet |
| Individual Contribution | Needs Verification | Requires project owner's confirmation (`INDIVIDUAL_CONTRIBUTION_QUESTIONS.md`) |
| Testing | Complete (with noted gaps) | Live RTSP test & multi-identity FAR/FRR benchmark not run |
| Deployment | Complete | Local prototype only; no cloud/Docker/SSL |
| Future Scope | Complete | None |
| Evidence | Complete (UI screenshots pending) | Browser UI screenshots, demo video, and GitHub link not available |

## Documentation Rules Compliance

1. Every technical detail, path, line count, endpoint, and schema is verified from the live repository and executed commands (`2026-12-22`).
2. No technologies, models, features, benchmarks, or achievements have been fabricated.
3. All features carry explicit statuses (`IMPLEMENTED`, `PARTIALLY IMPLEMENTED`, `UNVERIFIED`, `NOT IMPLEMENTED`).
4. Code existence is separated from executed runtime verification.
5. Part 8 and Part 14.4 explicitly await owner confirmation.
6. Unknown items are recorded as `Not Available`; unconfirmed items as `Needs Verification`.
7. Secret scan confirmed zero credentials/tokens exist or are exposed.
8. Traceability is maintained via file paths, function/class names, and route listings.
