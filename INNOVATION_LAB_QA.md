# Innovation Lab Evaluation Q&A

**Project:** Person Finder System (`c:\Users\gowin\Desktop\camera`)  
**Total Questions:** 32 (grounded strictly in verified codebase evidence as of `2026-12-22`)

---

## A. Project Overview & Problem

### Q1. What is your project in one paragraph?
Person Finder System is a local Python/Flask web application that accepts one or more reference photos of a target person, connects to a live webcam (`1280×720` HD) or IP/RTSP/HTTP camera feeds, performs real-time crowd-aware face detection and recognition on CPU using OpenCV's pretrained YuNet and SFace ONNX models, and saves **strictly one** clean HD evidence image (with a zoomed `MATCHED FACE` close-up inset and metadata footer) once a match is confirmed.

### Q2. What exact problem does it solve?
It reduces manual monitoring of live camera feeds to locate a target individual in crowded spaces. It specifically tackles four real-world failure modes observed in testing: backlit/dark faces, small distant or tilted faces, duplicate snapshot flooding, and cluttered/low-resolution evidence frames.

### Q3. Who are the intended users, and what industries could benefit?
Potential users include event organizers, campus/building security staff, and researchers needing an offline, low-cost person-search prototype. Potential domains include public events, campuses, offices, transit hubs, and missing-person desk workflows — strictly with legal authorization and privacy safeguards.

### Q4. Why not just use a basic webcam recording and review it later?
Post-hoc manual review takes time proportional to video length and camera count. Live recognition flags a match as it happens, counts visible faces, and saves a single structured evidence snapshot with camera label, timestamp, and similarity score.

### Q5. Is this a production system or a prototype?
It is a **local working prototype**. Core single-camera webcam recognition, crowd preprocessing, and single-shot HD evidence capture work live, while authentication, HTTPS, database persistence in `app.py`, live RTSP multi-camera testing, and formal FAR/FRR benchmarking remain incomplete.

---

## B. Architecture & Software Engineering

### Q6. Explain your overall system architecture.
It is a three-layer monolithic local app:
1. **Presentation (`templates/index.html`):** Single-page vanilla HTML/CSS/JS UI using `fetch`, `FormData`, `<img src="/video_feed">` MJPEG streaming, and `300 ms` polling on `/status`.
2. **Application (`app.py`):** Threaded Flask server exposing 15 custom endpoints, managing camera lifecycles, global session state (`camera_state`, `multi_cameras`), locking (`camera_lock`, `evidence_lock`), MJPEG generators, and filesystem persistence (`uploads/`, `detected_images/`).
3. **AI Inference (`face_recognition_module.py`):** Thread-locked `FaceRecognition` class wrapping OpenCV `FaceDetectorYN` (YuNet) and `FaceRecognizerSF` (SFace) plus multi-pass preprocessing.

*(Legacy `database.py`/`people.db` and broken `video_processor.py` exist in the folder but are not connected to `app.py`.)*

### Q7. How does the frontend receive live video and status updates simultaneously?
Video frames stream continuously over `multipart/x-mixed-replace; boundary=frame` (`GET /video_feed` and `GET /video_feed/<cam_id>`) directly into HTML `<img>` tags. Simultaneously, JavaScript polls `GET /status` every `300 ms` to update the `IMAGE FOUND` / `Scanning...` card, `Faces in view` badge, target thumbnails, and trigger `GET /evidence` whenever a new `evidence_image` filename appears.

### Q8. How did you prevent race conditions between Flask threads?
Three `threading.Lock` objects protect shared mutable resources:
- `camera_lock` (`app.py`) serializes `get_camera()`, `cap.read()`, `set_ip_camera()` swaps, and `reset()` releases.
- `FaceRecognition._lock` (`face_recognition_module.py`) serializes `setInputSize()`, `detect()`, `alignCrop()`, `feature()`, and `match()` across all streams and uploads.
- `evidence_lock` (`app.py`) makes the check-and-write for single-shot evidence capture atomic.
- `reference_embeddings` and `reference_images` lists are replaced by new list objects rather than mutated in place.

### Q9. Why does `app.py` not use `people.db` (`database.py`) right now?
`database.py` and `people.db` were scaffolded in the initial prototype (`2026-01-04`, currently containing only 1 test row in `people` and 1 in `detections`) alongside `video_processor.py`. When the live web workflow was refactored around `app.py` + YuNet/SFace ONNX on `2026-01-27`, `app.py` used in-memory `camera_state` and filesystem folders (`uploads/`, `detected_images/`), leaving `database.py` decoupled. Wiring SQLite back in is listed as a top next step.

### Q10. Why did you choose Flask + MJPEG over React + WebRTC?
Minimal dependencies, zero frontend build step, and native browser `<img>` rendering make Flask + MJPEG fast to prototype and easy to run locally on Windows. The trade-offs are higher bandwidth per viewer, no audio, no adaptive bitrate, and weaker scaling compared to WebRTC.

### Q11. What happens when the server restarts?
Uploaded photos in `uploads/` and saved evidence JPEGs in `detected_images/` remain on disk (and reappear in the Evidence History grid via `GET /evidence`). However, active target embeddings, `camera_state`, and registered `multi_cameras` are in-memory and reset on restart.

### Q12. What happens if `face_recognition_module` fails to import or raises during streaming?
`app.py` guards the import with `FACE_REC_AVAILABLE` and falls back to OpenCV's classical Haar Cascade (`haarcascade_frontalface_default.xml`), drawing generic face boxes without identity recognition so the stream does not crash.

---

## C. AI / Deep Learning Implementation

### Q13. What exact AI models are used — are there any LLMs or AI agents?
Two pretrained discriminative CNN models in ONNX format from OpenCV Zoo:
1. **YuNet** (`face_detection_yunet_2023mar.onnx`, `232 KB`): face detection and 5-point facial landmarks.
2. **SFace** (`face_recognition_sface_2021dec.onnx`, `38.7 MB`): aligned 128-D face embeddings and cosine similarity matching.

There are **zero LLMs, zero Generative AI models, and zero AI agents** in this project.

### Q14. Did you train these models yourself?
No. This project performs **inference only** using pretrained OpenCV Zoo ONNX weights (downloadable via `download_models.py`). No custom training scripts or labeled training datasets are in the repository.

### Q15. Why choose YuNet + SFace ONNX over `dlib` / `face_recognition`?
`face_recognition` (`dlib`) frequently fails to install on Windows because it requires CMake and Visual C++ compilation (`README.md` notes this explicitly, and `.venv` even contains `cmake 4.2.1` from prior setup attempts). OpenCV's built-in `FaceDetectorYN` and `FaceRecognizerSF` run straight out of the `opencv-python` wheel on CPU with a ~`39 MB` combined footprint, offline privacy, and zero cloud API fees.

### Q16. How does cosine similarity matching work in SFace?
`SFace.alignCrop()` warps each detected face using YuNet's 5 landmarks (eyes, nose tip, mouth corners) into a canonical crop, then `SFace.feature()` outputs a 128-D embedding vector. `SFace.match(..., cv2.FaceRecognizerSF_FR_COSINE)` computes the cosine similarity between two embeddings (higher = more similar). OpenCV's reference default threshold is `0.363`; this app exposes `Strict (0.45)`, `Balanced (0.38)`, and `High Recall (0.33)`.

### Q17. Why create 4 embeddings per uploaded target photo?
Each reference photo is expanded into `[original, horizontally_flipped, CLAHE, CLAHE_flipped]`. Horizontal flipping provides mirror/opposite-angle robustness (costing almost zero runtime during vector matching), while CLAHE handles harsh backlighting/shadows. Users can also upload multiple distinct photos (`+ Add Angle / Lighting Photo`) to cover front, side, and varied lighting.

### Q18. How does the system handle backlit, dim, tilted, and distant crowd faces?
In `FaceRecognition.detect_crowd_faces()`:
- **Backlit/dim:** Full-frame LAB-channel CLAHE pass (`clipLimit=2.2`, `tileGridSize=(8,8)`), plus CLAHE embedding for raw-pass faces.
- **Small/distant:** Minimum face size lowered from `40` → `20` px, score threshold `0.55`, and 2×2 overlapping `60%×60%` tile scans every 3rd frame.
- **Tilted/angled:** `±20°` rotated detection passes every 6th frame with inverse affine box mapping; uploaded target photos also fall back through `-20°, +20°, ±90°, 180°`.
- **Deduplication:** Cross-pass NMS removes overlapping duplicates (`iou > 0.42` or `inter_over_min > 0.68`), keeping the highest-score detection and aligning directly on that pass's source image.

### Q19. Why did you choose LAB-channel CLAHE instead of gamma correction?
In a controlled workspace test on the real backlit frame (`detected_a5f62860_1797947565.jpg`), raw YuNet found `0` faces and global gamma (`1.5`) also found `0` faces, whereas LAB-channel CLAHE detected the face at `0.917` confidence while leaving color channels (`A`, `B`) untouched.

### Q20. How do you avoid false positives in a large crowd?
Three layered controls:
1. Operator-selectable **`Strict (0.45)`** mode for dense crowds.
2. **2-frame temporal confirmation** (`CONFIRM_FRAMES_REQUIRED = 2`), bypassing only on a very strong match (`>= threshold + 0.10`), so single-frame flickers don't trigger alerts or save false evidence.
3. Support for uploading **multiple reference photos** of the target person for cleaner verification. *(Trade-off: taking the max across 4 embedding variants + `high_recall=0.33` can still raise false alarms if not tested on large stranger populations.)*

---

## D. Evidence Capture, Debugging & Testing

### Q21. How do you guarantee only one evidence image is saved per match?
Under `evidence_lock`, `save_evidence_image()` returns immediately if `camera_state['evidence_image'] is not None`. Once the first confirmed match writes a JPEG to `detected_images/`, no further files are written across any camera stream until the user clicks **Reset** (`/reset`) or uploads a new target search (`/upload`).

### Q22. How do you keep the saved evidence image clear even when the person is small in a crowd?
1. Local webcam runs at native **`1280×720` HD** via DirectShow (`CAP_DSHOW`), `BUFFERSIZE=1` (3× more pixels than default `640×480`).
2. `raw_frame = frame.copy()` is taken *before* any live overlays are drawn, avoiding red `No Match` clutter.
3. Only the matched face is boxed in green, saved at JPEG quality **`95`**.
4. `draw_face_inset()` adds a square zoomed **`MATCHED FACE`** close-up (`180×180` on 720p, auto-placed top-left if the target is in top-right) plus a metadata bar (`camera | date time | score | face count`).

### Q23. Describe a major bug you encountered and its root cause.
In `detected_images/detected_4a4f0eff_1797947294.jpg`, hundreds of tiny red `No Match` boxes completely covered the frame. Server logs showed two `/video_feed` streams running concurrently (`19:17:54` and `19:18:04`) sharing un-locked `cv2.VideoCapture` and `cv2.FaceDetectorYN` objects — triggering an MSMF error (`-1072873821`) and corrupting YuNet's internal detection buffers. Adding `camera_lock`, `FaceRecognition._lock`, array copies, and `CAP_DSHOW` completely eliminated the issue (verified with a 4-thread mixed-resolution stress test).

### Q24. What actual performance measurements do you have?
On local CPU (`.venv`, OpenCV `4.8.1`):
- `1280×720` single-pass detection (empty frame): `62.6 ms` avg (`~16 FPS`).
- Backlit frame (`detected_a5f62860_1797947565.jpg`): raw `0` faces (`91.1 ms`) vs CLAHE `1` face at `0.917` (`135.6 ms`).
- Synthetic `1280×720` crowd with 3 small distant target faces (`~40×48` px) + 4 tiles: `224.6 ms` (`~4.5 FPS`), `3/3` matched.
- Transformed single-subject suite (`thr=0.38`): backlit `0.896`, 40% dark `0.846`, flipped `0.903`, `+20°` tilt `0.861`.
- Live webcam match w/ phone occlusion (`detected_d895e6bb_1797948014.jpg`): `0.44`, saved strictly once at `1280×720`.

### Q25. What tests have NOT been completed yet?
- Formal multi-identity FAR/FRR/precision/recall evaluation on a diverse labeled crowd dataset.
- Real RTSP / multi-camera IP stream testing (`/set_ip_camera`, `/add_camera`, `/video_feed/<cam_id>`).
- Automated `pytest` suite (`test.py` is currently broken).
- Dynamic security/penetration testing.

---

## E. Innovation, Security, Limitations & Future Scope

### Q26. What makes this different from existing solutions?
Unlike basic Haar cascades, it performs deep identity matching. Unlike `dlib`, it installs cleanly on Windows without C++ builds. Unlike cloud APIs, it runs 100% locally/offline with zero API fees. Unlike interval loggers, it captures one clean dual-context HD evidence image with a zoomed face inset and suppresses clutter/duplicates.

### Q27. What are the biggest technical limitations right now?
- Extreme side profiles (`~90°`), heavy occlusion (masks/hands covering eyes and nose), and severe motion blur limit 2D YuNet/SFace.
- CPU-only inference behind one global `self._lock` divides FPS across multiple active cameras.
- Only one target identity is searched per session (though multiple photos of that person are supported).
- `video_processor.py` and `test.py` are broken, `database.py` is disconnected, `requirements.txt` has version drift, and `README.md` is stale.

### Q28. What security and privacy issues exist in the current prototype?
- No authentication or authorization on any route.
- `CORS(app)` permits all origins; `app.py` defaults to `debug=True` on `0.0.0.0`.
- `refreshMultiCameras()` in `templates/index.html` injects `cam.name` via `innerHTML` (potential stored XSS).
- Camera URLs pass straight to `cv2.VideoCapture(url)` without scheme/host allowlisting (SSRF/local file probe risk).
- No upload size cap (`MAX_CONTENT_LENGTH`), no TLS/HTTPS, and biometric photos sit unencrypted on disk.
- *(Positive notes: zero hardcoded secrets found; `os.path.basename()` and `send_from_directory()` protect upload/evidence paths; SQLite queries in `database.py` are parameterized.)*

### Q29. What ethics/privacy rules must apply before deploying this in public?
Biometric surveillance carries significant legal and ethical risks. Any real-world deployment would require lawful authorization, clear notice/consent rules, strict role-based access control, TLS encryption, automated data retention/deletion, audit logging, and human review (never automated punitive action based solely on a similarity score).

### Q30. What is your top roadmap priority to move from prototype to v1.0?
1. Fix `video_processor.py`/`test.py` and wire `database.py` (`people.db`) into `app.py` for persistent match logging and multi-target search.
2. Harden security (auth, `debug=False`, escape `cam.name`, URL/upload validation, HTTPS).
3. Scale inference (per-camera worker processes, face tracking between detection frames, ONNX Runtime/GPU acceleration).
4. Evaluate **Person Re-ID** (clothing/body cues for back-facing crowd targets) and automated **face-quality scoring** to pick the sharpest evidence frame.

### Q31. What was your individual contribution vs AI tool assistance?
**Owner must answer personally before presenting.** Repository evidence shows `.github/copilot-instructions.md` (Copilot scaffolding checklist) and `2026-12-22` enhancements implemented collaboratively with the Antigravity AI coding assistant under the user's direction. Complete [INDIVIDUAL_CONTRIBUTION_QUESTIONS.md](INDIVIDUAL_CONTRIBUTION_QUESTIONS.md) to state exact human authorship honestly.

### Q32. Why did you run on port `5001` instead of `5000` during the demo check?
Port `5000` was already occupied on the host machine by an earlier copy of the project (`C:\Users\gowin\Desktop\camera - Copy - Copy - Copy\app.py`). To avoid disturbing that running process, this workspace was started cleanly on port `5001` with `debug=False`.
