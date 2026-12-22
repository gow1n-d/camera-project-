# Project Executive Summary

**Project:** Person Finder System (UI title: `Face Detection System`)  
**Status:** Local Working Prototype (`2026-12-22`)  
**Primary Entry Point:** `app.py` (tested on `http://127.0.0.1:5001`; default port `5000`)

---

## 1. Project Introduction

Person Finder System is a lightweight, offline-capable Python/Flask web application that locates a specific individual across live webcam or IP/RTSP/HTTP camera feeds under challenging crowd conditions. Users upload one or more reference photos of a target person, tune recognition sensitivity live, view annotated MJPEG camera stream(s), and automatically collect **one** clean `1280×720` HD evidence image (with a zoomed `MATCHED FACE` close-up inset and metadata footer) when a confirmed match occurs.

## 2. Problem Statement

Finding one target individual in crowded real-time video streams poses four practical problems:
1. **Manual fatigue & missed targets:** Continuous human monitoring of live CCTV/camera streams is slow and error-prone.
2. **Real-world visual degradation:** Standard detectors miss faces under strong backlighting, low light, head tilt, partial occlusion, and distant crowd scale — demonstrated directly in this workspace where raw YuNet missed a backlit frame that LAB CLAHE detected at `0.917` confidence.
3. **Deployment & privacy friction:** `dlib`/`face_recognition` requires tricky C++/CMake compilation on Windows (`README.md`), while cloud vision APIs create recurring costs, internet dependency, and external biometric exposure.
4. **Noisy, duplicate evidence:** Naive interval capture saves repeated duplicates (e.g., `6` images in `30 s` during the earlier `5 s` cooldown test) and bakes distracting live overlays into low-resolution frames.

## 3. Solution

A local CPU-based computer vision pipeline built on OpenCV (`4.8.1.78`) and pretrained OpenCV Zoo ONNX models (`YuNet` + `SFace`), wrapped in a single-page Flask web app:
- **Multi-photo target enrollment:** Upload 1+ target photos and append additional angle/lighting photos live (`/add_reference`). Each photo generates a 4-variant embedding bank (`original`, `flipped`, `CLAHE`, `CLAHE flipped`) with rotation fallbacks (`±20°`, `±90°`, `180°`).
- **Crowd-aware multi-pass detection:** Raw pass + LAB-channel CLAHE pass + periodic 2×2 overlapping tiles (`60%×60%`) for distant faces (`min_face_size=20`) + periodic `±20°` rotation passes, fused via IoU/IoMin NMS.
- **Operator control & anti-false-alarm gating:** Live `Strict (0.45)` / `Balanced (0.38)` / `High Recall (0.33)` modes, `Crowd Deep Scan` toggle, and 2-frame consecutive confirmation (instant on strong match ≥ `threshold + 0.10`).
- **Single-shot HD dual-context evidence:** Captures **strictly one** untouched `1280×720` JPEG (quality `95`) per session with only the matched face highlighted, a smart-positioned `MATCHED FACE` zoom inset, and a bottom metadata bar (`camera | date time | score | face count`), viewable and downloadable via the browser.

## 4. Technologies Used

| Layer | Actual Verified Technology |
|---|---|
| Backend | Python `3.13.14` (`.venv`), Flask `2.3.3`, `flask-cors` `6.0.2`, `threading.Lock` |
| Computer Vision / AI | OpenCV `4.8.1.78`, NumPy `1.26.4`, YuNet ONNX (`232 KB`), SFace ONNX (`38.7 MB`), Haar Cascade fallback |
| Frontend | Vanilla HTML5, CSS3, JavaScript (`fetch` + MJPEG `<img>` streaming), Google Fonts `Inter` |
| Persistence | Local filesystem (`uploads/`, `detected_images/`); decoupled legacy SQLite (`database.py`, `people.db`) |
| Generative AI / Agents | **None** (zero LLMs or agent frameworks) |
| Deployment | Local Windows host (no Docker, cloud, CI/CD, auth, or TLS) |

## 5. Innovation Highlights

1. **Zero-cloud multi-pass crowd fusion on CPU** combining CLAHE lighting recovery, overlapping tiles, and `±20°` rotation with IoU/IoMin deduplication.
2. **4-variant reference embedding bank + live angle enrollment** without dropping the active video stream.
3. **Single-shot dual-context HD evidence image** pairing the wide scene with a smart-placed zoomed `MATCHED FACE` inset — zero duplicate spam.
4. **Concurrency-hardened OpenCV DNN/VideoCapture access** (`camera_lock`, `evidence_lock`, `FaceRecognition._lock`) and Windows DirectShow (`CAP_DSHOW`) 720p capture, fixing real-world stream-corruption bugs observed in testing.

## 6. Impact & Verified Evidence

### Measured Outcomes (Workspace Experiments, `2026-12-22`)
- **Backlit detection recovery:** `0` faces (raw YuNet) → `1` face at `0.917` confidence (CLAHE).
- **Capture clarity:** `640×480` cluttered multi-box artifact (`detected_4a4f0eff_1797947294.jpg`) → clean `1280×720` HD frame with zoomed face inset (`detected_d895e6bb_1797948014.jpg`, score `0.44` despite phone occlusion + backlight).
- **Duplicate suppression:** `6` files in `30 s` (cooldown) → strictly `1` file per session.
- **Transformed crowd suite (single subject):** backlit `0.896`, 40% dark `0.846`, flipped `0.903`, `+20°` tilt `0.861`, synthetic 3-target distant crowd `3/3` matched in `224.6 ms`.
- **Single-pass 720p latency:** `~62.6 ms/frame` (`~16 FPS` on blank frame).

### Potential Benefits (Not Yet Field-Measured)
- Reduced manual CCTV scanning time and elimination of recurring cloud face-API fees for small venues, campus security, event lost-and-found assistance, and academic demos (requires legal/privacy governance, auth, and TLS before real-world use).

### Key Gaps to Address
- Multi-identity FAR/FRR crowd benchmarking and live RTSP multi-camera tests have not yet been run.
- Legacy `video_processor.py` and `test.py` are broken; `database.py` is not wired into `app.py`.
- Prototype lacks authentication, encryption, HTTPS, and XSS escaping on multi-camera names.
- Individual ownership/contribution details require confirmation in [INDIVIDUAL_CONTRIBUTION_QUESTIONS.md](INDIVIDUAL_CONTRIBUTION_QUESTIONS.md).
