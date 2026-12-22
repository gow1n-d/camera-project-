# Project Executive Summary

**Project:** Person Finder System  
**Repository:** https://github.com/gow1n-d/camera-project-.git (`main`, commit `2d775d0`)  
**Status:** Working Prototype (local + Vercel-ready browser camera + LAN RTSP CCTV module) — `2026-12-22`

---

## 1. Project Introduction

Person Finder System is a lightweight Python/Flask web application that locates a target individual across **browser webcams** (including deployed HTTPS / Vercel & mobile devices), **local USB webcams**, and **real-time IP/RTSP/HTTP CCTV feeds**. It features an uncluttered **Upload → Compare → Records** dashboard (`/`), a dedicated **IP Camera & Real-Time CCTV Setup** page (`/cameras`), low-latency crowd-resilient YuNet + SFace recognition, single-shot `1280×720` HD evidence capture with a zoomed face close-up inset, and **Supabase** cloud Storage + Database integration.

## 2. Problem Statement

1. Manual CCTV monitoring in crowds is slow and error-prone.
2. Backlighting, low light, head tilt, occlusion, and distant faces defeat naive detectors.
3. Cloud vision APIs add recurring costs and latency; `dlib` has difficult Windows builds.
4. Naive snapshot loggers flood disk with duplicates and cluttered low-res frames.
5. Cloud serverless deployments (Vercel) cannot access physical server webcams or hold infinite MJPEG streams.

## 3. Complete Solution Built

- **Simple Dashboard (`/`):** Only Upload Image → compact live feed while scanning → side-by-side **Uploaded Image** vs **Evidence / Extracted Image** → **Saved Records** (Supabase synced, graceful local fallback).
- **Browser Webcam + Stateless API (Vercel-Ready):** `getUserMedia()` + `<canvas>` overlay (auto-clearing via `clearOverlay()` `800 ms` after capture and on errors) + mobile **Flip Camera** posting compact `≤800px` frames (`37.5 KB`) + 5-decimal rounded embeddings (`4.8 KB`) with `15s` timeout & exponential backoff to hardened `POST /recognize_frame` (JSON `try/except`, sync Supabase w/ `6s`/`8s` timeouts + inline `evidence_data_url`).
- **Low-Latency Crowd Engine (`face_recognition_module.py`):** Every-frame `640px` CLAHE detection (`31.9 ms`) aligned on full `1280×720`, staggered full-res/2×2 tile/`±20°` rotation passes (never stacked), 4-variant embedding bank, live sensitivity modes, and **instant 1-frame capture** (`CONFIRM_FRAMES_REQUIRED = 1`).
- **Single-Shot HD Evidence & Camera Locator:** Strictly **one** clean `1280×720` JPEG (q95) per session captured immediately on match with target box, zoomed `MATCHED FACE` inset, and `Camera @ Location | date time | score | faces` footer — plus a green **Target Located** banner on `/` linking directly to the glowing **`TARGET LOCATED HERE`** CCTV card (`/cameras#cam-<id>`).
- **Real-Time IP / RTSP CCTV Setup (`/cameras`, `cctv_manager.py`, `CCTV_SETUP.md`):** Brand preset builder (Hikvision, Dahua/CP Plus, Tapo, Reolink, Uniview, Android IP Webcam), URL allowlist, password masking, **Test Connection** (`POST /test_camera`), FFmpeg TCP + 5s timeout, auto-reconnecting `CameraGrabber`, and flicker-free live telemetry (`ONLINE` / `RECONNECTING`, `FPS`, `ms`, `Faces`).
- **Supabase Integration (`supabase_db.py`, `supabase_schema.sql`):** Private `camera-evidence` Storage bucket (created live) + `public.recognition_records` table (RLS enabled) using stdlib HTTPS (`apikey: sb_secret_...`). Zero extra pip dependencies.

## 4. Verified Metrics (`2026-12-22`, CPU `.venv`)

- **Latency:** Normal fast pass improved `179.9 ms` → **`31.9 ms` (`5.6×`)**; worst-case combined stall `661.4 ms` → **eliminated (`93.0 ms` max)**; 18-frame Deep Scan cycle avg + encode **`60.4 ms` (`16.6 FPS`)**; post-match **`44.5 ms` (`22.5 FPS`)**; stateless `/recognize_frame` **`84.0 ms`** (including evidence render + base64).
- **Accuracy (transformed single-subject suite + live):** Backlit `0.863`, 40% dark `0.788`, flipped `0.783`, `+20°` tilt `0.918`, 3-target distant synthetic crowd `3/3`, live phone occlusion `0.44`.
- **CCTV Simulator Test:** `POST /test_camera` (`226.6 ms`, `640×480`), password masking, live `/video_feed/<id>`, clean disconnect, and `file://` blocking all passed.

## 5. Remaining User Actions & Known Gaps

1. Run [supabase_schema.sql](supabase_schema.sql) once in Supabase Dashboard → SQL Editor to activate cloud DB records (`camera-evidence` bucket is already created).
2. Add Supabase environment variables in Vercel and redeploy `main` (`2d775d0`) to verify live browser-camera deployment.
3. Rotate `SUPABASE_SECRET_KEY` (previously pasted in chat).
4. Test `/cameras` against real third-party RTSP CCTV hardware (requires local/LAN or VPN-connected server, not Vercel serverless).
5. Remaining gaps: authentication/RBAC, multi-identity FAR/FRR crowd benchmarking, multi-target simultaneous search, and legacy cleanup (`database.py`, broken `video_processor.py`, stale `test.py` & `README.md`).
6. Personal ownership & contribution fields await confirmation in [INDIVIDUAL_CONTRIBUTION_QUESTIONS.md](INDIVIDUAL_CONTRIBUTION_QUESTIONS.md).
