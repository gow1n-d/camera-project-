# IP Camera & Real-Time CCTV Setup Guide

This project supports **three camera modes** side by side without breaking any existing feature:
1. **Browser Webcam (`/`)** — works everywhere including **Vercel HTTPS**, laptops, and phones (front/rear camera flip).
2. **Local USB Webcam (`/`)** — click *Use Server Camera* when running locally on non-HTTPS LAN URLs.
3. **IP Cameras & Real-Time CCTV (`/cameras`)** — connect one or multiple RTSP / RTSPS / HTTP / HTTPS CCTV feeds with auto-reconnect, live FPS/latency/face telemetry, and single-shot HD evidence capture synced to Supabase.

> **Important (Vercel vs Local/VPS for CCTV):**  
> Vercel serverless functions cannot reach private LAN CCTV cameras (`192.168.x.x`) or sustain continuous RTSP streams. Run `python app.py` locally on the same network as your CCTV/NVR (or deploy to a persistent server/VPS with VPN access to the cameras).

---

## 1. Quick Start (Local CCTV / Multi-Camera Mode)

```powershell
.\.venv\Scripts\python.exe app.py
```
1. Open **http://127.0.0.1:5000** → upload 1 or more target photos (to register the person).
2. Open **http://127.0.0.1:5000/cameras** → choose your camera brand preset, enter Host/IP + credentials, click **Test Connection**, then **+ Add CCTV Camera**.
3. Every added CCTV feed runs on its own background `CameraGrabber` thread with **FFmpeg TCP transport** and **automatic reconnect backoff (`1s → 2s → 5s`)**.
4. When a confirmed match appears on any CCTV feed, **one** clean HD evidence image (with zoomed `MATCHED FACE` close-up + camera name + date/time + score + face count) is saved to `detected_images/` and synced to **Supabase** (if configured).

---

## 2. Common RTSP / HTTP Stream Formats

| Brand / Source | Default Port | Stream Path |
|---|---|---|
| **Android IP Webcam app** | `8080` | `http://<IP>:8080/video` |
| **Hikvision** | `554` | `rtsp://<USER>:<PASS>@<IP>:554/Streaming/Channels/101` (`102` for sub-stream) |
| **Dahua / CP Plus** | `554` | `rtsp://<USER>:<PASS>@<IP>:554/cam/realmonitor?channel=1&subtype=0` (`subtype=1` for sub-stream) |
| **TP-Link Tapo** | `554` | `rtsp://<USER>:<PASS>@<IP>:554/stream1` (`stream2` for lower bandwidth) |
| **Reolink** | `554` | `rtsp://<USER>:<PASS>@<IP>:554/h264Preview_01_main` (`_sub` for sub-stream) |
| **Uniview** | `554` | `rtsp://<USER>:<PASS>@<IP>:554/media/video1` |

*Tip:* If your password contains special characters (`@`, `#`, `:`, `/`), the `/cameras` URL builder automatically URL-encodes them.

---

## 3. Troubleshooting

- **Stream hangs or freezes:** `cctv_manager.py` sets `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp|stimeout;5000000` (TCP + 5s timeout). Ensure port `554` (RTSP) or `8080` (HTTP) is open through your firewall/VLAN.
- **High CPU with 4+ CCTV cameras:** Switch cameras to their **sub-stream** (`720p` / `640×360` channel `102`, `subtype=1`, or `stream2`), or toggle **Crowd Deep Scan** off for fast pass only.
- **Wrong match / missed match in crowds:** Use `Strict (0.45)` in dense crowds, or upload 2–4 target photos (front, slight left/right, dim/outdoor light) via **`+ Add Angle`** on `/`.

---

## 4. Security Notes

- CCTV passwords are **never** written to disk, **never** returned by `/list_cameras`, and **masked** (`user:***@host`) in logs.
- Only `rtsp://`, `rtsps://`, `http://`, and `https://` URLs are accepted.
- Create a **read-only CCTV viewer account** on your NVR/IP cameras rather than using admin credentials, and isolate cameras on a trusted VLAN/VPN.
