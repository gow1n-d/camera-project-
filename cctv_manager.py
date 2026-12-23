"""IP camera & real-time RTSP/HTTP CCTV stream management.

Provides:
  - Strict URL scheme validation (rtsp/rtsps/http/https only).
  - Password masking so CCTV credentials never leak into API responses or logs.
  - Reliable FFmpeg RTSP options (TCP transport + 5s socket timeout).
  - Low-latency background CameraGrabber with automatic reconnect backoff.
  - Thread-safe CCTVManager for multi-camera real-time feeds and health telemetry.
"""

import os
import threading
import time
import urllib.parse
import uuid

import cv2

ALLOWED_SCHEMES = ("rtsp", "rtsps", "http", "https")

# Enforce reliable TCP transport and 5s timeout for FFmpeg RTSP streams before opening captures.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")


def validate_camera_url(url):
    """Validate that a camera URL uses an allowed network scheme and includes a host."""
    raw = (url or "").strip()
    if not raw:
        return False, "Camera URL is required."
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        return False, f"Unsupported scheme '{scheme or 'none'}'. Use rtsp://, rtsps://, http://, or https://."
    if not parsed.hostname:
        return False, "Camera URL must include a valid host or IP address."
    return True, None


def mask_camera_url(url):
    """Mask embedded credentials (user:password@host -> user:***@host) for safe logging/APIs."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlparse(raw)
        if parsed.password is None:
            return raw
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        user = urllib.parse.quote(parsed.username or "", safe="")
        masked_netloc = f"{user}:***@{host}{port}"
        return urllib.parse.urlunparse(parsed._replace(netloc=masked_netloc))
    except Exception:
        return "<camera-url>"


def open_stream_capture(url):
    """Open an IP/RTSP/HTTP stream with low-buffer FFmpeg settings."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(url)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def test_stream_connection(url):
    """Validate and probe a camera URL by reading one frame. Never returns plaintext passwords."""
    valid, err = validate_camera_url(url)
    if not valid:
        return {"ok": False, "error": err}

    masked = mask_camera_url(url)
    t0 = time.perf_counter()
    cap = open_stream_capture(url)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        return {"ok": False, "error": "Could not open stream. Check IP, port, credentials, and network.", "masked_url": masked}

    try:
        ok, frame = cap.read()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not ok or frame is None:
            return {"ok": False, "error": "Connected to camera but failed to read a video frame.", "masked_url": masked}
        h, w = frame.shape[:2]
        return {
            "ok": True,
            "width": int(w),
            "height": int(h),
            "connect_ms": elapsed_ms,
            "masked_url": masked,
        }
    finally:
        cap.release()


class CameraGrabber:
    """Continuously reads the latest frame on a daemon thread to eliminate stale buffers.

    When `reconnect_url` is provided (RTSP/HTTP CCTV streams), dropped connections
    automatically reconnect using capped exponential backoff (1s -> 2s -> 5s).
    """

    def __init__(self, cap, reconnect_url=None):
        self.cap = cap
        self.reconnect_url = reconnect_url
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._last_frame_ts = 0.0
        self._status = "online" if (cap is not None and cap.isOpened()) else "offline"
        self._last_error = None
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        fail_streak = 0
        backoff = 1.0
        while not self._stopped:
            if self.cap is None or not self.cap.isOpened():
                if not self.reconnect_url:
                    with self._lock:
                        self._status = "offline"
                    time.sleep(0.1)
                    continue
                with self._lock:
                    self._status = "reconnecting"
                    self._last_error = f"Reconnecting in {int(backoff)}s..."
                time.sleep(backoff)
                if self._stopped:
                    break
                new_cap = open_stream_capture(self.reconnect_url)
                if new_cap and new_cap.isOpened():
                    self.cap = new_cap
                    fail_streak = 0
                    backoff = 1.0
                else:
                    if new_cap:
                        new_cap.release()
                    backoff = min(5.0, backoff * 2.0)
                continue

            ok, frame = self.cap.read()
            if not ok or frame is None:
                fail_streak += 1
                if self.reconnect_url and fail_streak >= 15:
                    with self._lock:
                        self._status = "reconnecting"
                        self._last_error = "Stream dropped; reconnecting..."
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    fail_streak = 0
                    continue
                time.sleep(0.015)
                continue

            fail_streak = 0
            backoff = 1.0
            with self._lock:
                self._frame = frame
                self._seq += 1
                self._last_frame_ts = time.time()
                self._status = "online"
                self._last_error = None

    def read_latest(self, last_seq=-1):
        """Return (frame_copy_or_None, seq). Never blocks on camera I/O."""
        with self._lock:
            if self._frame is None or self._seq == last_seq:
                return None, self._seq
            return self._frame.copy(), self._seq

    def health(self):
        with self._lock:
            age = round(time.time() - self._last_frame_ts, 1) if self._last_frame_ts > 0 else None
            return {
                "status": self._status,
                "last_error": self._last_error,
                "last_frame_age_sec": age,
            }

    def is_opened(self):
        if self._stopped:
            return False
        if self.reconnect_url:
            return True
        return self.cap is not None and self.cap.isOpened()

    def stop(self):
        self._stopped = True
        try:
            self._thread.join(timeout=1.5)
        except Exception:
            pass
        if self.cap and self.cap.isOpened():
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        with self._lock:
            self._status = "offline"


class CCTVManager:
    """Thread-safe registry for real-time IP/RTSP/HTTP CCTV streams and telemetry."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cameras = {}

    def count(self):
        with self._lock:
            return len(self._cameras)

    def add_camera(self, url, name=None, location=None):
        valid, err = validate_camera_url(url)
        if not valid:
            return None, err

        masked = mask_camera_url(url)
        with self._lock:
            cam_name = (name or "").strip()[:48] or f"CCTV {len(self._cameras) + 1}"
            cam_location = (location or "").strip()[:64] or cam_name

        print(f"[CCTV] Connecting: {cam_name} @ {cam_location} ({masked})")
        cap = open_stream_capture(url)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            return None, "Could not connect to camera URL. Check IP, port, and credentials."

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return None, "Connected to camera but failed to read stream frame."

        cam_id = uuid.uuid4().hex[:8]
        grabber = CameraGrabber(cap, reconnect_url=url)
        h, w = frame.shape[:2]
        with self._lock:
            self._cameras[cam_id] = {
                "id": cam_id,
                "name": cam_name,
                "location": cam_location,
                "url": url,
                "masked_url": masked,
                "grabber": grabber,
                "active": True,
                "width": int(w),
                "height": int(h),
                "fps": 0.0,
                "latency_ms": 0.0,
                "detected_faces": 0,
                "matched": False,
                "person_ids": [],
            }
        print(f"[CCTV] Added {cam_name} @ {cam_location} ({cam_id}, {w}x{h})")
        return {
            "cam_id": cam_id,
            "name": cam_name,
            "location": cam_location,
            "masked_url": masked,
            "width": int(w),
            "height": int(h),
        }, None

    def remove_camera(self, cam_id):
        with self._lock:
            entry = self._cameras.pop(cam_id, None)
        if not entry:
            return False
        entry["grabber"].stop()
        print(f"[CCTV] Removed {entry['name']} ({cam_id})")
        return True

    def get_camera(self, cam_id):
        with self._lock:
            return self._cameras.get(cam_id)

    def update_metrics(self, cam_id, fps=None, latency_ms=None, detected_faces=None, matched=None, person_ids=None):
        with self._lock:
            entry = self._cameras.get(cam_id)
            if not entry:
                return
            if fps is not None:
                entry["fps"] = round(float(fps), 1)
            if latency_ms is not None:
                entry["latency_ms"] = round(float(latency_ms), 1)
            if detected_faces is not None:
                entry["detected_faces"] = int(detected_faces)
            if matched is not None:
                entry["matched"] = bool(matched)
            if person_ids is not None:
                entry["person_ids"] = list(person_ids)

    def list_cameras(self):
        with self._lock:
            entries = list(self._cameras.values())
        result = []
        for e in entries:
            health = e["grabber"].health()
            result.append({
                "id": e["id"],
                "name": e["name"],
                "location": e.get("location") or e["name"],
                "masked_url": e["masked_url"],
                "active": e["active"],
                "status": health["status"],
                "last_error": health["last_error"],
                "last_frame_age_sec": health["last_frame_age_sec"],
                "width": e["width"],
                "height": e["height"],
                "fps": e["fps"],
                "latency_ms": e["latency_ms"],
                "detected_faces": e["detected_faces"],
                "matched": e["matched"],
                "person_ids": list(e.get("person_ids", [])),
            })
        return result

    def stop_all(self):
        with self._lock:
            entries = list(self._cameras.values())
            self._cameras.clear()
        for e in entries:
            e["grabber"].stop()
