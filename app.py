from flask import Flask, request, jsonify, render_template, Response, send_from_directory
from flask_cors import CORS
import os
import json
import cv2
import time
import base64
import uuid
import threading
import datetime
import numpy as np

from supabase_db import SupabaseStore
from person_tracker import PersonTracker
from cctv_manager import (
    CCTVManager,
    CameraGrabber,
    mask_camera_url,
    open_stream_capture,
    test_stream_connection,
    validate_camera_url,
)

# Try to import our new module
try:
    from face_recognition_module import FaceRecognition
    FACE_REC_AVAILABLE = True
except Exception as e:
    print(f"Warning: face_recognition_module issue: {e}")
    FACE_REC_AVAILABLE = False

app = Flask(__name__)
CORS(app)

IS_VERCEL = bool(os.environ.get('VERCEL'))
BASE_STORAGE_DIR = '/tmp' if IS_VERCEL else os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_STORAGE_DIR, 'uploads')
app.config['DETECTED_FOLDER'] = os.path.join(BASE_STORAGE_DIR, 'detected_images')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['DETECTED_FOLDER'], exist_ok=True)

evidence_lock = threading.Lock()
camera_lock = threading.Lock()
supabase_store = SupabaseStore()
cctv_manager = CCTVManager()
global_tracker = PersonTracker(persist_seconds=0.75, reid_interval_frames=4, max_missed_frames=6)
_sb_status_cache = {'ts': 0.0, 'data': None}
_sb_status_lock = threading.Lock()

def get_cached_supabase_status(force=False):
    """Return Supabase status cached for 30s so 300ms /status polls never spam Supabase."""
    now = time.time()
    with _sb_status_lock:
        if not force and _sb_status_cache['data'] is not None and (now - _sb_status_cache['ts']) < 30:
            return _sb_status_cache['data']
    data = supabase_store.status()
    with _sb_status_lock:
        _sb_status_cache['ts'] = now
        _sb_status_cache['data'] = data
    return data

# Initialize Face Recognition
face_rec = None
if FACE_REC_AVAILABLE:
    try:
        face_rec = FaceRecognition()
        print("[INIT] Face Recognition module loaded.")
    except Exception as e:
        print(f"[ERROR] Failed to init Face Recognition: {e}")

# Crowd recognition sensitivity presets
MATCH_MODES = {
    'strict': 0.45,
    'balanced': 0.38,
    'high_recall': 0.33,
}
CONFIRM_FRAMES_REQUIRED = 1

# Camera state
camera_state = {
    'active': False,
    'image_found': False,
    'uploaded_image': None,
    'ip_camera_url': None,
    'using_ip_camera': False,
    'camera_name': 'Device Camera',
    'camera_location': 'Local Device',
    'found_camera': None,
    'found_location': None,
    'found_camera_id': None,
    'reference_embedding': None,
    'reference_embeddings': [],
    'reference_images': [],
    'mode': 'balanced',
    'threshold': MATCH_MODES['balanced'],
    'crowd_deep_scan': True,
    'detected_faces': 0,
    'match_score': 0.0,
    'evidence_image': None,
    'evidence_time': None,
    'evidence_date': None,
    'evidence_camera': None,
    'evidence_location': None,
    'evidence_score': None,
    'session_id': None,
    'record_id': None,
    'uploaded_storage_paths': {},
    'evidence_storage_path': None,
    'fps': 0.0,
    'latency_ms': 0.0,
}

STREAM_MAX_WIDTH = 960
STREAM_JPEG_QUALITY = 75

camera_grabber = None

def _process_tracked_frame(
    camera_id,
    frame,
    ref_bank,
    threshold,
    deep_scan,
    frame_index,
    include_full_res=False,
    include_tiles=False,
    include_rotation=False,
):
    """Single shared detect -> selective SFace -> global cross-camera track pipeline.

    Used identically by primary webcam, all RTSP/HTTP CCTV streams, and /recognize_frame
    so there is zero duplicate tracking logic and Person IDs stay consistent everywhere.
    Returns (tracked_list, best_match_score, best_match_box, live_face_count).
    """
    kept = face_rec.detect_face_candidates(
        frame,
        deep_scan=deep_scan,
        include_full_res=include_full_res,
        include_tiles=include_tiles,
        include_rotation=include_rotation,
    )
    boxes = [item[0] for item in kept]
    need_emb_indices, _ = global_tracker.select_embedding_indices(
        camera_id,
        boxes,
        frame_index,
        has_target_bank=bool(ref_bank),
    )
    emb_map = (
        face_rec.extract_candidate_embeddings(kept, indices=need_emb_indices, deep_scan=deep_scan)
        if need_emb_indices
        else {}
    )
    tracked = global_tracker.update(
        camera_id,
        boxes,
        emb_map,
        frame.shape[:2],
        frame_index,
        target_embeddings=ref_bank,
        target_threshold=threshold,
    )
    best_match_score = None
    best_match_box = None
    live_face_count = 0
    for tr in tracked:
        if tr['predicted']:
            continue
        live_face_count += 1
        if tr['is_match']:
            score = float(tr['score'])
            if best_match_score is None or score > best_match_score:
                best_match_score = score
                best_match_box = tr['box']
    return tracked, best_match_score, best_match_box, live_face_count


def _draw_tracked_boxes(frame, tracked, has_target_bank):
    """Render persistent tracked boxes with Person IDs (dashed/softer while held on missed frames)."""
    for tr in tracked:
        x, y, w, h = tr['box']
        pid = tr['person_id']
        score = float(tr['score'])
        predicted = bool(tr['predicted'])
        if tr['is_match']:
            color = (0, 220, 90) if not predicted else (0, 175, 110)
            label = f"{pid} MATCH ({score:.2f})" if not predicted else f"{pid} MATCH (held)"
        elif has_target_bank:
            color = (0, 165, 255) if not predicted else (0, 125, 195)
            label = f"{pid} ({score:.2f})" if (score > 0 and not predicted) else (f"{pid} (held)" if predicted else pid)
        else:
            color = (255, 190, 0) if not predicted else (190, 145, 40)
            label = f"{pid} (held)" if predicted else pid

        thickness = 2 if not predicted else 1
        if predicted:
            # Draw subtle segmented border for predicted/held boxes during brief occlusions.
            seg = 10
            for sx in range(x, x + w, seg * 2):
                ex = min(x + w, sx + seg)
                cv2.line(frame, (sx, y), (ex, y), color, thickness)
                cv2.line(frame, (sx, y + h), (ex, y + h), color, thickness)
            for sy in range(y, y + h, seg * 2):
                ey = min(y + h, sy + seg)
                cv2.line(frame, (x, sy), (x, ey), color, thickness)
                cv2.line(frame, (x + w, sy), (x + w, ey), color, thickness)
        else:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(frame, label, (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2 if not predicted else 1, cv2.LINE_AA)


def _encode_stream_frame(frame):
    """Resize stream preview to <=960px wide at JPEG quality 75 for snappy MJPEG latency."""
    h, w = frame.shape[:2]
    out = frame
    if w > STREAM_MAX_WIDTH:
        scale = STREAM_MAX_WIDTH / float(w)
        out = cv2.resize(frame, (STREAM_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY])

def draw_face_inset(canvas, source_frame, face_box):
    """Overlay a zoomed square close-up of the matched face so small crowd faces stay clear."""
    h, w = source_frame.shape[:2]
    x, y, bw, bh = face_box
    side = int(max(bw, bh) * 1.7)
    side = max(side, 60)
    cx, cy = x + bw // 2, y + bh // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    x1 = max(0, x2 - side)
    y1 = max(0, y2 - side)

    crop = source_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return

    inset_size = 180 if h >= 700 else 130
    interp = cv2.INTER_CUBIC if crop.shape[0] < inset_size else cv2.INTER_AREA
    inset = cv2.resize(crop, (inset_size, inset_size), interpolation=interp)

    margin = 14
    header_h = 22
    bar_h = 38 if h >= 700 else 32
    if inset_size + margin * 2 + header_h + bar_h >= h:
        return

    # Place top-right by default; move top-left if the matched face is in the top-right.
    pos_y = margin + header_h
    if x + bw > w - inset_size - margin * 2 and y < pos_y + inset_size:
        pos_x = margin
    else:
        pos_x = w - inset_size - margin

    cv2.rectangle(canvas, (pos_x - 2, pos_y - header_h), (pos_x + inset_size + 2, pos_y), (0, 180, 0), -1)
    cv2.putText(canvas, "MATCHED FACE", (pos_x + 8, pos_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
    canvas[pos_y:pos_y + inset_size, pos_x:pos_x + inset_size] = inset
    cv2.rectangle(canvas, (pos_x - 2, pos_y - 2), (pos_x + inset_size + 2, pos_y + inset_size + 2), (0, 255, 0), 2)

def _sync_evidence_to_supabase(snapshot):
    """Upload captured evidence JPEG to Supabase Storage and update/insert the DB record."""
    if not supabase_store.enabled:
        return None
    try:
        ev_remote = supabase_store.upload_image(
            snapshot['filepath'],
            f"evidence/{snapshot['filename']}",
        )
        matched_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        updates = {
            'status': 'matched',
            'evidence_filename': snapshot['filename'],
            'evidence_storage_path': ev_remote,
            'evidence_camera': snapshot['camera_name'],
            'evidence_location': snapshot.get('camera_location'),
            'match_score': round(float(snapshot['score']), 3),
            'detected_faces': int(snapshot['face_count']),
            'matched_at': matched_iso,
        }
        updated = None
        if snapshot['record_id']:
            updated = supabase_store.update_record(snapshot['record_id'], updates)
        if not updated:
            payload = {
                'session_id': snapshot['session_id'] or uuid.uuid4().hex,
                'uploaded_filename': snapshot['uploaded_filename'] or 'unknown',
                'uploaded_storage_path': snapshot['uploaded_storage_path'],
                'reference_images': snapshot['reference_images'] or [],
                'mode': snapshot['mode'],
                **updates,
            }
            created = supabase_store.create_record(payload)
            if created and created.get('id') and camera_state['session_id'] == snapshot['session_id']:
                camera_state['record_id'] = created['id']
        if ev_remote and camera_state['session_id'] == snapshot['session_id']:
            camera_state['evidence_storage_path'] = ev_remote
        get_cached_supabase_status(force=True)
        return ev_remote
    except Exception as e:
        print(f"[SUPABASE] Evidence sync error: {e}")
        return None

def render_evidence_image(frame, camera_name, score, face_box=None, face_count=1, now=None, camera_location=None):
    """Render annotated HD evidence JPEG array + metadata dict without mutating input frame."""
    if now is None:
        now = time.time()
    timestamp_str = time.strftime("%H:%M:%S", time.localtime(now))
    date_str = time.strftime("%Y-%m-%d", time.localtime(now))
    filename = f"detected_{uuid.uuid4().hex[:8]}_{int(now)}.jpg"
    loc_text = (camera_location or '').strip()
    source_label = f"{camera_name} @ {loc_text}" if (loc_text and loc_text.lower() != camera_name.lower()) else camera_name

    evidence_frame = frame.copy()
    h, w = evidence_frame.shape[:2]

    # Highlight only the matched face so the evidence image stays clean and unobstructed.
    if face_box is not None:
        x, y, bw, bh = face_box
        cv2.rectangle(evidence_frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        label_y = y - 10 if y > 24 else min(h - 40, y + bh + 22)
        cv2.putText(evidence_frame, f"MATCH ({float(score):.2f})", (x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        draw_face_inset(evidence_frame, frame, face_box)

    bar_height = 38 if h >= 700 else 32
    bar_top = max(0, h - bar_height)
    font_scale = 0.58 if h >= 700 else 0.48
    label = f"{source_label} | {date_str} {timestamp_str} | Score: {float(score):.2f} | Faces: {face_count}"
    cv2.rectangle(evidence_frame, (0, bar_top), (w, h), (0, 0, 0), -1)
    cv2.putText(evidence_frame, label, (12, max(16, h - 11)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 1, cv2.LINE_AA)

    meta = {
        'filename': filename,
        'time': timestamp_str,
        'date': date_str,
        'camera': camera_name,
        'location': loc_text or camera_name,
        'score': round(float(score), 3),
        'face_count': int(face_count),
        'width': w,
        'height': h,
    }
    return evidence_frame, meta

def save_evidence_image(frame, camera_name, score, face_box=None, face_count=1,
                        sync_now=None, override_context=None, allow_stateless=False,
                        camera_location=None, camera_id=None):
    """Save a clean, high-quality matched frame (with zoomed face inset) instantly, once per session."""
    if sync_now is None:
        sync_now = IS_VERCEL
    sync_snapshot = None
    filename = None
    meta = None
    jpeg_bytes = None
    loc_text = (camera_location or '').strip() or camera_name
    with evidence_lock:
        if not allow_stateless and camera_state['evidence_image'] is not None:
            return None

        evidence_frame, meta = render_evidence_image(
            frame, camera_name, score, face_box, face_count, camera_location=loc_text
        )
        filename = meta['filename']
        filepath = os.path.join(app.config['DETECTED_FOLDER'], filename)

        ok, enc = cv2.imencode('.jpg', evidence_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            print(f"[EVIDENCE] Failed to encode image: {filepath}")
            return None
        jpeg_bytes = enc.tobytes()
        try:
            with open(filepath, 'wb') as fh:
                fh.write(jpeg_bytes)
        except OSError as e:
            print(f"[EVIDENCE] Failed to write image {filepath}: {e}")
            return None

        camera_state['evidence_image'] = filename
        camera_state['evidence_time'] = meta['time']
        camera_state['evidence_date'] = meta['date']
        camera_state['evidence_camera'] = camera_name
        camera_state['evidence_location'] = loc_text
        camera_state['found_camera'] = camera_name
        camera_state['found_location'] = loc_text
        camera_state['found_camera_id'] = camera_id
        camera_state['evidence_score'] = meta['score']
        ctx = override_context or {}
        primary_up = ctx.get('uploaded_filename') or camera_state['uploaded_image']
        sync_snapshot = {
            'record_id': ctx.get('record_id') or camera_state['record_id'],
            'session_id': ctx.get('session_id') or camera_state['session_id'],
            'filepath': filepath,
            'filename': filename,
            'camera_name': camera_name,
            'camera_location': loc_text,
            'score': float(score),
            'face_count': face_count,
            'uploaded_filename': primary_up,
            'uploaded_storage_path': ctx.get('uploaded_storage_path') or (
                camera_state['uploaded_storage_paths'].get(primary_up) if primary_up else None
            ),
            'reference_images': ctx.get('reference_images') or list(camera_state['reference_images']),
            'mode': ctx.get('mode') or camera_state['mode'],
        }
        print(f"[EVIDENCE] INSTANT CAPTURE {filepath} ({meta['width']}x{meta['height']}, {camera_name} @ {loc_text}, score={meta['score']:.3f}, faces={face_count})")

    ev_remote = None
    if sync_snapshot and supabase_store.enabled:
        if sync_now:
            ev_remote = _sync_evidence_to_supabase(sync_snapshot)
        else:
            threading.Thread(target=_sync_evidence_to_supabase, args=(sync_snapshot,), daemon=True).start()

    if allow_stateless:
        return {
            **meta,
            'camera_id': camera_id,
            'jpeg_bytes': jpeg_bytes,
            'storage_path': ev_remote,
        }
    return filename

def clear_evidence_state():
    """Clear current session's evidence & camera locator metadata so the next match can be captured."""
    with evidence_lock:
        camera_state['evidence_image'] = None
        camera_state['evidence_time'] = None
        camera_state['evidence_date'] = None
        camera_state['evidence_camera'] = None
        camera_state['evidence_location'] = None
        camera_state['found_camera'] = None
        camera_state['found_location'] = None
        camera_state['found_camera_id'] = None
        camera_state['evidence_score'] = None
        camera_state['evidence_storage_path'] = None

# Camera instance
camera = None

def open_device_camera():
    """Open local webcam at 1280x720 HD (preferring DirectShow on Windows to avoid MSMF errors)."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

def get_camera():
    """Get camera - IP camera if set, otherwise device camera"""
    global camera
    
    # If IP camera URL is set, use it
    if camera_state['ip_camera_url']:
        if camera is None or not camera.isOpened():
            print(f"[CAMERA] Connecting to IP camera: {mask_camera_url(camera_state['ip_camera_url'])}")
            camera = open_stream_capture(camera_state['ip_camera_url'])
            if camera.isOpened():
                camera_state['using_ip_camera'] = True
                print("[CAMERA] IP camera connected successfully")
            else:
                print("[CAMERA] IP camera failed, falling back to device camera")
                camera = open_device_camera()
                camera_state['using_ip_camera'] = False
    else:
        # Use default device camera
        if camera is None or not camera.isOpened():
            camera = open_device_camera()
            camera_state['using_ip_camera'] = False
    
    return camera

def get_camera_grabber():
    """Get active low-latency CameraGrabber (IP camera if set, else local HD webcam)."""
    global camera, camera_grabber
    if camera_grabber is not None and camera_grabber.is_opened():
        return camera_grabber
    if camera_grabber is not None:
        camera_grabber.stop()
        camera_grabber = None
    cap = get_camera()
    if cap is not None and cap.isOpened():
        rec_url = camera_state['ip_camera_url'] if camera_state['using_ip_camera'] else None
        camera_grabber = CameraGrabber(cap, reconnect_url=rec_url)
    return camera_grabber

def _release_camera_locked():
    """Stop active CameraGrabber and release camera handle (caller holds camera_lock)."""
    global camera, camera_grabber
    if camera_grabber is not None:
        camera_grabber.stop()
        camera_grabber = None
    elif camera and camera.isOpened():
        camera.release()
    camera = None

def generate_frames():
    """Generate low-latency video frames with multi-person crowd face recognition"""
    # Fallback cascade if models fail
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    frame_index = 0
    consecutive_matches = 0
    last_seq = -1
    smooth_latency = 0.0
    fps_window_start = time.perf_counter()
    fps_counter = 0
    
    while True:
        # If camera not active, show waiting message
        if not camera_state['active']:
            frame = create_waiting_frame()
            consecutive_matches = 0
            last_seq = -1
            camera_state['fps'] = 0.0
            camera_state['latency_ms'] = 0.0
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.1)
            continue
        
        # Get latest non-stale frame from background grabber thread
        with camera_lock:
            grabber = get_camera_grabber()
        if grabber is None or not grabber.is_opened():
            frame = create_no_camera_frame()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.5)
            continue

        frame, seq = grabber.read_latest(last_seq)
        if frame is None:
            time.sleep(0.005)
            continue
        last_seq = seq
        t_start = time.perf_counter()

        frame_index += 1
        # Keep an untouched full-resolution 1280x720 copy for clean evidence capture.
        raw_frame = frame.copy()
        
        # --- Low-Latency Crowd Face Detection & Recognition Logic ---
        best_match_score = None
        best_match_box = None
        confirmed_match = False
        face_count = 0
        live_face_count = 0
        ref_bank = camera_state['reference_embeddings']
        threshold = camera_state['threshold']
        deep_scan = camera_state['crowd_deep_scan']
        evidence_already_saved = camera_state['evidence_image'] is not None

        if face_rec:
            try:
                # Stagger heavy passes so tiles and rotation NEVER stack on the same frame.
                run_deep_extras = deep_scan and not evidence_already_saved
                slot = frame_index % 18
                include_rotation = run_deep_extras and (slot == 12)
                include_tiles = run_deep_extras and (slot == 6)
                include_full_res = run_deep_extras and (slot in (3, 9, 15))
                tracked, best_match_score, best_match_box, live_face_count = _process_tracked_frame(
                    'primary',
                    frame,
                    ref_bank,
                    threshold,
                    deep_scan,
                    frame_index,
                    include_full_res=include_full_res,
                    include_tiles=include_tiles,
                    include_rotation=include_rotation,
                )
                face_count = len(tracked)
                camera_state['detected_faces'] = face_count
                _draw_tracked_boxes(frame, tracked, bool(ref_bank))

                found_match_in_frame = best_match_score is not None
                if found_match_in_frame:
                    camera_state['match_score'] = best_match_score
                    consecutive_matches += 1
                    # Confirm immediately on strong/live match (CONFIRM_FRAMES_REQUIRED = 1).
                    if consecutive_matches >= CONFIRM_FRAMES_REQUIRED or best_match_score >= threshold + 0.10:
                        confirmed_match = True
                else:
                    consecutive_matches = 0

                camera_state['image_found'] = confirmed_match

            except Exception as e:
                print(f"[Video Loop Error] {e}")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                face_count = len(faces)
                live_face_count = face_count
                camera_state['detected_faces'] = face_count
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        else:
            # Fallback to old cascade method
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            face_count = len(faces)
            live_face_count = face_count
            camera_state['detected_faces'] = face_count
            camera_state['image_found'] = len(faces) > 0
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Save evidence INSTANTLY at full 1280x720 before downscaling preview for MJPEG stream.
        if confirmed_match and best_match_score is not None:
            cv2.putText(frame, 'IDENTITY VERIFIED', (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cam_label = camera_state['camera_name'] or ('IP Camera' if camera_state['using_ip_camera'] else 'Device Camera')
            cam_loc = camera_state['camera_location'] or ('Primary IP Stream' if camera_state['using_ip_camera'] else 'Local Device')
            save_evidence_image(raw_frame, cam_label, best_match_score, best_match_box, live_face_count, camera_location=cam_loc)

        # Track smooth latency & FPS metrics
        frame_ms = (time.perf_counter() - t_start) * 1000.0
        smooth_latency = frame_ms if smooth_latency == 0.0 else (0.75 * smooth_latency + 0.25 * frame_ms)
        camera_state['latency_ms'] = round(smooth_latency, 1)
        fps_counter += 1
        elapsed_fps = time.perf_counter() - fps_window_start
        if elapsed_fps >= 1.0:
            camera_state['fps'] = round(fps_counter / elapsed_fps, 1)
            fps_counter = 0
            fps_window_start = time.perf_counter()

        # Add global status text
        timestamp = time.strftime("%H:%M:%S")
        mode_tag = "DEEP" if deep_scan else "FAST"
        cv2.putText(
            frame,
            f"{timestamp} | {camera_state['fps']:.1f} FPS ({smooth_latency:.0f}ms) | Faces: {face_count} | {mode_tag} ({threshold:.2f})",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        ret, buffer = _encode_stream_frame(frame)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

def create_waiting_frame():
    """Frame shown when waiting for image upload"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (40, 40, 50)
    cv2.putText(frame, 'Upload User Image to Start', (130, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()

def create_no_camera_frame():
    """Frame when no camera available"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (40, 40, 50)
    cv2.putText(frame, 'No Camera Available', (170, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 255), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/cameras')
def cameras_page():
    return render_template('cameras.html')

def _process_uploaded_photos(files):
    """Save uploaded photo(s) and build reference embeddings (orig, flip, CLAHE, CLAHE flip)."""
    saved_names = []
    new_embeddings = []
    skipped = []

    for photo in files:
        if not photo or photo.filename == '':
            continue
        safe_name = os.path.basename(photo.filename)
        filename = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        photo.save(filepath)

        if face_rec:
            img_bgr = cv2.imread(filepath)
            if img_bgr is None:
                skipped.append(f"{safe_name}: invalid image")
                continue
            result = face_rec.get_reference_embeddings(img_bgr)
            if result is None:
                skipped.append(f"{safe_name}: no face detected")
                continue
            embs, _ = result
            new_embeddings.extend(embs)

        saved_names.append(filename)

    return saved_names, new_embeddings, skipped

@app.route('/upload', methods=['POST'])
def upload():
    """Upload one or more reference photos of the target person and start camera."""
    files = request.files.getlist('photo')
    if not files:
        return jsonify({'error': 'No photo provided'}), 400

    try:
        saved_names, new_embeddings, skipped = _process_uploaded_photos(files)
    except Exception as e:
        print(f"Error processing upload: {e}")
        return jsonify({'error': 'Error processing face in image'}), 500

    if not saved_names:
        reason = '; '.join(skipped) if skipped else 'No valid image selected.'
        return jsonify({'error': f'No usable face found! ({reason})'}), 400

    session_id = uuid.uuid4().hex
    storage_paths = {}
    record_id = None
    if supabase_store.enabled:
        for name in saved_names:
            local_p = os.path.join(app.config['UPLOAD_FOLDER'], name)
            remote_p = supabase_store.upload_image(local_p, f"uploads/{name}")
            if remote_p:
                storage_paths[name] = remote_p
        sb_row = supabase_store.create_record({
            'session_id': session_id,
            'status': 'scanning',
            'uploaded_filename': saved_names[0],
            'uploaded_storage_path': storage_paths.get(saved_names[0]),
            'reference_images': saved_names,
            'detected_faces': 0,
            'mode': camera_state['mode'],
        })
        if sb_row and sb_row.get('id'):
            record_id = sb_row['id']
        get_cached_supabase_status(force=True)

    camera_state['session_id'] = session_id
    camera_state['record_id'] = record_id
    camera_state['uploaded_storage_paths'] = storage_paths
    camera_state['reference_embeddings'] = new_embeddings
    camera_state['reference_embedding'] = new_embeddings[0] if new_embeddings else None
    camera_state['reference_images'] = saved_names
    camera_state['active'] = True
    camera_state['uploaded_image'] = saved_names[0]
    camera_state['image_found'] = False
    camera_state['match_score'] = 0.0
    camera_state['detected_faces'] = 0
    global_tracker.reset()
    clear_evidence_state()

    print(f"[RECOGNITION] Registered {len(saved_names)} target photo(s), {len(new_embeddings)} embeddings.")
    return jsonify({
        'status': 'ok',
        'message': f'Registered {len(saved_names)} target photo(s) ({len(new_embeddings)} angle/lighting variants). Camera started.',
        'filename': saved_names[0],
        'reference_images': saved_names,
        'reference_embeddings': [np.round(np.asarray(e, dtype=np.float64), 5).tolist() for e in new_embeddings],
        'uploaded_storage_path': storage_paths.get(saved_names[0]),
        'session_id': session_id,
        'record_id': record_id,
        'serverless': IS_VERCEL,
        'skipped': skipped
    })

@app.route('/add_reference', methods=['POST'])
def add_reference():
    """Append additional angle/lighting photo(s) of the same target person without resetting camera."""
    files = request.files.getlist('photo')
    if not files:
        return jsonify({'error': 'No photo provided'}), 400

    try:
        saved_names, new_embeddings, skipped = _process_uploaded_photos(files)
    except Exception as e:
        print(f"Error adding reference photo: {e}")
        return jsonify({'error': 'Error processing face in image'}), 500

    if not saved_names:
        reason = '; '.join(skipped) if skipped else 'No valid image selected.'
        return jsonify({'error': f'Could not add photo ({reason})'}), 400

    # Replace list references atomically for concurrent stream readers.
    updated_refs = camera_state['reference_images'] + saved_names
    camera_state['reference_embeddings'] = camera_state['reference_embeddings'] + new_embeddings
    camera_state['reference_images'] = updated_refs
    if camera_state['reference_embedding'] is None and new_embeddings:
        camera_state['reference_embedding'] = new_embeddings[0]
    if not camera_state['active']:
        camera_state['active'] = True
        camera_state['uploaded_image'] = saved_names[0]

    if supabase_store.enabled:
        new_paths = dict(camera_state['uploaded_storage_paths'])
        for name in saved_names:
            local_p = os.path.join(app.config['UPLOAD_FOLDER'], name)
            remote_p = supabase_store.upload_image(local_p, f"uploads/{name}")
            if remote_p:
                new_paths[name] = remote_p
        camera_state['uploaded_storage_paths'] = new_paths
        if camera_state['record_id']:
            supabase_store.update_record(camera_state['record_id'], {'reference_images': updated_refs})

    print(f"[RECOGNITION] Added {len(saved_names)} photo(s). Total: {len(camera_state['reference_images'])} photos, {len(camera_state['reference_embeddings'])} embeddings.")
    return jsonify({
        'status': 'ok',
        'message': f'Added {len(saved_names)} photo(s). Total target photos: {len(camera_state["reference_images"])}.',
        'reference_images': camera_state['reference_images'],
        'added_embeddings': [np.round(np.asarray(e, dtype=np.float64), 5).tolist() for e in new_embeddings],
        'skipped': skipped
    })

def _parse_reference_embeddings(raw_json):
    """Validate client-supplied stateless SFace embeddings (list of 128-D float vectors)."""
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except ValueError:
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    bank = []
    for vec in parsed[:64]:
        try:
            arr = np.asarray(vec, dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (1, 128) or not np.all(np.isfinite(arr)):
            continue
        bank.append(arr)
    return bank if bank else None

@app.route('/recognize_frame', methods=['POST'])
def recognize_frame():
    """Stateless single-frame recognition for browser webcam (works on Vercel HTTPS and locally)."""
    t0 = time.perf_counter()
    try:
        if 'frame' not in request.files:
            return jsonify({'error': 'No frame provided'}), 400
        raw_bytes = request.files['frame'].read()
        if not raw_bytes:
            return jsonify({'error': 'Empty frame'}), 400

        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'error': 'Invalid frame image'}), 400
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        raw_frame = frame.copy()
        h, w = frame.shape[:2]

        ref_bank = _parse_reference_embeddings(request.form.get('reference_embeddings'))
        if not ref_bank:
            ref_bank = camera_state['reference_embeddings']

        mode = str(request.form.get('mode') or camera_state['mode'])
        if mode not in MATCH_MODES:
            mode = camera_state['mode']
        threshold = MATCH_MODES[mode]
        deep_scan_raw = request.form.get('deep_scan')
        deep_scan = camera_state['crowd_deep_scan'] if deep_scan_raw is None else (str(deep_scan_raw).lower() in ('1', 'true', 'yes'))
        evidence_saved = str(request.form.get('evidence_saved', 'false')).lower() in ('1', 'true', 'yes')
        camera_name = (request.form.get('camera_name') or 'Browser Camera').strip()[:48] or 'Browser Camera'
        camera_location = (request.form.get('camera_location') or camera_name).strip()[:64] or camera_name
        camera_id = (request.form.get('camera_id') or camera_name).strip()[:64] or camera_name
        try:
            frame_index = int(request.form.get('frame_index', '1'))
        except ValueError:
            frame_index = 1
        try:
            consecutive_in = max(0, int(request.form.get('consecutive_matches', '0')))
        except ValueError:
            consecutive_in = 0

        faces_out = []
        best_match_score = None
        best_match_box = None
        live_face_count = 0
        found_match = False
        warning_msg = None

        if face_rec:
            run_deep = deep_scan and not evidence_saved
            if IS_VERCEL:
                # Space out heavier deep passes on serverless CPU to prevent timeouts.
                slot = frame_index % 30
                inc_full = run_deep and (slot == 10)
                inc_tiles = run_deep and (slot == 20)
                inc_rot = run_deep and (slot == 0 and frame_index >= 30)
            else:
                slot = frame_index % 18
                inc_full = run_deep and (slot in (3, 9, 15))
                inc_tiles = run_deep and (slot == 6)
                inc_rot = run_deep and (slot == 12)
            tracked, best_match_score, best_match_box, live_face_count = _process_tracked_frame(
                camera_id,
                frame,
                ref_bank,
                threshold,
                deep_scan,
                frame_index,
                include_full_res=inc_full,
                include_tiles=inc_tiles,
                include_rotation=inc_rot,
            )
            found_match = best_match_score is not None
            for tr in tracked:
                x, y, bw, bh = tr['box']
                faces_out.append({
                    'box': [int(x), int(y), int(bw), int(bh)],
                    'person_id': tr['person_id'],
                    'track_id': tr['track_id'],
                    'score': round(float(tr['score']), 3),
                    'is_match': bool(tr['is_match']),
                    'predicted': bool(tr['predicted']),
                    'cameras_seen': tr['cameras_seen'],
                })
        else:
            warning_msg = 'Face recognition model is unavailable on server.'

        consecutive_out = consecutive_in + 1 if (found_match and best_match_score is not None) else 0
        confirmed = bool(
            found_match and best_match_score is not None and (
                consecutive_out >= CONFIRM_FRAMES_REQUIRED or best_match_score >= threshold + 0.10
            )
        )

        evidence_payload = None
        if confirmed and not evidence_saved and best_match_score is not None:
            ref_imgs_raw = request.form.get('reference_images')
            ref_imgs = []
            if ref_imgs_raw:
                try:
                    parsed_imgs = json.loads(ref_imgs_raw)
                    if isinstance(parsed_imgs, list):
                        ref_imgs = [str(x) for x in parsed_imgs[:20]]
                except ValueError:
                    pass
            ctx = {
                'session_id': request.form.get('session_id') or camera_state['session_id'],
                'record_id': request.form.get('record_id') or camera_state['record_id'],
                'uploaded_filename': request.form.get('uploaded_filename') or camera_state['uploaded_image'],
                'uploaded_storage_path': request.form.get('uploaded_storage_path') or None,
                'reference_images': ref_imgs or list(camera_state['reference_images']),
                'mode': mode,
            }
            saved = save_evidence_image(
                raw_frame,
                camera_name,
                best_match_score,
                best_match_box,
                live_face_count,
                sync_now=IS_VERCEL,
                override_context=ctx,
                allow_stateless=True,
                camera_location=camera_location,
                camera_id=camera_id,
            )
            if isinstance(saved, dict):
                ev_url = f"/detected_images/{saved['filename']}"
                ev_data_url = None
                if IS_VERCEL:
                    ev_data_url = 'data:image/jpeg;base64,' + base64.b64encode(saved['jpeg_bytes']).decode('ascii')
                    if saved.get('storage_path'):
                        signed = supabase_store.get_signed_urls([saved['storage_path']])
                        if signed.get(saved['storage_path']):
                            ev_url = signed[saved['storage_path']]
                    else:
                        ev_url = ev_data_url
                evidence_payload = {
                    'evidence_image': saved['filename'],
                    'evidence_url': ev_url,
                    'evidence_data_url': ev_data_url,
                    'evidence_camera': saved['camera'],
                    'evidence_location': saved['location'],
                    'evidence_camera_id': saved.get('camera_id'),
                    'evidence_date': saved['date'],
                    'evidence_time': saved['time'],
                    'evidence_score': saved['score'],
                    'face_count': saved['face_count'],
                }

        camera_state['detected_faces'] = len(faces_out)
        camera_state['image_found'] = confirmed
        if best_match_score is not None:
            camera_state['match_score'] = best_match_score
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        camera_state['latency_ms'] = latency_ms

        return jsonify({
            'faces': faces_out,
            'detected_faces': len(faces_out),
            'matched': found_match,
            'confirmed': confirmed,
            'best_score': round(float(best_match_score), 3) if best_match_score is not None else 0.0,
            'consecutive_matches': consecutive_out,
            'frame_width': w,
            'frame_height': h,
            'latency_ms': latency_ms,
            'warning': warning_msg,
            'evidence': evidence_payload,
        })
    except Exception as e:
        print(f"[RECOGNIZE_FRAME ERROR] {type(e).__name__}: {e}")
        return jsonify({'error': f'{type(e).__name__}: {str(e)[:180]}'}), 500

@app.route('/set_settings', methods=['POST'])
def set_settings():
    """Update crowd recognition mode and deep-scan flag live."""
    data = request.json or {}
    if 'mode' in data:
        mode = str(data['mode'])
        if mode not in MATCH_MODES:
            return jsonify({'error': 'Invalid mode'}), 400
        camera_state['mode'] = mode
        camera_state['threshold'] = MATCH_MODES[mode]
    if 'crowd_deep_scan' in data:
        camera_state['crowd_deep_scan'] = bool(data['crowd_deep_scan'])
    if 'camera_location' in data:
        camera_state['camera_location'] = str(data['camera_location']).strip()[:64] or 'Local Device'

    return jsonify({
        'status': 'ok',
        'mode': camera_state['mode'],
        'threshold': camera_state['threshold'],
        'crowd_deep_scan': camera_state['crowd_deep_scan'],
        'camera_location': camera_state['camera_location'],
    })

@app.route('/set_ip_camera', methods=['POST'])
def set_ip_camera():
    """Set primary IP/RTSP/HTTP camera URL with validation, TCP transport, and auto-reconnect."""
    global camera, camera_grabber
    
    data = request.json or {}
    if 'url' not in data:
        return jsonify({'error': 'IP camera URL required'}), 400
    
    url = str(data['url']).strip()
    
    if url:
        valid, err = validate_camera_url(url)
        if not valid:
            return jsonify({'error': err}), 400
        masked = mask_camera_url(url)
        print(f"[IP CAMERA] Validating URL: {masked}")
        test_cap = open_stream_capture(url)
        
        if test_cap.isOpened():
            ret, _ = test_cap.read()
            if ret:
                print(f"[IP CAMERA] Success. Switching to: {masked}")
                camera_state['ip_camera_url'] = url
                camera_state['using_ip_camera'] = True
                camera_state['camera_name'] = str(data.get('name') or 'IP Camera').strip()[:48] or 'IP Camera'
                camera_state['camera_location'] = str(data.get('location') or 'Primary IP Stream').strip()[:64] or 'Primary IP Stream'
                
                with camera_lock:
                    _release_camera_locked()
                    camera = test_cap
                    camera_grabber = CameraGrabber(test_cap, reconnect_url=url)
                
                return jsonify({
                    'status': 'ok',
                    'message': f"IP Camera connected ({camera_state['camera_name']} @ {camera_state['camera_location']})",
                    'masked_url': masked,
                    'location': camera_state['camera_location'],
                })
            else:
                test_cap.release()
                print("[IP CAMERA] Failed to read frame")
                return jsonify({'error': 'Connected to camera but failed to read stream'}), 400
        else:
            test_cap.release()
            print("[IP CAMERA] Failed to open URL")
            return jsonify({'error': 'Could not connect to camera URL'}), 400
    else:
        print("[IP CAMERA] Switching to Default Device Camera")
        camera_state['ip_camera_url'] = None
        camera_state['using_ip_camera'] = False
        camera_state['camera_name'] = 'Device Camera'
        camera_state['camera_location'] = 'Local Device'
        with camera_lock:
            _release_camera_locked()
        return jsonify({'status': 'ok', 'message': 'Switched to device camera', 'masked_url': ''})

@app.route('/test_camera', methods=['POST'])
def test_camera():
    """Probe an IP/RTSP/HTTP CCTV URL without interrupting active streams."""
    data = request.json or {}
    url = str(data.get('url', '')).strip()
    result = test_stream_connection(url)
    if not result.get('ok'):
        return jsonify(result), 400
    return jsonify(result)

# ============= MULTI-CAMERA REAL-TIME CCTV SUPPORT =============

def create_reconnecting_frame(name, status_text='Reconnecting...'):
    """Status frame shown while a dropped CCTV stream reconnects automatically."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (24, 30, 46)
    cv2.putText(frame, name[:32], (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, status_text[:40], (30, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()

@app.route('/add_camera', methods=['POST'])
def add_camera():
    """Add a new real-time IP/RTSP/HTTP CCTV camera with auto-reconnect."""
    data = request.json or {}
    url = str(data.get('url', '')).strip()
    cam_name = data.get('name')
    cam_location = data.get('location')

    info, err = cctv_manager.add_camera(url, cam_name, cam_location)
    if err:
        return jsonify({'error': err}), 400
    return jsonify({
        'status': 'ok',
        'message': f'CCTV "{info["name"]}" @ {info["location"]} connected ({info["width"]}x{info["height"]})',
        'cam_id': info['cam_id'],
        'location': info['location'],
        'masked_url': info['masked_url'],
    })

@app.route('/remove_camera/<cam_id>', methods=['POST'])
def remove_camera(cam_id):
    """Remove and disconnect a CCTV camera stream."""
    if cctv_manager.remove_camera(cam_id):
        return jsonify({'status': 'ok', 'message': 'Camera removed'})
    return jsonify({'error': 'Camera not found'}), 404

@app.route('/list_cameras')
def list_cameras():
    """List all connected CCTV cameras with masked URLs and live telemetry."""
    return jsonify({'cameras': cctv_manager.list_cameras()})

def generate_multi_frames(cam_id):
    """Generate low-latency MJPEG stream for a CCTV camera with shared CameraGrabber."""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    frame_index = 0
    consecutive_matches = 0
    last_seq = -1
    smooth_latency = 0.0
    fps_window_start = time.perf_counter()
    fps_counter = 0
    last_fps = 0.0
    
    while True:
        cam_info = cctv_manager.get_camera(cam_id)
        if not cam_info:
            break

        grabber = cam_info['grabber']
        health = grabber.health()
        frame, seq = grabber.read_latest(last_seq)
        if frame is None:
            if health['status'] != 'online':
                placeholder = create_reconnecting_frame(cam_info['name'], health['last_error'] or 'Reconnecting...')
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + placeholder + b'\r\n')
                time.sleep(0.5)
            else:
                time.sleep(0.01)
            continue

        last_seq = seq
        t_start = time.perf_counter()
        frame_index += 1
        raw_frame = frame.copy()
        ref_bank = camera_state['reference_embeddings']
        threshold = camera_state['threshold']
        deep_scan = camera_state['crowd_deep_scan']
        
        best_match_score = None
        best_match_box = None
        confirmed_match = False
        face_count = 0
        live_face_count = 0
        person_ids = []
        if face_rec:
            try:
                slot = frame_index % 18
                run_deep = deep_scan and camera_state['evidence_image'] is None
                tracked, best_match_score, best_match_box, live_face_count = _process_tracked_frame(
                    cam_id,
                    frame,
                    ref_bank,
                    threshold,
                    deep_scan,
                    frame_index,
                    include_full_res=run_deep and (slot in (3, 9, 15)),
                    include_tiles=run_deep and (slot == 6),
                    include_rotation=run_deep and (slot == 12),
                )
                face_count = len(tracked)
                person_ids = [t['person_id'] for t in tracked]
                _draw_tracked_boxes(frame, tracked, bool(ref_bank))

                if best_match_score is not None:
                    consecutive_matches += 1
                    if consecutive_matches >= CONFIRM_FRAMES_REQUIRED or best_match_score >= threshold + 0.10:
                        confirmed_match = True
                else:
                    consecutive_matches = 0
            except Exception as e:
                print(f"[CCTV {cam_id}] Error: {e}")
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            face_count = len(faces)
            live_face_count = face_count
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        if confirmed_match and best_match_score is not None:
            cv2.putText(frame, 'IDENTITY VERIFIED', (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            save_evidence_image(
                raw_frame,
                cam_info['name'],
                best_match_score,
                best_match_box,
                live_face_count,
                camera_location=cam_info.get('location') or cam_info['name'],
                camera_id=cam_id,
            )

        frame_ms = (time.perf_counter() - t_start) * 1000.0
        smooth_latency = frame_ms if smooth_latency == 0.0 else (0.75 * smooth_latency + 0.25 * frame_ms)
        fps_counter += 1
        elapsed_fps = time.perf_counter() - fps_window_start
        if elapsed_fps >= 1.0:
            last_fps = fps_counter / elapsed_fps
            fps_counter = 0
            fps_window_start = time.perf_counter()
        cctv_manager.update_metrics(
            cam_id,
            fps=last_fps,
            latency_ms=smooth_latency,
            detected_faces=face_count,
            matched=confirmed_match,
            person_ids=person_ids,
        )

        cv2.putText(
            frame,
            f"{cam_info['name']} | {last_fps:.1f} FPS ({smooth_latency:.0f}ms) | Faces: {face_count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        ret, buffer = _encode_stream_frame(frame)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video_feed/<cam_id>')
def video_feed_multi(cam_id):
    """Video feed for a specific CCTV camera"""
    if not cctv_manager.get_camera(cam_id):
        return "Camera not found", 404
    return Response(generate_multi_frames(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')

# ============= END MULTI-CAMERA =============

@app.route('/status')
def status():
    return jsonify({
        'active': camera_state['active'],
        'image_found': camera_state['image_found'],
        'uploaded_image': camera_state['uploaded_image'],
        'reference_images': camera_state['reference_images'],
        'reference_count': len(camera_state['reference_images']),
        'mode': camera_state['mode'],
        'threshold': camera_state['threshold'],
        'crowd_deep_scan': camera_state['crowd_deep_scan'],
        'detected_faces': camera_state['detected_faces'],
        'using_ip_camera': camera_state['using_ip_camera'],
        'match_score': round(float(camera_state['match_score']), 3),
        'evidence_image': camera_state['evidence_image'],
        'evidence_time': camera_state['evidence_time'],
        'evidence_date': camera_state['evidence_date'],
        'evidence_camera': camera_state['evidence_camera'],
        'evidence_location': camera_state['evidence_location'],
        'found_camera': camera_state['found_camera'],
        'found_location': camera_state['found_location'],
        'found_camera_id': camera_state['found_camera_id'],
        'camera_name': camera_state['camera_name'],
        'camera_location': camera_state['camera_location'],
        'evidence_score': camera_state['evidence_score'],
        'fps': camera_state['fps'],
        'latency_ms': camera_state['latency_ms'],
        'session_id': camera_state['session_id'],
        'record_id': camera_state['record_id'],
        'supabase': get_cached_supabase_status(),
        'serverless': IS_VERCEL,
        'multi_camera_count': cctv_manager.count(),
        'tracked_count': len(global_tracker.snapshot()),
    })

@app.route('/tracks')
def list_tracks():
    """Return all active/remembered cross-camera person identities and cameras seen."""
    return jsonify({'identities': global_tracker.snapshot()})

@app.route('/records')
def list_records():
    """Return recognition records from Supabase (with signed image URLs) or local fallback."""
    sb_status = get_cached_supabase_status(force=True)
    if sb_status.get('table_ready'):
        rows = supabase_store.list_records(limit=50)
        if rows is not None:
            return jsonify({'source': 'supabase', 'supabase': sb_status, 'records': rows})

    # Graceful local fallback if Supabase SQL table is not created yet or offline.
    folder = app.config['DETECTED_FOLDER']
    local_records = []
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            if not name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            stat = os.stat(path)
            local_records.append({
                'id': name,
                'status': 'matched',
                'uploaded_filename': None,
                'uploaded_image_url': None,
                'evidence_filename': name,
                'evidence_image_url': f'/detected_images/{name}',
                'evidence_camera': 'Local Archive',
                'match_score': None,
                'detected_faces': None,
                'created_at': time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
                'matched_at': time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
            })
    local_records.sort(key=lambda r: r['created_at'], reverse=True)
    return jsonify({'source': 'local', 'supabase': sb_status, 'records': local_records[:50]})

@app.route('/evidence')
def list_evidence():
    """List collected evidence images sorted newest first."""
    folder = app.config['DETECTED_FOLDER']
    items = []
    for name in os.listdir(folder):
        if not name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        stat = os.stat(path)
        items.append({
            'filename': name,
            'url': f'/detected_images/{name}',
            'timestamp': int(stat.st_mtime),
            'captured_at': time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            'size_bytes': stat.st_size
        })
    items.sort(key=lambda item: item['timestamp'], reverse=True)
    return jsonify({'evidence': items})

@app.route('/detected_images/<filename>')
def serve_detected(filename):
    return send_from_directory(app.config['DETECTED_FOLDER'], filename)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reset', methods=['POST'])
def reset():
    global camera
    old_record_id = camera_state['record_id']
    had_evidence = camera_state['evidence_image'] is not None
    if supabase_store.enabled and old_record_id and not had_evidence:
        threading.Thread(
            target=supabase_store.update_record,
            args=(old_record_id, {'status': 'reset'}),
            daemon=True,
        ).start()

    camera_state['active'] = False
    camera_state['image_found'] = False
    camera_state['uploaded_image'] = None
    camera_state['reference_embedding'] = None
    camera_state['reference_embeddings'] = []
    camera_state['reference_images'] = []
    camera_state['detected_faces'] = 0
    camera_state['match_score'] = 0.0
    camera_state['session_id'] = None
    camera_state['record_id'] = None
    camera_state['uploaded_storage_paths'] = {}
    global_tracker.reset()
    clear_evidence_state()
    camera_state['fps'] = 0.0
    camera_state['latency_ms'] = 0.0
    with camera_lock:
        _release_camera_locked()
    return jsonify({'status': 'reset'})

@app.route('/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)