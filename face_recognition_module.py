
import cv2
import numpy as np
import os
import threading


def enhance_clahe(bgr):
    """Apply CLAHE on the LAB luminance channel to recover dark/backlit/shadowed faces."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _rotate_image_with_matrix(image, angle_deg):
    """Rotate image around its center without clipping corners; returns (rotated, M, inv_M)."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_v = abs(M[0, 0])
    sin_v = abs(M[0, 1])
    new_w = int((h * sin_v) + (w * cos_v))
    new_h = int((h * cos_v) + (w * sin_v))
    M[0, 2] += (new_w / 2.0) - center[0]
    M[1, 2] += (new_h / 2.0) - center[1]
    rotated = cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inv_M = cv2.invertAffineTransform(M)
    return rotated, inv_M


def _map_box_back(face, inv_M, max_w, max_h):
    """Project a bounding box from a rotated image back into original frame coordinates."""
    x, y, bw, bh = float(face[0]), float(face[1]), float(face[2]), float(face[3])
    corners = np.array([
        [x, y, 1.0],
        [x + bw, y, 1.0],
        [x, y + bh, 1.0],
        [x + bw, y + bh, 1.0],
    ])
    orig = corners @ inv_M.T
    x1 = int(max(0, min(max_w - 1, np.floor(orig[:, 0].min()))))
    y1 = int(max(0, min(max_h - 1, np.floor(orig[:, 1].min()))))
    x2 = int(max(0, min(max_w, np.ceil(orig[:, 0].max()))))
    y2 = int(max(0, min(max_h, np.ceil(orig[:, 1].max()))))
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def _box_overlap(a, b):
    """Return (iou, inter_over_min) for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, aw * ah))
    area_b = float(max(1, bw * bh))
    union = area_a + area_b - inter
    return inter / max(1.0, union), inter / min(area_a, area_b)


class FaceRecognition:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.detector_path = os.path.join(base_dir, "models", "face_detection_yunet_2023mar.onnx")
        self.recognizer_path = os.path.join(base_dir, "models", "face_recognition_sface_2021dec.onnx")

        if not os.path.exists(self.detector_path) or not os.path.exists(self.recognizer_path):
            raise FileNotFoundError("Model files not found. Please run download_models.py")

        self.detector = cv2.FaceDetectorYN.create(
            self.detector_path,
            "",
            (320, 320),
            0.55, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            self.recognizer_path,
            ""
        )

        # OpenCV DNN/YuNet objects are not thread-safe when sharing setInputSize/detect.
        self._lock = threading.Lock()
        self.min_face_size = 20

        # Thresholds (SFace recommended cosine threshold is 0.363)
        self.cosine_threshold = 0.38
        self.l2_threshold = 1.128

    def _is_valid_face(self, face):
        return float(face[2]) >= self.min_face_size and float(face[3]) >= self.min_face_size

    def _detect_raw_locked(self, image, min_size=None):
        """Detect valid faces while caller holds self._lock."""
        h, w = image.shape[:2]
        min_px = self.min_face_size if min_size is None else min_size
        self.detector.setInputSize((w, h))
        faces_result = self.detector.detect(image)
        if faces_result[1] is None:
            return []
        return [
            face.copy() for face in faces_result[1]
            if float(face[2]) >= min_px and float(face[3]) >= min_px
        ]

    def _extract_feature_locked(self, image, face):
        """Align and compute SFace embedding while caller holds self._lock."""
        aligned = self.recognizer.alignCrop(image, face)
        return self.recognizer.feature(aligned).copy(), aligned

    def _find_best_reference_face(self, image):
        """Locate the target face using raw, CLAHE, and rotation fallbacks."""
        candidates = [(image, 0)]
        clahe_img = enhance_clahe(image)
        candidates.append((clahe_img, 0))
        # Handle sideways, tilted, or upside-down uploaded photos.
        for angle in (-20, 20, 90, -90, 180):
            rot_img, _ = _rotate_image_with_matrix(clahe_img, angle)
            candidates.append((rot_img, angle))

        with self._lock:
            for src_img, _ in candidates:
                faces = self._detect_raw_locked(src_img)
                if not faces:
                    continue
                best_face = max(faces, key=lambda f: float(f[2]) * float(f[3]) * float(f[14]))
                return src_img, best_face
        return None, None

    def get_reference_embeddings(self, image):
        """
        Build a multi-condition embedding bank (original, flipped, CLAHE, CLAHE flipped)
        from a reference photo to improve pose, angle, and lighting tolerance.
        Returns (embeddings_list, best_face_box) or None if no face found.
        """
        if image is None:
            return None

        src_img, best_face = self._find_best_reference_face(image)
        if best_face is None:
            return None

        embeddings = []
        with self._lock:
            try:
                emb_orig, aligned = self._extract_feature_locked(src_img, best_face)
                embeddings.append(emb_orig)

                aligned_flip = cv2.flip(aligned, 1)
                embeddings.append(self.recognizer.feature(aligned_flip).copy())

                aligned_clahe = enhance_clahe(aligned)
                embeddings.append(self.recognizer.feature(aligned_clahe).copy())

                aligned_clahe_flip = cv2.flip(aligned_clahe, 1)
                embeddings.append(self.recognizer.feature(aligned_clahe_flip).copy())
            except Exception:
                return None

        return embeddings, best_face.copy()

    def get_embedding(self, image):
        """
        Detect face and return embedding for the largest face.
        Returns None if no face detected.
        """
        result = self.get_reference_embeddings(image)
        if result is None:
            return None
        embeddings, best_face = result
        return embeddings[0], best_face

    def get_all_embeddings(self, image):
        """
        Detect all faces and return list of (embedding, face_box) for each.
        """
        if image is None:
            return []

        with self._lock:
            faces = self._detect_raw_locked(image)
            results = []
            for face in faces:
                try:
                    embedding, _ = self._extract_feature_locked(image, face)
                    results.append((embedding, face.copy()))
                except Exception:
                    continue
            return results

    def detect_face_candidates(self, image, deep_scan=True, include_full_res=False, include_tiles=False, include_rotation=False):
        """Detect deduplicated face candidates without running SFace yet.

        Allows callers with an active tracker to skip redundant SFace inference
        for detections firmly continuing an existing tracked bounding box.
        Returns list of (box, det_score, src_img, src_face, is_clahe).
        """
        if image is None:
            return []

        h, w = image.shape[:2]
        candidates = []

        # Downscaled fast detection (~4x-8x faster than running YuNet on full 720p every frame).
        det_scale = min(1.0, 640.0 / float(w)) if w > 640 else 1.0
        fast_img = (
            cv2.resize(image, (int(w * det_scale), int(h * det_scale)), interpolation=cv2.INTER_AREA)
            if det_scale < 1.0 else image
        )
        fast_clahe = enhance_clahe(fast_img) if deep_scan else None
        fast_min_px = max(10, int(self.min_face_size * det_scale))

        # Only compute full-res CLAHE when a staggered deep full-res or tile pass requests it.
        clahe_full = enhance_clahe(image) if (deep_scan and (include_full_res or include_tiles)) else None

        with self._lock:
            # Pass 1 (every frame): fast CLAHE (or raw if deep_scan off), aligned on full-res image.
            fast_src = fast_clahe if fast_clahe is not None else fast_img
            for face in self._detect_raw_locked(fast_src, min_size=fast_min_px):
                full_face = face.copy()
                if det_scale < 1.0:
                    full_face[:14] /= det_scale
                x = int(max(0, full_face[0]))
                y = int(max(0, full_face[1]))
                bw = min(int(full_face[2]), w - x)
                bh = min(int(full_face[3]), h - y)
                if bw >= self.min_face_size and bh >= self.min_face_size:
                    candidates.append(((x, y, bw, bh), float(face[14]), image, full_face, False))

            # Pass 2 (staggered): full-resolution CLAHE for small distant crowd faces.
            if include_full_res and clahe_full is not None:
                for face in self._detect_raw_locked(clahe_full):
                    x = int(max(0, face[0]))
                    y = int(max(0, face[1]))
                    bw = min(int(face[2]), w - x)
                    bh = min(int(face[3]), h - y)
                    if bw >= self.min_face_size and bh >= self.min_face_size:
                        candidates.append(((x, y, bw, bh), float(face[14]), clahe_full, face, True))

            # Pass 3 (staggered): overlapping 2x2 tiles on full-res CLAHE for very small faces.
            if include_tiles and clahe_full is not None and w >= 320 and h >= 240:
                tw, th = int(w * 0.6), int(h * 0.6)
                for x0, y0 in ((0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)):
                    tile = clahe_full[y0:y0 + th, x0:x0 + tw]
                    for face in self._detect_raw_locked(tile):
                        gx = int(max(0, x0 + face[0]))
                        gy = int(max(0, y0 + face[1]))
                        bw = min(int(face[2]), w - gx)
                        bh = min(int(face[3]), h - gy)
                        if bw >= self.min_face_size and bh >= self.min_face_size:
                            candidates.append(((gx, gy, bw, bh), float(face[14]), tile, face, True))

            # Pass 4 (staggered): +-20 deg rotation on fast 640px CLAHE (~12x faster than 720p rotation).
            if include_rotation and fast_clahe is not None:
                for angle in (-20, 20):
                    rot_img, inv_M = _rotate_image_with_matrix(fast_clahe, angle)
                    for face in self._detect_raw_locked(rot_img, min_size=fast_min_px):
                        scaled_box = _map_box_back(face, inv_M, fast_clahe.shape[1], fast_clahe.shape[0])
                        if det_scale < 1.0:
                            bx = int(max(0, scaled_box[0] / det_scale))
                            by = int(max(0, scaled_box[1] / det_scale))
                            bw = min(int(scaled_box[2] / det_scale), w - bx)
                            bh = min(int(scaled_box[3] / det_scale), h - by)
                            box = (bx, by, max(1, bw), max(1, bh))
                        else:
                            box = scaled_box
                        if box[2] >= self.min_face_size and box[3] >= self.min_face_size:
                            candidates.append((box, float(face[14]) * 0.96, rot_img, face, True))

        # Deduplicate overlapping detections across passes (highest score first).
        candidates.sort(key=lambda item: item[1], reverse=True)
        kept = []
        for item in candidates:
            box = item[0]
            duplicate = False
            for existing in kept:
                iou, io_min = _box_overlap(box, existing[0])
                if iou > 0.42 or io_min > 0.68:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(item)
        return kept

    def extract_candidate_embeddings(self, kept_candidates, indices=None, deep_scan=True):
        """Extract SFace embedding(s) only for selected candidate indices."""
        target_indices = range(len(kept_candidates)) if indices is None else indices
        out = {}
        with self._lock:
            for idx in target_indices:
                if idx < 0 or idx >= len(kept_candidates):
                    continue
                _, _, src_img, src_face, is_clahe = kept_candidates[idx]
                try:
                    emb, aligned = self._extract_feature_locked(src_img, src_face)
                    embeddings = [emb]
                    if not is_clahe and deep_scan:
                        aligned_clahe = enhance_clahe(aligned)
                        embeddings.append(self.recognizer.feature(aligned_clahe).copy())
                    out[idx] = embeddings
                except Exception:
                    continue
        return out

    def detect_crowd_faces(self, image, deep_scan=True, include_full_res=False, include_tiles=False, include_rotation=False):
        """
        Low-latency crowd face detector combining:
          - Fast every-frame detection on downscaled 640px CLAHE image (~22 ms on 720p),
            with landmarks mapped back to full resolution for crisp SFace alignment.
          - Optional staggered full-res, 2x2 tile, and +-20 deg rotated passes (never stacked).
        Returns deduplicated list of dicts: {'box': (x, y, w, h), 'score': float, 'embeddings': [...]}.
        """
        kept = self.detect_face_candidates(
            image,
            deep_scan=deep_scan,
            include_full_res=include_full_res,
            include_tiles=include_tiles,
            include_rotation=include_rotation,
        )
        if not kept:
            return []
        emb_map = self.extract_candidate_embeddings(kept, deep_scan=deep_scan)
        results = []
        for idx, (box, det_score, _, _, _) in enumerate(kept):
            if idx in emb_map:
                results.append({
                    'box': box,
                    'score': det_score,
                    'embeddings': emb_map[idx],
                })
        return results

    def match_against_bank(self, face_embeddings, reference_embeddings, threshold=None):
        """
        Compare all embeddings of a detected face against the reference embedding bank.
        Returns (is_match, best_score).
        """
        if not face_embeddings or not reference_embeddings:
            return False, 0.0

        thr = self.cosine_threshold if threshold is None else float(threshold)
        best_score = -1.0
        with self._lock:
            for f_emb in face_embeddings:
                for r_emb in reference_embeddings:
                    score = float(self.recognizer.match(r_emb, f_emb, cv2.FaceRecognizerSF_FR_COSINE))
                    if score > best_score:
                        best_score = score

        if best_score < -0.99:
            return False, 0.0
        return best_score >= thr, best_score

    def compare(self, embedding1, embedding2):
        """
        Compare two embeddings using Cosine Similarity.
        Returns (is_match, score)
        """
        if embedding1 is None or embedding2 is None:
            return False, 0.0

        with self._lock:
            score = self.recognizer.match(embedding1, embedding2, cv2.FaceRecognizerSF_FR_COSINE)
        is_match = score >= self.cosine_threshold

        return is_match, float(score)