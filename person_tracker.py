"""Thread-safe cross-camera person tracking and identity re-identification.

Single shared tracker used by all camera pipelines (primary webcam, IP/RTSP
CCTV streams, and browser /recognize_frame requests) so:
  - Every detected person receives a stable global Person ID (e.g. P-001, P-002)
    retained across Camera 1 -> Camera 2 transitions without manual intervention.
  - Overlapping frames skip redundant SFace inference for steady tracks while
    periodically re-verifying identity and maintaining persistent smoothed boxes
    during brief missed detections or occlusions.
  - Vectorized NumPy cosine similarity avoids holding OpenCV DNN locks for matching.
"""

import threading
import time

import numpy as np


def _normalize(vec):
    """Return flattened L2-normalized float32 vector of shape (128,), or None if invalid."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != 128 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return None
    return arr / norm


def _iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(max(1, aw * ah) + max(1, bw * bh)) - inter
    return inter / max(1.0, union)


def _center_dist_ratio(a, b):
    acx, acy = a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bcx, bcy = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    dist = float(np.hypot(acx - bcx, acy - bcy))
    ref_size = float(max(20.0, (max(a[2], a[3]) + max(b[2], b[3])) * 0.5))
    return dist / ref_size


def _clamp_box(x, y, w, h, frame_w, frame_h):
    bw = int(max(1, min(round(w), frame_w)))
    bh = int(max(1, min(round(h), frame_h)))
    bx = int(max(0, min(round(x), frame_w - bw)))
    by = int(max(0, min(round(y), frame_h - bh)))
    return (bx, by, bw, bh)


def _max_cosine(query_vecs, gallery_vecs):
    """Fast vectorized max cosine similarity between two lists of unit float32 vectors."""
    if not query_vecs or not gallery_vecs:
        return -1.0
    q_mat = np.vstack(query_vecs)
    g_mat = np.vstack(gallery_vecs)
    return float(np.max(q_mat @ g_mat.T))


class PersonTracker:
    """Global cross-camera tracker with persistent smoothed bounding boxes."""

    def __init__(
        self,
        persist_seconds=0.75,
        reid_interval_frames=4,
        reid_threshold=0.38,
        identity_ttl_seconds=600.0,
        max_identities=128,
        max_gallery_per_id=6,
        smooth_alpha=0.72,
        max_missed_frames=6,
    ):
        self._lock = threading.Lock()
        self.persist_seconds = float(persist_seconds)
        self.reid_interval_frames = int(reid_interval_frames)
        self.reid_threshold = float(reid_threshold)
        self.identity_ttl_seconds = float(identity_ttl_seconds)
        self.max_identities = int(max_identities)
        self.max_gallery_per_id = int(max_gallery_per_id)
        self.smooth_alpha = float(smooth_alpha)
        self.max_missed_frames = int(max_missed_frames)

        self._next_id = 1
        self._next_track_id = 1
        self._identities = {}       # person_id -> dict
        self._tracks = {}           # camera_id -> list[dict]
        self._camera_last_ts = {}   # camera_id -> float timestamp of last update
        self._target_person_id = None
        self._target_bank_norm = []

    def reset(self):
        """Clear all active tracks and global identities (e.g. on /reset or new target upload)."""
        with self._lock:
            self._next_id = 1
            self._next_track_id = 1
            self._identities.clear()
            self._tracks.clear()
            self._camera_last_ts.clear()
            self._target_person_id = None
            self._target_bank_norm = []

    def _sync_target_bank_locked(self, target_embeddings):
        if not target_embeddings:
            self._target_bank_norm = []
            return
        normed = [v for v in (_normalize(e) for e in target_embeddings) if v is not None]
        self._target_bank_norm = normed

    def _prune_identities_locked(self, now):
        expired = [
            pid for pid, info in self._identities.items()
            if not info["is_target"] and (now - info["last_seen_ts"]) > self.identity_ttl_seconds
        ]
        for pid in expired:
            del self._identities[pid]
        if len(self._identities) > self.max_identities:
            candidates = sorted(
                ((pid, info) for pid, info in self._identities.items() if not info["is_target"]),
                key=lambda item: item[1]["last_seen_ts"],
            )
            for pid, _ in candidates[: max(0, len(self._identities) - self.max_identities)]:
                del self._identities[pid]

    def _mint_identity_locked(self, embeddings, camera_id, now, is_target=False, score=0.0):
        if is_target and self._target_person_id and self._target_person_id in self._identities:
            return self._target_person_id
        person_id = f"P-{self._next_id:03d}"
        self._next_id += 1
        gallery = []
        for emb in embeddings:
            if len(gallery) >= self.max_gallery_per_id:
                break
            gallery.append(emb)
        self._identities[person_id] = {
            "person_id": person_id,
            "is_target": bool(is_target),
            "embeddings": gallery,
            "first_seen_ts": now,
            "last_seen_ts": now,
            "last_camera_id": camera_id,
            "cameras_seen": [camera_id],
            "last_score": float(score),
        }
        if is_target:
            self._target_person_id = person_id
        return person_id

    def _append_gallery_locked(self, info, embeddings):
        """Add diverse new appearance vectors so cross-camera angle/lighting changes stay linked."""
        if not embeddings or not info["embeddings"]:
            return
        for emb in embeddings:
            sim = _max_cosine([emb], info["embeddings"])
            # Store genuinely distinct views (avoid filling gallery with near-identical frames).
            if sim < 0.88:
                if len(info["embeddings"]) < self.max_gallery_per_id:
                    info["embeddings"].append(emb)
                else:
                    # Replace oldest non-anchor vector to keep initial anchor stable.
                    info["embeddings"][1:] = info["embeddings"][2:] + [emb]

    def _match_track_indices_locked(self, tracks, boxes):
        """Greedy highest-IoU spatial association between incoming boxes and camera tracks."""
        pairs = []
        for ti, tr in enumerate(tracks):
            for bi, box in enumerate(boxes):
                overlap = _iou(tr["box"], box)
                dist_ratio = _center_dist_ratio(tr["box"], box)
                if overlap >= 0.25 or (tr["missed_frames"] <= 3 and dist_ratio <= 0.75):
                    score = overlap + max(0.0, 0.35 - dist_ratio * 0.4)
                    pairs.append((score, ti, bi, overlap))
        pairs.sort(key=lambda item: item[0], reverse=True)

        box_to_track = {}
        used_tracks = set()
        for _, ti, bi, overlap in pairs:
            if ti in used_tracks or bi in box_to_track:
                continue
            used_tracks.add(ti)
            box_to_track[bi] = (ti, overlap)
        return box_to_track

    def select_embedding_indices(self, camera_id, boxes, frame_index, has_target_bank=True):
        """Decide which detected boxes need fresh SFace embedding extraction this frame.

        Skips redundant SFace calls for boxes firmly continuing an existing verified track
        (IoU >= 0.55 and within `reid_interval_frames`), cutting inference cost dramatically.
        """
        with self._lock:
            tracks = self._tracks.get(camera_id, [])
            if not tracks:
                return set(range(len(boxes))), {}

            box_to_track = self._match_track_indices_locked(tracks, boxes)
            need_emb = set()
            for bi in range(len(boxes)):
                match = box_to_track.get(bi)
                if match is None:
                    need_emb.add(bi)
                    continue
                ti, overlap = match
                tr = tracks[ti]
                age = frame_index - tr["last_reid_frame"]
                # Always extract embeddings for new/unconfirmed/drifting tracks or on periodic re-check.
                if (
                    age < 0
                    or overlap < 0.55
                    or tr["missed_frames"] > 0
                    or age >= self.reid_interval_frames
                    or (has_target_bank and not tr["is_target"] and tr["person_id"] is None)
                ):
                    need_emb.add(bi)
            return need_emb, box_to_track

    def update(self, camera_id, boxes, embeddings_by_idx, frame_size, frame_index,
               target_embeddings=None, target_threshold=0.38, now=None):
        """Update tracks for `camera_id` and return all live + persisted tracked boxes.

        Each returned dict has:
          box, person_id, track_id, is_match (target match), score, predicted, cameras_seen
        """
        if now is None:
            now = time.time()
        frame_h, frame_w = frame_size
        thr = float(target_threshold)
        reid_thr = max(self.reid_threshold, thr)

        with self._lock:
            self._prune_identities_locked(now)
            if target_embeddings is not None:
                self._sync_target_bank_locked(target_embeddings)
            target_bank = self._target_bank_norm

            prev_cam_ts = self._camera_last_ts.get(camera_id)
            dt = max(0.0, now - prev_cam_ts) if prev_cam_ts is not None else 0.0
            self._camera_last_ts[camera_id] = now

            # Adaptive smoothing: smooth jitter at high FPS, snap straight to fresh box on slow/gappy streams.
            if prev_cam_ts is None or dt >= 0.25:
                eff_alpha = 1.0
            elif dt <= 0.12:
                eff_alpha = self.smooth_alpha
            else:
                frac = (dt - 0.12) / (0.25 - 0.12)
                eff_alpha = self.smooth_alpha + (1.0 - self.smooth_alpha) * frac

            tracks = self._tracks.get(camera_id, [])
            box_to_track = self._match_track_indices_locked(tracks, boxes)

            assigned_tracks = set()
            used_person_ids_in_frame = set()
            new_tracks = []
            results = []

            # Process tracked target and highest-scoring target matches first so two faces
            # in the same frame never clone the same Person ID or steal the target's ID.
            target_sims = {}
            norm_embs_by_idx = {}
            for bi in range(len(boxes)):
                norm_embs = [
                    v for v in (_normalize(e) for e in embeddings_by_idx.get(bi, []))
                    if v is not None
                ]
                norm_embs_by_idx[bi] = norm_embs
                target_sims[bi] = _max_cosine(norm_embs, target_bank) if (target_bank and norm_embs) else -1.0

            ordered_indices = sorted(
                range(len(boxes)),
                key=lambda bi: (
                    0 if (bi in box_to_track and tracks[box_to_track[bi][0]]["is_target"]) else (
                        1 if target_sims[bi] >= thr else (2 if bi in box_to_track else 3)
                    ),
                    -target_sims[bi],
                ),
            )

            for bi in ordered_indices:
                raw_box = boxes[bi]
                norm_embs = norm_embs_by_idx[bi]
                prev_match = box_to_track.get(bi)
                prev_tr = tracks[prev_match[0]] if prev_match is not None else None
                if prev_match is not None:
                    assigned_tracks.add(prev_match[0])

                person_id = prev_tr["person_id"] if prev_tr else None
                is_target = prev_tr["is_target"] if prev_tr else False
                score = prev_tr["score"] if prev_tr else 0.0
                last_reid_frame = prev_tr["last_reid_frame"] if prev_tr else frame_index

                # Re-identify whenever fresh embeddings were extracted for this detection.
                if norm_embs:
                    last_reid_frame = frame_index
                    target_sim = target_sims[bi]
                    target_pid_available = (
                        self._target_person_id is None
                        or self._target_person_id not in used_person_ids_in_frame
                    )

                    if target_bank and target_sim >= thr and target_pid_available:
                        person_id = self._mint_identity_locked(
                            norm_embs, camera_id, now, is_target=True, score=target_sim
                        )
                        is_target = True
                        score = target_sim
                        self._append_gallery_locked(self._identities[person_id], norm_embs)
                    else:
                        # Cross-camera global identity matching (exclude IDs already used by another face here).
                        best_pid = None
                        best_sim = -1.0
                        for pid, info in self._identities.items():
                            if pid in used_person_ids_in_frame:
                                continue
                            if info["is_target"]:
                                # Target must meet target threshold above; don't confuse strangers with target.
                                continue
                            sim = _max_cosine(norm_embs, info["embeddings"])
                            if sim > best_sim:
                                best_sim = sim
                                best_pid = pid

                        if best_pid is not None and best_sim >= reid_thr:
                            person_id = best_pid
                            is_target = False
                            score = best_sim
                            self._append_gallery_locked(self._identities[person_id], norm_embs)
                        elif person_id is not None and person_id in self._identities and person_id not in used_person_ids_in_frame:
                            # Keep existing track ID if still matching reasonably or newly occluded,
                            # preventing flicker ID-switching during temporary pose/light drops.
                            if is_target and target_bank and target_sim >= (thr - 0.10):
                                score = max(0.0, target_sim)
                            elif not is_target:
                                cur_sim = _max_cosine(norm_embs, self._identities[person_id]["embeddings"])
                                if cur_sim >= (reid_thr - 0.12):
                                    score = max(0.0, cur_sim)
                                else:
                                    person_id = self._mint_identity_locked(
                                        norm_embs, camera_id, now, is_target=False, score=0.0
                                    )
                                    is_target = False
                                    score = 0.0
                            else:
                                person_id = self._mint_identity_locked(
                                    norm_embs, camera_id, now, is_target=False, score=0.0
                                )
                                is_target = False
                                score = 0.0
                        else:
                            person_id = self._mint_identity_locked(
                                norm_embs, camera_id, now, is_target=False, score=0.0
                            )
                            is_target = False
                            score = 0.0
                elif person_id is None:
                    # Safety fallback if detection had no embedding yet.
                    person_id = f"P-{self._next_id:03d}"
                    self._next_id += 1

                used_person_ids_in_frame.add(person_id)

                # Smooth bounding box & velocity (snap immediately when frame gap is large so boxes never lag/stick).
                if prev_tr is not None:
                    px, py, pw, ph = prev_tr["box"]
                    nx, ny, nw, nh = raw_box
                    if dt <= 0.25:
                        vx = (nx - px) * 0.5 + prev_tr["vx"] * 0.5
                        vy = (ny - py) * 0.5 + prev_tr["vy"] * 0.5
                    else:
                        vx, vy = 0.0, 0.0
                    a = eff_alpha
                    sm_box = _clamp_box(
                        a * nx + (1.0 - a) * px,
                        a * ny + (1.0 - a) * py,
                        a * nw + (1.0 - a) * pw,
                        a * nh + (1.0 - a) * ph,
                        frame_w, frame_h,
                    )
                    track_id = prev_tr["track_id"]
                else:
                    vx, vy = 0.0, 0.0
                    sm_box = _clamp_box(*raw_box, frame_w, frame_h)
                    track_id = self._next_track_id
                    self._next_track_id += 1

                info = self._identities.get(person_id)
                cams_seen = [camera_id]
                if info is not None:
                    info["last_seen_ts"] = now
                    info["last_camera_id"] = camera_id
                    if camera_id not in info["cameras_seen"]:
                        info["cameras_seen"].append(camera_id)
                    info["last_score"] = float(score)
                    cams_seen = list(info["cameras_seen"])

                tr_obj = {
                    "track_id": track_id,
                    "person_id": person_id,
                    "is_target": bool(is_target),
                    "box": sm_box,
                    "vx": float(max(-20.0, min(20.0, vx))),
                    "vy": float(max(-20.0, min(20.0, vy))),
                    "score": float(max(0.0, score)),
                    "missed_frames": 0,
                    "last_seen_ts": now,
                    "last_reid_frame": last_reid_frame,
                    "cameras_seen": cams_seen,
                }
                new_tracks.append(tr_obj)
                results.append({
                    "box": sm_box,
                    "person_id": person_id,
                    "track_id": track_id,
                    "is_match": bool(is_target),
                    "score": round(float(max(0.0, score)), 3),
                    "predicted": False,
                    "cameras_seen": cams_seen,
                })

            # Keep unmatched active tracks alive briefly with damped motion (zero flicker on smooth streams),
            # but never hold stale boxes across long frame gaps (prevents boxes sticking on slow/paused streams).
            allow_hold = dt <= 0.45
            for ti, tr in enumerate(tracks):
                if ti in assigned_tracks:
                    continue
                if tr["person_id"] in used_person_ids_in_frame:
                    continue
                if (
                    not allow_hold
                    or tr["missed_frames"] >= self.max_missed_frames
                    or (now - tr["last_seen_ts"]) > self.persist_seconds
                ):
                    continue
                dvx = tr["vx"] * 0.6 if dt <= 0.25 else 0.0
                dvy = tr["vy"] * 0.6 if dt <= 0.25 else 0.0
                px, py, pw, ph = tr["box"]
                pred_box = _clamp_box(px + dvx, py + dvy, pw, ph, frame_w, frame_h)
                held = {
                    **tr,
                    "box": pred_box,
                    "vx": dvx,
                    "vy": dvy,
                    "missed_frames": tr["missed_frames"] + 1,
                }
                new_tracks.append(held)
                results.append({
                    "box": pred_box,
                    "person_id": tr["person_id"],
                    "track_id": tr["track_id"],
                    "is_match": bool(tr["is_target"]),
                    "score": round(float(max(0.0, tr["score"])), 3),
                    "predicted": True,
                    "cameras_seen": list(tr.get("cameras_seen", [camera_id])),
                })

            self._tracks[camera_id] = new_tracks
            return results

    def snapshot(self):
        """Return summary of tracked global identities across all cameras."""
        with self._lock:
            items = []
            for pid, info in sorted(
                self._identities.items(),
                key=lambda kv: (0 if kv[1]["is_target"] else 1, -kv[1]["last_seen_ts"]),
            ):
                items.append({
                    "person_id": pid,
                    "is_target": info["is_target"],
                    "last_camera": info["last_camera_id"],
                    "cameras_seen": list(info["cameras_seen"]),
                    "last_score": round(float(info["last_score"]), 3),
                    "last_seen_ts": int(info["last_seen_ts"]),
                })
            return items
