"""Lightweight Supabase REST + Storage client using Python stdlib only.

Reads credentials strictly from environment variables (or local .env file):
  - SUPABASE_URL
  - SUPABASE_SECRET_KEY   (server-side only; sent in `apikey` header, never Bearer JWT)
  - SUPABASE_BUCKET       (default: camera-evidence)
"""

import json
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request


def load_env_file(env_path=None):
    """Load key=value pairs from .env without overriding already-set environment variables."""
    if env_path is None:
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        pass


class SupabaseStore:
    def __init__(self):
        load_env_file()
        self.url = os.environ.get("SUPABASE_URL", "").rstrip("/")
        self.secret_key = os.environ.get("SUPABASE_SECRET_KEY", "").strip()
        self.bucket = os.environ.get("SUPABASE_BUCKET", "camera-evidence").strip() or "camera-evidence"
        self.table = "recognition_records"
        self.enabled = bool(self.url and self.secret_key)
        self._bucket_checked = False

    def _headers(self, extra=None):
        headers = {
            "apikey": self.secret_key,
            "Accept": "application/json",
            "User-Agent": "camera-project-backend/1.0",
        }
        if extra:
            headers.update(extra)
        return headers

    def _request(self, method, path, data=None, headers=None, timeout=6):
        req = urllib.request.Request(
            self.url + path,
            data=data,
            headers=self._headers(headers),
            method=method,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if not raw:
                return resp.status, None
            try:
                return resp.status, json.loads(raw.decode("utf-8"))
            except ValueError:
                return resp.status, raw.decode("utf-8", errors="replace")

    def status(self):
        """Check connectivity, storage bucket, and table availability (never exposes keys)."""
        if not self.enabled:
            return {
                "configured": False,
                "connected": False,
                "table_ready": False,
                "bucket": self.bucket,
                "error": "SUPABASE_URL or SUPABASE_SECRET_KEY not set",
            }
        try:
            self._request("GET", "/storage/v1/bucket")
        except urllib.error.HTTPError as e:
            return {
                "configured": True,
                "connected": False,
                "table_ready": False,
                "bucket": self.bucket,
                "error": f"Supabase HTTP {e.code}",
            }
        except Exception as e:
            return {
                "configured": True,
                "connected": False,
                "table_ready": False,
                "bucket": self.bucket,
                "error": str(e),
            }

        try:
            self._request("GET", f"/rest/v1/{self.table}?select=id&limit=1")
            return {
                "configured": True,
                "connected": True,
                "table_ready": True,
                "bucket": self.bucket,
                "error": None,
            }
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            msg = "Run supabase_schema.sql in Supabase SQL Editor" if e.code == 404 or "PGRST205" in body else f"Table error HTTP {e.code}"
            return {
                "configured": True,
                "connected": True,
                "table_ready": False,
                "bucket": self.bucket,
                "error": msg,
            }
        except Exception as e:
            return {
                "configured": True,
                "connected": True,
                "table_ready": False,
                "bucket": self.bucket,
                "error": str(e),
            }

    def ensure_bucket(self):
        """Ensure private storage bucket exists."""
        if not self.enabled:
            return False
        if self._bucket_checked:
            return True
        try:
            _, buckets = self._request("GET", "/storage/v1/bucket")
            names = {b.get("name") for b in (buckets or []) if isinstance(b, dict)}
            if self.bucket not in names:
                payload = json.dumps({
                    "id": self.bucket,
                    "name": self.bucket,
                    "public": False,
                }).encode("utf-8")
                self._request(
                    "POST",
                    "/storage/v1/bucket",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
            self._bucket_checked = True
            return True
        except Exception as e:
            print(f"[SUPABASE] Bucket check failed: {e}")
            return False

    def upload_image(self, local_path, remote_path):
        """Upload a local image file to private Supabase Storage. Returns remote_path or None."""
        if not self.enabled or not os.path.isfile(local_path):
            return None
        if not self.ensure_bucket():
            return None
        try:
            ctype = mimetypes.guess_type(local_path)[0] or "image/jpeg"
            with open(local_path, "rb") as fh:
                content = fh.read()
            safe_path = urllib.parse.quote(remote_path.lstrip("/"), safe="/")
            self._request(
                "POST",
                f"/storage/v1/object/{self.bucket}/{safe_path}",
                data=content,
                headers={"Content-Type": ctype, "x-upsert": "true"},
                timeout=8,
            )
            return remote_path.lstrip("/")
        except urllib.error.HTTPError as e:
            print(f"[SUPABASE] Upload HTTP {e.code} for {remote_path}")
            return None
        except Exception as e:
            print(f"[SUPABASE] Upload failed for {remote_path}: {e}")
            return None

    def get_signed_urls(self, paths, expires_in=3600):
        """Batch-sign private object paths. Returns dict {path: full_signed_url}."""
        unique = [p for p in dict.fromkeys(paths) if p]
        if not self.enabled or not unique:
            return {}
        try:
            payload = json.dumps({"expiresIn": expires_in, "paths": unique}).encode("utf-8")
            _, body = self._request(
                "POST",
                f"/storage/v1/object/sign/{self.bucket}",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            signed = {}
            for item in body or []:
                p = item.get("path")
                surl = item.get("signedURL") or item.get("signedUrl")
                if p and surl:
                    if surl.startswith("http"):
                        signed[p] = surl
                    elif surl.startswith("/storage/"):
                        signed[p] = self.url + surl
                    else:
                        signed[p] = self.url + "/storage/v1" + surl
            return signed
        except Exception as e:
            print(f"[SUPABASE] Sign URLs failed: {e}")
            return {}

    def _strip_optional_location(self, payload, err_body):
        """Fallback when DB table predates evidence_location: fold location into evidence_camera."""
        if "evidence_location" not in payload:
            return None
        if "evidence_location" not in err_body and "PGRST204" not in err_body:
            return None
        retry = dict(payload)
        loc = retry.pop("evidence_location", None)
        cam = retry.get("evidence_camera")
        if loc and cam and loc.lower() not in cam.lower():
            retry["evidence_camera"] = f"{cam} @ {loc}"
        elif loc and not cam:
            retry["evidence_camera"] = loc
        return retry

    def create_record(self, payload):
        """Insert a recognition record row. Returns created row dict or None."""
        if not self.enabled:
            return None
        try:
            _, body = self._request(
                "POST",
                f"/rest/v1/{self.table}",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Prefer": "return=representation",
                },
            )
            if isinstance(body, list) and body:
                return body[0]
            return None
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            retry = self._strip_optional_location(payload, err_body) if e.code == 400 else None
            if retry is not None:
                return self.create_record(retry)
            print(f"[SUPABASE] Insert HTTP {e.code}: {err_body[:200]}")
            return None
        except Exception as e:
            print(f"[SUPABASE] Insert failed: {e}")
            return None

    def update_record(self, record_id, updates):
        """Update a recognition record row by UUID. Returns updated row or None."""
        if not self.enabled or not record_id:
            return None
        try:
            encoded_id = urllib.parse.quote(str(record_id), safe="")
            _, body = self._request(
                "PATCH",
                f"/rest/v1/{self.table}?id=eq.{encoded_id}",
                data=json.dumps(updates).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Prefer": "return=representation",
                },
            )
            if isinstance(body, list) and body:
                return body[0]
            return None
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            retry = self._strip_optional_location(updates, err_body) if e.code == 400 else None
            if retry is not None:
                return self.update_record(record_id, retry)
            print(f"[SUPABASE] Update HTTP {e.code}: {err_body[:200]}")
            return None
        except Exception as e:
            print(f"[SUPABASE] Update failed: {e}")
            return None

    def list_records(self, limit=50):
        """Fetch latest recognition records with signed URLs for private images."""
        if not self.enabled:
            return None
        try:
            _, rows = self._request(
                "GET",
                f"/rest/v1/{self.table}?select=*&order=created_at.desc&limit={int(limit)}",
            )
        except Exception as e:
            print(f"[SUPABASE] List records failed: {e}")
            return None

        if not isinstance(rows, list):
            return None

        paths = []
        for row in rows:
            if row.get("uploaded_storage_path"):
                paths.append(row["uploaded_storage_path"])
            if row.get("evidence_storage_path"):
                paths.append(row["evidence_storage_path"])
        signed = self.get_signed_urls(paths)

        for row in rows:
            up = row.get("uploaded_storage_path")
            ev = row.get("evidence_storage_path")
            row["uploaded_image_url"] = signed.get(up) if up else None
            row["evidence_image_url"] = signed.get(ev) if ev else None
        return rows
