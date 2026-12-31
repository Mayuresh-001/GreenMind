#!/usr/bin/env python3
"""
GreenMind AI Waste Intelligence & Material Research Server
----------------------------------------------------------
Production-grade local & self-hosted backend providing:
1. SQLite persistent storage (users, sessions, scans, api_cache)
2. Secure image upload storage & deletion controls (uploads/)
3. PBKDF2-HMAC-SHA256 user authentication & session isolation
4. Secure server-side Gemini Multimodal Vision API (/api/vision-classify)
   with timeout, exponential backoff retry, and strict schema validation
5. Live External Search & Material Research API (/api/research)
   combining Wikipedia Search/Summary API, optional Google Custom Search API,
   and Gemini AI synthesis with strict separation of AI predictions vs external facts
6. Sliding-window rate limiting, input/image validation, and CORS protection
"""

import base64
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from http.cookies import SimpleCookie
from http.server import HTTPServer, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from PIL import Image, ImageOps
    import numpy as np
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except ImportError:
    genai = None
    genai_types = None
    HAS_GENAI = False

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
DIRECTORY = Path(__file__).resolve().parent
DB_PATH = DIRECTORY / "greenmind.db"
UPLOADS_DIR = DIRECTORY / "uploads"
MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MB HTTP JSON cap so 10 MB base64 payloads fit completely
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB decoded image cap
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days

ALLOWED_ORIGINS = {
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:3000",
    "https://mayuresh-001.github.io",
    "https://mayureshpolke36-sketch.github.io",
}

GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash"]
USER_AGENT = "GreenMind-WasteIntelligence/3.0 (https://mayuresh-001.github.io/GreenMind/)"

db_lock = threading.Lock()
rate_lock = threading.Lock()
rate_buckets = defaultdict(deque)
gemini_quota_lock = threading.Lock()
_gemini_quota_blocked_until = 0.0
_gemini_quota_note = ""


class GeminiQuotaCooldownError(RuntimeError):
    def __init__(self, remaining_sec, message):
        super().__init__(message)
        self.remaining_sec = int(max(1, remaining_sec))


def get_gemini_cooldown_remaining():
    with gemini_quota_lock:
        rem = _gemini_quota_blocked_until - time.time()
        return max(0, int(round(rem))) if rem > 0 else 0


def trip_gemini_quota_cooldown(seconds=90, reason=""):
    global _gemini_quota_blocked_until, _gemini_quota_note
    sec = max(15, min(int(seconds or 90), 600))
    with gemini_quota_lock:
        _gemini_quota_blocked_until = max(_gemini_quota_blocked_until, time.time() + sec)
        _gemini_quota_note = str(reason or "Gemini API quota limit reached (HTTP 429).")[:240]
    return get_gemini_cooldown_remaining()


def _extract_retry_seconds(text_or_hdr, default_sec=90):
    m = re.search(r"retry\s*(?:in|after)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s?", str(text_or_hdr or ""), re.IGNORECASE)
    if m:
        try:
            return max(15, min(int(float(m.group(1)) + 2), 600))
        except Exception:
            pass
    return default_sec


# ============================================================
# ENVIRONMENT CONFIGURATION (SERVER-SIDE ONLY)
# ============================================================
def load_env_file():
    """Load environment variables from .env in project root without overwriting system env."""
    env_path = DIRECTORY / ".env"
    if not env_path.exists():
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k and not os.environ.get(k):
                        os.environ[k] = v
    except Exception as e:
        print(f"[ENV] Error loading .env: {e}")


load_env_file()


def get_gemini_api_key():
    """Return server-side Gemini API key from environment/.env only."""
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def get_google_cse_config():
    """Return optional Google Programmable Search (Custom Search JSON API) credentials."""
    key = (os.environ.get("GOOGLE_CSE_API_KEY") or "").strip()
    cx = (os.environ.get("GOOGLE_CSE_CX") or "").strip()
    return key, cx


def get_google_maps_api_key():
    """Return optional server-side Google Maps Geocoding API key from .env/environment."""
    return (os.environ.get("GOOGLE_MAPS_API_KEY") or "").strip()


# ============================================================
# SQLITE PERSISTENCE LAYER
# ============================================================
def get_db_conn():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db():
    """Initialize SQLite schema and ensure uploads directory exists."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with db_lock:
        conn = get_db_conn()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_key TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT 'credentials',
                    password_salt TEXT,
                    password_hash TEXT,
                    picture TEXT,
                    created_at TEXT NOT NULL,
                    last_login TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_key TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_key) REFERENCES users(user_key) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS scans (
                    scan_id TEXT PRIMARY KEY,
                    user_key TEXT NOT NULL,
                    record_type TEXT NOT NULL CHECK(record_type IN ('REAL', 'DEMO')),
                    object_name TEXT NOT NULL,
                    objects_detected_json TEXT,
                    category TEXT NOT NULL,
                    primary_material TEXT NOT NULL,
                    secondary_material TEXT,
                    plastic_code TEXT,
                    components_json TEXT,
                    biodegradability TEXT NOT NULL,
                    recyclable TEXT NOT NULL,
                    compostable TEXT NOT NULL,
                    reusability TEXT,
                    confidence REAL,
                    confidence_tier TEXT NOT NULL,
                    quality_status TEXT NOT NULL,
                    weight_kg REAL,
                    decomp_years REAL,
                    decomp_label TEXT,
                    co2_avoided_kg REAL,
                    environmental_json TEXT,
                    research_json TEXT,
                    image_path TEXT,
                    timestamp_iso TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_key) REFERENCES users(user_key) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_scans_user_time ON scans(user_key, timestamp_iso DESC);
                CREATE INDEX IF NOT EXISTS idx_scans_user_type ON scans(user_key, record_type);

                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    retrieved_at TEXT NOT NULL
                );
                """
            )
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(scans)").fetchall()}
            for col_name, col_def in (
                ("extra_meta_json", "TEXT"),
                ("reclassification_json", "TEXT"),
                ("reanalysis_json", "TEXT"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE scans ADD COLUMN {col_name} {col_def}")
            existing_user_cols = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
            for col_name, col_def in (
                ("location", "TEXT"),
                ("location_lat", "REAL"),
                ("location_lon", "REAL"),
                ("location_accuracy_m", "REAL"),
                ("location_city", "TEXT"),
                ("location_state", "TEXT"),
                ("location_country", "TEXT"),
                ("location_source", "TEXT"),
                ("location_updated_at", "TEXT"),
                ("bio", "TEXT"),
                ("preferences_json", "TEXT"),
            ):
                if col_name not in existing_user_cols:
                    conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")
            conn.commit()
        finally:
            conn.close()


init_db()


# ============================================================
# CRYPTO & SECURITY HELPERS
# ============================================================
def hash_password(password, salt_hex=None):
    if not salt_hex:
        salt_hex = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 120_000)
    return salt_hex, dk.hex()


def verify_password(password, salt_hex, expected_hash_hex):
    if not salt_hex or not expected_hash_hex:
        return False
    _, actual = hash_password(password, salt_hex)
    return hmac.compare_digest(actual, expected_hash_hex)


def check_rate_limit(client_ip, bucket="api", limit=120, window_sec=60):
    now = time.time()
    key = f"{bucket}:{client_ip}"
    with rate_lock:
        q = rate_buckets[key]
        while q and (now - q[0]) > window_sec:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True


def detect_image_mime(raw_bytes):
    """Validate image magic bytes rather than trusting file extension or MIME string."""
    if not raw_bytes or len(raw_bytes) < 12:
        return None
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def safe_user_folder(user_key):
    digest = hashlib.sha256(user_key.encode("utf-8")).hexdigest()[:16]
    folder = UPLOADS_DIR / digest
    folder.mkdir(parents=True, exist_ok=True)
    return digest, folder


def _composite_rgb_white(img):
    """Flatten RGBA/LA/palette transparency onto clean white RGB before JPEG encoding or luma check."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def save_scan_image(user_key, scan_id, data_url):
    """Validate, optionally downscale, and persist scan thumbnail securely on disk."""
    if not data_url or not isinstance(data_url, str) or ";base64," not in data_url:
        return None
    _, _, b64_part = data_url.partition(";base64,")
    try:
        raw_bytes = base64.b64decode(re.sub(r"\s+", "", b64_part), validate=True)
    except Exception:
        return None
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds 10 MB maximum upload size.")
    mime = detect_image_mime(raw_bytes)
    if not mime:
        raise ValueError("Unsupported or invalid image file signature.")

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", scan_id)
    if not safe_id:
        safe_id = secrets.token_hex(8)
    digest, folder = safe_user_folder(user_key)
    filename = f"{safe_id}.jpg"
    target_path = folder / filename

    if HAS_PIL:
        try:
            opened = Image.open(io.BytesIO(raw_bytes))
            opened = ImageOps.exif_transpose(opened)
            img = _composite_rgb_white(opened)
            img.thumbnail((1280, 1280))
            img.save(target_path, format="JPEG", quality=88, optimize=True)
            return f"/uploads/{digest}/{filename}"
        except Exception:
            pass

    ext = "png" if mime == "image/png" else ("webp" if mime == "image/webp" else "jpg")
    filename = f"{safe_id}.{ext}"
    with open(folder / filename, "wb") as f:
        f.write(raw_bytes)
    return f"/uploads/{digest}/{filename}"


def delete_image_file(image_path):
    """Delete a stored image file safely if it resides inside UPLOADS_DIR."""
    if not image_path or not image_path.startswith("/uploads/"):
        return
    rel = image_path[len("/uploads/"):]
    candidate = (UPLOADS_DIR / rel).resolve()
    if UPLOADS_DIR.resolve() in candidate.parents and candidate.is_file():
        try:
            candidate.unlink()
        except Exception as e:
            print(f"[UPLOADS] Failed deleting {candidate}: {e}")


# ============================================================
# HTTP JSON CALL WITH RETRY & BACKOFF
# ============================================================
def http_json_request(url, payload=None, headers=None, timeout=12, retries=2):
    """Execute HTTP GET/POST JSON request with retries on transient 429/502/503/504 errors."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
        method = "POST"

    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {body[:240] or e.reason}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.8 * (2 ** attempt))
                continue
            raise last_err
        except Exception as e:
            last_err = RuntimeError(str(e))
            if attempt < retries:
                time.sleep(0.6 * (2 ** attempt))
                continue
            raise last_err
    raise last_err


def call_gemini_with_fallback(payload, api_key, timeout=10):
    """Try supported Gemini models in order, surfacing clear quota/auth errors and avoiding quota hammering."""
    rem = get_gemini_cooldown_remaining()
    if rem > 0:
        raise GeminiQuotaCooldownError(rem, f"Gemini API quota cooldown active ({rem}s remaining after HTTP 429).")

    last_error = None
    saw_quota = False
    for model_name in GEMINI_MODELS[:3]:
        url = f"https://generativelanguage.googleapis.com/v1/models/{model_name}:generateContent"
        for backoff_idx in range(2):
            try:
                resp = http_json_request(url, payload=payload, headers={"x-goog-api-key": api_key}, timeout=min(timeout, 6), retries=0)
                return resp, model_name
            except RuntimeError as e:
                msg = str(e)
                last_error = e
                if "HTTP 400" in msg and "API_KEY" in msg.upper():
                    raise RuntimeError("Invalid Gemini API key configured on server.")
                if "HTTP 401" in msg or "HTTP 403" in msg:
                    raise RuntimeError(f"Gemini API authorization error: {msg}")
                if "HTTP 429" in msg:
                    cd = trip_gemini_quota_cooldown(_extract_retry_seconds(msg, 90), msg)
                    raise GeminiQuotaCooldownError(cd, f"Gemini API quota limit exceeded (HTTP 429). Cooldown active for {cd}s.")
                if "HTTP 404" in msg or "HTTP 503" in msg or "HTTP 500" in msg or "timed out" in msg.lower():
                    if backoff_idx == 0 and ("HTTP 503" in msg or "HTTP 500" in msg):
                        time.sleep(1.0 * (2 ** backoff_idx))
                        continue
                    break
                break
    if saw_quota:
        cd = trip_gemini_quota_cooldown(_extract_retry_seconds(str(last_error), 90), str(last_error))
        raise GeminiQuotaCooldownError(cd, f"Gemini API quota limit exceeded (HTTP 429). Cooldown active for {cd}s.")
    raise last_error or RuntimeError("All Gemini endpoints failed.")


def parse_json_from_model_text(text_content):
    cleaned = (text_content or "").strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise ValueError("Model returned non-JSON response.")


def call_gemini_vision_with_sdk(img_bytes, mime_type, api_key, timeout=25):
    """Call Gemini multimodal vision using the official google-genai SDK (or REST fallback)."""
    rem = get_gemini_cooldown_remaining()
    if rem > 0:
        raise GeminiQuotaCooldownError(rem, f"Gemini Vision API quota cooldown active ({rem}s remaining after HTTP 429).")

    if not HAS_GENAI:
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": VISION_PROMPT},
                        {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(img_bytes).decode("ascii")}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        resp, model_used = call_gemini_with_fallback(payload, api_key, timeout=timeout)
        cand = (resp.get("candidates") or [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join([p.get("text", "") for p in parts]).strip()
        return text, model_used

    client = genai.Client(api_key=api_key, http_options={"timeout": int(timeout * 1000)})
    last_error = None
    saw_timeout = False
    saw_quota = False
    for model_name in GEMINI_MODELS:
        for use_thinking_zero in (True, False):
            try:
                cfg_kwargs = {"temperature": 0.1, "response_mime_type": "application/json"}
                if use_thinking_zero and hasattr(genai_types, "ThinkingConfig"):
                    cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        VISION_PROMPT,
                        genai_types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                    ],
                    config=genai_types.GenerateContentConfig(**cfg_kwargs),
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text and getattr(response, "candidates", None):
                    parts = getattr(response.candidates[0].content, "parts", []) or []
                    text = "".join([getattr(p, "text", "") or "" for p in parts]).strip()
                if not text:
                    raise ValueError("Gemini Vision returned an empty response.")
                return text, model_name
            except Exception as e:
                last_error = e
                msg = str(e)
                up = msg.upper()
                if "API_KEY" in up or "API KEY" in up or "401" in msg or "403" in msg or "PERMISSION_DENIED" in up:
                    raise RuntimeError("Invalid or unauthorized Gemini API key configured on server.")
                if "429" in msg or "RESOURCE_EXHAUSTED" in up or "QUOTA" in up:
                    saw_quota = True
                    if use_thinking_zero:
                        time.sleep(1.5)
                        continue
                    break  # try fallback model cleanly instead of instant abort
                if ("400" in msg or "INVALID_ARGUMENT" in up) and use_thinking_zero:
                    continue  # retry same model without thinking_budget=0
                if "404" in msg or "NOT_FOUND" in up or "500" in msg:
                    break  # move on to next fallback model
                if "503" in msg or "UNAVAILABLE" in up:
                    if use_thinking_zero:
                        time.sleep(1.5)
                        continue
                    break
                if "TIMEOUT" in up or "TIMED OUT" in up or "DEADLINE_EXCEEDED" in up:
                    saw_timeout = True
                    break
                break
    if saw_quota:
        cd = trip_gemini_quota_cooldown(_extract_retry_seconds(str(last_error), 90), str(last_error))
        raise GeminiQuotaCooldownError(cd, f"Gemini Vision API quota limit exceeded (HTTP 429). Cooldown active for {cd}s.")
    if saw_timeout and last_error and ("TIMEOUT" in str(last_error).upper() or "TIMED OUT" in str(last_error).upper()):
        raise TimeoutError(f"Gemini Vision request timed out: {last_error}")
    raise last_error or RuntimeError("All Gemini Vision endpoints failed.")


# ============================================================
# VISION QUALITY & GEMINI MULTIMODAL VISION CLASSIFIER
# ============================================================
VISION_PROMPT = """
You are an expert Multimodal AI Vision Assistant, Materials Scientist, and Waste Analyst.
Analyze the ACTUAL photograph carefully and truthfully.

CRITICAL RULES:
1. Identify the ACTUAL object(s) shown in the photograph (never restrict to a fixed list — recognize everyday items, tools, stationery, clothing/textiles, electronics, appliances, packaging, containers, food items, furniture, or mixed objects).
2. Provide BOTH the everyday common_name and an accurate technical_name, plus a concise visual description referencing visible details (shape, texture, stitching, labels, ports, hinges, springs, optical finish).
3. Break down every visible component:
   - component_name, material, material_code (e.g. "PP #5", "PET #1", "N/A", "Unknown"), certainty ("Visually Supported" | "Likely / Unverified" | "Requires Physical Verification"), evidence, separable (true|false), recyclable (true|false), biodegradable (true|false).
   - Never assume an item has only one material (e.g. a plastic clothespin has a PP/polymer body AND a galvanized steel spring; a wireless earbud has ABS/PC housing AND internal Li-ion battery + PCB + copper coil; a charging cable has PVC/TPE insulation AND copper conductors + aluminum/steel connectors).
   - Never claim exact chemical composition is verified from a photograph alone when markings are unseen.
4. Choose category from: "bio" | "plastic" | "paper" | "metal" | "glass" | "textile" | "ewaste" | "hazardous" | "mixed" | "unknown" | "non_waste".
5. NEVER mark plastic, metal, glass, textiles, electronics, or unidentified items as biodegradable.
6. If blurry, too dark, obstructed, or ambiguous, return category "unknown", confidence null, uncertainties explaining why, and request a clearer photograph.
7. NEVER invent numerical confidence percentages — set "confidence" to null unless an objective visual match certainty is strictly warranted, and ALWAYS explain certainty honestly in "confidence_explanation".

Return ONLY valid JSON matching this schema:
{
  "object_name": "string",
  "common_name": "string",
  "technical_name": "string",
  "category": "bio" | "plastic" | "paper" | "metal" | "glass" | "textile" | "ewaste" | "hazardous" | "mixed" | "unknown" | "non_waste",
  "description": "string",
  "objects_detected": [
    {"name": "string", "confidence": null, "notes": "string"}
  ],
  "visual_evidence": "string",
  "primary_material": "string",
  "secondary_material": "string",
  "material_certainty": "verified_visual" | "inferred_from_object" | "uncertain",
  "plastic_code": "string",
  "is_mixed_material": true | false,
  "possible_uses": ["string"],
  "components": [
    {
      "component_name": "string",
      "part": "string",
      "material": "string",
      "material_code": "string",
      "plastic_code": "string",
      "certainty": "Visually Supported" | "Likely / Unverified" | "Requires Physical Verification",
      "evidence": "string",
      "separable": true | false,
      "recyclable": true | false,
      "biodegradable": true | false
    }
  ],
  "biodegradability": "biodegradable" | "non_biodegradable" | "mixed_material" | "uncertain",
  "biodegradability_reason": "string",
  "recyclability": "string",
  "recyclable": "yes" | "no" | "conditional" | "unknown",
  "recyclability_reason": "string",
  "compostable": "home_compostable" | "industrial_only" | "no" | "unknown",
  "compostability_reason": "string",
  "reusability": "string",
  "confidence": null,
  "confidence_tier": "high" | "medium" | "low" | "uncertain",
  "confidence_explanation": "string",
  "uncertainties": ["string"],
  "disposal_recommendation": "string",
  "recommended_disposal": "string",
  "recycling_instructions": "string",
  "environmental_impact": "string",
  "potential_hazards": "string",
  "estimated_weight_g": number_or_null,
  "decomp_lifespan": "string",
  "decomp_years": number_or_null,
  "co2_avoided_kg": number_or_null,
  "carbon_note": "string"
}
"""


def validate_vision_payload(raw):
    out = dict(raw) if isinstance(raw, dict) else {}
    out["object_name"] = str(out.get("object_name") or out.get("common_name") or "Unknown Object").strip()[:120]
    out["common_name"] = str(out.get("common_name") or out["object_name"]).strip()[:120]
    out["technical_name"] = str(out.get("technical_name") or out["common_name"]).strip()[:140]
    out["description"] = str(out.get("description") or out.get("visual_evidence") or "Visual inspection performed.").strip()[:500]

    objs = out.get("objects_detected")
    if not isinstance(objs, list) or not objs:
        out["objects_detected"] = [{"name": out["object_name"], "confidence": out.get("confidence"), "notes": "Primary subject"}]
    else:
        clean_objs = []
        for o in objs[:8]:
            if isinstance(o, dict) and o.get("name"):
                c = o.get("confidence")
                clean_objs.append({
                    "name": str(o["name"]).strip()[:80],
                    "confidence": round(float(c), 1) if isinstance(c, (int, float)) and not isinstance(c, bool) else None,
                    "notes": str(o.get("notes") or "").strip()[:160],
                })
        out["objects_detected"] = clean_objs or [{"name": out["object_name"], "confidence": None, "notes": ""}]

    valid_cats = {"bio", "non", "plastic", "paper", "metal", "glass", "textile", "ewaste", "hazardous", "mixed", "unknown", "non_waste"}
    cat = str(out.get("category") or "unknown").lower().strip()
    out["category"] = cat if cat in valid_cats else "unknown"

    valid_mc = {"verified_visual", "inferred_from_object", "uncertain"}
    mc = str(out.get("material_certainty") or ("uncertain" if out["category"] == "unknown" else "inferred_from_object")).lower().strip()
    out["material_certainty"] = mc if mc in valid_mc else "uncertain"

    out["visual_evidence"] = str(out.get("visual_evidence") or out["description"]).strip()
    out["primary_material"] = str(out.get("primary_material") or "Unknown / Verify Material").strip()
    out["secondary_material"] = str(out.get("secondary_material") or "None identified").strip()
    out["plastic_code"] = str(out.get("plastic_code") or "N/A").strip()

    comps = out.get("components")
    norm_comps = []
    if isinstance(comps, list):
        for c in comps[:10]:
            if isinstance(c, dict):
                cname = str(c.get("component_name") or c.get("part") or "Component").strip()
                mcode = str(c.get("material_code") or c.get("plastic_code") or "N/A").strip()
                norm_comps.append({
                    "component_name": cname,
                    "part": cname,
                    "material": str(c.get("material") or "Unknown").strip(),
                    "material_code": mcode,
                    "plastic_code": mcode,
                    "certainty": str(c.get("certainty") or "Likely / Unverified").strip(),
                    "evidence": str(c.get("evidence") or "Visual appearance").strip(),
                    "separable": bool(c.get("separable", False)),
                    "recyclable": bool(c.get("recyclable", False)),
                    "biodegradable": bool(c.get("biodegradable", False)),
                })
    out["components"] = norm_comps
    out["is_mixed_material"] = bool(out.get("is_mixed_material")) if "is_mixed_material" in out else (len(norm_comps) > 1 or out["category"] in ("mixed", "ewaste"))

    uses = out.get("possible_uses")
    out["possible_uses"] = [str(u).strip()[:120] for u in uses[:6] if str(u).strip()] if isinstance(uses, list) else []

    valid_bio = {"biodegradable", "non_biodegradable", "mixed_material", "uncertain"}
    bio = str(out.get("biodegradability") or "uncertain").lower().strip()
    if out["category"] in ("non", "plastic", "metal", "glass", "textile", "ewaste", "hazardous") and bio == "biodegradable":
        bio = "non_biodegradable"
    out["biodegradability"] = bio if bio in valid_bio else "uncertain"
    out["biodegradability_reason"] = str(out.get("biodegradability_reason") or "Evaluated from identified material properties.").strip()

    valid_rec = {"yes", "no", "conditional", "unknown"}
    rec = str(out.get("recyclable") or "unknown").lower().strip()
    if rec not in valid_rec:
        rec_text = str(out.get("recyclability") or "").lower()
        if "conditional" in rec_text or "separate" in rec_text:
            rec = "conditional"
        elif "non-recycl" in rec_text or "not recycl" in rec_text or rec_text.startswith("no"):
            rec = "no"
        elif "yes" in rec_text or "recycl" in rec_text:
            rec = "yes"
        else:
            rec = "unknown"
    out["recyclable"] = rec
    out["recyclability"] = str(out.get("recyclability") or out.get("recyclability_reason") or rec).strip()
    out["recyclability_reason"] = str(out.get("recyclability_reason") or out["recyclability"] or "Check municipal sorting rules.").strip()

    valid_comp = {"home_compostable", "industrial_only", "no", "unknown"}
    comp = str(out.get("compostable") or "no").lower().strip()
    out["compostable"] = comp if comp in valid_comp else "unknown"
    out["compostability_reason"] = str(out.get("compostability_reason") or "").strip()

    out["reusability"] = str(out.get("reusability") or "Assess condition before reuse; clean intact items may be reusable.").strip()

    conf = out.get("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool):
        out["confidence"] = round(max(0.0, min(99.9, float(conf))), 1)
    else:
        out["confidence"] = None

    valid_tiers = {"high", "medium", "low", "uncertain"}
    tier = str(out.get("confidence_tier") or "uncertain").lower().strip()
    out["confidence_tier"] = tier if tier in valid_tiers else "uncertain"

    unc_list = out.get("uncertainties")
    if isinstance(unc_list, list):
        clean_unc = [str(u).strip()[:200] for u in unc_list[:6] if str(u).strip()]
    else:
        clean_unc = []
    note_str = str(out.get("uncertainty_note") or "").strip()
    if not clean_unc and note_str:
        clean_unc = [note_str]
    out["uncertainties"] = clean_unc
    out["uncertainty_note"] = note_str or (" · ".join(clean_unc) if clean_unc else "")
    out["confidence_explanation"] = str(out.get("confidence_explanation") or out["visual_evidence"] or "Visual assessment without invented probability.").strip()

    disp = str(out.get("disposal_recommendation") or out.get("recommended_disposal") or "Verify local municipal waste rules before disposal.").strip()
    out["disposal_recommendation"] = disp
    out["recommended_disposal"] = disp
    out["recycling_instructions"] = str(out.get("recycling_instructions") or "Empty, clean, and separate separable components if accepted locally.").strip()
    out["environmental_impact"] = str(out.get("environmental_impact") or "Impact depends on material recovery vs landfilling.").strip()
    out["potential_hazards"] = str(out.get("potential_hazards") or "None established from visual inspection.").strip()

    for num_k in ("estimated_weight_g", "decomp_years", "co2_avoided_kg"):
        val = out.get(num_k)
        out[num_k] = round(float(val), 4) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    out["decomp_lifespan"] = str(out.get("decomp_lifespan") or "Unknown / Depends on environmental conditions").strip()
    out["carbon_note"] = str(out.get("carbon_note") or ("Unavailable without verified material mass" if out["co2_avoided_kg"] is None else "Estimated lifecycle benchmark (EPA WARM)")).strip()
    return out


def prepare_vision_image(raw_bytes):
    """Verify image integrity, apply EXIF orientation, preserve high resolution, and normalize JPEG/PNG/WebP."""
    detected_mime = detect_image_mime(raw_bytes)
    if detected_mime not in ("image/jpeg", "image/png", "image/webp"):
        raise ValueError("Unsupported image format. Please upload a JPEG, PNG, or WebP image.")
    if not HAS_PIL:
        return raw_bytes, detected_mime, {}

    try:
        probe = Image.open(io.BytesIO(raw_bytes))
        probe.verify()
    except Exception:
        raise ValueError("Corrupted or unreadable image file.")

    img = Image.open(io.BytesIO(raw_bytes))
    orig_orientation = img.getexif().get(274, 1) if hasattr(img, "getexif") else 1
    img = ImageOps.exif_transpose(img)
    if img.width < 32 or img.height < 32:
        raise ValueError("Image dimensions are too small (< 32x32). Upload a clearer photo.")

    needs_reencode = (orig_orientation != 1) or max(img.width, img.height) > 1600 or len(raw_bytes) > 3_500_000
    meta = {"width": img.width, "height": img.height, "exif_rotated": orig_orientation != 1, "compressed": needs_reencode}

    if not needs_reencode:
        return raw_bytes, detected_mime, meta

    img = _composite_rgb_white(img)
    if max(img.width, img.height) > 1600:
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        img.thumbnail((1600, 1600), resample)
        meta["width"], meta["height"] = img.width, img.height

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue(), "image/jpeg", meta


def check_server_image_quality(raw_bytes):
    if not HAS_PIL:
        return {"pass": True, "issue": None}
    try:
        opened = Image.open(io.BytesIO(raw_bytes))
        img = _composite_rgb_white(opened).convert("L")
        if img.width < 64 or img.height < 64:
            return {"pass": False, "issue": "low_resolution", "message": "Image resolution is too small for reliable inspection."}
        img_small = img.resize((200, 150))
        arr = np.array(img_small, dtype=np.float64)
        luma = float(arr.mean())
        std_luma = float(arr.std())
        lap = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] - 4 * arr[1:-1, 1:-1]
        var_lap = float(lap.var())
        if luma < 28.0:
            return {"pass": False, "issue": "dark", "luma": round(luma, 1), "message": "Insufficient lighting detected. Please improve lighting and retake."}
        if luma > 240.0:
            return {"pass": False, "issue": "overexposed", "luma": round(luma, 1), "message": "Severe overexposure or glare detected. Reduce glare and retake."}
        if std_luma < 10.0:
            return {"pass": False, "issue": "blank", "std": round(std_luma, 1), "message": "Image lacks visible object contrast or detail."}
        if var_lap < 25.0:
            return {"pass": False, "issue": "blurry", "variance": round(var_lap, 1), "message": f"Image is blurry (sharpness {var_lap:.1f}). Hold camera steady and retake."}
        return {"pass": True, "issue": None, "variance": round(var_lap, 1), "luma": round(luma, 1)}
    except Exception:
        return {"pass": True, "issue": None}


# ============================================================
# EXTERNAL RESEARCH ENGINE (WIKIPEDIA + OPTIONAL GOOGLE CSE + GEMINI)
# ============================================================
def extract_domain(url):
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
        return host.replace("www.", "") or "external-source"
    except Exception:
        return "external-source"


def query_wikipedia_external(object_name, primary_material="", secondary_material=""):
    """
    Query official Wikipedia Search & REST Summary APIs (free, supported, no scraping).
    Returns real article extracts and clickable URLs.
    """
    queries = []
    clean_obj = re.sub(r"\([^)]*\)", "", object_name or "").strip()
    if clean_obj and clean_obj.lower() not in ("unknown", "unknown object", "unidentified object"):
        queries.append(clean_obj)
    if primary_material and primary_material.lower() not in ("unknown", "indeterminate", "mixed waste", "general waste", "none identified"):
        mat_clean = re.sub(r"\([^)]*\)", "", primary_material).split(",")[0].strip()
        if mat_clean and mat_clean.lower() not in (clean_obj.lower()):
            queries.append(mat_clean)
    if secondary_material and secondary_material.lower() not in ("none", "none identified", "unknown", "n/a"):
        sec_clean = re.sub(r"\([^)]*\)", "", secondary_material).split(",")[0].strip()
        if sec_clean:
            queries.append(sec_clean)
    # Also add waste stream context if helpful
    if clean_obj:
        queries.append(f"{clean_obj} recycling")

    seen_titles = set()
    sources = []
    extracts = []
    retrieved_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    for q in queries[:4]:
        try:
            search_url = (
                "https://en.wikipedia.org/w/api.php?"
                + urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": q, "srlimit": 3, "format": "json"})
            )
            data = http_json_request(search_url, timeout=8, retries=1)
            hits = data.get("query", {}).get("search", [])
            picked = 0
            for h in hits:
                title = h.get("title")
                if not title or title in seen_titles or "(disambiguation)" in title.lower():
                    continue
                if "code" in title.lower() and "plastic" not in title.lower() and "resin" not in title.lower():
                    continue
                seen_titles.add(title)
                picked += 1
                slug = urllib.parse.quote(title.replace(" ", "_"))
                sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
                try:
                    sum_data = http_json_request(sum_url, timeout=7, retries=1)
                    page_url = sum_data.get("content_urls", {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{slug}"
                    extract = (sum_data.get("extract") or "").strip()
                    if extract:
                        extracts.append({"topic": title, "summary": extract[:500], "url": page_url})
                    sources.append({
                        "title": f"{title} — Wikipedia",
                        "website": "en.wikipedia.org",
                        "url": page_url,
                        "retrieved_at": retrieved_at,
                        "provider": "Wikipedia REST API",
                    })
                except Exception:
                    page_url = f"https://en.wikipedia.org/wiki/{slug}"
                    sources.append({
                        "title": f"{title} — Wikipedia",
                        "website": "en.wikipedia.org",
                        "url": page_url,
                        "retrieved_at": retrieved_at,
                        "provider": "Wikipedia Search API",
                    })
                if len(sources) >= 4 or picked >= 1:
                    break
        except Exception as e:
            print(f"[WIKIPEDIA] Query '{q}' error: {e}")
        if len(sources) >= 4:
            break

    return sources, extracts, retrieved_at


def query_google_cse(query_text, cse_key, cse_cx):
    """Query Google Programmable Search JSON API when configured."""
    url = "https://www.googleapis.com/customsearch/v1?" + urllib.parse.urlencode(
        {"key": cse_key, "cx": cse_cx, "q": query_text, "num": 4}
    )
    data = http_json_request(url, timeout=10, retries=2)
    retrieved_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    sources = []
    snippets = []
    for item in data.get("items", []):
        link = item.get("link")
        title = item.get("title") or "Google Search Result"
        snip = item.get("snippet") or ""
        if link:
            sources.append({
                "title": title,
                "website": extract_domain(link),
                "url": link,
                "retrieved_at": retrieved_at,
                "provider": "Google Custom Search API",
            })
            if snip:
                snippets.append({"topic": title, "summary": snip, "url": link})
    return sources, snippets


def synthesize_research_with_gemini(object_name, primary_material, secondary_material, category, external_extracts, api_key):
    """Use Gemini API (with Google Search grounding if available) to analyze retrieved external facts."""
    facts_context = "\n".join(
        [f"- [{e['topic']}]({e['url']}): {e['summary']}" for e in external_extracts]
    ) or "No pre-fetched snippets available."

    prompt = f"""
You are a Materials & Environmental Research Analyst.
Object identified: {object_name}
Primary material: {primary_material}
Secondary material: {secondary_material}
Category: {category}

Retrieved external reference excerpts:
{facts_context}

Tasks:
1. Summarize verified external facts strictly from the retrieved information or Google Search grounding (material composition, industrial uses, recycling realities, known hazards).
2. Separate AI-generated interpretation/disposal synthesis from externally verified facts.
3. Never invent URLs, sources, decomposition timelines, or carbon numbers if unknown — state "Unknown / Varies by local facility and resin composition".

Return ONLY valid JSON:
{{
  "external_facts_summary": "string (only externally verified facts)",
  "ai_analysis_summary": "string (AI-generated synthesis and practical guidance)",
  "material_composition": "string",
  "biodegradability_detail": "string",
  "decomposition_estimate": "string",
  "recycling_instructions": "string",
  "reusability_notes": "string",
  "environmental_impact": "string",
  "potential_hazards": "string"
}}
"""
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1400},
    }
    try:
        resp, model_used = call_gemini_with_fallback(payload, api_key, timeout=10)
    except RuntimeError as e:
        # Retry without google_search tool if tool unsupported on account tier
        if "google_search" in str(e).lower() or "tool" in str(e).lower() or "HTTP 400" in str(e):
            payload.pop("tools", None)
            resp, model_used = call_gemini_with_fallback(payload, api_key, timeout=10)
        else:
            raise

    cand = (resp.get("candidates") or [{}])[0]
    parts = cand.get("content", {}).get("parts", [])
    text = "".join([p.get("text", "") for p in parts]).strip()
    parsed = parse_json_from_model_text(text)

    grounding_sources = []
    retrieved_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    chunks = cand.get("groundingMetadata", {}).get("groundingChunks", [])
    for ch in chunks:
        web = ch.get("web", {})
        if web.get("uri"):
            grounding_sources.append({
                "title": web.get("title") or "Google Search Grounded Source",
                "website": extract_domain(web["uri"]),
                "url": web["uri"],
                "retrieved_at": retrieved_at,
                "provider": f"Gemini Grounding ({model_used})",
            })
    return parsed, grounding_sources, model_used


# ============================================================
# HTTP REQUEST HANDLER
# ============================================================
class GreenMindHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)

    def _cors_origin(self):
        origin = (self.headers.get("Origin") or "").strip()
        if origin in ALLOWED_ORIGINS:
            return origin
        if origin.startswith("http://localhost:") or origin.startswith("http://127.0.0.1:"):
            return origin
        return "http://localhost:8080"

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", self._cors_origin())
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Token")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_cors_headers(self):
        origin = (self.headers.get("Origin") or "").strip()
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Token")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def log_message(self, format, *args):
        # Quiet clean access logging without exposing tokens
        sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} - {format % args}\n")

    def read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self.send_json(400, {"status": "error", "message": "Invalid Content-Length header."})
            return None
        if length <= 0:
            self.send_json(400, {"status": "error", "message": "Request body cannot be empty."})
            return None
        if length > MAX_BODY_BYTES:
            self.send_json(413, {"status": "error", "message": "Payload exceeds maximum 12 MB limit."})
            return None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            self.send_json(400, {"status": "error", "message": "Malformed JSON payload."})
            return None

    def send_json(self, status_code, payload, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _build_session_cookie(self, token, max_age=SESSION_TTL_SECONDS):
        """Build an HttpOnly SameSite=Lax session cookie header value."""
        is_https = (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"
        parts = [f"gm_session={token}", "Path=/", f"Max-Age={int(max_age)}", "HttpOnly", "SameSite=Lax"]
        if is_https:
            parts.append("Secure")
        return "; ".join(parts)

    def _extract_session_token(self):
        hdr_tok = (self.headers.get("X-Session-Token") or "").strip()
        if hdr_tok and hdr_tok != "__cookie__":
            return hdr_tok
        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            try:
                jar = SimpleCookie()
                jar.load(raw_cookie)
                morsel = jar.get("gm_session")
                if morsel and morsel.value:
                    return morsel.value.strip()
            except Exception:
                pass
        return ""

    def get_authenticated_user(self):
        token = self._extract_session_token()
        if not token:
            return None
        with db_lock:
            conn = get_db_conn()
            try:
                row = conn.execute(
                    """
                    SELECT s.user_key, s.expires_at, u.name, u.email, u.provider, u.picture,
                           u.location, u.location_lat, u.location_lon, u.location_accuracy_m,
                           u.location_city, u.location_state, u.location_country,
                           u.location_source, u.location_updated_at,
                           u.bio, u.preferences_json
                    FROM sessions s
                    JOIN users u ON u.user_key = s.user_key
                    WHERE s.token = ?
                    """,
                    (token,),
                ).fetchone()
                if not row:
                    return None
                if time.time() > row["expires_at"]:
                    conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                    conn.commit()
                    return None
                return dict(row)
            finally:
                conn.close()

    def create_session(self, user_key):
        token = secrets.token_urlsafe(32)
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        expires_at = time.time() + SESSION_TTL_SECONDS
        with db_lock:
            conn = get_db_conn()
            try:
                conn.execute(
                    "INSERT INTO sessions (token, user_key, expires_at, created_at) VALUES (?, ?, ?, ?)",
                    (token, user_key, expires_at, now_iso),
                )
                conn.commit()
            finally:
                conn.close()
        return token, expires_at

    # --------------------------------------------------------
    # ROUTING: GET
    # --------------------------------------------------------
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            return self.handle_health()
        if path == "/api/auth/session":
            return self.handle_get_session()
        if path == "/api/auth/profile":
            return self.handle_get_profile()
        if path == "/api/location/reverse-geocode":
            return self.handle_reverse_geocode(parsed.query)
        if path == "/api/scans":
            return self.handle_get_scans(parsed.query)
        if path.startswith("/api/scans/"):
            scan_id = urllib.parse.unquote(path[len("/api/scans/"):]).strip("/")
            return self.handle_get_scan_by_id(scan_id)
        if path == "/api/research":
            return self.handle_research_get(parsed.query)
        if path.startswith("/uploads/"):
            return self.handle_get_upload(path)
        # Prevent serving internal DB, .env, or server code directly
        forbidden = {"/.env", "/greenmind.db", "/greenmind.db-wal", "/greenmind.db-shm", "/server.py"}
        if path in forbidden or path.endswith(".db") or path.endswith(".env"):
            return self.send_json(403, {"status": "error", "message": "Access denied."})
        return super().do_GET()

    # --------------------------------------------------------
    # ROUTING: POST
    # --------------------------------------------------------
    def do_POST(self):
        ip = self.client_address[0]
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/auth/") or path in ("/api/vision-classify", "/api/research"):
            if not check_rate_limit(ip, bucket="heavy", limit=30, window_sec=60):
                return self.send_json(429, {"status": "error", "message": "Rate limit exceeded. Please wait a moment."})
        elif not check_rate_limit(ip, bucket="api", limit=120, window_sec=60):
            return self.send_json(429, {"status": "error", "message": "Too many requests."})

        if path == "/api/auth/register":
            return self.handle_auth_register()
        if path == "/api/auth/login":
            return self.handle_auth_login()
        if path == "/api/auth/google":
            return self.handle_auth_google()
        if path == "/api/auth/logout":
            return self.handle_auth_logout()
        if path == "/api/auth/profile":
            return self.handle_post_profile()
        if path == "/api/scans":
            return self.handle_post_scan()
        if path == "/api/scans/reclassify":
            return self.handle_post_reclassify()
        if path == "/api/scans/reanalysis":
            return self.handle_post_reanalysis()
        if path == "/api/vision-classify":
            return self.handle_vision_classify()
        if path == "/api/research":
            return self.handle_research_post()

        return self.send_json(404, {"status": "error", "message": "Endpoint not found."})

    # --------------------------------------------------------
    # ROUTING: DELETE
    # --------------------------------------------------------
    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/scans":
            return self.handle_delete_scans(parsed.query)
        return self.send_json(404, {"status": "error", "message": "Endpoint not found."})

    # --------------------------------------------------------
    # HANDLER: HEALTH
    # --------------------------------------------------------
    def handle_health(self):
        cse_key, cse_cx = get_google_cse_config()
        with db_lock:
            conn = get_db_conn()
            try:
                scans_count = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
                users_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                cache_count = conn.execute("SELECT COUNT(*) FROM api_cache").fetchone()[0]
            finally:
                conn.close()
        self.send_json(
            200,
            {
                "status": "healthy",
                "service": "GreenMind AI Waste Intelligence Server v3.2",
                "database": "sqlite3",
                "database_path": str(DB_PATH.name),
                "users_count": users_count,
                "scans_count": scans_count,
                "cache_entries": cache_count,
                "google_genai_sdk": HAS_GENAI,
                "gemini_api_configured": bool(get_gemini_api_key()),
                "gemini_quota_cooldown_sec": get_gemini_cooldown_remaining(),
                "google_cse_configured": bool(cse_key and cse_cx),
                "google_maps_configured": bool(get_google_maps_api_key()),
                "wikipedia_search_ready": True,
            },
        )

    # --------------------------------------------------------
    # HANDLER: UPLOADS SERVING (SAFE)
    # --------------------------------------------------------
    def handle_get_upload(self, path):
        rel = path[len("/uploads/"):]
        candidate = (UPLOADS_DIR / rel).resolve()
        if UPLOADS_DIR.resolve() not in candidate.parents or not candidate.is_file():
            return self.send_json(404, {"status": "error", "message": "Image not found."})
        ext = candidate.suffix.lower()
        mime = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg")
        with open(candidate, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    # --------------------------------------------------------
    # HANDLERS: AUTHENTICATION
    # --------------------------------------------------------
    def handle_auth_register(self):
        req = self.read_json_body()
        if req is None:
            return
        user_id = str(req.get("user_id") or "").strip()
        password = str(req.get("password") or "")
        name = str(req.get("name") or user_id).strip()[:80]
        if not user_id or len(password) < 4:
            return self.send_json(400, {"status": "error", "message": "User ID and password (min 4 characters) required."})

        user_key = (user_id if "@" in user_id else f"{user_id}@greenmind.eco").lower()
        salt, pwd_hash = hash_password(password)
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        with db_lock:
            conn = get_db_conn()
            try:
                existing = conn.execute("SELECT user_key FROM users WHERE user_key = ?", (user_key,)).fetchone()
                if existing:
                    return self.send_json(409, {"status": "error", "message": "An account with this User ID / Email already exists."})
                conn.execute(
                    """
                    INSERT INTO users (user_key, name, email, provider, password_salt, password_hash, created_at, last_login)
                    VALUES (?, ?, ?, 'credentials', ?, ?, ?, ?)
                    """,
                    (user_key, name, user_key, salt, pwd_hash, now_iso, now_iso),
                )
                conn.commit()
            finally:
                conn.close()

        token, expires_at = self.create_session(user_key)
        self.send_json(
            201,
            {
                "status": "ok",
                "token": token,
                "expires_at": int(expires_at * 1000),
                "user": {"id": user_key, "name": name, "email": user_key, "provider": "credentials"},
            },
            extra_headers=[("Set-Cookie", self._build_session_cookie(token))],
        )

    def build_user_profile_dict(self, row, prefs=None):
        """Build a clean serializable user profile object including structured location fields."""
        def _val(k, default=""):
            try:
                v = row[k]
                return default if v is None else v
            except Exception:
                return row.get(k, default) if isinstance(row, dict) else default

        if prefs is None:
            raw_prefs = _val("preferences_json", "")
            prefs = {}
            if raw_prefs:
                try:
                    prefs = json.loads(raw_prefs) or {}
                except Exception:
                    prefs = {}
        return {
            "id": _val("user_key") or _val("id"),
            "name": _val("name"),
            "email": _val("email"),
            "provider": _val("provider", "credentials"),
            "picture": _val("picture"),
            "location": _val("location"),
            "location_lat": _val("location_lat", None),
            "location_lon": _val("location_lon", None),
            "location_accuracy_m": _val("location_accuracy_m", None),
            "location_city": _val("location_city"),
            "location_state": _val("location_state"),
            "location_country": _val("location_country"),
            "location_source": _val("location_source"),
            "location_updated_at": _val("location_updated_at"),
            "bio": _val("bio"),
            "preferences": prefs,
        }

    def handle_auth_login(self):
        req = self.read_json_body()
        if req is None:
            return
        user_id = str(req.get("user_id") or "").strip()
        password = str(req.get("password") or "")
        if not user_id or not password:
            return self.send_json(400, {"status": "error", "message": "User ID and password are required."})

        user_key = (user_id if "@" in user_id else f"{user_id}@greenmind.eco").lower()
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with db_lock:
            conn = get_db_conn()
            try:
                row = conn.execute("SELECT * FROM users WHERE user_key = ?", (user_key,)).fetchone()
                if not row or not verify_password(password, row["password_salt"], row["password_hash"]):
                    return self.send_json(401, {"status": "error", "message": "Invalid User ID or password."})
                conn.execute("UPDATE users SET last_login = ? WHERE user_key = ?", (now_iso, user_key))
                conn.commit()
                user_obj = self.build_user_profile_dict(row)
            finally:
                conn.close()

        token, expires_at = self.create_session(user_key)
        self.send_json(
            200,
            {"status": "ok", "token": token, "expires_at": int(expires_at * 1000), "user": user_obj},
            extra_headers=[("Set-Cookie", self._build_session_cookie(token))],
        )

    def handle_auth_google(self):
        req = self.read_json_body()
        if req is None:
            return
        email = str(req.get("email") or "").lower().strip()
        name = str(req.get("name") or "Google User").strip()[:80]
        picture = str(req.get("picture") or "")[:400]
        if not email or "@" not in email:
            return self.send_json(400, {"status": "error", "message": "Valid Google account email required."})

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with db_lock:
            conn = get_db_conn()
            try:
                existing = conn.execute("SELECT user_key FROM users WHERE user_key = ?", (email,)).fetchone()
                if not existing:
                    conn.execute(
                        """
                        INSERT INTO users (user_key, name, email, provider, picture, created_at, last_login)
                        VALUES (?, ?, ?, 'google', ?, ?, ?)
                        """,
                        (email, name, email, picture, now_iso, now_iso),
                    )
                else:
                    conn.execute(
                        "UPDATE users SET name = ?, picture = ?, last_login = ? WHERE user_key = ?",
                        (name, picture, now_iso, email),
                    )
                conn.commit()
                row_u = conn.execute("SELECT * FROM users WHERE user_key = ?", (email,)).fetchone()
            finally:
                conn.close()

        token, expires_at = self.create_session(email)
        user_obj = self.build_user_profile_dict(row_u) if row_u else {
            "id": email, "name": name, "email": email, "picture": picture, "provider": "google", "location": "", "bio": "", "preferences": {}
        }
        self.send_json(
            200,
            {"status": "ok", "token": token, "expires_at": int(expires_at * 1000), "user": user_obj},
            extra_headers=[("Set-Cookie", self._build_session_cookie(token))],
        )

    def handle_get_session(self):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(200, {"status": "ok", "authenticated": False, "user": None})
        self.send_json(200, {
            "status": "ok",
            "authenticated": True,
            "expires_at": int(user["expires_at"] * 1000) if user.get("expires_at") else None,
            "user": self.build_user_profile_dict(user),
        })

    def handle_get_profile(self):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})
        self.send_json(200, {"status": "ok", "user": self.build_user_profile_dict(user)})

    def handle_post_profile(self):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})
        req = self.read_json_body()
        if req is None:
            return
        new_name = str(req.get("name") if req.get("name") is not None else user["name"]).strip()[:80]
        if not new_name:
            return self.send_json(400, {"status": "error", "message": "Display name cannot be empty."})

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        clear_loc = bool(req.get("clear_location"))
        loc_updated_at = user.get("location_updated_at") or ""

        if clear_loc:
            new_loc = ""
            new_lat = None
            new_lon = None
            new_acc_m = None
            new_city = ""
            new_state = ""
            new_country = ""
            new_source = "cleared"
            loc_updated_at = now_iso
        else:
            has_loc_field = any(
                k in req for k in ("location", "location_lat", "location_lon", "location_accuracy_m", "location_city", "location_state", "location_country", "location_source")
            )
            new_loc = str(req.get("location") if req.get("location") is not None else (user.get("location") or "")).strip()[:120]
            new_city = str(req.get("location_city") if req.get("location_city") is not None else (user.get("location_city") or "")).strip()[:80]
            new_state = str(req.get("location_state") if req.get("location_state") is not None else (user.get("location_state") or "")).strip()[:80]
            new_country = str(req.get("location_country") if req.get("location_country") is not None else (user.get("location_country") or "")).strip()[:80]

            raw_lat = req.get("location_lat") if "location_lat" in req else user.get("location_lat")
            raw_lon = req.get("location_lon") if "location_lon" in req else user.get("location_lon")
            new_lat = None
            new_lon = None
            if raw_lat is not None and raw_lat != "" and raw_lon is not None and raw_lon != "":
                try:
                    import math
                    lat_f = float(raw_lat)
                    lon_f = float(raw_lon)
                    if not (math.isfinite(lat_f) and math.isfinite(lon_f) and -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
                        return self.send_json(400, {"status": "error", "message": "Invalid latitude or longitude range."})
                    if lat_f == 0.0 and lon_f == 0.0:
                        return self.send_json(400, {"status": "error", "message": "Invalid zero coordinates rejected."})
                    new_lat = round(lat_f, 6)
                    new_lon = round(lon_f, 6)
                except (TypeError, ValueError):
                    return self.send_json(400, {"status": "error", "message": "Latitude and longitude must be numeric."})
            elif ("location_lat" in req and req.get("location_lat") is not None) or ("location_lon" in req and req.get("location_lon") is not None):
                return self.send_json(400, {"status": "error", "message": "Both latitude and longitude are required together."})

            raw_acc = req.get("location_accuracy_m") if "location_accuracy_m" in req else user.get("location_accuracy_m")
            new_acc_m = None
            if raw_acc is not None and raw_acc != "":
                try:
                    import math
                    acc_f = float(raw_acc)
                    if not math.isfinite(acc_f) or acc_f < 0:
                        return self.send_json(400, {"status": "error", "message": "location_accuracy_m must be a non-negative number."})
                    new_acc_m = round(acc_f, 1)
                except (TypeError, ValueError):
                    return self.send_json(400, {"status": "error", "message": "location_accuracy_m must be numeric."})

            raw_src = req.get("location_source")
            allowed_sources = {"", "geolocation", "manual", "unavailable", "cleared"}
            if raw_src is not None:
                new_source = str(raw_src).strip()[:24]
                if new_source not in allowed_sources:
                    return self.send_json(400, {"status": "error", "message": "Invalid location_source value."})
            elif "location" in req:
                if not new_loc and "location_lat" not in req:
                    new_city = ""
                    new_state = ""
                    new_country = ""
                    new_lat = None
                    new_lon = None
                    new_acc_m = None
                    new_source = "cleared"
                elif "location_lat" not in req:
                    # Manual location text entry clears stale GPS coordinates if changed
                    if new_loc != (user.get("location") or ""):
                        new_lat = None
                        new_lon = None
                        new_acc_m = None
                        new_city = ""
                        new_state = ""
                        new_country = ""
                    new_source = "manual"
                else:
                    new_source = "geolocation"
            else:
                new_source = user.get("location_source") or ""

            if new_source == "manual":
                new_lat = None
                new_lon = None
                new_acc_m = None

            if not new_loc and any((new_city, new_state, new_country)):
                parts = []
                for p in (new_city, new_state, new_country):
                    if p and p.lower() not in [x.lower() for x in parts]:
                        parts.append(p)
                new_loc = ", ".join(parts)[:120]

            if has_loc_field:
                loc_updated_at = now_iso

        new_bio = str(req.get("bio") if req.get("bio") is not None else (user.get("bio") or "")).strip()[:300]
        prefs_in = req.get("preferences")
        existing_prefs = {}
        if user.get("preferences_json"):
            try:
                existing_prefs = json.loads(user["preferences_json"]) or {}
            except Exception:
                existing_prefs = {}
        if isinstance(prefs_in, dict):
            existing_prefs.update({k: prefs_in[k] for k in ("autoScan", "highAccuracy", "darkMode", "ecoNotifications", "language") if k in prefs_in})
        prefs_str = json.dumps(existing_prefs)
        with db_lock:
            conn = get_db_conn()
            try:
                conn.execute(
                    """
                    UPDATE users
                    SET name = ?, location = ?, location_lat = ?, location_lon = ?,
                        location_accuracy_m = ?, location_city = ?, location_state = ?,
                        location_country = ?, location_source = ?, location_updated_at = ?,
                        bio = ?, preferences_json = ?
                    WHERE user_key = ?
                    """,
                    (
                        new_name, new_loc, new_lat, new_lon,
                        new_acc_m, new_city, new_state,
                        new_country, new_source, loc_updated_at,
                        new_bio, prefs_str, user["user_key"],
                    ),
                )
                conn.commit()
                updated_row = conn.execute("SELECT * FROM users WHERE user_key = ?", (user["user_key"],)).fetchone()
            finally:
                conn.close()
        self.send_json(200, {"status": "ok", "user": self.build_user_profile_dict(updated_row, existing_prefs)})

    @staticmethod
    def _haversine_km(lat1, lon1, lat2, lon2):
        import math
        r = 6371.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(dl / 2) ** 2)
        return 2 * r * math.asin(min(1.0, math.sqrt(a)))

    def handle_reverse_geocode(self, raw_query):
        """Reverse geocode lat/lon using Google Maps Geocoding API (when configured) with Nominatim fallback."""
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})
        qs = urllib.parse.parse_qs(raw_query)
        try:
            import math
            lat = float((qs.get("lat") or [""])[0])
            lon = float((qs.get("lon") or [""])[0])
            if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return self.send_json(400, {"status": "error", "message": "Latitude/longitude out of valid range."})
            if lat == 0.0 and lon == 0.0:
                return self.send_json(400, {"status": "error", "message": "Invalid zero coordinates rejected."})
        except (TypeError, ValueError):
            return self.send_json(400, {"status": "error", "message": "Valid numeric lat and lon parameters required."})

        force_fresh = (qs.get("fresh") or ["0"])[0] in ("1", "true", "yes")
        gmaps_key = get_google_maps_api_key()
        provider_tag = "gmaps_rev" if gmaps_key else "nominatim_rev_v2"
        cache_key = f"{provider_tag}:{lat:.4f},{lon:.4f}"
        if not force_fresh:
            with db_lock:
                conn = get_db_conn()
                try:
                    cached = conn.execute("SELECT payload_json FROM api_cache WHERE cache_key = ?", (cache_key,)).fetchone()
                finally:
                    conn.close()
            if cached:
                try:
                    data = json.loads(cached["payload_json"])
                    if data.get("location") and (data.get("city") or data.get("state") or data.get("country")):
                        data["cached"] = True
                        data["latitude"] = round(lat, 6)
                        data["longitude"] = round(lon, 6)
                        return self.send_json(200, data)
                except Exception:
                    pass

        result = None

        # 1. Primary: Google Maps Geocoding API (if GOOGLE_MAPS_API_KEY is configured)
        if gmaps_key:
            gm_url = (
                "https://maps.googleapis.com/maps/api/geocode/json?"
                + urllib.parse.urlencode({"latlng": f"{lat:.6f},{lon:.6f}", "language": "en", "key": gmaps_key})
            )
            try:
                gm_req = urllib.request.Request(gm_url, headers={"Accept": "application/json"})
                with urllib.request.urlopen(gm_req, timeout=8) as resp:
                    gm_json = json.loads(resp.read().decode("utf-8"))
                if gm_json.get("status") == "OK" and gm_json.get("results"):
                    comps = {}
                    dist_km = None
                    top_geo = (gm_json["results"][0].get("geometry") or {}).get("location") or {}
                    if isinstance(top_geo.get("lat"), (int, float)) and isinstance(top_geo.get("lng"), (int, float)):
                        dist_km = round(self._haversine_km(lat, lon, float(top_geo["lat"]), float(top_geo["lng"])), 2)
                    for res_item in gm_json["results"]:
                        for comp in res_item.get("address_components") or []:
                            for t in comp.get("types") or []:
                                if t not in comps and comp.get("long_name"):
                                    comps[t] = str(comp["long_name"]).strip()[:80]
                    city = (
                        comps.get("locality")
                        or comps.get("administrative_area_level_3")
                        or comps.get("administrative_area_level_2")
                        or comps.get("sublocality_level_1")
                        or ""
                    )[:80]
                    state = (comps.get("administrative_area_level_1") or "")[:80]
                    country = (comps.get("country") or "")[:80]
                    parts = []
                    for p in (city, state, country):
                        if p and p.lower() not in [x.lower() for x in parts]:
                            parts.append(p)
                    loc_str = ", ".join(parts)[:120]
                    if loc_str and (dist_km is None or dist_km <= 80.0):
                        result = {
                            "status": "ok",
                            "provider": "Google Maps Geocoding",
                            "latitude": round(lat, 6),
                            "longitude": round(lon, 6),
                            "city": city,
                            "state": state,
                            "country": country,
                            "location": loc_str,
                            "distance_check_km": dist_km,
                            "validated": True,
                            "cached": False,
                        }
            except Exception:
                result = None

        # 2. Fallback: OpenStreetMap Nominatim (prefer city/town/municipality/subdistrict over village/suburb)
        if result is None:
            url = (
                "https://nominatim.openstreetmap.org/reverse?"
                + urllib.parse.urlencode({"format": "jsonv2", "lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "addressdetails": "1", "accept-language": "en"})
            )
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "GreenMind-SmartWasteAI/3.2 (https://mayuresh-001.github.io)",
                    "Accept": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=8) as resp:
                    raw_json = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return self.send_json(502, {"status": "error", "message": f"Reverse geocoding failed (HTTP {e.code})."})
            except Exception:
                return self.send_json(504, {"status": "error", "message": "Reverse geocoding failed (service unavailable or timed out)."})

            if raw_json.get("error"):
                return self.send_json(422, {"status": "error", "message": "Unable to determine your location for these coordinates."})

            addr = raw_json.get("address") or {}
            # Validate returned geometry corresponds to queried coordinates
            dist_km = None
            in_bbox = False
            try:
                bb = raw_json.get("boundingbox") or []
                if len(bb) == 4:
                    s, n, w, e_lon = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                    in_bbox = (s - 0.15 <= lat <= n + 0.15) and (w - 0.15 <= lon <= e_lon + 0.15)
                if raw_json.get("lat") is not None and raw_json.get("lon") is not None:
                    dist_km = round(self._haversine_km(lat, lon, float(raw_json["lat"]), float(raw_json["lon"])), 2)
            except Exception:
                pass
            if not in_bbox and dist_km is not None and dist_km > 80.0:
                return self.send_json(422, {"status": "error", "message": "Reverse-geocoded result does not correspond to detected coordinates."})

            admin_area = re.sub(r"\s+(Subdistrict|District|Taluka|Tehsil)$", "", str(addr.get("county") or addr.get("state_district") or "").strip(), flags=re.IGNORECASE).strip()
            city = str(
                addr.get("city")
                or addr.get("town")
                or addr.get("municipality")
                or admin_area
                or addr.get("city_district")
                or addr.get("village")
                or addr.get("suburb")
                or ""
            ).strip()[:80]
            state = str(addr.get("state") or addr.get("region") or "").strip()[:80]
            country = str(addr.get("country") or "").strip()[:80]

            parts = []
            for p in (city, state, country):
                if p and p.lower() not in [x.lower() for x in parts]:
                    parts.append(p)
            location_str = ", ".join(parts)[:120]
            if not location_str:
                return self.send_json(422, {"status": "error", "message": "Reverse geocoding returned incomplete address fields."})

            result = {
                "status": "ok",
                "provider": "OpenStreetMap Nominatim (Fallback)",
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "city": city,
                "state": state,
                "country": country,
                "location": location_str,
                "distance_check_km": dist_km,
                "validated": True,
                "cached": False,
            }

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with db_lock:
            conn = get_db_conn()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO api_cache (cache_key, kind, payload_json, retrieved_at) VALUES (?, ?, ?, ?)",
                    (cache_key, provider_tag, json.dumps(result, ensure_ascii=False), now_iso),
                )
                conn.commit()
            finally:
                conn.close()
        self.send_json(200, result)

    def handle_auth_logout(self):
        token = self._extract_session_token()
        if token:
            with db_lock:
                conn = get_db_conn()
                try:
                    conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                    conn.commit()
                finally:
                    conn.close()
        self.send_json(
            200,
            {"status": "ok"},
            extra_headers=[("Set-Cookie", self._build_session_cookie("", max_age=0))],
        )

    # --------------------------------------------------------
    # HANDLERS: SCANS DATABASE CRUD (USER-ISOLATED)
    # --------------------------------------------------------
    def _row_to_scan(self, row):
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        extra_meta = {}
        if "extra_meta_json" in keys and row["extra_meta_json"]:
            try:
                extra_meta = json.loads(row["extra_meta_json"]) or {}
            except Exception:
                extra_meta = {}
        reclass = None
        if "reclassification_json" in keys and row["reclassification_json"]:
            try:
                reclass = json.loads(row["reclassification_json"])
            except Exception:
                reclass = None
        reanalysis = None
        if "reanalysis_json" in keys and row["reanalysis_json"]:
            try:
                reanalysis = json.loads(row["reanalysis_json"])
            except Exception:
                reanalysis = None

        env_analysis = json.loads(row["environmental_json"]) if row["environmental_json"] else {}
        img_path = row["image_path"]
        img_available = False
        if img_path and isinstance(img_path, str):
            if img_path.startswith("blob:"):
                img_path = None
            elif img_path.startswith("/uploads/"):
                rel = img_path[len("/uploads/"):]
                candidate = (UPLOADS_DIR / rel).resolve()
                img_available = (UPLOADS_DIR.resolve() in candidate.parents and candidate.is_file())
            elif img_path.startswith("assets/demo/"):
                demo_root = (DIRECTORY / "assets" / "demo").resolve()
                candidate = (DIRECTORY / img_path).resolve()
                img_available = (demo_root in candidate.parents and candidate.is_file())
            elif img_path.startswith("data:image/"):
                img_available = True

        rec = {
            "scanId": row["scan_id"],
            "record_type": row["record_type"],
            "isDemo": row["record_type"] == "DEMO",
            "object_name": row["object_name"],
            "item": row["object_name"],
            "label": row["object_name"],
            "common_name": extra_meta.get("common_name"),
            "technical_name": extra_meta.get("technical_name"),
            "description": extra_meta.get("description"),
            "visual_evidence": extra_meta.get("visual_evidence"),
            "is_mixed_material": extra_meta.get("is_mixed_material"),
            "possible_uses": extra_meta.get("possible_uses") or [],
            "confidence_explanation": extra_meta.get("confidence_explanation"),
            "uncertainties": extra_meta.get("uncertainties") or [],
            "uncertainty_note": extra_meta.get("uncertainty_note"),
            "model_used": extra_meta.get("model_used"),
            "sdk": extra_meta.get("sdk"),
            "objects_detected": json.loads(row["objects_detected_json"]) if row["objects_detected_json"] else [],
            "type": row["category"],
            "category": row["category"],
            "material": row["primary_material"],
            "primary_material": row["primary_material"],
            "secondary_material": row["secondary_material"] or "None identified",
            "plastic_code": row["plastic_code"] or "N/A",
            "components": json.loads(row["components_json"]) if row["components_json"] else [],
            "biodegradability": row["biodegradability"],
            "recyclable": row["recyclable"],
            "compostable": row["compostable"],
            "reusability": row["reusability"] or "Unknown",
            "recommended_disposal": extra_meta.get("recommended_disposal") or env_analysis.get("recommended_disposal"),
            "conf": f"{row['confidence']:.1f}" if row["confidence"] is not None else "Uncertain",
            "confidence": row["confidence"],
            "tier": row["confidence_tier"],
            "qualityStatus": row["quality_status"],
            "weightKg": row["weight_kg"],
            "decompYears": row["decomp_years"],
            "decompLabel": row["decomp_label"] or "Unknown",
            "co2AvoidedKg": row["co2_avoided_kg"],
            "environmental_analysis": env_analysis,
            "research": json.loads(row["research_json"]) if row["research_json"] else None,
            "thumbUrl": img_path,
            "image_available": img_available,
            "timestamp": row["timestamp_iso"],
            "created_at": row["created_at"],
            "user_reclassification": reclass,
            "reanalysis_comparison": reanalysis,
            "extra_meta": extra_meta,
        }
        return rec

    def handle_get_scan_by_id(self, scan_id):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})
        if not scan_id:
            return self.send_json(400, {"status": "error", "message": "Missing scan_id."})
        with db_lock:
            conn = get_db_conn()
            try:
                row = conn.execute(
                    "SELECT * FROM scans WHERE user_key = ? AND scan_id = ?",
                    (user["user_key"], scan_id),
                ).fetchone()
            finally:
                conn.close()
        if not row:
            return self.send_json(404, {"status": "error", "message": f"Record {scan_id} was not found."})
        self.send_json(200, {"status": "ok", "record": self._row_to_scan(row)})

    def handle_get_scans(self, query_str):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})

        qs = urllib.parse.parse_qs(query_str)
        scan_id = (qs.get("scan_id", [""])[0] or "").strip()
        if scan_id:
            return self.handle_get_scan_by_id(scan_id)

        scope = (qs.get("scope", ["all"])[0] or "all").lower()
        q = (qs.get("q", [""])[0] or "").strip().lower()

        sql = "SELECT * FROM scans WHERE user_key = ?"
        params = [user["user_key"]]
        if scope == "real_only":
            sql += " AND record_type = 'REAL'"
        elif scope == "demo_only":
            sql += " AND record_type = 'DEMO'"
        if q:
            like_q = f"%{q}%"
            sql += " AND (LOWER(scan_id) LIKE ? OR LOWER(object_name) LIKE ? OR LOWER(category) LIKE ? OR LOWER(primary_material) LIKE ? OR LOWER(timestamp_iso) LIKE ?)"
            params.extend([like_q, like_q, like_q, like_q, like_q])
        sql += " ORDER BY timestamp_iso DESC, rowid DESC"

        with db_lock:
            conn = get_db_conn()
            try:
                rows = conn.execute(sql, params).fetchall()
                records = [self._row_to_scan(r) for r in rows]
            finally:
                conn.close()

        self.send_json(200, {"status": "ok", "count": len(records), "records": records})

    def handle_post_scan(self):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})

        req = self.read_json_body()
        if req is None:
            return

        scan_id = str(req.get("scanId") or f"GM-{int(time.time()*1000)}").strip()[:48]
        record_type = "DEMO" if (req.get("record_type") == "DEMO" or req.get("isDemo")) else "REAL"
        object_name = str(req.get("object_name") or req.get("item") or req.get("label") or "Unknown Object").strip()[:120]
        category = str(req.get("type") or req.get("category") or "unknown").strip()[:32]
        primary_material = str(req.get("primary_material") or req.get("material") or "Unknown").strip()[:160]
        secondary_material = str(req.get("secondary_material") or "None identified").strip()[:160]
        plastic_code = str(req.get("plastic_code") or "N/A").strip()[:40]
        biodegradability = str(req.get("biodegradability") or "uncertain").strip()[:32]
        recyclable = str(req.get("recyclable") or "unknown").strip()[:32]
        compostable = str(req.get("compostable") or "unknown").strip()[:32]
        reusability = str(req.get("reusability") or "Unknown").strip()[:200]
        conf_raw = req.get("confidence", req.get("conf"))
        try:
            confidence = float(conf_raw) if conf_raw not in (None, "", "Uncertain", "N/A") else None
        except (ValueError, TypeError):
            confidence = None
        tier = str(req.get("tier") or "uncertain").strip()[:24]
        quality_status = str(req.get("qualityStatus") or "Verified").strip()[:48]

        def opt_float(v):
            try:
                return float(v) if v is not None and v != "" else None
            except (ValueError, TypeError):
                return None

        weight_kg = opt_float(req.get("weightKg"))
        decomp_years = opt_float(req.get("decompYears"))
        decomp_label = str(req.get("decompLabel") or "Unknown").strip()[:120]
        co2_kg = opt_float(req.get("co2AvoidedKg"))
        timestamp_iso = str(req.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        image_path = None
        thumb = req.get("thumbUrl")
        user_digest, _ = safe_user_folder(user["user_key"])
        if thumb and isinstance(thumb, str):
            thumb = thumb.strip()
            if thumb.startswith("blob:"):
                return self.send_json(400, {"status": "error", "message": "Temporary blob URLs cannot be stored as permanent image references."})
            elif thumb.startswith(f"/uploads/{user_digest}/"):
                rel = thumb[len("/uploads/"):]
                candidate = (UPLOADS_DIR / rel).resolve()
                if UPLOADS_DIR.resolve() in candidate.parents and candidate.is_file():
                    image_path = thumb
            elif thumb.startswith("assets/demo/") and ".." not in thumb and re.match(r"^assets/demo/[a-zA-Z0-9._-]+\.(jpg|jpeg|png|webp)$", thumb):
                image_path = thumb
            elif ";base64," in thumb:
                try:
                    image_path = save_scan_image(user["user_key"], scan_id, thumb)
                except ValueError as ve:
                    return self.send_json(400, {"status": "error", "message": str(ve)})

        extra_meta = {
            k: req.get(k)
            for k in (
                "common_name",
                "technical_name",
                "description",
                "visual_evidence",
                "is_mixed_material",
                "possible_uses",
                "confidence_explanation",
                "uncertainties",
                "uncertainty_note",
                "recommended_disposal",
                "model_used",
                "sdk",
            )
            if req.get(k) not in (None, "", [])
        }
        reclass_json = json.dumps(req.get("user_reclassification")) if req.get("user_reclassification") else None
        reanalysis_json = json.dumps(req.get("reanalysis_comparison")) if req.get("reanalysis_comparison") else None
        research_json = json.dumps(req.get("research")) if req.get("research") else None

        with db_lock:
            conn = get_db_conn()
            try:
                existing = conn.execute(
                    "SELECT image_path, research_json, reclassification_json, reanalysis_json, extra_meta_json FROM scans WHERE scan_id = ? AND user_key = ?",
                    (scan_id, user["user_key"]),
                ).fetchone()
                if existing:
                    if not image_path and existing["image_path"]:
                        image_path = existing["image_path"]
                    if not research_json and existing["research_json"]:
                        research_json = existing["research_json"]
                    if not reclass_json:
                        reclass_json = existing["reclassification_json"]
                    if not reanalysis_json:
                        reanalysis_json = existing["reanalysis_json"]
                    if existing["extra_meta_json"] and not extra_meta:
                        try:
                            extra_meta = json.loads(existing["extra_meta_json"]) or {}
                        except Exception:
                            pass
                else:
                    # Avoid primary-key scan_id collision across distinct user accounts
                    conflict = conn.execute("SELECT user_key FROM scans WHERE scan_id = ?", (scan_id,)).fetchone()
                    if conflict and conflict["user_key"] != user["user_key"]:
                        scan_id = f"{scan_id[:36]}-{user_digest[:6]}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO scans (
                        scan_id, user_key, record_type, object_name, objects_detected_json,
                        category, primary_material, secondary_material, plastic_code, components_json,
                        biodegradability, recyclable, compostable, reusability, confidence, confidence_tier,
                        quality_status, weight_kg, decomp_years, decomp_label, co2_avoided_kg,
                        environmental_json, research_json, image_path, timestamp_iso, created_at,
                        extra_meta_json, reclassification_json, reanalysis_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scan_id,
                        user["user_key"],
                        record_type,
                        object_name,
                        json.dumps(req.get("objects_detected") or []),
                        category,
                        primary_material,
                        secondary_material,
                        plastic_code,
                        json.dumps(req.get("components") or []),
                        biodegradability,
                        recyclable,
                        compostable,
                        reusability,
                        confidence,
                        tier,
                        quality_status,
                        weight_kg,
                        decomp_years,
                        decomp_label,
                        co2_kg,
                        json.dumps(req.get("environmental_analysis") or {}),
                        research_json,
                        image_path,
                        timestamp_iso,
                        now_iso,
                        json.dumps(extra_meta) if extra_meta else None,
                        reclass_json,
                        reanalysis_json,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        self.send_json(201, {"status": "ok", "scanId": scan_id, "image_path": image_path, "image_available": bool(image_path)})

    def handle_post_reclassify(self):
        """Save an authorized user correction WITHOUT overwriting the original AI prediction."""
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})
        req = self.read_json_body()
        if req is None:
            return
        scan_id = str(req.get("scanId") or "").strip()
        if not scan_id:
            return self.send_json(400, {"status": "error", "message": "Missing scanId."})

        correction = {
            "corrected_object_name": str(req.get("corrected_object_name") or "").strip()[:120],
            "corrected_category": str(req.get("corrected_category") or "").strip()[:40],
            "corrected_primary_material": str(req.get("corrected_primary_material") or "").strip()[:160],
            "corrected_biodegradability": str(req.get("corrected_biodegradability") or "uncertain").strip()[:32],
            "corrected_recyclable": str(req.get("corrected_recyclable") or "unknown").strip()[:32],
            "correction_reason": str(req.get("correction_reason") or "").strip()[:400],
            "corrected_by": user["user_key"],
            "corrected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if not correction["corrected_object_name"] or not correction["corrected_category"]:
            return self.send_json(400, {"status": "error", "message": "Object name and category are required."})

        with db_lock:
            conn = get_db_conn()
            try:
                row = conn.execute(
                    "SELECT * FROM scans WHERE user_key = ? AND scan_id = ?",
                    (user["user_key"], scan_id),
                ).fetchone()
                if not row:
                    return self.send_json(404, {"status": "error", "message": f"Record {scan_id} not found."})
                conn.execute(
                    "UPDATE scans SET reclassification_json = ? WHERE user_key = ? AND scan_id = ?",
                    (json.dumps(correction), user["user_key"], scan_id),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM scans WHERE user_key = ? AND scan_id = ?",
                    (user["user_key"], scan_id),
                ).fetchone()
            finally:
                conn.close()
        self.send_json(200, {"status": "ok", "record": self._row_to_scan(updated)})

    def handle_post_reanalysis(self):
        """Save an explicit re-analysis comparison snapshot separately from original stored results."""
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})
        req = self.read_json_body()
        if req is None:
            return
        scan_id = str(req.get("scanId") or "").strip()
        snapshot = req.get("reanalysis_comparison")
        if not scan_id or not isinstance(snapshot, dict):
            return self.send_json(400, {"status": "error", "message": "Missing scanId or reanalysis payload."})

        snapshot["reanalyzed_at"] = snapshot.get("reanalyzed_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with db_lock:
            conn = get_db_conn()
            try:
                row = conn.execute(
                    "SELECT scan_id FROM scans WHERE user_key = ? AND scan_id = ?",
                    (user["user_key"], scan_id),
                ).fetchone()
                if not row:
                    return self.send_json(404, {"status": "error", "message": f"Record {scan_id} not found."})
                conn.execute(
                    "UPDATE scans SET reanalysis_json = ? WHERE user_key = ? AND scan_id = ?",
                    (json.dumps(snapshot), user["user_key"], scan_id),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM scans WHERE user_key = ? AND scan_id = ?",
                    (user["user_key"], scan_id),
                ).fetchone()
            finally:
                conn.close()
        self.send_json(200, {"status": "ok", "record": self._row_to_scan(updated)})

    def handle_delete_scans(self, query_str):
        user = self.get_authenticated_user()
        if not user:
            return self.send_json(401, {"status": "error", "message": "Authentication required."})

        qs = urllib.parse.parse_qs(query_str)
        scan_id = (qs.get("scan_id", [""])[0] or "").strip()
        scope = (qs.get("scope", [""])[0] or "").lower().strip()

        with db_lock:
            conn = get_db_conn()
            try:
                if scan_id:
                    rows = conn.execute(
                        "SELECT image_path FROM scans WHERE user_key = ? AND scan_id = ?",
                        (user["user_key"], scan_id),
                    ).fetchall()
                    conn.execute(
                        "DELETE FROM scans WHERE user_key = ? AND scan_id = ?",
                        (user["user_key"], scan_id),
                    )
                elif scope == "demo":
                    rows = conn.execute(
                        "SELECT image_path FROM scans WHERE user_key = ? AND record_type = 'DEMO'",
                        (user["user_key"],),
                    ).fetchall()
                    conn.execute(
                        "DELETE FROM scans WHERE user_key = ? AND record_type = 'DEMO'",
                        (user["user_key"],),
                    )
                elif scope == "all":
                    rows = conn.execute(
                        "SELECT image_path FROM scans WHERE user_key = ?",
                        (user["user_key"],),
                    ).fetchall()
                    conn.execute("DELETE FROM scans WHERE user_key = ?", (user["user_key"],))
                else:
                    return self.send_json(400, {"status": "error", "message": "Specify scan_id or scope=demo|all."})

                conn.commit()
            finally:
                conn.close()

        for r in rows:
            delete_image_file(r["image_path"])

        self.send_json(200, {"status": "ok", "deleted": len(rows)})

    # --------------------------------------------------------
    # HANDLER: SERVER-SIDE VISION CLASSIFICATION
    # --------------------------------------------------------
    def handle_vision_classify(self):
        req = self.read_json_body()
        if req is None:
            return
        raw_image = str(req.get("image") or "").strip()
        if not raw_image:
            return self.send_json(400, {"status": "error", "error_type": "empty_image", "message": "Missing image payload."})

        mime_type = "image/jpeg"
        if ";base64," in raw_image:
            header, _, b64_part = raw_image.partition(";base64,")
            raw_image = b64_part
            header_low = header.lower()
            if "image/png" in header_low:
                mime_type = "image/png"
            elif "image/webp" in header_low:
                mime_type = "image/webp"

        clean_b64 = re.sub(r"\s+", "", raw_image)
        if not clean_b64:
            return self.send_json(400, {"status": "error", "error_type": "empty_image", "message": "Uploaded image data is empty."})

        try:
            img_bytes = base64.b64decode(clean_b64, validate=True)
        except Exception:
            return self.send_json(400, {"status": "error", "error_type": "invalid_base64", "message": "Invalid base64 image data."})

        if not img_bytes:
            return self.send_json(400, {"status": "error", "error_type": "empty_image", "message": "Uploaded file contains zero image bytes."})

        if len(img_bytes) > MAX_IMAGE_BYTES:
            return self.send_json(413, {"status": "error", "error_type": "payload_too_large", "message": "Image exceeds 10 MB limit."})

        try:
            img_bytes, mime_type, img_meta = prepare_vision_image(img_bytes)
        except ValueError as ve:
            err_msg = str(ve)
            if "Unsupported" in err_msg:
                etype = "unsupported_format"
            elif "too small" in err_msg:
                etype = "low_resolution"
            else:
                etype = "corrupted_image"
            return self.send_json(400, {"status": "error", "error_type": etype, "message": err_msg})

        # 1. Server-side image quality check
        quality = check_server_image_quality(img_bytes)
        if not quality["pass"]:
            return self.send_json(
                200,
                {
                    "status": "quality_rejected",
                    "message": quality["message"],
                    "quality": quality,
                    "image_meta": img_meta,
                    "data": validate_vision_payload(
                        {
                            "object_name": "Unsuitable Image / Quality Failed",
                            "common_name": "Unsuitable Image",
                            "technical_name": "Quality Rejected Capture",
                            "category": "unknown",
                            "description": quality["message"],
                            "visual_evidence": quality["message"],
                            "primary_material": "Indeterminate",
                            "secondary_material": "None",
                            "material_certainty": "uncertain",
                            "plastic_code": "Uncertain",
                            "biodegradability": "uncertain",
                            "recyclable": "unknown",
                            "compostable": "unknown",
                            "confidence": None,
                            "confidence_tier": "uncertain",
                            "confidence_explanation": quality["message"],
                            "uncertainties": [quality["message"]],
                            "disposal_recommendation": "Capture a sharp, well-lit image centered on the waste item.",
                        }
                    ),
                },
            )

        # 2. Check server-side Gemini API key (NEVER accept keys from client!)
        api_key = get_gemini_api_key()
        if not api_key:
            return self.send_json(
                503,
                {
                    "status": "unconfigured",
                    "error_type": "missing_api_key",
                    "message": "Gemini Vision API key (GEMINI_API_KEY) is not configured on the backend server. Add GEMINI_API_KEY to .env and restart server.py.",
                },
            )

        # 3. Check SQLite vision cache by normalized image SHA-256
        img_hash = f"vision_v32:{hashlib.sha256(img_bytes).hexdigest()}"
        with db_lock:
            conn = get_db_conn()
            try:
                cached = conn.execute("SELECT payload_json FROM api_cache WHERE cache_key = ?", (img_hash,)).fetchone()
                if cached:
                    return self.send_json(
                        200,
                        {"status": "ok", "source": "cached_gemini_vision", "image_meta": img_meta, "data": json.loads(cached["payload_json"])},
                    )
            finally:
                conn.close()

        # 4. Call Gemini Multimodal Vision via Official Google Gen AI SDK
        try:
            text, model_used = call_gemini_vision_with_sdk(img_bytes, mime_type, api_key, timeout=18)
            parsed = validate_vision_payload(parse_json_from_model_text(text))
            parsed["model_used"] = model_used
            parsed["sdk"] = "google-genai" if HAS_GENAI else "rest"

            with db_lock:
                conn = get_db_conn()
                try:
                    conn.execute(
                        "INSERT OR REPLACE INTO api_cache (cache_key, kind, payload_json, retrieved_at) VALUES (?, 'vision', ?, ?)",
                        (img_hash, json.dumps(parsed, ensure_ascii=False), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                    )
                    conn.commit()
                finally:
                    conn.close()

            return self.send_json(
                200,
                {
                    "status": "ok",
                    "source": "gemini_multimodal_vision",
                    "model": model_used,
                    "sdk": parsed["sdk"],
                    "image_meta": img_meta,
                    "data": parsed,
                },
            )
        except TimeoutError as te:
            print(f"[VISION TIMEOUT] {te}")
            return self.send_json(
                504,
                {
                    "status": "error",
                    "error_type": "timeout",
                    "message": "Gemini Vision API request timed out. Please retry with a stable connection.",
                },
            )
        except ValueError as ve:
            print(f"[VISION MALFORMED] {ve}")
            return self.send_json(
                502,
                {
                    "status": "error",
                    "error_type": "malformed_response",
                    "message": "Gemini Vision returned an unreadable or malformed response. Please retry.",
                },
            )
        except GeminiQuotaCooldownError as qe:
            print(f"[VISION QUOTA] {qe}")
            return self.send_json(
                429,
                {
                    "status": "error",
                    "error_type": "quota_exceeded",
                    "cooldown_remaining_sec": qe.remaining_sec,
                    "message": str(qe),
                },
            )
        except Exception as e:
            msg = str(e)
            up = msg.upper()
            print(f"[VISION ERROR] {msg}")
            if "QUOTA" in up or "429" in msg:
                cd = trip_gemini_quota_cooldown(_extract_retry_seconds(msg, 90), msg)
                return self.send_json(429, {"status": "error", "error_type": "quota_exceeded", "cooldown_remaining_sec": cd, "message": f"Gemini API quota exceeded (HTTP 429). Cooldown active for {cd}s."})
            if "API KEY" in up or "UNAUTHORIZED" in up or "401" in msg or "403" in msg:
                return self.send_json(401, {"status": "error", "error_type": "invalid_api_key", "message": "Server Gemini API key is invalid or unauthorized. Verify GEMINI_API_KEY in .env."})
            return self.send_json(
                502,
                {
                    "status": "error",
                    "error_type": "network_or_api_error",
                    "message": f"Gemini Vision service unavailable: {msg}",
                },
            )

    # --------------------------------------------------------
    # HANDLER: EXTERNAL MATERIAL & OBJECT RESEARCH
    # --------------------------------------------------------
    def handle_research_get(self, query_str):
        qs = urllib.parse.parse_qs(query_str)
        obj_name = (qs.get("object", [""])[0] or "").strip()
        primary_mat = (qs.get("primary_material", [qs.get("material", [""])[0]])[0] or "").strip()
        secondary_mat = (qs.get("secondary_material", [""])[0] or "").strip()
        category = (qs.get("category", [qs.get("stream", ["unknown"])[0]])[0] or "unknown").strip()
        self.process_research(obj_name, primary_mat, secondary_mat, category)

    def handle_research_post(self):
        req = self.read_json_body()
        if req is None:
            return
        obj_name = str(req.get("object_name") or req.get("object") or "").strip()[:120]
        primary_mat = str(req.get("primary_material") or req.get("material") or "").strip()[:160]
        secondary_mat = str(req.get("secondary_material") or "").strip()[:160]
        category = str(req.get("category") or req.get("stream") or "unknown").strip()[:40]
        self.process_research(obj_name, primary_mat, secondary_mat, category)

    def process_research(self, obj_name, primary_mat, secondary_mat, category):
        if not obj_name or obj_name.lower() in ("unknown", "unknown object", "unidentified object"):
            return self.send_json(
                400,
                {"status": "error", "message": "Cannot research an unidentified object. Capture a clearer image first."},
            )

        norm_key = f"research:{obj_name.lower()}|{primary_mat.lower()}|{secondary_mat.lower()}"
        with db_lock:
            conn = get_db_conn()
            try:
                cached = conn.execute("SELECT payload_json FROM api_cache WHERE cache_key = ?", (norm_key,)).fetchone()
                if cached:
                    payload = json.loads(cached["payload_json"])
                    payload["cached"] = True
                    return self.send_json(200, {"status": "ok", "source": "cache", "research": payload})
            finally:
                conn.close()

        # 1. External Search Retrieval (Wikipedia REST API + optional Google CSE)
        sources = []
        extracts = []
        retrieved_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

        cse_key, cse_cx = get_google_cse_config()
        if cse_key and cse_cx:
            try:
                q_text = f"{obj_name} {primary_mat} material recycling environmental impact".strip()
                cse_sources, cse_snips = query_google_cse(q_text, cse_key, cse_cx)
                sources.extend(cse_sources)
                extracts.extend(cse_snips)
            except Exception as e:
                print(f"[GOOGLE CSE] Error: {e}")

        wiki_sources, wiki_extracts, retrieved_at = query_wikipedia_external(obj_name, primary_mat, secondary_mat)
        sources.extend(wiki_sources)
        extracts.extend(wiki_extracts)

        # Deduplicate sources by URL
        seen_urls = set()
        unique_sources = []
        for s in sources:
            u = s.get("url")
            if u and u not in seen_urls:
                seen_urls.add(u)
                unique_sources.append(s)

        # 2. Gemini AI Analysis (when GEMINI_API_KEY is configured in server .env and not in quota cooldown)
        api_key = get_gemini_api_key()
        gemini_error = None
        gemini_cooldown_sec = get_gemini_cooldown_remaining()
        if api_key and gemini_cooldown_sec == 0:
            try:
                gem_data, grounding_sources, model_used = synthesize_research_with_gemini(
                    obj_name, primary_mat, secondary_mat, category, extracts, api_key
                )
                for gs in grounding_sources:
                    if gs.get("url") not in seen_urls:
                        seen_urls.add(gs["url"])
                        unique_sources.append(gs)

                research_payload = {
                    "object_name": obj_name,
                    "retrieval_mode": "gemini_plus_external_search",
                    "model_used": model_used,
                    "external_facts_summary": gem_data.get("external_facts_summary") or (extracts[0]["summary"] if extracts else "No external snippets returned."),
                    "ai_analysis_summary": gem_data.get("ai_analysis_summary") or "",
                    "material_composition": gem_data.get("material_composition") or primary_mat,
                    "biodegradability_detail": gem_data.get("biodegradability_detail") or "",
                    "decomposition_estimate": gem_data.get("decomposition_estimate") or "Unknown / Varies",
                    "recycling_instructions": gem_data.get("recycling_instructions") or "",
                    "reusability_notes": gem_data.get("reusability_notes") or "",
                    "environmental_impact": gem_data.get("environmental_impact") or "",
                    "potential_hazards": gem_data.get("potential_hazards") or "",
                    "sources": unique_sources,
                    "retrieved_at": retrieved_at,
                    "gemini_status": "active",
                }
                with db_lock:
                    conn = get_db_conn()
                    try:
                        conn.execute(
                            "INSERT OR REPLACE INTO api_cache (cache_key, kind, payload_json, retrieved_at) VALUES (?, 'research', ?, ?)",
                            (norm_key, json.dumps(research_payload, ensure_ascii=False), retrieved_at),
                        )
                        conn.commit()
                    finally:
                        conn.close()
                return self.send_json(200, {"status": "ok", "source": "gemini_plus_external_search", "research": research_payload})
            except GeminiQuotaCooldownError as qe:
                gemini_cooldown_sec = qe.remaining_sec
                gemini_error = str(qe)
                print(f"[GEMINI RESEARCH COOLDOWN] {gemini_error}")
            except Exception as e:
                gemini_error = str(e)
                print(f"[GEMINI RESEARCH ERROR] {gemini_error}")
        elif api_key and gemini_cooldown_sec > 0:
            gemini_error = f"Gemini API quota cooldown active ({gemini_cooldown_sec}s remaining after HTTP 429). Serving verified external sources without retrying Gemini."

        # 3. External Search Active (Wikipedia / Google CSE) without Gemini synthesis
        if unique_sources or extracts:
            combined_facts = "\n\n".join([f"{e['topic']}: {e['summary']}" for e in extracts[:2]])
            gem_status = "quota_cooldown" if (api_key and gemini_cooldown_sec > 0) else ("error" if gemini_error else "unconfigured")
            research_payload = {
                "object_name": obj_name,
                "retrieval_mode": "external_search_only",
                "external_facts_summary": combined_facts or f"External encyclopedia articles retrieved for {obj_name}.",
                "ai_analysis_summary": (
                    f"Gemini AI synthesis paused ({gemini_error}). Displaying verified Wikipedia REST references."
                    if gemini_error
                    else "Server GEMINI_API_KEY not configured — displaying live retrieved external search references alongside local AI material analysis."
                ),
                "material_composition": primary_mat or "See external reference articles.",
                "sources": unique_sources,
                "retrieved_at": retrieved_at,
                "gemini_status": gem_status,
                "cooldown_remaining_sec": gemini_cooldown_sec,
                "gemini_note": gemini_error or "Set GEMINI_API_KEY in server .env to enable Gemini AI synthesis + Google Search grounding.",
            }
            return self.send_json(200, {"status": "ok", "source": "external_search_only", "research": research_payload})

        # 4. Complete external failure (network offline / no results found)
        return self.send_json(
            200,
            {
                "status": "error",
                "message": gemini_error or "Unable to reach external search APIs (Wikipedia / Google). Check internet connection or server API credentials.",
                "research": None,
            },
        )


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """Persistent multi-threaded server resilient to rapid browser reloads."""

    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address):
        _, exc_val, _ = sys.exc_info()
        if isinstance(exc_val, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def run():
    server = ReusableThreadingHTTPServer(("", PORT), GreenMindHandler)
    cse_key, cse_cx = get_google_cse_config()
    print("=" * 64)
    print("  GreenMind AI Waste Intelligence & Material Research Server v3.0")
    print(f"  Listening on http://localhost:{PORT}")
    print(f"  SQLite DB: {DB_PATH}")
    print(f"  Gemini API configured: {bool(get_gemini_api_key())}")
    print(f"  Google CSE configured: {bool(cse_key and cse_cx)}")
    print("  Wikipedia Live Search: Enabled")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down gracefully...")
        server.server_close()


if __name__ == "__main__":
    run()
