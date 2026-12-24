#!/usr/bin/env python3
"""
GreenMind v3.2 Live Gemini Vision 12-Object Verification & Schema Audit Suite
Tests actual image upload -> server EXIF/MIME validation -> Google Gen AI SDK ->
structured JSON validation -> SQLite scan persistence.

Does NOT simulate or hardcode AI responses. Fails explicitly if GEMINI_API_KEY
is missing or if any test image is absent.
"""

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("GREENMIND_SERVER", "http://127.0.0.1:8080")
PHOTOS_DIR = Path(__file__).resolve().parent / "test_dataset" / "real_photos"

TEST_CASES = [
    ("1. Plastic clothespin", "clothespin.jpg"),
    ("2. Metal spoon", "metal_spoon.jpg"),
    ("3. Wooden pencil", "wooden_pencil.jpg"),
    ("4. Paper notebook", "paper_notebook.jpg"),
    ("5. Plastic water bottle", "plastic_water_bottle.jpg"),
    ("6. Smartphone", "smartphone.jpg"),
    ("7. Electric charging cable", "charging_cable.jpg"),
    ("8. Glass bottle", "glass_bottle.jpg"),
    ("9. Banana", "banana_peel.jpg"),
    ("10. Cardboard box", "cardboard_box.jpg"),
    ("11. Cotton T-shirt", "cotton_tshirt.jpg"),
    ("12. Mixed-material electronic item (Wireless earbuds)", "wireless_earbud.jpg"),
]

REQUIRED_KEYS = {
    "object_name",
    "common_name",
    "technical_name",
    "category",
    "description",
    "primary_material",
    "components",
    "is_mixed_material",
    "possible_uses",
    "recyclability",
    "biodegradability",
    "disposal_recommendation",
    "confidence_explanation",
    "uncertainties",
}


def http_json(method, path, body=None, headers=None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(f"{BASE}{path}", data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="ignore")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"message": raw}
    except Exception as exc:
        return 0, {"message": str(exc)}


def run_suite():
    st, health = http_json("GET", "/api/health")
    print(f"[HEALTH] status={st} sdk={health.get('google_genai_sdk')} gemini_configured={health.get('gemini_api_configured')}")
    if not health.get("gemini_api_configured"):
        print("[BLOCKED] Server reports gemini_api_configured=False. Add GEMINI_API_KEY to .env and restart server.py.")
        return 2

    # Register temporary isolated test user
    uid = f"gemini_suite_{int(time.time())}"
    st, reg = http_json("POST", "/api/auth/register", {"user_id": uid, "password": "TestSuiteUser123!", "name": "Gemini Audit"})
    assert st in (200, 201), f"Register failed: {st} {reg}"
    token = reg["token"]

    results = []
    failures = 0

    for idx, (label, fname) in enumerate(TEST_CASES, start=1):
        if idx > 1:
            time.sleep(1.5)
        fpath = PHOTOS_DIR / fname
        if not fpath.exists():
            print(f"[SKIP/MISSING] {label} -> missing file {fpath}")
            failures += 1
            continue

        b64 = "data:image/jpeg;base64," + base64.b64encode(fpath.read_bytes()).decode("ascii")
        st, vres = http_json("POST", "/api/vision-classify", {"image": b64})
        if st != 200 or vres.get("status") != "ok":
            print(f"[FAIL] {label} ({fname}) -> HTTP {st}: {vres}")
            failures += 1
            continue

        payload = vres.get("data") or {}
        missing_keys = REQUIRED_KEYS - set(payload.keys())
        if missing_keys:
            print(f"[FAIL] {label} missing JSON schema keys: {sorted(missing_keys)}")
            failures += 1
            continue

        scan_id = f"GM-LIVE-{idx:02d}"
        save_body = {
            "scanId": scan_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "record_type": "REAL",
            "category": payload["category"],
            "object_name": payload["object_name"],
            "objects_detected": payload.get("objects_detected") or [],
            "primary_material": payload["primary_material"],
            "secondary_material": payload.get("secondary_material") or "None identified",
            "plastic_code": payload.get("plastic_code") or "N/A",
            "components": payload.get("components") or [],
            "biodegradability": payload["biodegradability"],
            "recyclable": payload.get("recyclable") or "unknown",
            "compostable": payload.get("compostable") or "unknown",
            "reusability": payload.get("reusability") or "Unknown",
            "confidence": payload.get("confidence"),
            "confidence_tier": payload.get("confidence_tier") or "qualitative",
            "qualityStatus": "Verified",
            "thumbUrl": b64[:150000] if len(b64) < 150000 else None,
        }
        s_st, s_res = http_json("POST", "/api/scans", save_body, headers={"X-Session-Token": token})
        if s_st not in (200, 201):
            print(f"[FAIL] {label} scan save failed: {s_st} {s_res}")
            failures += 1
            continue

        comps_desc = "; ".join([f"{c.get('component_name')}: {c.get('material')} ({c.get('certainty')})" for c in payload.get("components") or []])
        print(
            f"[PASS] {label} -> object='{payload['object_name']}' (tech='{payload['technical_name']}'), "
            f"cat={payload['category']}, mixed={payload['is_mixed_material']}, model={vres.get('model')}, "
            f"components=[{comps_desc}]"
        )
        results.append({"case": label, "file": fname, "model": vres.get("model"), "data": payload, "saved_scan_id": scan_id})

    # Verify DB persistence
    g_st, g_res = http_json("GET", "/api/scans?scope=real_only", headers={"X-Session-Token": token})
    saved_records = g_res.get("records", [])
    print(f"[DB CHECK] HTTP {g_st}, saved real scans={len(saved_records)}")

    report_path = Path(__file__).resolve().parent / "gemini_12_test_report.json"
    report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved detailed JSON report -> {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run_suite())
