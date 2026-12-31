#!/usr/bin/env python3
"""
GreenMind v3.0 End-to-End Backend & Security Integration Test Suite
Tests SQLite persistence, PBKDF2 authentication, cross-user isolation,
image validation, file deletion, quality rejection, external Wikipedia research,
and unconfigured Gemini error handling against the running server on port 8080.
"""

import base64
import http.cookiejar
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

BASE = "http://127.0.0.1:8080"


def req_json(method, path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Session-Token"] = token
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="ignore")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def make_jpeg_b64(blur=False):
    img = Image.new("RGB", (320, 240), (220, 220, 220))
    d = ImageDraw.Draw(img)
    if not blur:
        d.rectangle([80, 60, 240, 180], fill=(30, 120, 220), outline=(10, 10, 10), width=4)
        d.line([60, 60, 260, 180], fill=(240, 240, 240), width=3)
    else:
        d.ellipse([90, 70, 230, 170], fill=(150, 150, 150))
        img = img.filter(ImageFilter.GaussianBlur(radius=14))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_tests():
    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}" + (f" -> {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" -> {detail}" if detail else ""))

    # 1. Health check
    st, health = req_json("GET", "/api/health")
    check("Health endpoint", st == 200 and health.get("database") == "sqlite3" and "gemini_quota_cooldown_sec" in health, json.dumps(health))

    # 2. Protected file security (cannot read .env or greenmind.db)
    st_db, _ = req_json("GET", "/greenmind.db")
    st_srv, _ = req_json("GET", "/server.py")
    check("Block direct DB & server download", st_db == 403 and st_srv == 403, f"db={st_db}, server={st_srv}")

    # 3. User registration + duplicate block + password validation
    uid_a = f"tester_a_{int(time.time())}"
    uid_b = f"tester_b_{int(time.time())}"
    st_reg, d_reg = req_json("POST", "/api/auth/register", {"user_id": uid_a, "name": "Tester A", "password": "secret123"})
    check("Register user A (PBKDF2)", st_reg == 201 and bool(d_reg.get("token")), f"status={st_reg}")
    tok_a = d_reg.get("token")

    st_bad_pw, _ = req_json("POST", "/api/auth/login", {"user_id": uid_a, "password": "wrong_password"})
    check("Reject wrong password on login", st_bad_pw == 401, f"status={st_bad_pw}")

    st_good_pw, d_login = req_json("POST", "/api/auth/login", {"user_id": uid_a, "password": "secret123"})
    check("Login with valid password", st_good_pw == 200 and bool(d_login.get("token")), f"status={st_good_pw}")
    tok_a = d_login.get("token")

    # Profile GET & POST persistence check
    st_prof_unauth, _ = req_json("GET", "/api/auth/profile")
    check("Reject unauthenticated /api/auth/profile", st_prof_unauth == 401, f"status={st_prof_unauth}")
    st_prof_upd, d_prof_upd = req_json("POST", "/api/auth/profile", {
        "name": "Tester Alpha",
        "location": "Nashik, India",
        "bio": "Think Green. Live Clean.",
        "preferences": {"darkMode": True, "highAccuracy": True, "autoScan": False, "ecoNotifications": True}
    }, token=tok_a)
    u_upd = d_prof_upd.get("user") or {}
    check(
        "POST /api/auth/profile updates profile & preferences",
        st_prof_upd == 200 and u_upd.get("name") == "Tester Alpha" and u_upd.get("location") == "Nashik, India" and (u_upd.get("preferences") or {}).get("highAccuracy") is True,
        f"name={u_upd.get('name')}, loc={u_upd.get('location')}"
    )

    # Geolocation & reverse-geocoding security + validation + persistence checks
    st_rev_unauth, _ = req_json("GET", "/api/location/reverse-geocode?lat=19.9975&lon=73.7898")
    check("Reject unauthenticated /api/location/reverse-geocode", st_rev_unauth == 401, f"status={st_rev_unauth}")

    st_rev_bad, _ = req_json("GET", "/api/location/reverse-geocode?lat=999&lon=73.7898", token=tok_a)
    check("Reject out-of-range coordinates on reverse-geocode", st_rev_bad == 400, f"status={st_rev_bad}")

    st_prof_bad_coord, _ = req_json("POST", "/api/auth/profile", {
        "location_lat": 120.5,
        "location_lon": 73.7898
    }, token=tok_a)
    check("Reject invalid lat/lon on /api/auth/profile", st_prof_bad_coord == 400, f"status={st_prof_bad_coord}")

    st_zero_coord, _ = req_json("GET", "/api/location/reverse-geocode?lat=0&lon=0", token=tok_a)
    check("Reject invalid zero coordinates (0,0)", st_zero_coord == 400, f"status={st_zero_coord}")

    st_bad_acc, _ = req_json("POST", "/api/auth/profile", {
        "location": "Nashik, Maharashtra, India",
        "location_lat": 19.9975,
        "location_lon": 73.7898,
        "location_accuracy_m": -10
    }, token=tok_a)
    check("Reject negative location_accuracy_m", st_bad_acc == 400, f"status={st_bad_acc}")

    st_ocean, _ = req_json("GET", "/api/location/reverse-geocode?lat=-45.0&lon=-140.0&fresh=1", token=tok_a)
    check("Reject ocean/unresolvable coordinates cleanly without fake fallback", st_ocean == 422, f"status={st_ocean}")

    st_rev_ok, d_rev_ok = req_json("GET", "/api/location/reverse-geocode?lat=19.9975&lon=73.7898&fresh=1", token=tok_a)
    check(
        "Live reverse-geocode validates coordinate match & bypasses cache with fresh=1",
        st_rev_ok == 200 and d_rev_ok.get("status") == "ok" and d_rev_ok.get("validated") is True and d_rev_ok.get("cached") is False and "India" in (d_rev_ok.get("country") or "") and bool(d_rev_ok.get("location")),
        f"status={st_rev_ok}, loc={d_rev_ok.get('location')}, dist_km={d_rev_ok.get('distance_check_km')}"
    )

    st_loc_save, d_loc_save = req_json("POST", "/api/auth/profile", {
        "location": d_rev_ok.get("location") or "Nashik, Maharashtra, India",
        "location_lat": 19.9975,
        "location_lon": 73.7898,
        "location_accuracy_m": 42.0,
        "location_city": d_rev_ok.get("city") or "Nashik",
        "location_state": d_rev_ok.get("state") or "Maharashtra",
        "location_country": d_rev_ok.get("country") or "India",
        "location_source": "geolocation"
    }, token=tok_a)
    u_loc = d_loc_save.get("user") or {}
    check(
        "Structured geolocation + accuracy saved and retrieved via GET /api/auth/profile",
        st_loc_save == 200 and u_loc.get("location_source") == "geolocation" and u_loc.get("location_accuracy_m") == 42.0 and abs((u_loc.get("location_lat") or 0) - 19.9975) < 0.001,
        f"loc={u_loc.get('location')}, acc={u_loc.get('location_accuracy_m')}m"
    )

    # User changes geographical location (Mumbai replaces previously saved Nashik)
    st_rev_m, d_rev_m = req_json("GET", "/api/location/reverse-geocode?lat=19.0760&lon=72.8777&fresh=1", token=tok_a)
    st_loc_chg, d_loc_chg = req_json("POST", "/api/auth/profile", {
        "location": d_rev_m.get("location") or "Mumbai, Maharashtra, India",
        "location_lat": 19.0760,
        "location_lon": 72.8777,
        "location_accuracy_m": 30.0,
        "location_city": d_rev_m.get("city") or "Mumbai",
        "location_state": d_rev_m.get("state") or "Maharashtra",
        "location_country": d_rev_m.get("country") or "India",
        "location_source": "geolocation"
    }, token=tok_a)
    u_chg = d_loc_chg.get("user") or {}
    check(
        "Changed geographical location overwrites previously saved city cleanly",
        st_rev_m == 200 and st_loc_chg == 200 and "Mumbai" in (u_chg.get("location") or ""),
        f"new_loc={u_chg.get('location')}"
    )

    st_reg_b, d_reg_b = req_json("POST", "/api/auth/register", {"user_id": uid_b, "name": "Tester B", "password": "secret456"})
    tok_b = d_reg_b.get("token")
    check("Register user B", st_reg_b == 201 and bool(tok_b), f"status={st_reg_b}")

    _, d_prof_b = req_json("GET", "/api/auth/profile", token=tok_b)
    check("Cross-user profile isolation preserves empty location for user B", not ((d_prof_b.get("user") or {}).get("location")), f"loc={(d_prof_b.get('user') or {}).get('location')}")

    st_loc_clr, d_loc_clr = req_json("POST", "/api/auth/profile", {"clear_location": True}, token=tok_a)
    u_clr = d_loc_clr.get("user") or {}
    check(
        "Clear saved location wipes structured fields",
        st_loc_clr == 200 and u_clr.get("location") == "" and u_clr.get("location_lat") is None and u_clr.get("location_accuracy_m") is None and u_clr.get("location_source") == "cleared",
        f"src={u_clr.get('location_source')}"
    )

    # 4. Unauthenticated /api/scans rejected
    st_unauth, _ = req_json("GET", "/api/scans")
    check("Reject unauthenticated /api/scans", st_unauth == 401, f"status={st_unauth}")

    # 5. Save real & demo scans + image persistence + user isolation
    sharp_b64 = make_jpeg_b64(blur=False)
    st_post1, res_p1 = req_json("POST", "/api/scans", {
        "scanId": "GM-T101",
        "record_type": "REAL",
        "object_name": "Plastic Clothespin with Metal Spring",
        "type": "mixed",
        "primary_material": "Polypropylene (PP #5)",
        "secondary_material": "Galvanized Steel Spring",
        "plastic_code": "PP #5",
        "components": [
            {"part": "Body", "material": "PP #5", "separable": True, "recyclable": True},
            {"part": "Spring", "material": "Steel", "separable": True, "recyclable": True}
        ],
        "biodegradability": "non_biodegradable",
        "recyclable": "conditional",
        "compostable": "no",
        "reusability": "Reusable",
        "confidence": 88.5,
        "tier": "high",
        "weightKg": 0.012,
        "co2AvoidedKg": None,
        "thumbUrl": sharp_b64,
        "timestamp": "2026-12-17T12:00:00Z"
    }, token=tok_a)
    check("Save scan + image file to SQLite", st_post1 == 201 and bool(res_p1.get("image_path")), json.dumps(res_p1))
    img_path = res_p1.get("image_path")

    # Resyncing same scan without thumbUrl (e.g. attaching research) must preserve image_path!
    st_resync, res_rs = req_json("POST", "/api/scans", {
        "scanId": "GM-T101",
        "record_type": "REAL",
        "object_name": "Plastic Clothespin with Metal Spring",
        "type": "mixed",
        "primary_material": "Polypropylene (PP #5)",
        "research": {"summary": "Polypropylene clothespin with steel spring"},
        "thumbUrl": None,
        "timestamp": "2026-12-17T12:00:00Z"
    }, token=tok_a)
    check("Metadata resync without thumbUrl preserves existing image_path", st_resync == 201 and res_rs.get("image_path") == img_path, f"kept={res_rs.get('image_path')}")

    # Reject temporary blob URLs cleanly
    st_blob, _ = req_json("POST", "/api/scans", {
        "scanId": "GM-TBLOB",
        "object_name": "Test Item",
        "thumbUrl": "blob:http://localhost:8080/12345678-1234"
    }, token=tok_a)
    check("Reject temporary blob: URL on POST /api/scans", st_blob == 400, f"status={st_blob}")

    # Block cross-user /uploads/<user_a_digest>/ reference from User B
    st_xuser_img, res_xu = req_json("POST", "/api/scans", {
        "scanId": "GM-TB101",
        "object_name": "Cross User Image Attempt",
        "thumbUrl": img_path
    }, token=tok_b)
    check("Block cross-user image_path attachment", st_xuser_img == 201 and not res_xu.get("image_path"), f"img={res_xu.get('image_path')}")
    req_json("DELETE", "/api/scans?scan_id=GM-TB101", token=tok_b)

    st_post2, _ = req_json("POST", "/api/scans", {
        "scanId": "GM-T102",
        "record_type": "DEMO",
        "object_name": "Aluminum Can",
        "type": "non",
        "primary_material": "Aluminum Alloy",
        "biodegradability": "non_biodegradable",
        "recyclable": "yes",
        "compostable": "no",
        "confidence": 95.0,
        "timestamp": "2026-12-17T12:01:00Z"
    }, token=tok_a)
    check("Save demo scan to SQLite", st_post2 == 201)

    # Verify user B cannot see user A's scans
    st_b_scans, d_b_scans = req_json("GET", "/api/scans", token=tok_b)
    check("Cross-user database isolation", st_b_scans == 200 and d_b_scans.get("count") == 0, f"user B count={d_b_scans.get('count')}")

    # Verify scope filtering on backend
    st_real, d_real = req_json("GET", "/api/scans?scope=real_only", token=tok_a)
    st_demo, d_demo = req_json("GET", "/api/scans?scope=demo_only", token=tok_a)
    check("Backend real_only vs demo_only filtering", d_real.get("count") == 1 and d_demo.get("count") == 1, f"real={d_real.get('count')}, demo={d_demo.get('count')}")

    # Verify search query filtering on backend (?q=)
    st_q, d_q = req_json("GET", "/api/scans?q=Clothespin", token=tok_a)
    check("Backend search query (?q=) filtering", st_q == 200 and d_q.get("count") == 1 and d_q["records"][0]["scanId"] == "GM-T101", f"count={d_q.get('count')}")

    # Verify GET /api/scans/<scan_id> single-record retrieval & cross-user isolation
    st_one, d_one = req_json("GET", "/api/scans/GM-T101", token=tok_a)
    one_rec = d_one.get("record") or {}
    check(
        "GET /api/scans/<id> returns full record + image_available",
        st_one == 200 and d_one.get("status") == "ok" and one_rec.get("scanId") == "GM-T101" and one_rec.get("image_available") is True and bool(one_rec.get("created_at")),
        f"status={st_one}, img_avail={one_rec.get('image_available')}",
    )
    st_one_b, _ = req_json("GET", "/api/scans/GM-T101", token=tok_b)
    check("GET /api/scans/<id> blocks cross-user access (404)", st_one_b == 404, f"status={st_one_b}")

    # Verify POST /api/scans/reclassify preserves original prediction
    st_rc, d_rc = req_json("POST", "/api/scans/reclassify", {
        "scanId": "GM-T101",
        "corrected_object_name": "Heavy-Duty Clothespin",
        "corrected_category": "plastic",
        "corrected_primary_material": "Recycled Polypropylene",
        "corrected_biodegradability": "non_biodegradable",
        "corrected_recyclable": "conditional",
        "correction_note": "Manual inspection confirmed heavy spring clip.",
    }, token=tok_a)
    rc_rec = d_rc.get("record") or {}
    check(
        "POST /api/scans/reclassify saves correction without overwriting original prediction",
        st_rc == 200 and rc_rec.get("object_name") == "Plastic Clothespin with Metal Spring" and rc_rec.get("category") == "mixed" and (rc_rec.get("user_reclassification") or {}).get("corrected_object_name") == "Heavy-Duty Clothespin",
        f"orig={rc_rec.get('object_name')}, corr={(rc_rec.get('user_reclassification') or {}).get('corrected_object_name')}",
    )

    # Verify POST /api/scans/reanalysis preserves original prediction
    st_ra, d_ra = req_json("POST", "/api/scans/reanalysis", {
        "scanId": "GM-T101",
        "reanalysis_comparison": {
            "analyzed_at": "2026-12-26T10:30:00Z",
            "model_used": "gemini-2.5-flash",
            "object_name": "Clothespin (Re-check)",
            "category": "mixed",
            "primary_material": "Polypropylene",
            "confidence": 91.0,
            "biodegradability": "non_biodegradable",
        },
    }, token=tok_a)
    ra_rec = d_ra.get("record") or {}
    check(
        "POST /api/scans/reanalysis stores comparison separately",
        st_ra == 200 and ra_rec.get("object_name") == "Plastic Clothespin with Metal Spring" and (ra_rec.get("reanalysis_comparison") or {}).get("object_name") == "Clothespin (Re-check)",
        f"orig={ra_rec.get('object_name')}, re={(ra_rec.get('reanalysis_comparison') or {}).get('object_name')}",
    )

    # Verify saved image is accessible and then deleted with scan
    img_req = urllib.request.urlopen(BASE + img_path, timeout=5)
    check("Saved scan image accessible via /uploads/", img_req.status == 200, img_path)

    # Delete demo only -> real preserved
    req_json("DELETE", "/api/scans?scope=demo", token=tok_a)
    _, d_after_demo_del = req_json("GET", "/api/scans", token=tok_a)
    check("Delete demo only preserves real scans", d_after_demo_del.get("count") == 1)

    # Delete real scan -> image deleted on disk
    req_json("DELETE", "/api/scans?scan_id=GM-T101", token=tok_a)
    img_deleted = False
    try:
        urllib.request.urlopen(BASE + img_path, timeout=5)
    except urllib.error.HTTPError as e:
        img_deleted = (e.code == 404)
    check("Deleting scan removes stored image from disk", img_deleted)

    # 6. Blur & Invalid Image Validation on /api/vision-classify
    blur_b64 = make_jpeg_b64(blur=True)
    st_blur, d_blur = req_json("POST", "/api/vision-classify", {"image": blur_b64})
    check("Vision endpoint rejects blurry image", st_blur == 200 and d_blur.get("status") == "quality_rejected", d_blur.get("message", ""))

    st_bad_img, d_bad_img = req_json("POST", "/api/vision-classify", {"image": "data:image/jpeg;base64,not_an_image_12345"})
    check("Vision endpoint rejects invalid image signature", st_bad_img == 400 and d_bad_img.get("error_type") in ("invalid_base64", "unsupported_format"), f"status={st_bad_img}, type={d_bad_img.get('error_type')}")

    # Transparent RGBA PNG must not falsely trigger 'dark' luma rejection, and truncated JPEG must return corrupted_image
    rgba_img = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rgba_img)
    rd.rectangle([70, 50, 250, 190], fill=(20, 140, 210, 255), outline=(10, 40, 80, 255), width=4)
    pbuf = io.BytesIO()
    rgba_img.save(pbuf, format="PNG")
    png_b64 = "data:image/png;base64," + base64.b64encode(pbuf.getvalue()).decode("ascii")
    st_png, d_png = req_json("POST", "/api/vision-classify", {"image": png_b64})
    check(
        "Transparent RGBA PNG passes decode & quality luma check cleanly",
        st_png in (200, 429, 503) and (d_png.get("quality") or {}).get("issue") != "dark" and d_png.get("error_type") not in ("corrupted_image", "unsupported_format", "invalid_base64"),
        f"status={st_png}, err_type={d_png.get('error_type')}",
    )

    wbuf = io.BytesIO()
    rgba_img.convert("RGB").save(wbuf, format="WEBP", quality=90)
    webp_b64 = "data:image/webp;base64," + base64.b64encode(wbuf.getvalue()).decode("ascii")
    st_webp, d_webp = req_json("POST", "/api/vision-classify", {"image": webp_b64})
    check(
        "WebP payload accepted & decoded cleanly by /api/vision-classify",
        st_webp in (200, 429, 503) and d_webp.get("error_type") not in ("corrupted_image", "unsupported_format", "invalid_base64"),
        f"status={st_webp}, err_type={d_webp.get('error_type')}",
    )

    corrupt_jpg_b64 = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF_corrupted_truncated").decode("ascii")
    st_corrupt, d_corrupt = req_json("POST", "/api/vision-classify", {"image": corrupt_jpg_b64})
    check(
        "Truncated JPEG stream returns explicit corrupted_image error",
        st_corrupt == 400 and d_corrupt.get("error_type") == "corrupted_image",
        f"status={st_corrupt}, type={d_corrupt.get('error_type')}",
    )

    # 7. External Research (Wikipedia Live + clean error when object unknown)
    st_res, d_res = req_json("POST", "/api/research", {
        "object_name": "Plastic Clothespin",
        "primary_material": "Polypropylene",
        "secondary_material": "Galvanized Steel",
        "category": "mixed"
    })
    sources = (d_res.get("research") or {}).get("sources") or []
    check("Live External Research returns real Wikipedia sources", st_res == 200 and d_res.get("status") == "ok" and len(sources) > 0, f"sources={len(sources)} ({[s.get('url') for s in sources[:2]]})")

    st_unk_res, _ = req_json("POST", "/api/research", {"object_name": "Unknown Object"})
    check("Reject research on unidentified object", st_unk_res == 400, f"status={st_unk_res}")

    # 8. Logout invalidates token
    req_json("POST", "/api/auth/logout", token=tok_a)
    st_after_logout, _ = req_json("GET", "/api/scans", token=tok_a)
    check("Logout invalidates session token", st_after_logout == 401, f"status={st_after_logout}")

    # 9. HttpOnly cookie persistence across requests without X-Session-Token header
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    login_req = urllib.request.Request(
        BASE + "/api/auth/login",
        data=json.dumps({"user_id": uid_a, "password": "secret123"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(login_req, timeout=15) as lr:
        set_cookie_hdr = lr.headers.get("Set-Cookie") or ""
        check("Login issues HttpOnly gm_session cookie", "gm_session=" in set_cookie_hdr and "HttpOnly" in set_cookie_hdr, set_cookie_hdr[:60])

    # Request /api/auth/session & /api/auth/profile using ONLY cookie jar (no X-Session-Token)
    sess_cookie_req = urllib.request.Request(BASE + "/api/auth/session", method="GET")
    with opener.open(sess_cookie_req, timeout=15) as sr:
        sd = json.loads(sr.read().decode("utf-8"))
        check("Cookie-only /api/auth/session authenticates user", sr.status == 200 and sd.get("authenticated") is True and (sd.get("user") or {}).get("name") == "Tester Alpha")

    prof_cookie_req = urllib.request.Request(BASE + "/api/auth/profile", method="GET")
    with opener.open(prof_cookie_req, timeout=15) as pr:
        pd = json.loads(pr.read().decode("utf-8"))
        check("Cookie-only /api/auth/profile authenticates user", pr.status == 200 and (pd.get("user") or {}).get("name") == "Tester Alpha")

    # Logout using cookie clears session
    out_req = urllib.request.Request(BASE + "/api/auth/logout", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    with opener.open(out_req, timeout=15) as orsp:
        clear_hdr = orsp.headers.get("Set-Cookie") or ""
        check("Cookie logout expires gm_session", "Max-Age=0" in clear_hdr, clear_hdr[:60])
    with opener.open(urllib.request.Request(BASE + "/api/auth/session", method="GET"), timeout=15) as sr_out:
        sd_out = json.loads(sr_out.read().decode("utf-8"))
        check("/api/auth/session reports authenticated=False cleanly without 401", sr_out.status == 200 and sd_out.get("authenticated") is False)
    cookie_revoked = False
    try:
        opener.open(urllib.request.Request(BASE + "/api/auth/profile", method="GET"), timeout=15)
    except urllib.error.HTTPError as e:
        cookie_revoked = (e.code == 401)
    check("Cookie revoked after logout", cookie_revoked)

    # Cleanup test users
    req_json("POST", "/api/auth/logout", token=tok_b)

    print("=" * 60)
    print(f"TEST SUMMARY: {passed} PASSED, {failed} FAILED")
    print("=" * 60)
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    run_tests()
