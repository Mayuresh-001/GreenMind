#!/usr/bin/env python3
"""
GreenMind Smart Waste Management Server
Serves static frontend assets and provides backend API endpoints for
Google Search Grounded Object Research and Telemetry management.
"""

import os
import sys
import json
import time
import urllib.request
import urllib.error
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
DIRECTORY = Path(__file__).resolve().parent
CACHE_FILE = DIRECTORY / "research_cache.json"

def load_env_file():
    """Load key-value pairs from .env if present in workspace."""
    env_path = DIRECTORY / ".env"
    if env_path.exists():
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
            print(f"[ENV] Error reading .env: {e}")

load_env_file()

def get_api_key(request_key=None):
    """Retrieve Gemini API key from request, environment, or .env."""
    if request_key and request_key.strip():
        return request_key.strip()
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""

def load_cache():
    """Load cached research results from disk."""
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[CACHE] Error reading cache file: {e}")
    return {}

def save_cache(cache):
    """Persist cached research results to disk."""
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[CACHE] Error writing cache file: {e}")

research_cache = load_cache()

def extract_domain(url):
    """Extract clean domain/website name from URL."""
    if not url:
        return "Authoritative Source"
    try:
        clean = url.replace("https://", "").replace("http://", "").split("/")[0]
        return clean.replace("www.", "")
    except Exception:
        return url

def query_gemini_search_grounding(object_name, material_name, stream_key, is_bio, api_key):
    """
    Call Google Gemini 1.5 Flash API with Google Search Grounding to research
    the detected waste object using live web retrieval.
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"

    search_query = f"{object_name} {material_name} material composition recycling environmental impact decomposition disposal safety"
    if stream_key == "hazardous" or "battery" in object_name.lower() or "chemical" in object_name.lower():
        search_query = f"{object_name} hazardous waste safety precautions disposal regulations recycling"

    system_instruction = (
        "You are an expert environmental scientist, materials engineer, and municipal waste management researcher. "
        "Research the identified object using Google Search Grounding to collect verified, authoritative information. "
        "Distinguish verified facts from estimates. Do not fabricate citations, URLs, or decomposition timelines. "
        "Format your entire response as a single valid JSON object with the exact keys specified in the prompt."
    )

    prompt = f"""
Perform Google Search research for the following waste object:
- Object Name: {object_name}
- Inferred Waste Stream: {material_name} ({stream_key})
- Biodegradable: {is_bio}

Collect verified, authoritative information covering these 11 essential areas:
1. Common Object Name: standard consumer/industrial identifier.
2. Material Composition: specific polymer, alloy, glass type, or bio-matter (e.g. PET #1, Aluminum 3004, Soda-lime, Cellulose).
3. Common Applications & Uses: primary manufacturing and daily uses.
4. Biodegradability: explicit evaluation of natural biological decomposition capacity.
5. Approximate Decomposition Time: realistic duration grounded in peer-reviewed or EPA lifecycle data (clearly label if estimated).
6. Recycling Possibilities: curbside sorting feasibility, closed-loop recyclability, and recycling codes.
7. Environmental Impact: persistence in nature, carbon footprint, microplastic generation, or landfill emissions.
8. Proper Disposal Instructions: actionable consumer guidance (rinse, separate caps, dedicated bin stream).
9. Safety Precautions: chemical hazards, battery fire risk, sharp edges, or contamination handling.
10. Interesting Facts: 1-2 verified circular economy or sustainability facts.
11. Additional Useful Information: relevant standards or municipal guidance.

Return ONLY a JSON object with this exact structure:
{{
  "object_name": "{object_name}",
  "material_composition": "...",
  "applications_and_uses": "...",
  "biodegradability": "...",
  "decomposition_estimate": "...",
  "recycling_possibilities": "...",
  "environmental_impact": "...",
  "proper_disposal": "...",
  "safety_precautions": "...",
  "interesting_facts": "...",
  "additional_information": "..."
}}
"""

    payload = {
        "contents": [
            {
                "parts": [{"text": f"{system_instruction}\n\n{prompt}"}]
            }
        ],
        "tools": [
            {"google_search": {}}
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2048
        }
    }

    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp_body = resp.read().decode("utf-8")
            data = json.loads(resp_body)
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8") if e.fp else str(e)
        raise RuntimeError(f"Gemini API HTTP {e.code}: {err_msg}")
    except Exception as e:
        raise RuntimeError(f"Network error querying Gemini API: {str(e)}")

    # Extract model text response
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("No candidate response returned by Gemini API")

    first_cand = candidates[0]
    parts = first_cand.get("content", {}).get("parts", [])
    text_content = "".join([p.get("text", "") for p in parts]).strip()

    # Clean markdown fences if present
    if "```json" in text_content:
        text_content = text_content.split("```json")[1].split("```")[0].strip()
    elif "```" in text_content:
        text_content = text_content.split("```")[1].split("```")[0].strip()

    try:
        parsed_research = json.loads(text_content)
    except Exception:
        # Fallback regex extraction of JSON object if extra commentary exists
        start = text_content.find("{")
        end = text_content.rfind("}")
        if start != -1 and end != -1:
            parsed_research = json.loads(text_content[start:end+1])
        else:
            raise RuntimeError("Model response was not valid JSON")

    # Extract grounding metadata (Google Search sources)
    sources = []
    retrieved_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    grounding_meta = first_cand.get("groundingMetadata", {})
    grounding_chunks = grounding_meta.get("groundingChunks", [])

    for chunk in grounding_chunks:
        web = chunk.get("web", {})
        uri = web.get("uri")
        title = web.get("title") or "Web Search Source"
        if uri:
            sources.append({
                "title": title,
                "website": extract_domain(uri),
                "url": uri,
                "retrieved_at": retrieved_at
            })

    # If no grounding chunks returned in response, extract search queries
    search_queries = grounding_meta.get("webSearchQueries", [search_query])

    parsed_research["sources"] = sources
    parsed_research["search_queries"] = search_queries
    parsed_research["retrieved_at"] = retrieved_at
    parsed_research["grounding_status"] = "live_google_grounded"

    return parsed_research

class GreenMindRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)

    def end_headers(self):
        # Enable CORS and disable aggressive caching for API calls
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Gemini-Api-Key")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/health" or self.path.startswith("/api/health?"):
            self.handle_health()
        elif self.path.startswith("/api/research"):
            self.handle_research_get()
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/research":
            self.handle_research_post()
        else:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

    def handle_health(self):
        configured = bool(get_api_key())
        fresh = load_cache()
        res = {
            "status": "healthy",
            "service": "GreenMind Smart Waste Backend",
            "gemini_api_configured": configured,
            "cache_entries": len(fresh)
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(res).encode("utf-8"))

    def handle_research_get(self):
        """Allow quick GET lookup from query params."""
        import urllib.parse
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        obj_name = qs.get("object", [""])[0].strip()
        stream_key = qs.get("stream", ["plastic"])[0].strip()
        material_name = qs.get("material", ["General Waste"])[0].strip()
        is_bio = qs.get("isBio", ["false"])[0].lower() in ["true", "1"]
        self.process_research(obj_name, material_name, stream_key, is_bio, None)

    def handle_research_post(self):
        """Handle POST request with JSON payload."""
        content_len = int(self.headers.get("Content-Length", 0))
        if content_len == 0:
            self.send_json_response(400, {"status": "error", "message": "Empty request body"})
            return

        body = self.rfile.read(content_len).decode("utf-8")
        try:
            req = json.loads(body)
        except Exception:
            self.send_json_response(400, {"status": "error", "message": "Malformed JSON body"})
            return

        obj_name = req.get("object", "").strip()
        material_name = req.get("material", "General Waste").strip()
        stream_key = req.get("stream", "plastic").strip()
        is_bio = bool(req.get("isBio", False))
        req_key = self.headers.get("X-Gemini-Api-Key") or req.get("api_key")

        self.process_research(obj_name, material_name, stream_key, is_bio, req_key)

    def process_research(self, obj_name, material_name, stream_key, is_bio, req_key):
        if not obj_name:
            self.send_json_response(400, {
                "status": "error",
                "message": "Missing 'object' name parameter for research."
            })
            return

        cache_key = f"{obj_name.lower().strip()}_{stream_key.lower().strip()}"

        # 1. Check Cache
        fresh_cache = load_cache()
        match_key = None
        target = f"{obj_name.lower().strip()}_{stream_key.lower().strip()}"
        if target in fresh_cache:
            match_key = target
        else:
            low_obj = obj_name.lower().strip()
            for k in fresh_cache:
                k_obj, _, k_stream = k.partition("_")
                if (k_obj in low_obj or low_obj in k_obj) and (k_stream == stream_key.lower().strip() or not stream_key):
                    match_key = k
                    break
                elif k_obj in low_obj or low_obj in k_obj:
                    match_key = k
                    break

        if match_key and match_key in fresh_cache:
            cached_data = dict(fresh_cache[match_key])
            cached_data["grounding_status"] = "cached"
            self.send_json_response(200, {
                "status": "ok",
                "source": "cache",
                "research": cached_data
            })
            return

        # 2. Check API Key
        api_key = get_api_key(req_key)
        if not api_key:
            self.send_json_response(200, {
                "status": "unconfigured",
                "message": "Google Research API key not configured. Set GEMINI_API_KEY in environment or provide in request.",
                "research": None
            })
            return

        # 3. Query Google Gemini Search Grounding
        try:
            research_result = query_gemini_search_grounding(
                obj_name, material_name, stream_key, is_bio, api_key
            )
            # Store in cache
            research_cache[cache_key] = research_result
            save_cache(research_cache)

            self.send_json_response(200, {
                "status": "ok",
                "source": "live_google_grounded",
                "research": research_result
            })
        except Exception as e:
            print(f"[RESEARCH ERROR] {e}")
            self.send_json_response(200, {
                "status": "error",
                "message": f"Unable to retrieve external information. Error: {str(e)}",
                "research": None
            })

    def send_json_response(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

def run():
    server_address = ("", PORT)
    httpd = HTTPServer(server_address, GreenMindRequestHandler)
    print(f"========================================================")
    print(f"  GreenMind Smart Waste Server & Google Research API")
    print(f"  Active on http://localhost:{PORT}")
    print(f"  API Key configured: {bool(get_api_key())}")
    print(f"  Cached items: {len(research_cache)}")
    print(f"========================================================")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server gracefully...")
        httpd.server_close()

if __name__ == "__main__":
    run()
