/**
 * GreenMind Secure Vision Proxy (Cloudflare Worker)
 * Proxies image classification requests from GitHub Pages to Gemini Vision API
 * WITHOUT exposing GEMINI_API_KEY in frontend JS or public repositories.
 *
 * Deployment steps:
 *   1. npm install -g wrangler
 *   2. wrangler login
 *   3. cd cloudflare-worker
 *   4. wrangler secret put GEMINI_API_KEY
 *   5. wrangler deploy
 */

const ALLOWED_ORIGINS = [
  "https://mayureshpolke36-sketch.github.io",
  "https://mayuresh-001.github.io",
  "http://localhost:8080",
  "http://127.0.0.1:8080",
];

const GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash"];

const VISION_PROMPT = `
You are an expert Multimodal AI Vision Assistant, Materials Scientist, and Waste Analyst.
Analyze the ACTUAL photograph carefully and identify everyday objects (never restrict to a fixed list), visible components, materials, and disposal guidance.
Return ONLY valid JSON:
{
  "object_name": "string",
  "common_name": "string",
  "technical_name": "string",
  "category": "bio" | "plastic" | "paper" | "metal" | "glass" | "textile" | "ewaste" | "hazardous" | "mixed" | "unknown" | "non_waste",
  "description": "string",
  "objects_detected": [{"name": "string", "confidence": null, "notes": "string"}],
  "visual_evidence": "string",
  "primary_material": "string",
  "secondary_material": "string",
  "material_certainty": "verified_visual" | "inferred_from_object" | "uncertain",
  "plastic_code": "string",
  "is_mixed_material": true | false,
  "possible_uses": ["string"],
  "components": [{"component_name": "string", "part": "string", "material": "string", "material_code": "string", "plastic_code": "string", "certainty": "Visually Supported" | "Likely / Unverified" | "Requires Physical Verification", "evidence": "string", "separable": true, "recyclable": true, "biodegradable": false}],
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
}`;

function corsHeaders(origin) {
  const allow = ALLOWED_ORIGINS.includes(origin) ? origin : ALLOWED_ORIGINS[0];
  return {
    "Access-Control-Allow-Origin": allow,
    "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Vary": "Origin",
  };
}

function normalizeVisionPayload(p) {
  const catRaw = String(p.category || "unknown").toLowerCase().trim();
  const allowedCats = ["bio", "plastic", "paper", "metal", "glass", "textile", "ewaste", "hazardous", "mixed", "non_waste", "unknown"];
  const cat = allowedCats.includes(catRaw) ? catRaw : "unknown";
  const nonBioCats = new Set(["plastic", "metal", "glass", "ewaste", "hazardous", "textile"]);
  let bio = String(p.biodegradability || "uncertain").toLowerCase();
  if (nonBioCats.has(cat) && bio === "biodegradable") bio = "non_biodegradable";
  const tier = ["high", "medium", "uncertain"].includes(String(p.confidence_tier || "").toLowerCase())
    ? String(p.confidence_tier).toLowerCase()
    : "medium";
  return {
    ...p,
    object_name: String(p.object_name || p.common_name || "Unknown Object"),
    common_name: String(p.common_name || p.object_name || "Unknown Object"),
    technical_name: String(p.technical_name || p.object_name || "Unspecified Item"),
    category: cat,
    biodegradability: bio,
    is_mixed_material: Boolean(p.is_mixed_material),
    possible_uses: Array.isArray(p.possible_uses) ? p.possible_uses.slice(0, 6) : [],
    components: Array.isArray(p.components) ? p.components : [],
    uncertainties: Array.isArray(p.uncertainties) ? p.uncertainties : [],
    confidence: typeof p.confidence === "number" ? p.confidence : null,
    confidence_tier: tier,
  };
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const headers = { ...corsHeaders(origin), "Content-Type": "application/json" };

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers });
    }

    const url = new URL(request.url);
    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/api/health")) {
      return new Response(
        JSON.stringify({
          status: "healthy",
          service: "GreenMind Cloudflare Vision Proxy",
          gemini_api_configured: Boolean(env.GEMINI_API_KEY),
        }),
        { status: 200, headers }
      );
    }

    if (request.method !== "POST" || (url.pathname !== "/api/vision-classify" && url.pathname !== "/")) {
      return new Response(JSON.stringify({ status: "error", message: "Not Found" }), { status: 404, headers });
    }

    if (!env.GEMINI_API_KEY) {
      return new Response(
        JSON.stringify({ status: "unconfigured", error_type: "missing_api_key", message: "Worker GEMINI_API_KEY secret is not configured." }),
        { status: 503, headers }
      );
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return new Response(JSON.stringify({ status: "error", message: "Invalid JSON body." }), { status: 400, headers });
    }

    let rawImage = String(body.image || "").trim();
    if (!rawImage) {
      return new Response(JSON.stringify({ status: "error", error_type: "empty_image", message: "Missing image payload." }), { status: 400, headers });
    }
    if (rawImage.length > 9_500_000) {
      return new Response(JSON.stringify({ status: "error", error_type: "payload_too_large", message: "Oversized image payload exceeds worker limit." }), { status: 413, headers });
    }

    let declaredMime = "";
    if (rawImage.includes(";base64,")) {
      const idx = rawImage.indexOf(";base64,");
      const hdr = rawImage.slice(0, idx).toLowerCase();
      rawImage = rawImage.slice(idx + 8);
      if (hdr.includes("image/png")) declaredMime = "image/png";
      else if (hdr.includes("image/webp")) declaredMime = "image/webp";
      else if (hdr.includes("image/jpeg") || hdr.includes("image/jpg")) declaredMime = "image/jpeg";
    }
    rawImage = rawImage.replace(/\s+/g, "");
    if (!rawImage) {
      return new Response(JSON.stringify({ status: "error", error_type: "empty_image", message: "Uploaded image payload is empty." }), { status: 400, headers });
    }

    // Inspect decoded binary magic bytes cleanly rather than trusting Data URL header alone
    let mimeType = declaredMime || "image/jpeg";
    try {
      const prefixBin = atob(rawImage.slice(0, 24));
      if (prefixBin.charCodeAt(0) === 0xff && prefixBin.charCodeAt(1) === 0xd8 && prefixBin.charCodeAt(2) === 0xff) {
        mimeType = "image/jpeg";
      } else if (prefixBin.slice(0, 4) === "\x89PNG") {
        mimeType = "image/png";
      } else if (prefixBin.slice(0, 4) === "RIFF" && prefixBin.slice(8, 12) === "WEBP") {
        mimeType = "image/webp";
      } else if (prefixBin.slice(0, 4) === "GIF8") {
        return new Response(JSON.stringify({ status: "error", error_type: "unsupported_format", message: "Unsupported format GIF. Please upload JPEG, PNG, or WebP." }), { status: 400, headers });
      } else {
        return new Response(JSON.stringify({ status: "error", error_type: "corrupted_image", message: "Corrupted or unsupported image signature. Please upload a valid JPEG, PNG, or WebP image." }), { status: 400, headers });
      }
    } catch {
      return new Response(JSON.stringify({ status: "error", error_type: "invalid_base64", message: "Invalid base64 image data." }), { status: 400, headers });
    }

    const payload = {
      contents: [
        {
          parts: [
            { text: VISION_PROMPT },
            { inline_data: { mime_type: mimeType, data: rawImage } },
          ],
        },
      ],
      generationConfig: { temperature: 0.1, responseMimeType: "application/json" },
    };

    const apiKey = String(env.GEMINI_API_KEY || "").trim();
    const configs = [
      { temperature: 0.1, responseMimeType: "application/json", thinkingConfig: { thinkingBudget: 0 } },
      { temperature: 0.1, responseMimeType: "application/json" },
      { temperature: 0.1 },
    ];

    let sawQuota = false;
    for (const modelName of GEMINI_MODELS) {
      let resp = null;
      for (const genCfg of configs) {
        const apiUrl = `https://generativelanguage.googleapis.com/v1/models/${modelName}:generateContent`;
        resp = await fetch(apiUrl, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-goog-api-key": apiKey,
          },
          body: JSON.stringify({ ...payload, generationConfig: genCfg }),
        });
        if (resp.status === 400) {
          const preview = await resp.clone().text().catch(() => "");
          if (/API_KEY|API key not valid/i.test(preview)) {
            return new Response(
              JSON.stringify({ status: "error", error_type: "invalid_api_key", message: "Invalid Gemini API key configured on Cloudflare Worker." }),
              { status: 401, headers }
            );
          }
          continue; // try simpler generationConfig on v1
        }
        break;
      }
      if (resp && resp.status === 429) { sawQuota = true; continue; }
      if (!resp || resp.status === 404 || resp.status === 503) continue;
      if (resp.status === 401 || resp.status === 403) {
        return new Response(
          JSON.stringify({ status: "error", error_type: "invalid_api_key", message: "Invalid or unauthorized Gemini API key configured on Cloudflare Worker." }),
          { status: 401, headers }
        );
      }
      if (!resp.ok) {
        const errTxt = await resp.text();
        return new Response(
          JSON.stringify({ status: "error", error_type: resp.status === 429 ? "quota_exceeded" : "api_error", message: `Gemini API HTTP ${resp.status}: ${errTxt.slice(0, 180)}` }),
          { status: resp.status === 429 ? 429 : 502, headers }
        );
      }
      const data = await resp.json();
      const text = (data?.candidates?.[0]?.content?.parts || []).map((p) => p.text || "").join("").trim();
      try {
        const cleanJson = text.replace(/^```json\s*|\s*```$/g, "");
        const match = cleanJson.match(/\{[\s\S]*\}/);
        const parsed = normalizeVisionPayload(JSON.parse(match ? match[0] : cleanJson));
        parsed.model_used = modelName;
        return new Response(
          JSON.stringify({ status: "ok", source: "gemini_multimodal_vision", model: modelName, sdk: "cloudflare-worker-rest", data: parsed }),
          { status: 200, headers }
        );
      } catch {
        return new Response(JSON.stringify({ status: "error", message: "Invalid JSON from vision model." }), { status: 502, headers });
      }
    }

    if (sawQuota) {
      return new Response(JSON.stringify({ status: "error", error_type: "quota_exceeded", message: "Gemini API quota limit exceeded (HTTP 429). Please retry later." }), { status: 429, headers });
    }
    return new Response(JSON.stringify({ status: "error", message: "All Gemini Vision endpoints failed." }), { status: 502, headers });
  },
};
