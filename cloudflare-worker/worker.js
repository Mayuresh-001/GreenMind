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
    if (!rawImage || rawImage.length > 7_000_000) {
      return new Response(JSON.stringify({ status: "error", message: "Missing or oversized image payload." }), { status: 400, headers });
    }

    let mimeType = "image/jpeg";
    if (rawImage.includes(";base64,")) {
      const [hdr, b64] = rawImage.split(";base64,");
      rawImage = b64;
      if (hdr.includes("image/png")) mimeType = "image/png";
      else if (hdr.includes("image/webp")) mimeType = "image/webp";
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

    for (const modelName of GEMINI_MODELS) {
      const apiUrl = `https://generativelanguage.googleapis.com/v1beta/models/${modelName}:generateContent?key=${env.GEMINI_API_KEY}`;
      const resp = await fetch(apiUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.status === 404 || resp.status === 503) continue;
      if (!resp.ok) {
        const errTxt = await resp.text();
        return new Response(
          JSON.stringify({ status: "error", message: `Gemini API HTTP ${resp.status}: ${errTxt.slice(0, 180)}` }),
          { status: resp.status === 429 ? 429 : 502, headers }
        );
      }
      const data = await resp.json();
      const text = (data?.candidates?.[0]?.content?.parts || []).map((p) => p.text || "").join("").trim();
      try {
        const parsed = JSON.parse(text.replace(/^```json\s*|\s*```$/g, ""));
        parsed.model_used = modelName;
        return new Response(
          JSON.stringify({ status: "ok", source: "gemini_multimodal_vision", model: modelName, data: parsed }),
          { status: 200, headers }
        );
      } catch {
        return new Response(JSON.stringify({ status: "error", message: "Invalid JSON from vision model." }), { status: 502, headers });
      }
    }

    return new Response(JSON.stringify({ status: "error", message: "All Gemini Vision endpoints failed." }), { status: 502, headers });
  },
};
