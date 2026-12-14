import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB
MAX_PHOTOS_PER_ITEM = 6
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
PLACEHOLDER_KEYS = {
    "",
    "your_openrouter_api_key_here",
    "your_deepseek_api_key_here",
    "sk-or-v1-...",
    "changeme",
}

VINTED_CONDITIONS = {
    "New with tags",
    "New without tags",
    "Very good",
    "Good",
    "Satisfactory",
}
FB_CONDITIONS = {
    "New",
    "Used - Like New",
    "Used - Good",
    "Used - Fair",
}


DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
OPENROUTER_FREE_VISION_FALLBACKS = [
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
]


def get_openrouter_api_key() -> str:
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if key in PLACEHOLDER_KEYS:
        return ""
    return key


def get_openrouter_model() -> str:
    return (os.getenv("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL


def get_deepseek_api_key() -> str:
    key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if key in PLACEHOLDER_KEYS:
        return ""
    return key


def get_deepseek_model() -> str:
    return (os.getenv("DEEPSEEK_MODEL") or "deepseek-flash").strip() or "deepseek-flash"


def resolve_vision_provider() -> tuple[str, str, str, str]:
    load_dotenv(BASE_DIR / ".env", override=False)
    openrouter_key = get_openrouter_api_key()
    if openrouter_key:
        return ("openrouter", OPENROUTER_URL, openrouter_key, get_openrouter_model())
    deepseek_key = get_deepseek_api_key()
    if deepseek_key:
        return ("deepseek", DEEPSEEK_URL, deepseek_key, get_deepseek_model())
    return ("", "", "", get_openrouter_model())


def get_app_url() -> str:
    return (
        (os.getenv("APP_URL") or os.getenv("RENDER_EXTERNAL_URL") or "http://localhost:8000").strip()
        or "http://localhost:8000"
    )


class VintedListing(BaseModel):
    title: str = Field(..., description="Concise searchable Vinted AU title (<= 60 chars)")
    description: str = Field(..., description="Australian English item description")
    price_aud: int = Field(..., ge=1, description="Recommended AUD price")
    condition: str = Field(..., description="Vinted AU condition tier")
    category: str = Field(..., description="Suggested Vinted AU category path")
    brand: str = Field(..., description="Detected brand or Unbranded / Check tag")
    size: str = Field(..., description="Detected size or Check tag")
    material: str = Field(default="Check tag", description="Detected fabric/material from care tag or photo")
    colour: str = Field(..., description="Item colour in Australian spelling")
    parcel_size: str = Field(..., description="AusPost Vinted parcel tier")


class FacebookListing(BaseModel):
    title: str = Field(..., description="Punchy local FB Marketplace title (<= 65 chars)")
    description: str = Field(..., description="Practical local Aussie FB Marketplace copy")
    price_aud: int = Field(..., ge=1, description="Recommended AUD price")
    condition: str = Field(..., description="Facebook Marketplace condition tier")
    category: str = Field(..., description="Suggested FB Marketplace category")


class AnalyzeResponse(BaseModel):
    item_name: str
    category_type: str
    suggested_price_aud: int = Field(..., ge=1)
    vinted: VintedListing
    facebook: FacebookListing
    model_used: str
    is_demo: bool = False
    photo_count: int = Field(default=1, ge=1)


SYSTEM_PROMPT = """You are helping an everyday Australian declutter their wardrobe and home to sell items quickly on Vinted Australia and Facebook Marketplace Australia.

Examine ALL uploaded 4:5 photos of the SAME item together (e.g. Front, Back, Brand/Size Tag, Fabric/Care Tag, Close-up/Flaw) plus any optional user hint or pickup suburb, and return ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:
{
  "item_name": "Short clean item name (2-5 words)",
  "category_type": "clothing | household | kids | electronics | other",
  "suggested_price_aud": 25,
  "vinted": {
    "title": "Concise searchable title <= 60 chars (Brand + Item + Key Detail/Size)",
    "description": "Natural Australian English seller description (3-5 short lines). Include exact fabric/material & care info if visible on tags, colour, honest visible condition (including any close-up flaw), and finish with a friendly note about smoke-free home & fast tracked Australia Post dispatch.",
    "price_aud": 25,
    "condition": "New with tags | New without tags | Very good | Good | Satisfactory",
    "category": "e.g. Women > Clothes > Tops & T-shirts > Shirts",
    "brand": "Exact brand read from neck/brand tag or 'Unbranded / Check tag'",
    "size": "Exact AU/tagged size read from size tag or 'Check tag' (or approximate metric dimensions note for homeware)",
    "material": "Detected fabric/material from care tag or visual (e.g. '100% Linen', 'Cotton blend'), or 'Check tag'",
    "colour": "Australian spelling e.g. 'Charcoal Grey', 'Oatmeal Linen'",
    "parcel_size": "Small (< 500g) | Medium (< 1kg) | Large (< 2kg) | Heavy / Bulky (Best for local pickup)"
  },
  "facebook": {
    "title": "Clear punchy local title <= 65 chars",
    "description": "Practical Aussie Facebook Marketplace copy: what it is (with brand, size, and fabric from tags when visible), honest condition note, a pick-up suburb line if provided (otherwise 'Pick up locally'), and 'Cash or PayID on pick-up.'",
    "price_aud": 28,
    "condition": "New | Used - Like New | Used - Good | Used - Fair",
    "category": "e.g. Women's Clothing & Shoes | Home Goods | Furniture | Electronics"
  }
}

Rules you MUST follow:
1. Use Australian English spelling everywhere ('colour', 'jumper', 'linen', 'wardrobe', 'Australia Post', 'AUD', 'PayID', metric 'cm').
2. Keep tone warm, grounded, and practical—like a helpful Aussie neighbour, never salesy hype, never emoji spam (at most 0-1 clean checkmarks or none).
3. Read clothing neck labels, waist tags, and fabric/care tags carefully across ALL attached photos to pull exact brand, AU size, and fabric composition.
4. NEVER invent unseen brand names, sizes, fabrics, or measurements. If no tag photo is provided or a tag isn't legible and not in the hint, write "Check tag".
5. Incorporate any user hint (brand, size, flaw) and pickup suburb naturally.
6. For Vinted Australia, remember sellers keep 100% (0% seller fees) and post via prepaid Australia Post labels; pick an honest parcel_size tier.
7. For Facebook Marketplace, price can include a tiny $2-$5 local haggle buffer when appropriate and highlight local pick-up + Cash/PayID.
8. All prices must be realistic whole-dollar AUD integers (>= 5).
"""


def detect_image_mime(raw_bytes: bytes, declared_mime: str | None) -> str:
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"

    norm_declared = (declared_mime or "").split(";")[0].strip().lower()
    if norm_declared in ALLOWED_MIME_TYPES:
        return "image/jpeg" if norm_declared == "image/jpg" else norm_declared
    raise HTTPException(
        status_code=400,
        detail="Unsupported image format. Please upload a JPEG, PNG, or WebP photo.",
    )


def strip_json_fences(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise HTTPException(
        status_code=502,
        detail="AI vision model returned an unexpected response format. Please try again.",
    )


def coerce_price(val: Any, fallback: int = 20) -> int:
    if isinstance(val, (int, float)) and val >= 1:
        return max(1, int(round(val)))
    if isinstance(val, str):
        digits = re.findall(r"\d+", val)
        if digits:
            return max(1, int(digits[0]))
    return fallback


def normalize_choice(val: Any, allowed: set[str], fallback: str) -> str:
    text = str(val or "").strip()
    if text in allowed:
        return text
    lower_map = {item.lower(): item for item in allowed}
    if text.lower() in lower_map:
        return lower_map[text.lower()]
    return fallback


def normalize_analysis(
    data: dict[str, Any],
    model_used: str,
    suburb: str = "",
    is_demo: bool = False,
    photo_count: int = 1,
) -> AnalyzeResponse:
    v_raw = data.get("vinted") if isinstance(data.get("vinted"), dict) else {}
    f_raw = data.get("facebook") if isinstance(data.get("facebook"), dict) else {}

    suggested_price = coerce_price(
        data.get("suggested_price_aud"),
        coerce_price(v_raw.get("price_aud"), 25),
    )
    vinted_price = coerce_price(v_raw.get("price_aud"), suggested_price)
    fb_price = coerce_price(f_raw.get("price_aud"), suggested_price)

    suburb_clean = suburb.strip()
    fb_desc = str(f_raw.get("description") or "").strip()
    if not fb_desc:
        pickup_line = f"Pick up from {suburb_clean}." if suburb_clean else "Pick up locally."
        fb_desc = f"Clean pre-loved item in good ready-to-use condition.\n\n{pickup_line}\nCash or PayID on pick-up."
    elif suburb_clean and suburb_clean.lower() not in fb_desc.lower():
        fb_desc = f"{fb_desc}\n\nPick up from {suburb_clean}. Cash or PayID on pick-up."

    v_desc = str(v_raw.get("description") or "").strip()
    if not v_desc:
        v_desc = (
            "Clean pre-loved item ready for a new wardrobe or home.\n"
            "Please check the photos for exact colour, tags, and condition.\n\n"
            "From a smoke-free Aussie home. Happy to post quickly via Australia Post!"
        )

    cat_type = str(data.get("category_type") or "other").strip().lower()
    if cat_type not in {"clothing", "household", "kids", "electronics", "other"}:
        cat_type = "other"

    item_name = str(data.get("item_name") or v_raw.get("title") or "Pre-loved Item").strip()[:80]

    vinted = VintedListing(
        title=str(v_raw.get("title") or item_name).strip()[:60],
        description=v_desc,
        price_aud=vinted_price,
        condition=normalize_choice(v_raw.get("condition"), VINTED_CONDITIONS, "Very good"),
        category=str(v_raw.get("category") or "Women > Clothes").strip(),
        brand=str(v_raw.get("brand") or "Unbranded / Check tag").strip(),
        size=str(v_raw.get("size") or "Check tag").strip(),
        material=str(v_raw.get("material") or "Check tag").strip(),
        colour=str(v_raw.get("colour") or "See photo").strip(),
        parcel_size=str(v_raw.get("parcel_size") or "Medium (< 1kg)").strip(),
    )

    facebook = FacebookListing(
        title=str(f_raw.get("title") or item_name).strip()[:65],
        description=fb_desc,
        price_aud=fb_price,
        condition=normalize_choice(f_raw.get("condition"), FB_CONDITIONS, "Used - Good"),
        category=str(f_raw.get("category") or "Home Goods").strip(),
    )

    return AnalyzeResponse(
        item_name=item_name,
        category_type=cat_type,
        suggested_price_aud=suggested_price,
        vinted=vinted,
        facebook=facebook,
        model_used=model_used,
        is_demo=is_demo,
        photo_count=max(1, photo_count),
    )


def build_demo_response(
    hint: str,
    suburb: str,
    item_category: str = "clothing",
    photo_count: int = 1,
) -> AnalyzeResponse:
    hint_clean = hint.strip()
    suburb_clean = suburb.strip() or "Marrickville NSW"
    is_household = item_category.strip().lower() == "household"
    default_title = "Ceramic Tableware Pair" if is_household else "Country Road Linen Shirt Size 10"
    item_title = hint_clean if hint_clean else default_title
    short_title = item_title[:55]

    if is_household:
        vinted_desc = (
            f"{item_title} in very good pre-loved condition with no chips or cracks visible.\n"
            "Maker mark shown clearly in the close-up tag photo.\n\n"
            "From a clean, smoke-free home. Packed carefully and posted via Australia Post."
        )
        fb_desc = (
            f"{item_title} — clean and ready for a new home.\n"
            "Genuine household clearout, priced fairly for a quick sale.\n\n"
            f"Pick up from {suburb_clean}.\n"
            "Cash or PayID on pick-up."
        )
        return AnalyzeResponse(
            item_name=short_title,
            category_type="household",
            suggested_price_aud=22,
            vinted=VintedListing(
                title=short_title,
                description=vinted_desc,
                price_aud=22,
                condition="Very good",
                category="Home > Kitchen & Dining > Tableware",
                brand=hint_clean.split()[0] if hint_clean else "Check base stamp",
                size="Check photos",
                material="Stoneware / Ceramic",
                colour="Warm Cream",
                parcel_size="Medium (< 1kg)",
            ),
            facebook=FacebookListing(
                title=f"{short_title} - Clean Condition",
                description=fb_desc,
                price_aud=25,
                condition="Used - Like New",
                category="Home Goods",
            ),
            model_used="demo-preview",
            is_demo=True,
            photo_count=max(1, photo_count),
        )

    vinted_desc = (
        f"Easy-wearing {item_title.lower()} in very good pre-loved condition with no marks or pulls visible.\n"
        "100% Pure Linen — crisp breathable fabric, AU Size 10 shown on the neck tag.\n\n"
        "From a clean, smoke-free home. Posted promptly with a prepaid Australia Post label (no Vinted selling fees!)."
    )
    fb_desc = (
        f"{item_title} — 100% linen, freshly laundered, brand & care tags shown in photos.\n"
        "Genuine wardrobe clearout, priced fairly for a quick sale.\n\n"
        f"Pick up from {suburb_clean}.\n"
        "Cash or PayID on pick-up."
    )

    return AnalyzeResponse(
        item_name=short_title,
        category_type="clothing",
        suggested_price_aud=35,
        vinted=VintedListing(
            title=short_title,
            description=vinted_desc,
            price_aud=35,
            condition="Very good",
            category="Women > Clothes > Tops & T-shirts > Shirts",
            brand=hint_clean.split()[0] if hint_clean else "Country Road",
            size="AU 10",
            material="100% Pure Linen",
            colour="Oatmeal Linen",
            parcel_size="Small (< 500g)",
        ),
        facebook=FacebookListing(
            title=f"{short_title} - Clean Condition",
            description=fb_desc,
            price_aud=38,
            condition="Used - Like New",
            category="Women's Clothing & Shoes",
        ),
        model_used="demo-preview",
        is_demo=True,
        photo_count=max(1, photo_count),
    )


app = FastAPI(title="Clearout Snap", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    provider, _, api_key, model = resolve_vision_provider()
    return {
        "status": "ok",
        "api_configured": bool(api_key),
        "provider": provider or "none",
        "model": model,
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_item(
    images: list[UploadFile] = File(default=[]),
    image: UploadFile | None = File(default=None),
    photo_labels: str = Form(default=""),
    item_category: str = Form(default="clothing"),
    hint: str = Form(default=""),
    suburb: str = Form(default=""),
    demo: bool = Form(default=False),
) -> AnalyzeResponse:
    uploads: list[UploadFile] = list(images or [])
    if image is not None:
        uploads.append(image)

    if not uploads:
        raise HTTPException(status_code=400, detail="Please upload at least one item photo.")
    if len(uploads) > MAX_PHOTOS_PER_ITEM:
        for up in uploads:
            await up.close()
        raise HTTPException(
            status_code=400,
            detail=f"You can attach up to {MAX_PHOTOS_PER_ITEM} photos per item.",
        )

    parsed_labels: list[str] = []
    if photo_labels.strip():
        try:
            loaded = json.loads(photo_labels)
            if isinstance(loaded, list):
                parsed_labels = [str(item).strip() for item in loaded]
        except json.JSONDecodeError:
            parsed_labels = []

    data_uris: list[str] = []
    for idx, up in enumerate(uploads):
        try:
            raw_bytes = await up.read()
        finally:
            await up.close()

        if not raw_bytes:
            raise HTTPException(status_code=400, detail=f"Photo {idx + 1} is empty.")
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Photo {idx + 1} exceeds the 8 MB limit. Please retake or crop closer.",
            )

        mime_type = detect_image_mime(raw_bytes, up.content_type)
        if not demo:
            b64_image = base64.b64encode(raw_bytes).decode("ascii")
            data_uris.append(f"data:{mime_type};base64,{b64_image}")
        del raw_bytes

    photo_count = len(uploads)
    if demo:
        return build_demo_response(
            hint=hint,
            suburb=suburb,
            item_category=item_category,
            photo_count=photo_count,
        )

    provider, endpoint_url, api_key, model = resolve_vision_provider()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="No Vision API key configured. Set OPENROUTER_API_KEY or DEEPSEEK_API_KEY in .env.",
        )

    provider_label = "OpenRouter" if provider == "openrouter" else "DeepSeek"
    env_var_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "DEEPSEEK_API_KEY"

    label_descriptions = []
    for idx in range(photo_count):
        lbl = parsed_labels[idx] if idx < len(parsed_labels) and parsed_labels[idx] else f"Photo {idx + 1}"
        label_descriptions.append(f"Photo {idx + 1}: {lbl}")

    cat_hint = "clothing / footwear" if item_category.strip().lower() == "clothing" else "household / general item"
    user_parts = [
        f"Item type: {cat_hint}.",
        (
            f"Attached {photo_count} 4:5 {'photo' if photo_count == 1 else 'photos'} of the SAME item ("
            + "; ".join(label_descriptions)
            + "). Examine all photos together — read any brand, AU size, and fabric/care tags carefully — and write ready-to-paste Vinted Australia and Facebook Marketplace Australia listings in strict JSON."
        ),
    ]
    if hint.strip():
        user_parts.append(f"Seller hint (brand / size / flaw / details): {hint.strip()}")
    if suburb.strip():
        user_parts.append(f"Australian pick-up suburb for Facebook Marketplace: {suburb.strip()}")

    user_content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(user_parts)}]
    for uri in data_uris:
        user_content.append({"type": "image_url", "image_url": {"url": uri}})

    base_payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    if provider == "openrouter":
        base_payload["reasoning"] = {"effort": "none"}

    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = get_app_url()
        headers["X-Title"] = "Clearout Snap"

    candidate_models = [model]
    if provider == "openrouter" and (model.endswith(":free") or model == "openrouter/free"):
        candidate_models.extend(m for m in OPENROUTER_FREE_VISION_FALLBACKS if m != model)

    resp: httpx.Response | None = None
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            for idx, candidate_model in enumerate(candidate_models):
                has_fallback = idx + 1 < len(candidate_models)
                attempt_payload = dict(base_payload, model=candidate_model)
                try:
                    resp = await client.post(endpoint_url, json=attempt_payload, headers=headers)
                    if resp.status_code == 400:
                        err_lower = resp.text.lower()
                        retried_400 = False
                        if "response_format" in err_lower or "json_object" in err_lower:
                            attempt_payload.pop("response_format", None)
                            retried_400 = True
                        if "reasoning" in err_lower and "reasoning" in attempt_payload:
                            attempt_payload.pop("reasoning", None)
                            retried_400 = True
                        if retried_400:
                            resp = await client.post(endpoint_url, json=attempt_payload, headers=headers)
                except httpx.TimeoutException as exc:
                    if has_fallback:
                        continue
                    raise HTTPException(
                        status_code=504,
                        detail=f"{provider_label} took too long to respond. Please tap Generate again.",
                    ) from exc

                if resp.status_code in (429, 502, 503, 504) and has_fallback:
                    continue
                break
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach {provider_label} API: {exc}",
        ) from exc

    assert resp is not None
    if resp.status_code in (401, 403):
        raise HTTPException(
            status_code=502,
            detail=f"{provider_label} rejected the API key. Check {env_var_name} in .env.",
        )
    if resp.status_code >= 400:
        detail_msg = resp.text[:300].strip() or f"HTTP {resp.status_code}"
        raise HTTPException(
            status_code=502,
            detail=f"{provider_label} returned an error ({resp.status_code}): {detail_msg}",
        )

    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        raise HTTPException(status_code=502, detail=f"{provider_label} returned no completion choices.")

    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(status_code=502, detail=f"{provider_label} returned an empty listing.")

    parsed = extract_json_payload(content)
    actual_model = str(body.get("model") or model)
    return normalize_analysis(
        parsed,
        model_used=actual_model,
        suburb=suburb,
        is_demo=False,
        photo_count=photo_count,
    )


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "manifest.json",
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/favicon.ico")
async def serve_favicon() -> Response:
    return Response(status_code=204)
