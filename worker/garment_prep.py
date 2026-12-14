"""
Milestone 3 + Sprint 2 — Garment Cutout, Lighting Normalization, Multi-Angle Cache & VLM Prompting.

Prepares catalog garments once and caches the result in memory (public catalog
images only — NEVER user webcam frames):
  1. Shadow & Glare Normalization (`normalize_garment_lighting`):
     Tames harsh flash glare (>230) and deep crushed shadows (<35) on uploaded
     garment photos while preserving true garment color.
  2. Model-Face Stripping + Background Removal:
     Strips human model faces/hair via Apache 2.0 MediaPipe (when loaded) and
     removes studio backgrounds using MIT-licensed BiRefNet (`ZhengPeng7/BiRefNet`)
     on GPU (clean Pillow RGBA fallback on Mac/CPU).
  3. Multi-Angle Preset Cache (`front` + optional `back`):
     Caches prepared garments by `garment_id` with optional front + back reference
     slots for Spatial Memory-style 180-degree turn recall (<100 ms switches).
  4. Optional VLM Auto-Prompting (`enhance: bool = False` by default):
     - `enhance=False` (default): Zero-latency path for pre-tuned FitMe catalog prompts.
     - `enhance=True`: Calls Gemini Flash (`gemini-2.5-flash`) for rich positive-only
       garment conditioning descriptions.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import httpx
import numpy as np
from PIL import Image

from worker.joyai_engine import compose_multi_angle_reference, validate_positive_prompt

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

logger = logging.getLogger("fitme.vton.garment_prep")

CATEGORY_UNIVERSAL_PROMPTS: dict[str, str] = {
    "upper_body": (
        "Change the person's top to the exact garment shown in the reference image, "
        "matching its exact color, collar, full-length long sleeves covering both arms to the wrists "
        "or short sleeves matching the exact sleeve length shown in the reference photo, fabric texture, "
        "and natural drape under the room's lighting"
    ),
    "lower_body": (
        "Change the person's lower-body garment to the exact pants, jeans, or skirt shown in the reference image, "
        "matching its color, waistband, silhouette, fabric texture, and natural drape under the room's lighting"
    ),
    "full_body": (
        "Change the person's full outfit to the exact dress, kurta set, or ensemble shown in the reference image, "
        "matching its exact color, neckline, full-length long sleeves or short sleeves matching the exact sleeve "
        "length in the reference photo, length, fabric texture, and natural drape while maintaining the "
        "wearer's natural body posture, facing direction, and movements under the room's lighting"
    ),
    "saree_ethnic": (
        "Replace the person's outfit with the exact draped Indian saree or ethnic ensemble shown in the "
        "reference image, featuring a fitted matching blouse, neatly pleated diagonal pallu draped over "
        "the shoulder, intricate border and embroidery texture, and flowing layered fabric folds while "
        "maintaining the wearer's natural body posture, front-facing orientation, and movements under "
        "the room's lighting"
    ),
    "headwear": (
        "Wearing the exact cap, hat, or headwear shown in the reference image resting naturally on the "
        "head, matching its crown shape, brim angle, color, fabric texture, and logo detail under the room's lighting"
    ),
    "eyewear": (
        "Wearing the exact sunglasses or eyeglasses shown in the reference image sitting naturally across "
        "the nose bridge and ears, matching the frame shape, material, lens tint, and subtle reflections under the room's lighting"
    ),
    "footwear": (
        "Wearing the exact shoes, sneakers, or footwear shown in the reference image fitted naturally on "
        "both feet, matching their shape, sole profile, laces, color, and material texture under the room's lighting"
    ),
    "bag_accessory": (
        "Wearing or carrying the exact handbag, shoulder bag, scarf, or shawl shown in the reference image "
        "with natural strap tension, fabric drape, color, hardware, and texture under the room's lighting"
    ),
}

VALID_CONCRETE_CATEGORIES: tuple[str, ...] = tuple(CATEGORY_UNIVERSAL_PROMPTS.keys())
UNIVERSAL_CATALOG_PROMPT = CATEGORY_UNIVERSAL_PROMPTS["upper_body"]


_GENERIC_WEAK_PROMPTS: frozenset[str] = frozenset(
    {
        "",
        "try on",
        "try this",
        "wear this",
        "try on this",
        "try on garment",
        "try on this garment",
        "try on this uploaded garment",
        "try on uploaded garment",
        "try on this outfit",
        "try on this dress",
        "try on this shirt",
        "try on this saree",
        "wear this garment",
        "wear this outfit",
        "change clothes",
        "change outfit",
        "change garment",
    }
)


def get_universal_prompt(category: str = "upper_body") -> str:
    """Return the category-aware universal positive prompt for ANY fashion item."""
    return CATEGORY_UNIVERSAL_PROMPTS.get(category, UNIVERSAL_CATALOG_PROMPT)


def upgrade_weak_prompt(
    prompt: Optional[str],
    category: str = "upper_body",
    has_ref: bool = True,
) -> str:
    """
    Auto-upgrade weak/generic prompts (e.g. 'try on this garment' or blank) into the rich
    category-aware universal prompt when a reference clothing photo is present so JoyAI
    never drifts back to the original shirt or drapes a saree like a chest bib.
    """
    cleaned = (prompt or "").strip()
    if not cleaned:
        return get_universal_prompt(category)
    if not has_ref:
        return cleaned
    lowered = " ".join(cleaned.lower().rstrip(".!?").split())
    if lowered in _GENERIC_WEAK_PROMPTS or len(lowered.split()) <= 4:
        return get_universal_prompt(category)
    return cleaned


VLM_SYSTEM_INSTRUCTION = (
    "You are a fashion styling descriptor for a real-time virtual try-on video model. "
    "Describe ONLY the wearable item shown in the image in one concise, vivid sentence (20-40 words). "
    "Include exact color, item type, material/fabric texture, weave, embroidery/border, cut/shape, "
    "fit, and natural drape. For Indian ethnic wear (sarees, lehengas, kurtas, anarkalis), explicitly "
    "describe the draped pallu pleats over the shoulder, fitted matching blouse, zari/floral border, "
    "and flowing folds. For headwear/eyewear/bags/shoes, describe exact shape, finish, and placement. "
    "STRICT RULES: Use ONLY positive descriptive language. NEVER mention changing or keeping the "
    "wearer's face, background, or any negative words like 'don't', 'do not', 'no', 'never', or 'keep'."
)

VLM_CLASSIFY_INSTRUCTION = (
    "You classify fashion product photos for a live virtual try-on mirror and write a positive "
    "conditioning prompt. Respond ONLY with valid JSON: "
    '{"category": "<one of: upper_body, lower_body, full_body, saree_ethnic, headwear, eyewear, footwear, bag_accessory>", '
    '"prompt": "<one vivid positive sentence 20-40 words describing ONLY the wearable item>"}. '
    "NEVER use negative words (don't, do not, never, without, keep face)."
)


def normalize_garment_lighting(img: Image.Image) -> Image.Image:
    """
    Normalize harsh shadows and specular glare on uploaded garment photos while
    preserving alpha transparency (if RGBA) and true garment hue.
    """
    has_alpha = img.mode == "RGBA"
    alpha_band = img.getchannel("A") if has_alpha else None
    rgb_np = np.asarray(img.convert("RGB"), dtype=np.uint8)

    # Gentle S-shaped shadow lift & highlight roll-off LUT on luminance:
    # - Lifts crushed dark folds (<35) slightly so dark fabrics show weave detail
    # - Rolls off harsh flash glare (>228) slightly so highlights don't clip white
    x = np.arange(256, dtype=np.float32) / 255.0
    shadow_lift = np.where(x < 0.18, x + 0.14 * (0.18 - x) * (x / 0.18 + 0.25), x)
    glare_rolled = np.where(
        shadow_lift > 0.88,
        0.88 + (shadow_lift - 0.88) * 0.72,
        shadow_lift,
    )
    tone_lut = np.clip(glare_rolled * 255.0, 0, 255).astype(np.uint8)

    if cv2 is not None:
        ycrcb = cv2.cvtColor(np.ascontiguousarray(rgb_np), cv2.COLOR_RGB2YCrCb)
        y = cv2.LUT(ycrcb[:, :, 0], tone_lut)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        y_eq = clahe.apply(y)
        ycrcb[:, :, 0] = cv2.addWeighted(y_eq, 0.25, y, 0.75, 0)
        norm_rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    else:
        # Pure NumPy luminance-preserving ratio scaling (preserves garment chroma!)
        y_orig = (
            0.2126 * rgb_np[:, :, 0].astype(np.float32)
            + 0.7152 * rgb_np[:, :, 1].astype(np.float32)
            + 0.0722 * rgb_np[:, :, 2].astype(np.float32)
        )
        y_idx = np.clip(np.round(y_orig), 0, 255).astype(np.uint8)
        y_new = tone_lut[y_idx].astype(np.float32)
        scale = np.clip((y_new + 2.0) / (y_orig + 2.0), 0.75, 1.35)[..., None]
        norm_rgb = np.clip(rgb_np.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    out = Image.fromarray(norm_rgb, mode="RGB")
    if alpha_band is not None:
        out = out.convert("RGBA")
        out.putalpha(alpha_band)
    return out


@dataclass(frozen=True)
class PreparedGarment:
    garment_id: str
    content_hash: str
    cutout_png_bytes: bytes
    positive_prompt: str
    width: int
    height: int
    cutout_backend: str
    garment_category: str = "upper_body"
    back_cutout_png_bytes: Optional[bytes] = None
    multi_angle_png_bytes: Optional[bytes] = None
    has_back_view: bool = False
    enhanced: bool = False
    lighting_normalized: bool = True

    @property
    def effective_reference_bytes(self) -> bytes:
        """Return multi-angle `[FRONT | BACK]` sheet if back view exists, else front cutout."""
        return self.multi_angle_png_bytes or self.cutout_png_bytes


class GarmentPreparer:
    """Caches prepared catalog garments (normalized cutout + multi-angle slots + positive prompt)."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        mask_blender: Any = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._mask_blender = mask_blender
        self._cache: dict[str, PreparedGarment] = {}
        self._birefnet: Any = None

    def set_mask_blender(self, mask_blender: Any) -> None:
        """Attach shared Apache 2.0 TorsoMaskBlender for model-face stripping on e-commerce photos."""
        self._mask_blender = mask_blender

    def get_cached(self, garment_id: str) -> Optional[PreparedGarment]:
        return self._cache.get(garment_id)

    def list_cached_ids(self) -> list[str]:
        return list(self._cache.keys())

    def _cutout_garment(
        self,
        image_bytes: bytes,
        garment_category: str = "upper_body",
    ) -> tuple[bytes, int, int, str]:
        """
        Prepare a single garment angle:
          1. Category-aware model-face stripping (preserves headwear/eyewear intact!).
          2. Normalize harsh shadows and specular glare (`normalize_garment_lighting`).
          3. Remove garment background via MIT BiRefNet on GPU (or clean RGBA fallback).
        """
        raw = image_bytes
        face_stripped = False
        if self._mask_blender is not None and getattr(self._mask_blender, "backend", "") in (
            "mediapipe-tflite",
            "onnxruntime-gpu",
        ):
            isolated = self._mask_blender.isolate_garment_from_reference(
                raw, category=garment_category
            )
            if isolated is not raw:
                raw = isolated
                face_stripped = True

        img = Image.open(io.BytesIO(raw)).convert("RGBA")
        # Constrain max dimension to 1024px for fast reference conditioning
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        img = normalize_garment_lighting(img)

        try:
            import torch

            if torch.cuda.is_available():
                cutout = self._run_birefnet_gpu(img)
                if cutout is not None:
                    buf = io.BytesIO()
                    cutout.save(buf, format="PNG")
                    suffix = "+face-strip" if face_stripped else ""
                    return buf.getvalue(), cutout.width, cutout.height, f"birefnet-mit-gpu{suffix}"
        except Exception as exc:
            logger.warning("BiRefNet GPU cutout unavailable, using normalized RGBA fallback: %s", exc)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        suffix = "+face-strip" if face_stripped else ""
        return buf.getvalue(), img.width, img.height, f"rgba-normalized{suffix}"

    def _run_birefnet_gpu(self, img: Image.Image) -> Optional[Image.Image]:
        """Load & run MIT-licensed `ZhengPeng7/BiRefNet` on CUDA."""
        import torch
        from torchvision import transforms  # type: ignore
        from transformers import AutoModelForImageSegmentation  # type: ignore

        if self._birefnet is None:
            logger.info("Loading MIT-licensed ZhengPeng7/BiRefNet on CUDA...")
            self._birefnet = (
                AutoModelForImageSegmentation.from_pretrained(
                    "ZhengPeng7/BiRefNet",
                    trust_remote_code=True,
                )
                .to("cuda")
                .eval()
                .half()
            )

        tfm = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        rgb = img.convert("RGB")
        inp = tfm(rgb).unsqueeze(0).to("cuda", dtype=torch.float16)
        with torch.inference_mode():
            preds = self._birefnet(inp)[-1].sigmoid().squeeze().float().cpu().numpy()

        mask = Image.fromarray((preds * 255).clip(0, 255).astype("uint8")).resize(
            rgb.size, Image.Resampling.BILINEAR
        )
        out = rgb.copy()
        out.putalpha(mask)
        return out

    async def generate_positive_prompt(
        self,
        image_bytes: bytes,
        fallback_prompt: Optional[str] = None,
        garment_category: str = "upper_body",
    ) -> str:
        """
        Use Gemini Flash to auto-generate a rich positive garment prompt.
        Falls back cleanly to `fallback_prompt` or category-aware universal prompt
        if GEMINI_API_KEY is not configured.
        """
        if not self.gemini_api_key:
            if fallback_prompt:
                return validate_positive_prompt(fallback_prompt)
            return get_universal_prompt(garment_category)

        b64 = base64.b64encode(image_bytes).decode("ascii")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        user_msg = (
            f"Describe this garment (category: {garment_category}) for live virtual try-on conditioning."
        )
        if fallback_prompt:
            user_msg += f" Refine this catalog note into vivid positive fashion phrasing: {fallback_prompt}"
        payload = {
            "system_instruction": {"parts": [{"text": VLM_SYSTEM_INSTRUCTION}]},
            "contents": [
                {
                    "parts": [
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                        {"text": user_msg},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 96},
        }

        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        if not text:
            if fallback_prompt:
                return validate_positive_prompt(fallback_prompt)
            raise RuntimeError("VLM returned empty garment prompt.")

        return validate_positive_prompt(text)

    async def auto_classify_and_prompt(
        self,
        image_bytes: bytes,
        fallback_category: str = "upper_body",
        fallback_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        One-time Gemini Flash auto-routing for ANY wearable product photo:
        returns `(concrete_category, positive_prompt)` covering upper_body, lower_body,
        full_body, saree_ethnic, headwear, eyewear, footwear, and bag_accessory.
        Falls back cleanly without errors if GEMINI_API_KEY is unset or output is non-JSON.
        """
        safe_cat = fallback_category if fallback_category in VALID_CONCRETE_CATEGORIES else "upper_body"
        safe_prompt = (
            validate_positive_prompt(fallback_prompt)
            if fallback_prompt
            else get_universal_prompt(safe_cat)
        )
        if not self.gemini_api_key:
            return safe_cat, safe_prompt

        b64 = base64.b64encode(image_bytes).decode("ascii")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": VLM_CLASSIFY_INSTRUCTION}]},
            "contents": [
                {
                    "parts": [
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                        {"text": "Classify this wearable item and write its positive try-on prompt as JSON."},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 140,
                "responseMimeType": "application/json",
            },
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw_text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            parsed = json.loads(raw_text)
            cat = str(parsed.get("category", safe_cat)).strip().lower()
            if cat not in VALID_CONCRETE_CATEGORIES:
                cat = safe_cat
            prompt = validate_positive_prompt(str(parsed.get("prompt", "") or get_universal_prompt(cat)))
            return cat, prompt
        except Exception as exc:
            logger.warning("Auto-classify fallback (%s): %s", safe_cat, exc)
            return safe_cat, safe_prompt

    async def prepare_from_bytes(
        self,
        garment_id: str,
        image_bytes: bytes,
        override_prompt: Optional[str] = None,
        back_image_bytes: Optional[bytes] = None,
        enhance: bool = False,
        garment_category: str = "upper_body",
    ) -> PreparedGarment:
        """
        Normalize lighting, auto-classify if category=='auto', cut out front (and optional back)
        garment using category-aware isolation, resolve prompt, and cache by `garment_id`.
        """
        h = hashlib.sha256(image_bytes)
        if back_image_bytes:
            h.update(b"|back|")
            h.update(back_image_bytes)
        h.update(f"|cat={garment_category}".encode("utf-8"))
        content_hash = h.hexdigest()[:16]

        existing = self._cache.get(garment_id)
        if (
            existing
            and existing.content_hash == content_hash
            and not override_prompt
            and existing.enhanced == enhance
        ):
            return existing

        resolved_category = garment_category
        auto_prompt: Optional[str] = None
        if garment_category == "auto":
            resolved_category, auto_prompt = await self.auto_classify_and_prompt(
                image_bytes,
                fallback_category="upper_body",
                fallback_prompt=override_prompt,
            )

        cutout_bytes, w, h_px, backend = self._cutout_garment(image_bytes, garment_category=resolved_category)
        back_cutout_bytes: Optional[bytes] = None
        multi_angle_bytes: Optional[bytes] = None

        if back_image_bytes:
            back_cutout_bytes, _, _, _ = self._cutout_garment(
                back_image_bytes, garment_category=resolved_category
            )
            front_pil = Image.open(io.BytesIO(cutout_bytes)).convert("RGB")
            back_pil = Image.open(io.BytesIO(back_cutout_bytes)).convert("RGB")
            sheet = compose_multi_angle_reference(front_pil, back_pil)
            if sheet is not None:
                buf = io.BytesIO()
                sheet.save(buf, format="PNG")
                multi_angle_bytes = buf.getvalue()

        if enhance:
            prompt = await self.generate_positive_prompt(
                cutout_bytes,
                fallback_prompt=override_prompt or auto_prompt,
                garment_category=resolved_category,
            )
        elif override_prompt:
            prompt = validate_positive_prompt(override_prompt)
        elif auto_prompt:
            prompt = auto_prompt
        else:
            prompt = get_universal_prompt(resolved_category)

        prepared = PreparedGarment(
            garment_id=garment_id,
            content_hash=content_hash,
            cutout_png_bytes=cutout_bytes,
            positive_prompt=prompt,
            width=w,
            height=h_px,
            cutout_backend=backend,
            garment_category=resolved_category,
            back_cutout_png_bytes=back_cutout_bytes,
            multi_angle_png_bytes=multi_angle_bytes,
            has_back_view=back_cutout_bytes is not None,
            enhanced=enhance,
            lighting_normalized=True,
        )
        self._cache[garment_id] = prepared
        logger.info(
            "Prepared garment %s (%dx%d, cat=%s, backend=%s, has_back=%s, enhance=%s)",
            garment_id,
            w,
            h_px,
            resolved_category,
            backend,
            prepared.has_back_view,
            enhance,
        )
        return prepared

    async def prepare_from_url(
        self,
        garment_id: str,
        image_url: str,
        override_prompt: Optional[str] = None,
        back_image_url: Optional[str] = None,
        enhance: bool = False,
        garment_category: str = "upper_body",
    ) -> PreparedGarment:
        """Download catalog front (and optional back) garment image(s) and run `prepare_from_bytes`."""
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(image_url)
            resp.raise_for_status()
            image_bytes = resp.content
            back_bytes: Optional[bytes] = None
            if back_image_url:
                back_resp = await client.get(back_image_url)
                back_resp.raise_for_status()
                back_bytes = back_resp.content
        return await self.prepare_from_bytes(
            garment_id=garment_id,
            image_bytes=image_bytes,
            override_prompt=override_prompt,
            back_image_bytes=back_bytes,
            enhance=enhance,
            garment_category=garment_category,
        )
