"""
Milestone 3 — One-Time Garment Cutout & VLM Auto-Prompting.

Prepares catalog garments once and caches the result in memory (public catalog
images only — NEVER user webcam frames):
  1. Background Removal: MIT-licensed BiRefNet (`ZhengPeng7/BiRefNet`) on GPU
     (with a clean Pillow RGBA fallback when running locally without GPU).
  2. VLM Auto-Prompting: Calls Gemini Flash (`gemini-2.5-flash`) to generate a
     rich, positive-only garment description (color, fabric, weave, collar, fit,
     drape, lighting) strictly avoiding negative words like "don't" or "face".
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from PIL import Image

from worker.joyai_engine import validate_positive_prompt

logger = logging.getLogger("fitme.vton.garment_prep")

VLM_SYSTEM_INSTRUCTION = (
    "You are a fashion styling descriptor for a real-time virtual try-on video model. "
    "Describe ONLY the garment shown in the image in one concise, vivid sentence (20-35 words). "
    "Include exact color, garment type, fabric texture, collar/neckline, fit, and natural drape. "
    "STRICT RULES: Use ONLY positive descriptive language. NEVER mention the wearer's face, "
    "hair, background, or any negative words like 'don't', 'do not', 'no', 'never', or 'keep'."
)


@dataclass(frozen=True)
class PreparedGarment:
    garment_id: str
    content_hash: str
    cutout_png_bytes: bytes
    positive_prompt: str
    width: int
    height: int
    cutout_backend: str


class GarmentPreparer:
    """Caches prepared catalog garments (cutout PNG + positive JoyAI prompt)."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._cache: dict[str, PreparedGarment] = {}
        self._birefnet: Any = None

    def get_cached(self, garment_id: str) -> Optional[PreparedGarment]:
        return self._cache.get(garment_id)

    def _cutout_garment(self, image_bytes: bytes) -> tuple[bytes, int, int, str]:
        """
        Remove garment background using MIT-licensed BiRefNet on GPU when available,
        otherwise normalize to clean RGBA PNG.
        """
        img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        # Constrain max dimension to 1024px for fast reference conditioning
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        try:
            import torch

            if torch.cuda.is_available():
                cutout = self._run_birefnet_gpu(img)
                if cutout is not None:
                    buf = io.BytesIO()
                    cutout.save(buf, format="PNG")
                    return buf.getvalue(), cutout.width, cutout.height, "birefnet-mit-gpu"
        except Exception as exc:
            logger.warning("BiRefNet GPU cutout unavailable, using normalized RGBA fallback: %s", exc)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), img.width, img.height, "rgba-passthrough"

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
    ) -> str:
        """
        Use Gemini Flash to auto-generate a rich positive garment prompt.
        Falls back cleanly to `fallback_prompt` if GEMINI_API_KEY is not configured.
        """
        if not self.gemini_api_key:
            if fallback_prompt:
                return validate_positive_prompt(fallback_prompt)
            return "Wearing the tailored reference garment with natural fabric drape and soft ambient lighting."

        b64 = base64.b64encode(image_bytes).decode("ascii")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": VLM_SYSTEM_INSTRUCTION}]},
            "contents": [
                {
                    "parts": [
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                        {"text": "Describe this garment for live virtual try-on conditioning."},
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

    async def prepare_from_bytes(
        self,
        garment_id: str,
        image_bytes: bytes,
        override_prompt: Optional[str] = None,
    ) -> PreparedGarment:
        """Cut out garment + generate/validate positive prompt and cache by garment_id."""
        content_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
        existing = self._cache.get(garment_id)
        if existing and existing.content_hash == content_hash and not override_prompt:
            return existing

        cutout_bytes, w, h, backend = self._cutout_garment(image_bytes)
        if override_prompt:
            prompt = validate_positive_prompt(override_prompt)
        else:
            prompt = await self.generate_positive_prompt(cutout_bytes)

        prepared = PreparedGarment(
            garment_id=garment_id,
            content_hash=content_hash,
            cutout_png_bytes=cutout_bytes,
            positive_prompt=prompt,
            width=w,
            height=h,
            cutout_backend=backend,
        )
        self._cache[garment_id] = prepared
        logger.info("Prepared garment %s (%dx%d, backend=%s)", garment_id, w, h, backend)
        return prepared

    async def prepare_from_url(
        self,
        garment_id: str,
        image_url: str,
        override_prompt: Optional[str] = None,
    ) -> PreparedGarment:
        """Download a catalog garment image and run `prepare_from_bytes`."""
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(image_url)
            resp.raise_for_status()
            image_bytes = resp.content
        return await self.prepare_from_bytes(
            garment_id=garment_id,
            image_bytes=image_bytes,
            override_prompt=override_prompt,
        )
