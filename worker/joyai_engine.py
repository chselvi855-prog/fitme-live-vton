"""
JoyAI-Video-Edit 1.1 Engine Wrapper (FP8, CUDA Graphs, In-Process Streaming).

Drives JoyAI's native `JoyOmniRuntime` + `JoyOmniV2VStreamingSession` directly
in-process so the 16.26B FP8 DiT + Causal Video VAE + MiMo-VL-7B are loaded
ONCE at worker/API startup and shared across ephemeral try-on sessions.

Production runtime invariants:
  - JOYOMNI_FP8_IMG=1, JOYOMNI_FP8_TXT=1, JOYOMNI_FP8_FAST_ACCUM=0
  - JOYOMNI_CUDA_GRAPH=1, JOYOMNI_FA4_ATTN=0 (Ada L40S sm_89)
  - JOYOMNI_PE_BACKEND=api (skips unused local Qwen3.6-27B)
  - JOYOMNI_LOW_VRAM=1 on 48GB L40S (keeps 16GB FP8 DiT + VAE 100% in VRAM;
    offloads MiMo-VL-7B prompt encoder to 125GB host RAM since it only runs
    once per garment switch, 0 times per video frame)
  - output_codec="h264" (returns lossless raw RGB arrays from JoyAI instead of
    lossy JPEG re-encoding, ready for zero-artifact GPU Face/Background Lock)
  - Positive-only garment prompting (never negative prompts like "don't change face")
  - 100% ephemeral memory processing (zero user video frames written to disk)
"""

from __future__ import annotations

import io
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # Allows lightweight local Mac runs without PyTorch
    torch = None  # type: ignore

logger = logging.getLogger("fitme.vton.joyai")

NEGATIVE_PROMPT_PATTERNS = (
    re.compile(r"\bdon'?t\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\b", re.IGNORECASE),
    re.compile(r"\bnever\b", re.IGNORECASE),
    re.compile(r"\bwithout\b", re.IGNORECASE),
    re.compile(r"\bavoid\s+changing\b", re.IGNORECASE),
    re.compile(r"\bkeep\s+face\b", re.IGNORECASE),
)


def validate_positive_prompt(prompt: str) -> str:
    """
    Enforce the JoyAI prompting rule: positive descriptive garment prompts only.
    Diffusion models latch onto negated tokens like "don't change face".
    """
    cleaned = " ".join(prompt.strip().split())
    if not cleaned:
        raise ValueError("Garment prompt must not be empty.")
    for pattern in NEGATIVE_PROMPT_PATTERNS:
        if pattern.search(cleaned):
            raise ValueError(
                f"Prompting rule violation ({pattern.pattern}): avoid negative or face-focused "
                "phrasing. Describe only the desired garment positively (color, fabric, cut, fit)."
            )
    return cleaned


@dataclass(frozen=True)
class JoyAIConfig:
    """Runtime configuration for JoyAI-Video-Edit 1.1."""

    mode: str = os.getenv("VTON_WORKER_MODE", "joyai").lower()
    checkpoints_dir: Path = Path(os.getenv("CHECKPOINTS_DIR", "/workspace/checkpoints"))
    width: int = int(os.getenv("VTON_DEFAULT_WIDTH", "840"))
    height: int = int(os.getenv("VTON_DEFAULT_HEIGHT", "480"))
    target_fps: int = int(os.getenv("VTON_TARGET_FPS", "30"))
    low_vram: bool = os.getenv("JOYOMNI_LOW_VRAM", "1") == "1"
    fp8_img: bool = os.getenv("JOYOMNI_FP8_IMG", "1") == "1"
    fp8_txt: bool = os.getenv("JOYOMNI_FP8_TXT", "1") == "1"
    fp8_fast_accum: bool = os.getenv("JOYOMNI_FP8_FAST_ACCUM", "0") == "1"
    cuda_graph: bool = os.getenv("JOYOMNI_CUDA_GRAPH", "1") == "1"
    fa4_attn: bool = os.getenv("JOYOMNI_FA4_ATTN", "0") == "1"
    sage_attn: bool = os.getenv("JOYOMNI_SAGE_ATTN", "0") == "1"
    fast_boot: bool = os.getenv("VTON_FAST_BOOT", "1") == "1"
    skip_load_warmup: bool = os.getenv("JOYOMNI_SKIP_LOAD_WARMUP", "1") == "1"
    num_inference_steps: int = int(os.getenv("JOYOMNI_STEPS", "2"))

    def apply_env(self) -> None:
        """Apply JoyAI environment flags before importing xvideo modules."""
        os.environ["JOYOMNI_LOW_VRAM"] = "1" if self.low_vram else "0"
        os.environ["JOYOMNI_FP8_IMG"] = "1" if self.fp8_img else "0"
        os.environ["JOYOMNI_FP8_TXT"] = "1" if self.fp8_txt else "0"
        os.environ["JOYOMNI_FP8_FAST_ACCUM"] = "1" if self.fp8_fast_accum else "0"
        os.environ["JOYOMNI_CUDA_GRAPH"] = "1" if self.cuda_graph else "0"
        os.environ["JOYOMNI_FA4_ATTN"] = "1" if self.fa4_attn else "0"
        os.environ["JOYOMNI_SAGE_ATTN"] = "1" if self.sage_attn else "0"
        os.environ["JOYOMNI_PE_BACKEND"] = "api"
        if self.skip_load_warmup:
            os.environ["JOYOMNI_SKIP_LOAD_WARMUP"] = "1"
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@dataclass
class EditedChunk:
    """One completed chunk of RGB frames returned by JoyOmniV2VStreamingSession."""

    edited_frames: list[np.ndarray]  # Each (H, W, 3) uint8 RGB
    orig_frames: list[Optional[np.ndarray]]  # Aligned original RGB frames for GPU mask lock
    elapsed_ms: float


class JoyAIStreamingHandle:
    """
    Per-session handle wrapping `JoyOmniV2VStreamingSession` (or passthrough).

    Accepts incoming RGB frames via `push_frame` and yields completed edited
    chunks via `wait_chunk` so LiveKit ingest & publish run concurrently at 30 FPS.
    """

    def __init__(
        self,
        engine: "JoyAIEngine",
        prompt: str,
        width: int,
        height: int,
        ref_image: Optional[Image.Image] = None,
    ) -> None:
        self.engine = engine
        self.prompt = validate_positive_prompt(prompt)
        self.width = width
        self.height = height
        self.ref_image = ref_image.convert("RGB") if ref_image is not None else None
        self._session: Any = None
        self._seq: int = 0
        self._passthrough_queue: list[EditedChunk] = []

        if self.engine.is_gpu_mode and self.engine._runtime is not None:
            from xvideo.serving.joyomni_streaming import StreamingSettings  # type: ignore

            settings = StreamingSettings(
                height=self.height,
                width=self.width,
                num_inference_steps=self.engine.config.num_inference_steps,
                freeze_kv_on_static=True,
                store_clean_self_only=True,
                profile_timings=False,
                # "h264" makes JoyAI return raw lossless uint8 RGB numpy arrays
                # instead of lossy JPEG bytes — ideal for GPU Face/Bg Lock + LiveKit WebRTC!
                output_codec="h264",
            )
            self._session = self.engine._runtime.create_v2v_session(
                prompt=self.prompt,
                settings=settings,
                ref_image=self.ref_image,
            )
            logger.info(
                "Created JoyOmniV2VStreamingSession (%dx%d, has_ref=%s, prompt=%r)",
                self.width,
                self.height,
                self.ref_image is not None,
                self.prompt[:80],
            )

    def inflight_chunks(self) -> int:
        """Return number of chunks currently in flight inside JoyAI's GPU pipeline."""
        if self._session is None:
            return len(self._passthrough_queue)
        if hasattr(self._session, "inflight_chunks"):
            return int(self._session.inflight_chunks())
        return 0

    def push_frame(self, rgb_hwc: np.ndarray) -> None:
        """Submit a single RGB uint8 frame (H, W, 3) into JoyAI's async pipeline."""
        self._seq += 1
        if self._session is None:
            # Local Mac passthrough mode
            self._passthrough_queue.append(
                EditedChunk(edited_frames=[rgb_hwc], orig_frames=[rgb_hwc], elapsed_ms=0.0)
            )
            return

        pil_img = Image.fromarray(rgb_hwc, mode="RGB")
        meta = {
            "seq": self._seq,
            "t_capture_ms": time.time() * 1000.0,
            "orig_rgb": rgb_hwc,
        }
        self._session.push_frame(pil_img, frame_meta=meta, drain_results=False)

    def wait_chunk(self, timeout: float = 0.05) -> Optional[EditedChunk]:
        """Wait for the next completed chunk of edited RGB frames."""
        if self._session is None:
            if self._passthrough_queue:
                return self._passthrough_queue.pop(0)
            time.sleep(min(timeout, 0.01))
            return None

        res = self._session.wait_async_result(timeout=timeout)
        if res is None or not res.jpegs:
            return None

        frames: list[np.ndarray] = list(res.jpegs)
        if res.valid_count is not None:
            frames = frames[: int(res.valid_count)]

        origs: list[Optional[np.ndarray]] = []
        metas = res.source_metas or []
        for idx in range(len(frames)):
            if idx < len(metas) and isinstance(metas[idx], dict):
                origs.append(metas[idx].get("orig_rgb"))
            else:
                origs.append(None)

        elapsed_ms = float(res.elapsed) * 1000.0
        return EditedChunk(edited_frames=frames, orig_frames=origs, elapsed_ms=elapsed_ms)

    def close(self) -> None:
        """Close the JoyAI streaming session and release ephemeral KV cache."""
        if self._session is not None:
            try:
                self._session.close(timeout=5.0)
            except Exception as exc:
                logger.warning("Error closing JoyOmni session: %s", exc)
            self._session = None
        self._passthrough_queue.clear()


class JoyAIEngine:
    """
    Singleton GPU runtime holder for JoyAI-Video-Edit 1.1.
    Loads DiT + Causal VAE + MiMo-VL ONCE and spawns fast per-user sessions.
    """

    def __init__(self, config: Optional[JoyAIConfig] = None) -> None:
        self.config = config or JoyAIConfig()
        self.config.apply_env()
        self._loaded = False
        self._runtime: Any = None
        self._active_prompt: str = ""
        self._frame_count: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_gpu_mode(self) -> bool:
        return self.config.mode == "joyai" and torch is not None and torch.cuda.is_available()

    def verify_checkpoints(self) -> dict[str, bool]:
        """Check that required Apache 2.0 / MIT checkpoints exist on the Global Volume."""
        root = self.config.checkpoints_dir
        return {
            "JoyAI-Video-Edit": (root / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth").is_file(),
            "JoyAI-VAE": (root / "JoyAI-Video-Edit" / "vae").is_dir(),
            "MiMo-VL-7B-RL-2508": (root / "MiMo-VL-7B-RL-2508").is_dir()
            and any((root / "MiMo-VL-7B-RL-2508").iterdir()),
            "YuNet": (root / "face_detection_yunet_2023mar.onnx").is_file(),
        }

    def load(self) -> None:
        """Load JoyOmniRuntime (DiT FP8 + Causal VAE + MiMo-VL) once into GPU VRAM."""
        if self._loaded:
            return

        if self.config.mode == "passthrough":
            logger.info("JoyAIEngine initialized in PASSTHROUGH mode (local WebRTC dry-run).")
            self._loaded = True
            return

        if torch is None or not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for JoyAIEngine in 'joyai' mode. "
                "Set VTON_WORKER_MODE=passthrough for local Mac WebRTC testing."
            )

        status = self.verify_checkpoints()
        missing = [k for k, ok in status.items() if not ok and k != "YuNet"]
        if missing:
            raise FileNotFoundError(
                f"Missing checkpoints on Global Volume ({self.config.checkpoints_dir}): {missing}."
            )

        if self.config.fast_boot:
            self._enable_fast_cudnn_vae_boot()

        from xvideo.serving.joyomni_streaming import JoyOmniRuntime  # type: ignore

        root = self.config.checkpoints_dir
        dit_ckpt = str(root / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth")
        vae_ckpt = str(root / "JoyAI-Video-Edit" / "vae")
        te_ckpt = str(root / "MiMo-VL-7B-RL-2508")

        logger.info("Loading JoyOmniRuntime (FP8, L40S) from %s...", root)
        self._runtime = JoyOmniRuntime.load(
            dit_ckpt=dit_ckpt,
            vae_ckpt=vae_ckpt,
            text_encoder_ckpt=te_ckpt,
            device="cuda:0",
            vae_encode_device="cuda:0",
            vae_decode_device="cuda:0",
            vae_pseudo_device="cuda:0",
            postprocess_device="cuda:0",
            warmup_height=self.config.height,
            warmup_width=self.config.width,
        )
        self._loaded = True
        logger.info(
            "JoyOmniRuntime ready on %s (FP8_IMG=%s, FP8_TXT=%s, CUDA_GRAPH=%s, LOW_VRAM=%s)",
            torch.cuda.get_device_name(0),
            self.config.fp8_img,
            self.config.fp8_txt,
            self.config.cuda_graph,
            self.config.low_vram,
        )

    @staticmethod
    def _enable_fast_cudnn_vae_boot() -> None:
        """
        Skip JoyAI's 20-minute `max-autotune` Triton VAE compile loop and use
        native cuDNN `channels_last_3d` eager kernels (which already benchmarked
        at 100% speed on L40S Conv3d layers). Cuts cold pod boot from ~40m to ~3-4m!
        """
        try:
            import torch.nn as nn
            from xvideo.models.vae import vae_compile as vc  # type: ignore

            _converted: set[int] = set()

            def _channels_last_only(vae: Any) -> None:
                if id(vae) in _converted:
                    return
                for m in vae.modules():
                    if isinstance(m, nn.Conv3d):
                        m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
                _converted.add(id(vae))

            vc.maybe_setup_decode = _channels_last_only
            vc.maybe_setup_encode = _channels_last_only
            vc.maybe_setup_encode_dynamic = lambda _vae: None
            vc.warmup_decode = lambda *args, **kwargs: None
            vc.warmup_encode = lambda *args, **kwargs: None
            vc.warmup_encode_dynamic = lambda *args, **kwargs: None
            logger.info("VTON_FAST_BOOT=1: using native cuDNN channels_last_3d VAE (skipping 20-min autotune).")
        except Exception as exc:
            logger.warning("Fast-boot VAE patch skipped: %s", exc)

    def create_session(
        self,
        prompt: str,
        width: int,
        height: int,
        ref_image_bytes: Optional[bytes] = None,
    ) -> JoyAIStreamingHandle:
        """Create a new ephemeral streaming session sharing the loaded GPU runtime."""
        if not self._loaded:
            raise RuntimeError("Call load() before create_session().")
        ref_pil: Optional[Image.Image] = None
        if ref_image_bytes:
            ref_pil = Image.open(io.BytesIO(ref_image_bytes)).convert("RGB")
        return JoyAIStreamingHandle(
            engine=self,
            prompt=prompt,
            width=width,
            height=height,
            ref_image=ref_pil,
        )

    # Backward-compatible helpers used by local unit tests
    def reset_session(self, garment_prompt: str, reference_image_gpu: Optional[Any] = None) -> None:
        if not self._loaded:
            raise RuntimeError("Call load() before reset_session().")
        self._active_prompt = validate_positive_prompt(garment_prompt)
        _ = reference_image_gpu
        self._frame_count = 0

    def release_session(self) -> None:
        self._active_prompt = ""
        self._frame_count = 0
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def process_frame(self, frame: Any) -> tuple[Any, float]:
        if not self._loaded:
            raise RuntimeError("Call load() before process_frame().")
        t0 = time.perf_counter()
        self._frame_count += 1
        return frame, (time.perf_counter() - t0) * 1000.0
