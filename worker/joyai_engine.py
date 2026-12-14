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

import dataclasses
import importlib.util
import inspect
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


def compose_multi_angle_reference(
    front_img: Optional[Image.Image],
    back_img: Optional[Image.Image] = None,
    max_height: int = 768,
) -> Optional[Image.Image]:
    """
    Combine optional front + back garment cutouts into a single clean side-by-side
    studio reference sheet `[FRONT | BACK]` so JoyAI's permanent global attention sink
    (`ref_image` KV tokens) retains both front and back garment details simultaneously
    for Spatial Memory-style 180-degree turn recall.
    """
    if front_img is None and back_img is None:
        return None
    if back_img is None:
        return front_img.convert("RGB") if front_img is not None else None
    if front_img is None:
        return back_img.convert("RGB")

    f_rgb = front_img.convert("RGB")
    b_rgb = back_img.convert("RGB")
    target_h = min(max_height, max(f_rgb.height, b_rgb.height, 256))

    def _fit_h(img: Image.Image) -> Image.Image:
        new_w = max(64, int(round(img.width * (target_h / max(1, img.height)))))
        return img.resize((new_w, target_h), Image.Resampling.LANCZOS)

    f_fit = _fit_h(f_rgb)
    b_fit = _fit_h(b_rgb)
    gap = max(12, target_h // 48)
    canvas = Image.new("RGB", (f_fit.width + gap + b_fit.width, target_h), (245, 245, 245))
    canvas.paste(f_fit, (0, 0))
    canvas.paste(b_fit, (f_fit.width + gap, 0))
    return canvas


def resolve_attention_backend(
    prefer_sage: bool = True,
    prefer_fa4: bool = False,
    *,
    has_sage: Optional[bool] = None,
    has_fa4: Optional[bool] = None,
    compute_capability: Optional[tuple[int, int]] = None,
) -> tuple[str, dict[str, str]]:
    """
    Resolve the fastest available JoyAI attention backend with clean automatic fallback:
      1. Native SageAttention (`JOYOMNI_SAGE_ATTN=1`, `JOYOMNI_FA4_ATTN=0`) when installed
         and requested (or fallback when FA4 isn't requested/available).
      2. FlashAttention-4 (`JOYOMNI_FA4_ATTN=1`, `JOYOMNI_SAGE_ATTN=0`) on Blackwell
         (sm_100 / sm_120 RTX 5090 / B200) or when explicitly preferred and installed.
      3. PyTorch SDPA (cuDNN / Flash / Efficient) when neither custom kernel is installed.
    """
    sage_ok = (importlib.util.find_spec("sageattention") is not None) if has_sage is None else has_sage
    fa4_ok = (importlib.util.find_spec("flash_attn_interface") is not None) if has_fa4 is None else has_fa4
    if compute_capability is None and torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        compute_capability = (int(props.major), int(props.minor))
    is_blackwell = compute_capability is not None and compute_capability >= (10, 0)

    if prefer_sage and sage_ok:
        return "sageattention", {"JOYOMNI_SAGE_ATTN": "1", "JOYOMNI_FA4_ATTN": "0"}
    if (prefer_fa4 or is_blackwell) and fa4_ok:
        return "fa4", {"JOYOMNI_SAGE_ATTN": "0", "JOYOMNI_FA4_ATTN": "1"}
    if sage_ok:
        return "sageattention", {"JOYOMNI_SAGE_ATTN": "1", "JOYOMNI_FA4_ATTN": "0"}
    if fa4_ok:
        return "fa4", {"JOYOMNI_SAGE_ATTN": "0", "JOYOMNI_FA4_ATTN": "1"}
    return "sdpa", {"JOYOMNI_SAGE_ATTN": "0", "JOYOMNI_FA4_ATTN": "0"}


@dataclass(frozen=True)
class JoyAIConfig:
    """Runtime configuration for JoyAI-Video-Edit 1.1 (Native 720p @ 30 FPS ready)."""

    mode: str = os.getenv("VTON_WORKER_MODE", "joyai").lower()
    checkpoints_dir: Path = Path(os.getenv("CHECKPOINTS_DIR", "/workspace/checkpoints"))
    nvme_checkpoints_dir: Optional[Path] = (
        Path(os.getenv("VTON_NVME_CHECKPOINT_DIR", "").strip())
        if os.getenv("VTON_NVME_CHECKPOINT_DIR", "").strip()
        else None
    )
    width: int = int(os.getenv("VTON_DEFAULT_WIDTH", "840"))
    height: int = int(os.getenv("VTON_DEFAULT_HEIGHT", "480"))
    target_fps: int = int(os.getenv("VTON_TARGET_FPS", "30"))
    low_vram: bool = os.getenv("JOYOMNI_LOW_VRAM", "0") == "1"
    fp8_img: bool = os.getenv("JOYOMNI_FP8_IMG", "1") == "1"
    fp8_txt: bool = os.getenv("JOYOMNI_FP8_TXT", "1") == "1"
    fp8_fast_accum: bool = os.getenv("JOYOMNI_FP8_FAST_ACCUM", "0") == "1"
    cuda_graph: bool = os.getenv("JOYOMNI_CUDA_GRAPH", "1") == "1"
    fa4_attn: bool = os.getenv("JOYOMNI_FA4_ATTN", "0") == "1"
    sage_attn: bool = os.getenv("JOYOMNI_SAGE_ATTN", "1") == "1"
    fast_boot: bool = os.getenv("VTON_FAST_BOOT", "1") == "1"
    skip_load_warmup: bool = os.getenv("JOYOMNI_SKIP_LOAD_WARMUP", "1") == "1"
    num_inference_steps: int = int(os.getenv("JOYOMNI_STEPS", "2"))
    seed: Optional[int] = (
        int(os.getenv("JOYOMNI_SEED", "42"))
        if os.getenv("JOYOMNI_SEED", "42").strip().lower() not in ("", "-1", "none")
        else None
    )

    def effective_checkpoints_dir(self) -> Path:
        """Prefer fast regional NVMe checkpoints (`VTON_NVME_CHECKPOINT_DIR`) when populated."""
        if (
            self.nvme_checkpoints_dir is not None
            and (
                self.nvme_checkpoints_dir
                / "JoyAI-Video-Edit"
                / "dit"
                / "joyai_video_edit_dit_1101_face++.pth"
            ).is_file()
        ):
            return self.nvme_checkpoints_dir
        return self.checkpoints_dir

    def apply_env(self) -> str:
        """
        Apply JoyAI environment flags before importing xvideo modules, auto-resolving
        SageAttention -> FA4 (Blackwell) -> PyTorch SDPA so runtime never fails on missing kernels.
        Returns the resolved attention backend name.
        """
        backend, attn_env = resolve_attention_backend(
            prefer_sage=self.sage_attn,
            prefer_fa4=self.fa4_attn,
        )
        os.environ["JOYOMNI_LOW_VRAM"] = "1" if self.low_vram else "0"
        os.environ["JOYOMNI_FP8_IMG"] = "1" if self.fp8_img else "0"
        os.environ["JOYOMNI_FP8_TXT"] = "1" if self.fp8_txt else "0"
        os.environ["JOYOMNI_FP8_FAST_ACCUM"] = "1" if self.fp8_fast_accum else "0"
        os.environ["JOYOMNI_CUDA_GRAPH"] = "1" if self.cuda_graph else "0"
        os.environ["JOYOMNI_SAGE_ATTN"] = attn_env["JOYOMNI_SAGE_ATTN"]
        os.environ["JOYOMNI_FA4_ATTN"] = attn_env["JOYOMNI_FA4_ATTN"]
        os.environ["JOYOMNI_PE_BACKEND"] = "api"
        if self.skip_load_warmup:
            os.environ["JOYOMNI_SKIP_LOAD_WARMUP"] = "1"
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        return backend


@dataclass
class EditedChunk:
    """One completed chunk of RGB frames returned by JoyOmniV2VStreamingSession."""

    edited_frames: list[np.ndarray]  # Each (H, W, 3) uint8 RGB
    orig_frames: list[Optional[np.ndarray]]  # Aligned original RGB frames for Face+Hair Lock
    elapsed_ms: float


class JoyAIStreamingHandle:
    """
    Per-session handle wrapping `JoyOmniV2VStreamingSession` (or passthrough).

    Enforces:
      - Permanent global attention sink (`global_sink_chunk=True` + pinned `ref_image`
        KV tokens so garment conditioning is NEVER dropped mid-session).
      - Multi-angle `[FRONT | BACK]` reference compositing when a back garment photo
        is provided for Spatial Memory-style 180-degree turn recall.
      - Targeted `reset_kv_on_scene_cut()` that clears stale sliding-window KV frames
        ONLY on major scene cuts or walk-outs while keeping garment tokens pinned.
    """

    def __init__(
        self,
        engine: "JoyAIEngine",
        prompt: str,
        width: int,
        height: int,
        ref_image: Optional[Image.Image] = None,
        back_ref_image: Optional[Image.Image] = None,
    ) -> None:
        self.engine = engine
        self.prompt = validate_positive_prompt(prompt)
        self.width = width
        self.height = height
        self.ref_image = ref_image.convert("RGB") if ref_image is not None else None
        self.back_ref_image = back_ref_image.convert("RGB") if back_ref_image is not None else None
        self.effective_ref_image = compose_multi_angle_reference(self.ref_image, self.back_ref_image)
        self._session: Any = None
        self._seq: int = 0
        self._passthrough_queue: list[EditedChunk] = []
        self.global_sink_pinned: bool = True
        self.scene_cut_reset_count: int = 0
        self.seed: Optional[int] = engine.config.seed
        self._start_gpu_session()

    @property
    def has_back_ref(self) -> bool:
        return self.back_ref_image is not None

    def _start_gpu_session(self) -> None:
        if not (self.engine.is_gpu_mode and self.engine._runtime is not None):
            return

        from xvideo.serving.joyomni_streaming import StreamingSettings  # type: ignore

        seed = self.engine.config.seed
        if seed is not None and torch is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        settings_kwargs: dict[str, Any] = {
            "height": self.height,
            "width": self.width,
            "num_inference_steps": self.engine.config.num_inference_steps,
            "freeze_kv_on_static": True,
            "store_clean_self_only": True,
            "profile_timings": False,
            # "h264" makes JoyAI return raw lossless uint8 RGB numpy arrays
            # instead of lossy JPEG bytes — ideal for Enhancer + Face+Hair Lock + WebRTC!
            "output_codec": "h264",
        }
        # Pass deterministic seed only if StreamingSettings explicitly defines a seed field
        if seed is not None:
            accepted_fields: set[str] = set()
            if dataclasses.is_dataclass(StreamingSettings):
                accepted_fields = {f.name for f in dataclasses.fields(StreamingSettings)}
            else:
                try:
                    accepted_fields = set(inspect.signature(StreamingSettings).parameters.keys())
                except Exception:
                    accepted_fields = set()
            if "seed" in accepted_fields:
                settings_kwargs["seed"] = int(seed)

        settings = StreamingSettings(**settings_kwargs)
        self._session = self.engine._runtime.create_v2v_session(
            prompt=self.prompt,
            settings=settings,
            ref_image=self.effective_ref_image,
        )
        # Enforce permanent global attention sink (`self_anchor` / `ref_image` KV pinning)
        if hasattr(self._session, "global_sink_chunk"):
            self._session.global_sink_chunk = True
        self.global_sink_pinned = bool(getattr(self._session, "global_sink_chunk", True))
        logger.info(
            "Created JoyOmniV2VStreamingSession (%dx%d, seed=%s, has_ref=%s, has_back_ref=%s, sink_pinned=%s, prompt=%r)",
            self.width,
            self.height,
            seed,
            self.ref_image is not None,
            self.back_ref_image is not None,
            self.global_sink_pinned,
            self.prompt[:80],
        )

    def reset_kv_on_scene_cut(self) -> int:
        """
        Reset sliding-window KV cache on major scene cuts or walk-outs while keeping
        the exact same garment prompt & permanently pinned garment reference sink tokens.
        """
        self.scene_cut_reset_count += 1
        if self._session is not None:
            try:
                self._session.close(timeout=5.0)
            except Exception as exc:
                logger.warning("Error closing session during scene-cut reset: %s", exc)
            self._session = None
            self._start_gpu_session()
        self._passthrough_queue.clear()
        logger.info(
            "Scene-cut KV cache reset #%d complete (garment global attention sink preserved).",
            self.scene_cut_reset_count,
        )
        return self.scene_cut_reset_count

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
        self.attention_backend: str = self.config.apply_env()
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
        """Check that required Apache 2.0 / MIT checkpoints exist on NVMe or Global Volume."""
        root = self.config.effective_checkpoints_dir()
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
            logger.info(
                "JoyAIEngine initialized in PASSTHROUGH mode (attn=%s).",
                self.attention_backend,
            )
            self._loaded = True
            return

        if torch is None or not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for JoyAIEngine in 'joyai' mode. "
                "Set VTON_WORKER_MODE=passthrough for local Mac WebRTC testing."
            )

        root = self.config.effective_checkpoints_dir()
        status = self.verify_checkpoints()
        missing = [k for k, ok in status.items() if not ok and k != "YuNet"]
        if missing:
            raise FileNotFoundError(
                f"Missing checkpoints on volume ({root}): {missing}."
            )

        if self.config.fast_boot:
            self._enable_fast_cudnn_vae_boot()

        from xvideo.serving.joyomni_streaming import JoyOmniRuntime  # type: ignore

        dit_ckpt = str(root / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth")
        vae_ckpt = str(root / "JoyAI-Video-Edit" / "vae")
        te_ckpt = str(root / "MiMo-VL-7B-RL-2508")

        logger.info(
            "Loading JoyOmniRuntime (FP8, attn=%s, low_vram=%s) from %s...",
            self.attention_backend,
            self.config.low_vram,
            root,
        )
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
            "JoyOmniRuntime ready on %s (ATTN=%s, FP8_IMG=%s, FP8_TXT=%s, CUDA_GRAPH=%s, LOW_VRAM=%s)",
            torch.cuda.get_device_name(0),
            self.attention_backend,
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
        back_ref_image_bytes: Optional[bytes] = None,
    ) -> JoyAIStreamingHandle:
        """Create a new ephemeral streaming session sharing the loaded GPU runtime."""
        if not self._loaded:
            raise RuntimeError("Call load() before create_session().")
        ref_pil: Optional[Image.Image] = None
        if ref_image_bytes:
            ref_pil = Image.open(io.BytesIO(ref_image_bytes)).convert("RGB")
        back_pil: Optional[Image.Image] = None
        if back_ref_image_bytes:
            back_pil = Image.open(io.BytesIO(back_ref_image_bytes)).convert("RGB")
        return JoyAIStreamingHandle(
            engine=self,
            prompt=prompt,
            width=width,
            height=height,
            ref_image=ref_pil,
            back_ref_image=back_pil,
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
