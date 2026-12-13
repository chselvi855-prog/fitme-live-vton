"""
Milestone 3 — Real-Time Face+Hair-Only Lock (~6-8ms CPU SIMD / <2ms GPU VRAM).

Commercial Licensing (STRICT — Apache 2.0 / MIT ONLY):
  - Uses Google MediaPipe Multiclass Selfie Segmentation (`selfie_multiclass_256x256`)
    licensed under Apache 2.0.
  - NEVER uses Ultralytics YOLOv8 (AGPL-3.0) or NVIDIA research-only SegFormer MiT weights.
  - NEVER uses `cv2.dnn` (avoids dynamic-shape ONNX assertion crashes).

Semantic Classes (`selfie_multiclass_256x256`):
  0 = background   (JoyAI owns -> 1, prevents side-turn sleeve clipping!)
  1 = hair         (HARD LOCKED -> keep original = 1 -> edit mask = 0)
  2 = body-skin    (JoyAI owns -> 1, seamless short-to-long sleeve drape)
  3 = face-skin    (HARD LOCKED -> keep original = 1 -> edit mask = 0)
  4 = clothes      (JoyAI owns -> 1)
  5 = others       (JoyAI owns -> 1, avoids punching holes over collars/cords)

Blending Formula (Face+Hair-Only Lock):
  keep_original = max(core_face_hair, GaussianBlur(dilate(core_face_hair, guard)))
  M = 1.0 - keep_original
  final_frame = M * joyai_out + (1.0 - M) * original_frame
"""

from __future__ import annotations

import io
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image, ImageFilter

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore

logger = logging.getLogger("fitme.vton.mask")

CLASS_BACKGROUND = 0
CLASS_HAIR = 1
CLASS_BODY_SKIN = 2
CLASS_FACE_SKIN = 3
CLASS_CLOTHES = 4
CLASS_OTHERS = 5

GarmentCategory = Literal["upper_body", "lower_body", "full_body"]


@dataclass(frozen=True)
class MaskConfig:
    model_path: Path = Path(
        os.getenv("CHECKPOINTS_DIR", "/workspace/checkpoints")
    ) / "selfie_multiclass_256x256.tflite"
    onnx_model_path: Optional[Path] = None
    lock_mode: Literal["face_hair_only", "torso_only"] = "face_hair_only"
    dilate_px: int = 21           # Generous dilation (used in legacy torso_only mode)
    feather_px: int = 11          # Smooth feathered transition around jawline & hairline
    face_guard_px: int = 3        # Small safety margin around face & hair to prevent bleed
    include_body_skin: bool = True  # Include bare arms/shoulders (legacy torso_only mode)
    ema_alpha: float = 0.7        # Temporal EMA weight: mask_t = 0.7 * raw_t + 0.3 * mask_{t-1}


class TorsoMaskBlender:
    """
    Real-time Face+Hair-Only Lock using Apache 2.0 human-parsing segmentation + EMA smoothing.

    Execution priority:
      1. ONNXRuntime-GPU / TensorRT FP16 on 2nd CUDA stream with CUDA IOBinding (<1.5 ms)
      2. MediaPipe ImageSegmenter (`selfie_multiclass_256x256.tflite`, Apache 2.0, ~6 ms CPU SIMD)
      3. Graceful full-passthrough fallback if model file is not yet downloaded
    """

    def __init__(self, config: Optional[MaskConfig] = None) -> None:
        self.config = config or MaskConfig()
        self._ort_session: Any = None
        self._mp_segmenter: Any = None
        self._mp_lock = threading.Lock()
        self._gaussian_kernel_cache: dict[tuple[int, str], Any] = {}
        self._backend: str = "uninitialized"
        # Temporal EMA mask buffers (`mask_t = alpha * raw_t + (1 - alpha) * mask_{t-1}`)
        self._prev_keep_cpu: Optional[np.ndarray] = None
        self._prev_keep_gpu: Optional[Any] = None
        self._last_face_hair_ratio: float = 0.0

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def last_face_hair_ratio(self) -> float:
        return self._last_face_hair_ratio

    def reset_temporal_state(self) -> None:
        """Reset EMA temporal mask buffers (call on new session, garment switch, or scene cut)."""
        self._prev_keep_cpu = None
        self._prev_keep_gpu = None
        self._last_face_hair_ratio = 0.0

    def _apply_ema_cpu(self, keep_raw: np.ndarray) -> np.ndarray:
        """Smooth face/hair keep mask temporally: mask_t = alpha * raw_t + (1 - alpha) * mask_{t-1}."""
        alpha = float(np.clip(self.config.ema_alpha, 0.05, 1.0))
        if (
            self._prev_keep_cpu is None
            or self._prev_keep_cpu.shape != keep_raw.shape
            or alpha >= 0.999
        ):
            smoothed = keep_raw.astype(np.float32, copy=True)
        else:
            smoothed = (alpha * keep_raw + (1.0 - alpha) * self._prev_keep_cpu).astype(np.float32)
        self._prev_keep_cpu = smoothed.copy()
        return smoothed

    def load(self) -> None:
        """Initialize the fastest available Apache 2.0 segmentation backend."""
        # 1. Prefer ONNXRuntime-GPU (CUDA / TensorRT Execution Provider) for zero-copy VRAM
        onnx_path = self.config.onnx_model_path
        if onnx_path is None:
            candidate = self.config.model_path.with_suffix(".onnx")
            if candidate.is_file():
                onnx_path = candidate

        if onnx_path and onnx_path.is_file() and torch is not None and torch.cuda.is_available():
            try:
                import onnxruntime as ort  # type: ignore

                providers = [
                    (
                        "TensorrtExecutionProvider",
                        {
                            "trt_fp16_enable": True,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": os.getenv(
                                "TRT_ENGINE_CACHE_DIR", "/tmp/vton_caches/tensorrt"
                            ),
                        },
                    ),
                    "CUDAExecutionProvider",
                ]
                self._ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
                self._backend = "onnxruntime-gpu"
                logger.info("TorsoMaskBlender loaded ONNXRuntime-GPU backend: %s", onnx_path)
                return
            except Exception as exc:
                logger.warning("ONNXRuntime-GPU init failed, trying MediaPipe TFLite: %s", exc)

        # 2. MediaPipe ImageSegmenter (Apache 2.0, works on RunPod GPU & local Mac)
        if self.config.model_path.is_file():
            try:
                import mediapipe as mp  # type: ignore
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision  # type: ignore

                base_options = mp_python.BaseOptions(model_asset_path=str(self.config.model_path))
                options = vision.ImageSegmenterOptions(
                    base_options=base_options,
                    output_category_mask=True,
                )
                self._mp_segmenter = vision.ImageSegmenter.create_from_options(options)
                self._backend = "mediapipe-tflite"
                logger.info("TorsoMaskBlender loaded MediaPipe Apache 2.0 backend: %s", self.config.model_path)
                return
            except Exception as exc:
                logger.warning("MediaPipe ImageSegmenter init failed: %s", exc)

        self._backend = "noop"
        logger.warning(
            "TorsoMaskBlender running in noop mode (model not found at %s). "
            "Run docker/setup_volume.sh to download selfie_multiclass_256x256.tflite.",
            self.config.model_path,
        )

    def _get_gaussian_kernel_1d(self, kernel_size: int, device: Any) -> Any:
        assert torch is not None
        ks = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        key = (ks, str(device))
        if key not in self._gaussian_kernel_cache:
            sigma = max(1.0, ks / 3.0)
            coords = torch.arange(ks, dtype=torch.float16, device=device) - (ks - 1) / 2.0
            g = torch.exp(-(coords**2) / (2 * sigma**2))
            g = g / g.sum()
            self._gaussian_kernel_cache[key] = g
        return self._gaussian_kernel_cache[key]

    def _refine_mask_gpu(
        self,
        editable_mask: Any,
        hard_protected_mask: Any,
    ) -> Any:
        """
        Pure-VRAM mask refinement:
          1. Generously dilate editable region (`clothes | body-skin`) so long sleeves,
             jackets, and collars expand naturally beyond a t-shirt silhouette.
          2. Hard-subtract ONLY `face-skin | hair | others` (with a small guard margin)
             so face/hair stay 100% pixel-perfect while the outer garment rim feathers
             smoothly into the locked background.
          3. Apply separable Gaussian feathering and re-enforce hard zero on face/hair.
        """
        assert torch is not None and F is not None

        m = editable_mask.to(torch.float16)
        if self.config.dilate_px >= 3:
            k = self.config.dilate_px if self.config.dilate_px % 2 == 1 else self.config.dilate_px + 1
            m = F.max_pool2d(m, kernel_size=k, stride=1, padding=k // 2)

        hp = hard_protected_mask.to(torch.float16)
        if self.config.face_guard_px >= 3:
            fk = self.config.face_guard_px if self.config.face_guard_px % 2 == 1 else self.config.face_guard_px + 1
            hp = F.max_pool2d(hp, kernel_size=fk, stride=1, padding=fk // 2)

        # Hard Face, Hair, and Accessories lock (NEVER allow JoyAI to bleed here)
        m = m * (1.0 - hp)

        if self.config.feather_px >= 3:
            ks = self.config.feather_px if self.config.feather_px % 2 == 1 else self.config.feather_px + 1
            g1d = self._get_gaussian_kernel_1d(ks, m.device)
            kh = g1d.view(1, 1, 1, ks)
            kv = g1d.view(1, 1, ks, 1)
            m = F.conv2d(m, kh, padding=(0, ks // 2))
            m = F.conv2d(m, kv, padding=(ks // 2, 0))
            # Re-enforce strict zero on face & hair even after feathering
            m = m * (1.0 - hp)

        return m.clamp_(0.0, 1.0)

    def _refine_face_hair_lock_gpu(self, core_face_hair: Any) -> Any:
        """
        Pure-VRAM Face+Hair-Only Lock refinement:
          1. Keep `core_face_hair` (face-skin | hair) 100% locked to the original frame.
          2. Dilate slightly by `face_guard_px` and smoothly feather outward by `feather_px`
             so jawline/chin/hairline blend seamlessly without hard edges.
          3. Return `edit_mask = 1.0 - keep_original` so JoyAI owns 100% of clothes,
             sleeves, side-turns, arms, and waist hems below the chin!
        """
        assert torch is not None and F is not None

        core = core_face_hair.to(torch.float16)
        hp = core
        if self.config.face_guard_px >= 3:
            fk = self.config.face_guard_px if self.config.face_guard_px % 2 == 1 else self.config.face_guard_px + 1
            hp = F.max_pool2d(hp, kernel_size=fk, stride=1, padding=fk // 2)

        if self.config.feather_px >= 3:
            ks = self.config.feather_px if self.config.feather_px % 2 == 1 else self.config.feather_px + 1
            g1d = self._get_gaussian_kernel_1d(ks, hp.device)
            kh = g1d.view(1, 1, 1, ks)
            kv = g1d.view(1, 1, ks, 1)
            hp_soft = F.conv2d(hp, kh, padding=(0, ks // 2))
            hp_soft = F.conv2d(hp_soft, kv, padding=(ks // 2, 0))
            keep_raw = torch.maximum(core, hp_soft)
        else:
            keep_raw = hp

        # EMA temporal smoothing (mask_t = 0.7 * raw_t + 0.3 * mask_{t-1}) prevents chin/hairline jitter
        alpha = float(np.clip(self.config.ema_alpha, 0.05, 1.0))
        if (
            self._prev_keep_gpu is not None
            and self._prev_keep_gpu.shape == keep_raw.shape
            and self._prev_keep_gpu.device == keep_raw.device
            and alpha < 0.999
        ):
            keep = (alpha * keep_raw + (1.0 - alpha) * self._prev_keep_gpu).to(torch.float16)
        else:
            keep = keep_raw
        self._prev_keep_gpu = keep.detach().clone()

        return (1.0 - keep).clamp_(0.0, 1.0)

    def _build_masks_from_class_map_gpu(
        self,
        class_map: Any,
        target_h: int,
        target_w: int,
        category: GarmentCategory = "upper_body",
    ) -> Any:
        """Convert (1, 1, h, w) integer class map into a refined (1, 1, target_h, target_w) fp16 mask."""
        assert torch is not None and F is not None

        # Default: Face+Hair-Only Lock (`keep_original = face-skin | hair` only).
        # Lets JoyAI own 100% of clothes, sleeves, side-turns, and torso below the chin!
        if self.config.lock_mode == "face_hair_only":
            core_face_hair = (
                (class_map == CLASS_HAIR) | (class_map == CLASS_FACE_SKIN)
            ).to(torch.float16)
            core_full = F.interpolate(core_face_hair, size=(target_h, target_w), mode="nearest")
            return self._refine_face_hair_lock_gpu(core_full)

        # Legacy torso_only mode: whitelist clothes | body-skin
        editable = (class_map == CLASS_CLOTHES).to(torch.float16)
        if self.config.include_body_skin:
            editable = torch.clamp(editable + (class_map == CLASS_BODY_SKIN).to(torch.float16), 0.0, 1.0)

        hard_protected = (
            (class_map == CLASS_HAIR)
            | (class_map == CLASS_FACE_SKIN)
            | (class_map == CLASS_OTHERS)
        ).to(torch.float16)

        editable_full = F.interpolate(editable, size=(target_h, target_w), mode="bilinear", align_corners=False)
        hard_protected_full = F.interpolate(hard_protected, size=(target_h, target_w), mode="nearest")

        if category == "lower_body":
            cutoff = int(target_h * 0.40)
            editable_full[:, :, :cutoff, :] = 0.0

        return self._refine_mask_gpu(editable_full, hard_protected_full)

    def compute_torso_mask_gpu(
        self,
        frame_gpu: Any,
        category: GarmentCategory = "upper_body",
    ) -> Any:
        """
        Compute soft float16 mask (1, 1, H, W) on CUDA:
          1.0 = active garment region (take JoyAI output)
          0.0 = locked face, hair, accessories, and background (take original frame)
        """
        assert torch is not None and F is not None
        if not frame_gpu.is_cuda:
            raise ValueError("Zero-copy invariant violation: frame_gpu must be on CUDA.")

        _, _, h, w = frame_gpu.shape

        if self._backend == "onnxruntime-gpu" and self._ort_session is not None:
            # Zero-copy CUDA IOBinding path (100% VRAM)
            inp = F.interpolate(frame_gpu.to(torch.float32) / 255.0, size=(256, 256), mode="bilinear", align_corners=False)
            inp_nhwc = inp.permute(0, 2, 3, 1).contiguous()
            out_logits = torch.empty((1, 256, 256, 6), dtype=torch.float32, device=frame_gpu.device)

            io_binding = self._ort_session.io_binding()
            in_name = self._ort_session.get_inputs()[0].name
            out_name = self._ort_session.get_outputs()[0].name
            io_binding.bind_input(
                name=in_name,
                device_type="cuda",
                device_id=frame_gpu.device.index or 0,
                element_type=np.float32,
                shape=tuple(inp_nhwc.shape),
                buffer_ptr=inp_nhwc.data_ptr(),
            )
            io_binding.bind_output(
                name=out_name,
                device_type="cuda",
                device_id=frame_gpu.device.index or 0,
                element_type=np.float32,
                shape=tuple(out_logits.shape),
                buffer_ptr=out_logits.data_ptr(),
            )
            self._ort_session.run_with_iobinding(io_binding)
            class_map = out_logits.argmax(dim=-1, keepdim=False).unsqueeze(1)  # (1, 1, 256, 256)
            return self._build_masks_from_class_map_gpu(class_map, h, w, category=category)

        if self._backend == "mediapipe-tflite" and self._mp_segmenter is not None:
            import mediapipe as mp  # type: ignore

            # Downsample on GPU to tiny 256x256 before MediaPipe so transfer is negligible (192 KB)
            small = F.interpolate(frame_gpu.to(torch.float32), size=(256, 256), mode="bilinear", align_corners=False)
            small_u8 = small.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).cpu().numpy()
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small_u8))
            with self._mp_lock:
                result = self._mp_segmenter.segment(mp_img)
                cat_np = np.squeeze(result.category_mask.numpy_view()).copy()
            if cat_np.ndim != 2:
                cat_np = cat_np.reshape(256, 256)
            class_map = torch.from_numpy(cat_np).to(frame_gpu.device).unsqueeze(0).unsqueeze(0)
            return self._build_masks_from_class_map_gpu(class_map, h, w, category=category)

        # Noop fallback: full pass-through (all ones)
        return torch.ones((1, 1, h, w), dtype=torch.float16, device=frame_gpu.device)

    def blend_gpu(
        self,
        original_gpu: Any,
        joyai_out_gpu: Any,
        mask_gpu: Any,
    ) -> Any:
        """
        Blend JoyAI output onto original frame strictly in GPU VRAM.
        `final = M * joyai_out + (1 - M) * original`
        """
        assert torch is not None
        if not (original_gpu.is_cuda and joyai_out_gpu.is_cuda and mask_gpu.is_cuda):
            raise ValueError("All tensors must reside on CUDA (zero-copy invariant).")

        with torch.inference_mode():
            blended = (
                mask_gpu * joyai_out_gpu.to(torch.float16)
                + (1.0 - mask_gpu) * original_gpu.to(torch.float16)
            )
            return blended.clamp_(0.0, 255.0).to(original_gpu.dtype)

    @staticmethod
    def blend_numpy(
        original_rgb: np.ndarray,
        edited_rgb: np.ndarray,
        mask_hw: np.ndarray,
    ) -> np.ndarray:
        """CPU NumPy blend helper for local unit tests (never used in GPU production)."""
        m = np.clip(mask_hw.astype(np.float32), 0.0, 1.0)[..., None]
        out = m * edited_rgb.astype(np.float32) + (1.0 - m) * original_rgb.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def blend_frame_cpu(
        self,
        orig_rgb: np.ndarray,
        edited_rgb: np.ndarray,
        category: GarmentCategory = "upper_body",
    ) -> np.ndarray:
        """
        Zero-CUDA-contention Apache 2.0 Face & Background Lock for the MediaPipe TFLite
        backend (~5-8 ms on CPU via OpenCV C++ SIMD + MediaPipe XNNPACK).

        Running completely off the CUDA default stream prevents waiting behind JoyAI's
        concurrent 16B DiT diffusion chunks (which previously caused ~150 ms CUDA sync stalls).
        """
        if self._mp_segmenter is None:
            return edited_rgb

        import mediapipe as mp  # type: ignore

        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None  # type: ignore

        h, w = edited_rgb.shape[:2]
        if orig_rgb.shape[:2] != (h, w):
            if cv2 is not None:
                orig_rgb = cv2.resize(orig_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                orig_rgb = np.asarray(
                    Image.fromarray(orig_rgb, mode="RGB").resize((w, h), Image.BILINEAR),
                    dtype=np.uint8,
                )

        # 1. Downsample to 256x256 for MediaPipe (~0.15 ms)
        if cv2 is not None:
            small_u8 = cv2.resize(orig_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        else:
            small_u8 = np.asarray(
                Image.fromarray(orig_rgb, mode="RGB").resize((256, 256), Image.BILINEAR),
                dtype=np.uint8,
            )

        # 2. Run Apache 2.0 multiclass segmentation (~4-6 ms on XNNPACK CPU)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small_u8))
        with self._mp_lock:
            result = self._mp_segmenter.segment(mp_img)
            cat = np.squeeze(result.category_mask.numpy_view()).copy()
        if cat.ndim != 2:
            cat = cat.reshape(256, 256)

        # 3. Compute refinement kernels scaled to 256x256
        scale = 256.0 / float(max(h, w, 1))
        feather_k = max(5 if self.config.feather_px >= 11 else 3, int(round(self.config.feather_px * scale)))
        if feather_k % 2 == 0:
            feather_k += 1
        guard_k = max(3, int(round(self.config.face_guard_px * scale)))
        if guard_k % 2 == 0:
            guard_k += 1

        # Default: Face+Hair-Only Lock (`keep_original = face-skin | hair` only).
        # JoyAI owns 100% of clothes, sleeves, arms, side-turns, and torso below the chin,
        # while the user's real face & hair stay 100% pixel-locked with a smooth hairline/jaw feather.
        if self.config.lock_mode == "face_hair_only":
            keep_core = ((cat == CLASS_HAIR) | (cat == CLASS_FACE_SKIN)).astype(np.float32)
            self._last_face_hair_ratio = float(np.mean(keep_core))
            if not np.any(keep_core):
                self._prev_keep_cpu = None
                return edited_rgb

            if cv2 is not None:
                if self.config.face_guard_px >= 3:
                    k_grd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard_k, guard_k))
                    hp = cv2.dilate(keep_core, k_grd)
                else:
                    hp = keep_core
                hp_soft = cv2.GaussianBlur(hp, (feather_k, feather_k), 0)
                keep_raw = np.clip(np.maximum(keep_core, hp_soft), 0.0, 1.0).astype(np.float32)
                keep = self._apply_ema_cpu(keep_raw)
                m = 1.0 - keep

                mask_full = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                return cv2.blendLinear(
                    np.ascontiguousarray(edited_rgb),
                    np.ascontiguousarray(orig_rgb),
                    mask_full,
                    1.0 - mask_full,
                )

            # Pure PIL/NumPy fallback (when cv2 is not installed)
            hp_pil = Image.fromarray((keep_core * 255).astype(np.uint8), mode="L")
            if self.config.face_guard_px >= 3:
                hp_pil = hp_pil.filter(ImageFilter.MaxFilter(guard_k))
            hp_soft = (
                np.asarray(
                    hp_pil.filter(ImageFilter.GaussianBlur(radius=max(1.0, feather_k / 2.0))),
                    dtype=np.float32,
                )
                / 255.0
            )
            keep_raw = np.clip(np.maximum(keep_core, hp_soft), 0.0, 1.0).astype(np.float32)
            keep = self._apply_ema_cpu(keep_raw)
            m = 1.0 - keep
            mask_full = (
                np.asarray(
                    Image.fromarray((m * 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
            return self.blend_numpy(orig_rgb, edited_rgb, mask_full)

        # Legacy torso_only mode: whitelist clothes | body-skin
        editable = (cat == CLASS_CLOTHES).astype(np.float32)
        if self.config.include_body_skin:
            editable = np.maximum(editable, (cat == CLASS_BODY_SKIN).astype(np.float32))

        hard_protected = (
            (cat == CLASS_HAIR)
            | (cat == CLASS_FACE_SKIN)
            | (cat == CLASS_OTHERS)
        ).astype(np.float32)

        if category == "lower_body":
            editable[: int(256 * 0.40), :] = 0.0

        dilate_k = max(3, int(round(self.config.dilate_px * scale)))
        if dilate_k % 2 == 0:
            dilate_k += 1

        if cv2 is not None:
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
            m = cv2.dilate(editable, k_dil)
            if self.config.face_guard_px >= 3:
                k_grd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard_k, guard_k))
                hp = cv2.dilate(hard_protected, k_grd)
            else:
                hp = hard_protected
            m = m * (1.0 - hp)
            m = cv2.GaussianBlur(m, (feather_k, feather_k), 0)
            m = np.clip(m * (1.0 - hp), 0.0, 1.0).astype(np.float32)

            mask_full = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.blendLinear(
                np.ascontiguousarray(edited_rgb),
                np.ascontiguousarray(orig_rgb),
                mask_full,
                1.0 - mask_full,
            )

        m_pil = Image.fromarray((editable * 255).astype(np.uint8), mode="L")
        m_pil = m_pil.filter(ImageFilter.MaxFilter(dilate_k))
        m = np.asarray(m_pil, dtype=np.float32) / 255.0
        m = m * (1.0 - hard_protected)
        m_pil = Image.fromarray((m * 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=max(1.0, feather_k / 2.0))
        )
        m = np.clip((np.asarray(m_pil, dtype=np.float32) / 255.0) * (1.0 - hard_protected), 0.0, 1.0)
        mask_full = (
            np.asarray(
                Image.fromarray((m * 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        return self.blend_numpy(orig_rgb, edited_rgb, mask_full)

    def isolate_garment_from_reference(self, image_bytes: bytes) -> bytes:
        """
        Auto-strip human model's face, hair, and studio background from e-commerce
        reference photos (e.g., model wearing a blue shirt) using Apache 2.0
        MediaPipe `selfie_multiclass_256x256` so JoyAI ONLY sees the clothing item
        and NEVER copies the model's face onto the user!

        If the uploaded photo is already a flat-lay garment with no human face/hair
        (e.g., plain t-shirt on hanger), returns the original image untouched.
        """
        if self._mp_segmenter is None:
            return image_bytes

        try:
            import mediapipe as mp  # type: ignore

            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            orig_w, orig_h = img.size
            np_rgb = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_rgb)
            with self._mp_lock:
                result = self._mp_segmenter.segment(mp_img)
                cat = np.squeeze(result.category_mask.numpy_view()).copy()
            if cat.ndim != 2:
                cat = cat[..., 0]

            total_px = max(1, cat.size)
            face_hair_ratio = float(np.sum((cat == CLASS_FACE_SKIN) | (cat == CLASS_HAIR))) / total_px
            clothes_mask = (cat == CLASS_CLOTHES)
            clothes_ratio = float(np.sum(clothes_mask)) / total_px

            # Only strip if a human model (face/hair > 0.8%) AND clothing (> 3%) are present
            if face_hair_ratio < 0.008 or clothes_ratio < 0.03:
                return image_bytes

            # Keep ONLY clothes pixels (with tiny 3px dilation) on clean neutral studio gray/white
            mask_pil = Image.fromarray((clothes_mask.astype(np.uint8) * 255), mode="L")
            mask_pil = mask_pil.filter(ImageFilter.MaxFilter(5))
            # Hard-zero any face/hair pixels so no chin/neck bleeds in
            face_hair_np = (cat == CLASS_FACE_SKIN) | (cat == CLASS_HAIR)
            mask_np = np.asarray(mask_pil, dtype=np.uint8).copy()
            mask_np[face_hair_np] = 0

            bg = np.full_like(np_rgb, 245, dtype=np.uint8)
            alpha = (mask_np.astype(np.float32) / 255.0)[..., None]
            isolated = np.clip(alpha * np_rgb.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32), 0, 255).astype(np.uint8)

            # Tightly crop around the garment bounding box with 10% padding
            ys, xs = np.where(mask_np > 127)
            if len(ys) > 0 and len(xs) > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
                pad_y = max(16, int((y1 - y0) * 0.10))
                pad_x = max(16, int((x1 - x0) * 0.10))
                y0, y1 = max(0, y0 - pad_y), min(orig_h, y1 + pad_y)
                x0, x1 = max(0, x0 - pad_x), min(orig_w, x1 + pad_x)
                isolated = isolated[y0:y1, x0:x1]

            out_buf = io.BytesIO()
            Image.fromarray(isolated, mode="RGB").save(out_buf, format="PNG")
            logger.info(
                "Auto-isolated garment from model photo (face_hair=%.1f%%, clothes=%.1f%% -> cropped %dx%d)",
                face_hair_ratio * 100.0,
                clothes_ratio * 100.0,
                isolated.shape[1],
                isolated.shape[0],
            )
            return out_buf.getvalue()
        except Exception as exc:
            logger.warning("Reference garment isolation skipped: %s", exc)
            return image_bytes
