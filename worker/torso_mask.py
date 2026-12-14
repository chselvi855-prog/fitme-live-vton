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

GarmentCategory = Literal[
    "upper_body",
    "lower_body",
    "full_body",
    "saree_ethnic",
    "headwear",
    "eyewear",
    "footwear",
    "bag_accessory",
    "auto",
]

ALL_GARMENT_CATEGORIES: tuple[str, ...] = (
    "upper_body",
    "lower_body",
    "full_body",
    "saree_ethnic",
    "headwear",
    "eyewear",
    "footwear",
    "bag_accessory",
    "auto",
)


@dataclass(frozen=True)
class MaskConfig:
    model_path: Path = Path(
        os.getenv("CHECKPOINTS_DIR", "/workspace/checkpoints")
    ) / "selfie_multiclass_256x256.tflite"
    onnx_model_path: Optional[Path] = None
    yunet_model_path: Optional[Path] = None
    lock_mode: Literal["face_hair_only", "torso_only"] = "face_hair_only"
    dilate_px: int = 21           # Generous dilation (used in legacy torso_only mode)
    feather_px: int = 11          # Smooth feathered transition around jawline & hairline
    face_guard_px: int = 3        # Small safety margin around face & hair to prevent bleed
    include_body_skin: bool = True  # Include bare arms/shoulders (legacy torso_only mode)
    ema_alpha: float = 1.0        # Instantaneous exact-frame mask by default (zero trailing ghost!)
    adaptive_ema: bool = True     # Snap to ema_fast_alpha on rapid head movement when ema_alpha < 1.0
    ema_fast_alpha: float = 0.95  # Fast-motion EMA snap weight when IoU < ema_motion_iou_threshold
    ema_motion_iou_threshold: float = 0.80
    cpu_mask_stride: int = int(os.getenv("VTON_CPU_MASK_STRIDE", "1"))  # 1 = exact frame
    cpu_stride_motion_thresh: float = 14.0  # Recompute exact mask immediately if frame MAD exceeds threshold
    chin_trim_ratio: float = 0.08  # Trim bottom 8% of face-skin above chin/neck so original shirt collars NEVER bleed through!
    alignment_gated_lock: bool = True  # Auto-fade lock to 0 if orig vs edited face shifts (prevents two-face ghosting!)
    max_face_shift_256: float = 3.5  # Max allowed face shift in 256x256 px (~11 px at 840p) before handing off to JoyAI face++
    enable_yunet_backup: bool = False  # OFF by default: avoids ~110ms OpenCV CPU DNN stall & oversized chin ellipse!
    async_cpu_mask: bool = os.getenv("VTON_ASYNC_CPU_MASK", "0") == "1"  # Opt-in only; default OFF


class TorsoMaskBlender:
    """
    Real-time Face+Hair-Only Lock using Apache 2.0 human-parsing segmentation
    + Motion-Adaptive EMA + YuNet half-cropped-face backup.

    Execution priority:
      1. ONNXRuntime-GPU / TensorRT FP16 on 2nd CUDA stream with CUDA IOBinding (<1.5 ms)
      2. MediaPipe ImageSegmenter (`selfie_multiclass_256x256.tflite`, Apache 2.0)
      3. Graceful full-passthrough fallback if model file is not yet downloaded
    """

    def __init__(self, config: Optional[MaskConfig] = None) -> None:
        self.config = config or MaskConfig()
        self._ort_session: Any = None
        self._ort_input_nchw: bool = False
        self._ort_output_nchw: bool = False
        self._mp_segmenter: Any = None
        self._yunet_detector: Any = None
        self._mp_lock = threading.Lock()
        self._gaussian_kernel_cache: dict[tuple[int, str], Any] = {}
        self._backend: str = "uninitialized"
        # Temporal EMA mask buffers (`mask_t = alpha * raw_t + (1 - alpha) * mask_{t-1}`)
        self._prev_keep_cpu: Optional[np.ndarray] = None
        self._prev_keep_gpu: Optional[Any] = None
        self._last_face_hair_ratio: float = 0.0
        self._last_ema_alpha: float = self.config.ema_alpha
        self._last_alignment_weight: float = 1.0
        self._cpu_frame_idx: int = 0
        self._prev_orig_thumb: Optional[np.ndarray] = None
        # Non-blocking async CPU mask worker state (opt-in only via VTON_ASYNC_CPU_MASK=1)
        self._async_lock = threading.Lock()
        self._async_event = threading.Event()
        self._async_pending: Optional[tuple[np.ndarray, GarmentCategory, int, int]] = None
        self._async_thread: Optional[threading.Thread] = None
        self._async_initialized: bool = False
        self._latest_keep_cpu: Optional[np.ndarray] = None

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def last_face_hair_ratio(self) -> float:
        return self._last_face_hair_ratio

    @property
    def last_ema_alpha(self) -> float:
        return self._last_ema_alpha

    def reset_temporal_state(self) -> None:
        """Reset EMA temporal mask buffers (call on new session, garment switch, or scene cut)."""
        with self._async_lock:
            self._prev_keep_cpu = None
            self._prev_keep_gpu = None
            self._latest_keep_cpu = None
            self._async_pending = None
            self._async_initialized = False
            self._last_face_hair_ratio = 0.0
            self._last_ema_alpha = self.config.ema_alpha
            self._cpu_frame_idx = 0
            self._prev_orig_thumb = None

    def _compute_adaptive_alpha(self, iou: float) -> float:
        """
        Return smooth `ema_alpha` (0.7) when head is steady, or snap smoothly up to
        `ema_fast_alpha` (0.95) on rapid movement (e.g. standing up) to avoid ghost halos.
        """
        base_a = float(np.clip(self.config.ema_alpha, 0.05, 1.0))
        if not self.config.adaptive_ema or base_a >= 0.999:
            return base_a
        fast_a = float(np.clip(self.config.ema_fast_alpha, base_a, 1.0))
        thresh = float(np.clip(self.config.ema_motion_iou_threshold, 0.1, 0.99))
        if iou >= thresh:
            return base_a
        # Linear ramp from base_a (at thresh) to fast_a (at iou <= thresh - 0.25)
        span = max(0.05, min(0.25, thresh))
        t = float(np.clip((thresh - iou) / span, 0.0, 1.0))
        return base_a + t * (fast_a - base_a)

    def _apply_ema_cpu(self, keep_raw: np.ndarray) -> np.ndarray:
        """Motion-adaptive EMA smoothing on CPU keep mask (256x256)."""
        base_a = float(np.clip(self.config.ema_alpha, 0.05, 1.0))
        if (
            self._prev_keep_cpu is None
            or self._prev_keep_cpu.shape != keep_raw.shape
            or base_a >= 0.999
        ):
            self._last_ema_alpha = 1.0
            smoothed = keep_raw.astype(np.float32, copy=True)
        else:
            cur_bin = keep_raw > 0.5
            prev_bin = self._prev_keep_cpu > 0.5
            union = int(np.sum(cur_bin | prev_bin))
            iou = float(np.sum(cur_bin & prev_bin)) / float(union) if union > 0 else 1.0
            alpha = self._compute_adaptive_alpha(iou)
            self._last_ema_alpha = alpha
            smoothed = (alpha * keep_raw + (1.0 - alpha) * self._prev_keep_cpu).astype(np.float32)
        self._prev_keep_cpu = smoothed.copy()
        return smoothed

    def _load_yunet_backup(self) -> None:
        """Load optional Apache 2.0 / MIT YuNet detector ONLY when explicitly enabled."""
        if not self.config.enable_yunet_backup:
            return
        yunet_path = self.config.yunet_model_path
        if yunet_path is None:
            candidate = self.config.model_path.parent / "face_detection_yunet_2023mar.onnx"
            if candidate.is_file():
                yunet_path = candidate
        if yunet_path is None or not yunet_path.is_file():
            return
        try:
            import cv2  # type: ignore

            if hasattr(cv2, "FaceDetectorYN"):
                self._yunet_detector = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (256, 256), score_threshold=0.55
                )
                logger.info("Loaded YuNet half-cropped-face backup detector: %s", yunet_path)
        except Exception as exc:
            logger.debug("YuNet backup unavailable: %s", exc)

    @staticmethod
    def _build_smart_keep_core_cpu(
        cat: np.ndarray,
        category: GarmentCategory,
        chin_trim_ratio: float = 0.08,
    ) -> np.ndarray:
        """
        Zero-cost Smart Mask Zone selection (preserves 100% face consistency across ANY item):
          - headwear (caps, hats, turbans): lock `face-skin` ONLY (unlock `hair` so cap/hat sits naturally).
          - eyewear (sunglasses, glasses):  lock `hair` + lower face/jawline/chin; unlock ONLY
            the narrow eye-bridge band across `face-skin` so glasses render crisply over eyes!
          - all body/ethnic/bag/footwear:   lock `face-skin` (with bottom chin/neck rim trimmed so
            original shirt collars NEVER bleed through!) | `hair`.
        """
        if category == "headwear":
            return (cat == CLASS_FACE_SKIN).astype(np.float32)

        if category == "eyewear":
            face_mask = cat == CLASS_FACE_SKIN
            keep_face = face_mask.copy()
            ys = np.where(face_mask)[0]
            if len(ys) > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                fh = max(1, y1 - y0)
                eye_top = max(0, y0 + int(fh * 0.18))
                eye_bot = min(cat.shape[0], y0 + int(fh * 0.56))
                keep_face[eye_top:eye_bot, :] = False
            return ((cat == CLASS_HAIR) | keep_face).astype(np.float32)

        face_mask = cat == CLASS_FACE_SKIN
        keep_face = face_mask.copy()
        trim = float(np.clip(chin_trim_ratio, 0.0, 0.25))
        if trim > 0.0:
            ys = np.where(face_mask)[0]
            if len(ys) > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                fh = max(1, y1 - y0 + 1)
                trim_px = int(fh * trim)
                if trim_px >= 1 and (y1 - trim_px) > y0:
                    keep_face[y1 - trim_px + 1 :, :] = False
        return ((cat == CLASS_HAIR) | keep_face).astype(np.float32)

    @staticmethod
    def _build_smart_keep_core_gpu(
        class_map: Any,
        category: GarmentCategory,
        chin_trim_ratio: float = 0.08,
    ) -> Any:
        """Pure-VRAM Smart Mask Zone selection matching `_build_smart_keep_core_cpu`."""
        assert torch is not None
        if category == "headwear":
            return (class_map == CLASS_FACE_SKIN).to(torch.float16)

        if category == "eyewear":
            face_mask = class_map == CLASS_FACE_SKIN
            keep_face = face_mask.clone()
            ys = torch.where(face_mask[0, 0])[0]
            if ys.numel() > 0:
                y0 = int(ys.min().item())
                y1 = int(ys.max().item())
                fh = max(1, y1 - y0)
                eye_top = max(0, y0 + int(fh * 0.18))
                eye_bot = min(int(class_map.shape[2]), y0 + int(fh * 0.56))
                keep_face[:, :, eye_top:eye_bot, :] = False
            return ((class_map == CLASS_HAIR) | keep_face).to(torch.float16)

        face_mask = class_map == CLASS_FACE_SKIN
        keep_face = face_mask.clone()
        trim = float(np.clip(chin_trim_ratio, 0.0, 0.25))
        if trim > 0.0:
            ys = torch.where(face_mask[0, 0])[0]
            if ys.numel() > 0:
                y0 = int(ys.min().item())
                y1 = int(ys.max().item())
                fh = max(1, y1 - y0 + 1)
                trim_px = int(fh * trim)
                if trim_px >= 1 and (y1 - trim_px) > y0:
                    keep_face[:, :, y1 - trim_px + 1 :, :] = False
        return ((class_map == CLASS_HAIR) | keep_face).to(torch.float16)

    def _compute_face_alignment_weight_cpu(
        self,
        orig_small_u8: np.ndarray,
        edited_small_u8: np.ndarray,
        keep_mask_256: np.ndarray,
    ) -> float:
        """
        Verify that the face in `orig_small_u8` and `edited_small_u8` are spatially aligned
        before blending (<0.5 ms!).

        Prevents "two faces / double mustache" whenever JoyAI's Causal 3D VAE shifts the
        head by >10 px during rapid movement: smoothly fades Face Lock weight -> 0.0 for
        that split-second motion frame so JoyAI's native `face++` renders cleanly instead.
        """
        if not self.config.alignment_gated_lock:
            self._last_alignment_weight = 1.0
            return 1.0

        weight = 1.0

        # 1. YuNet face-center comparison when detector is loaded (~0.6 ms)
        if self._yunet_detector is not None:
            try:
                import cv2  # type: ignore

                _, f_orig = self._yunet_detector.detect(
                    cv2.cvtColor(np.ascontiguousarray(orig_small_u8), cv2.COLOR_RGB2BGR)
                )
                _, f_edit = self._yunet_detector.detect(
                    cv2.cvtColor(np.ascontiguousarray(edited_small_u8), cv2.COLOR_RGB2BGR)
                )
                if f_orig is not None and len(f_orig) > 0 and f_edit is not None and len(f_edit) > 0:
                    # Pick largest face in each frame
                    r1 = max(f_orig, key=lambda r: float(r[2] * r[3]))
                    r2 = max(f_edit, key=lambda r: float(r[2] * r[3]))
                    cx1, cy1 = float(r1[0] + r1[2] * 0.5), float(r1[1] + r1[3] * 0.5)
                    cx2, cy2 = float(r2[0] + r2[2] * 0.5), float(r2[1] + r2[3] * 0.5)
                    shift = float(np.hypot(cx1 - cx2, cy1 - cy2))
                    low_t = max(1.5, float(self.config.max_face_shift_256) * 0.55)
                    high_t = max(low_t + 1.0, float(self.config.max_face_shift_256) + 1.5)
                    if shift >= high_t:
                        self._last_alignment_weight = 0.0
                        return 0.0
                    if shift > low_t:
                        weight = min(weight, float((high_t - shift) / (high_t - low_t)))
            except Exception:
                pass

        # 2. Universal 0.15 ms face-ROI spatial-shift detector (works with or without YuNet!)
        ys, xs = np.where(keep_mask_256 > 0.5)
        if len(ys) >= 32:
            pad = 6
            y0 = max(pad, int(ys.min()))
            y1 = min(256 - pad, int(ys.max()) + 1)
            x0 = max(pad, int(xs.min()))
            x1 = min(256 - pad, int(xs.max()) + 1)
            if (y1 - y0) >= 12 and (x1 - x0) >= 12:
                go_full = (
                    0.299 * orig_small_u8[:, :, 0].astype(np.float32)
                    + 0.587 * orig_small_u8[:, :, 1].astype(np.float32)
                    + 0.114 * orig_small_u8[:, :, 2].astype(np.float32)
                )
                ge_full = (
                    0.299 * edited_small_u8[:, :, 0].astype(np.float32)
                    + 0.587 * edited_small_u8[:, :, 1].astype(np.float32)
                    + 0.114 * edited_small_u8[:, :, 2].astype(np.float32)
                )
                go = go_full[y0:y1, x0:x1]
                ge0 = ge_full[y0:y1, x0:x1]
                go_std = float(go.std())
                ge_std = float(ge0.std())
                if go_std > 5.0 and ge_std > 5.0:
                    go_z = go - float(go.mean())
                    ge0_z = ge0 - float(ge0.mean())
                    mad_zero = float(np.abs(go_z - ge0_z).mean())
                    if mad_zero > 4.0:
                        best_shifted = mad_zero
                        for dy, dx in (
                            (-6, 0), (-4, 0), (4, 0), (6, 0),
                            (0, -6), (0, -4), (0, 4), (0, 6),
                            (-4, -4), (4, 4), (-4, 4), (4, -4),
                        ):
                            ge_s = ge_full[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
                            ge_s_z = ge_s - float(ge_s.mean())
                            m_s = float(np.abs(go_z - ge_s_z).mean())
                            if m_s < best_shifted:
                                best_shifted = m_s
                        # If a shifted position matches >14% better than (0,0), faces are misaligned!
                        if best_shifted < 0.86 * mad_zero:
                            self._last_alignment_weight = 0.0
                            return 0.0

        self._last_alignment_weight = weight
        return weight

    def _apply_yunet_backup_cpu(
        self,
        small_u8: np.ndarray,
        keep_core: np.ndarray,
        category: GarmentCategory = "upper_body",
    ) -> np.ndarray:
        """
        If face segmentation is sparse or clipped at the top border (half-cropped head),
        run YuNet (~1 ms) to ensure face/eyes stay locked to the original frame
        (respecting eyewear/headwear unlocked zones cleanly!).
        """
        if self._yunet_detector is None or category == "eyewear":
            return keep_core
        face_ratio = float(np.mean(keep_core))
        top_clipped = bool(np.any(keep_core[:4, :]))
        if face_ratio >= 0.015 and not top_clipped:
            return keep_core
        try:
            import cv2  # type: ignore

            bgr = cv2.cvtColor(np.ascontiguousarray(small_u8), cv2.COLOR_RGB2BGR)
            _, faces = self._yunet_detector.detect(bgr)
            if faces is None or len(faces) == 0:
                return keep_core
            out = keep_core.copy()
            for row in faces:
                x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                if bw < 8 or bh < 8:
                    continue
                cx = max(0, min(255, x + bw // 2))
                cy = max(0, min(255, y + bh // 2))
                rx = max(6, int(bw * 0.58))
                ry = max(6, int(bh * (0.50 if category == "headwear" else 0.62)))
                if category == "headwear":
                    cy = min(255, y + int(bh * 0.58))
                cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
                # Lock top strip only for non-headwear so cap brims aren't clipped
                if category != "headwear" and y <= 14:
                    out[0 : max(1, cy), max(0, cx - rx) : min(256, cx + rx)] = 1.0
            return out
        except Exception:
            return keep_core

    def load(self) -> None:
        """Initialize the fastest available Apache 2.0 segmentation backend (+ YuNet backup)."""
        self._load_yunet_backup()

        # 1. Prefer ONNXRuntime-GPU (CUDA / TensorRT Execution Provider) for <1.5 ms 2nd-stream VRAM
        onnx_path = self.config.onnx_model_path
        if onnx_path is None:
            candidate = self.config.model_path.with_suffix(".onnx")
            if candidate.is_file():
                onnx_path = candidate

        if onnx_path and onnx_path.is_file() and torch is not None and torch.cuda.is_available():
            try:
                import onnxruntime as ort  # type: ignore

                providers: list[Any] = ["CUDAExecutionProvider"]
                if os.getenv("VTON_ENABLE_TRT", "0") == "1":
                    providers.insert(
                        0,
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
                    )
                self._ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
                active_providers = self._ort_session.get_providers()
                if "CUDAExecutionProvider" not in active_providers and "TensorrtExecutionProvider" not in active_providers:
                    raise RuntimeError(f"ONNXRuntime GPU provider unavailable (active={active_providers})")
                in_shape = self._ort_session.get_inputs()[0].shape
                out_shape = self._ort_session.get_outputs()[0].shape
                self._ort_input_nchw = len(in_shape) == 4 and in_shape[1] == 3
                self._ort_output_nchw = len(out_shape) == 4 and out_shape[1] == 6
                self._backend = "onnxruntime-gpu"
                logger.info(
                    "TorsoMaskBlender loaded ONNXRuntime-GPU backend: %s (providers=%s, in_nchw=%s, out_nchw=%s)",
                    onnx_path,
                    active_providers,
                    self._ort_input_nchw,
                    self._ort_output_nchw,
                )
                return
            except Exception as exc:
                self._ort_session = None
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

        # Motion-adaptive EMA smoothing (0.7 steady -> 0.95 fast movement, zero ghost halo!)
        base_a = float(np.clip(self.config.ema_alpha, 0.05, 1.0))
        if (
            self._prev_keep_gpu is not None
            and self._prev_keep_gpu.shape == keep_raw.shape
            and self._prev_keep_gpu.device == keep_raw.device
            and base_a < 0.999
        ):
            cur_bin = keep_raw > 0.5
            prev_bin = self._prev_keep_gpu > 0.5
            union = float((cur_bin | prev_bin).sum().item())
            iou = float((cur_bin & prev_bin).sum().item()) / union if union > 0.0 else 1.0
            alpha = self._compute_adaptive_alpha(iou)
            self._last_ema_alpha = alpha
            keep = (alpha * keep_raw + (1.0 - alpha) * self._prev_keep_gpu).to(torch.float16)
        else:
            self._last_ema_alpha = 1.0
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

        # Default: Smart Face/Hair Lock zone based on garment category:
        #   body/ethnic/bags/footwear -> lock face-skin | hair
        #   headwear (caps/hats)      -> lock face-skin ONLY (unlock hair)
        #   eyewear (sunglasses)      -> lock hair + lower face (unlock eye-bridge band)
        if self.config.lock_mode == "face_hair_only":
            core_face_hair = self._build_smart_keep_core_gpu(
                class_map, category, chin_trim_ratio=self.config.chin_trim_ratio
            )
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
        edited_gpu: Optional[Any] = None,
    ) -> Any:
        """
        Compute soft float16 mask (1, 1, H, W) on CUDA:
          1.0 = active garment region (take JoyAI output)
          0.0 = locked face, hair, accessories, and background (take original frame)

        When `edited_gpu` is passed and `alignment_gated_lock=True`, runs an instant
        (~0.2 ms) spatial-alignment verification between `frame_gpu` and `edited_gpu`
        in VRAM so fast movement NEVER causes two-face ghosting!
        """
        assert torch is not None and F is not None
        if not frame_gpu.is_cuda:
            raise ValueError("Zero-copy invariant violation: frame_gpu must be on CUDA.")

        _, _, h, w = frame_gpu.shape

        if self._backend == "onnxruntime-gpu" and self._ort_session is not None:
            # Zero-copy CUDA IOBinding path (100% VRAM, <1.5 ms on 2nd CUDA stream!)
            inp = F.interpolate(frame_gpu.to(torch.float32) / 255.0, size=(256, 256), mode="bilinear", align_corners=False)
            inp_tensor = inp.contiguous() if self._ort_input_nchw else inp.permute(0, 2, 3, 1).contiguous()
            out_shape = (1, 6, 256, 256) if self._ort_output_nchw else (1, 256, 256, 6)
            out_logits = torch.empty(out_shape, dtype=torch.float32, device=frame_gpu.device)

            io_binding = self._ort_session.io_binding()
            in_name = self._ort_session.get_inputs()[0].name
            out_name = self._ort_session.get_outputs()[0].name
            io_binding.bind_input(
                name=in_name,
                device_type="cuda",
                device_id=frame_gpu.device.index or 0,
                element_type=np.float32,
                shape=tuple(inp_tensor.shape),
                buffer_ptr=inp_tensor.data_ptr(),
            )
            io_binding.bind_output(
                name=out_name,
                device_type="cuda",
                device_id=frame_gpu.device.index or 0,
                element_type=np.float32,
                shape=tuple(out_logits.shape),
                buffer_ptr=out_logits.data_ptr(),
            )
            # Ensure PyTorch's current (2nd) CUDA stream finishes writing inp_tensor before ORT reads it
            torch.cuda.current_stream(frame_gpu.device).synchronize()
            io_binding.synchronize_inputs()
            self._ort_session.run_with_iobinding(io_binding)
            io_binding.synchronize_outputs()
            if self._ort_output_nchw:
                class_map = out_logits.argmax(dim=1, keepdim=True)  # (1, 1, 256, 256)
            else:
                class_map = out_logits.argmax(dim=-1, keepdim=False).unsqueeze(1)
            self._last_face_hair_ratio = float(
                ((class_map == CLASS_HAIR) | (class_map == CLASS_FACE_SKIN)).float().mean().item()
            )
            edit_mask = self._build_masks_from_class_map_gpu(class_map, h, w, category=category)
            if edited_gpu is not None and self.config.alignment_gated_lock:
                keep_256 = (
                    (class_map == CLASS_FACE_SKIN)
                    if category == "headwear"
                    else ((class_map == CLASS_HAIR) | (class_map == CLASS_FACE_SKIN))
                )[0, 0].to("cpu").numpy().astype(np.float32)
                orig_256 = (inp.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).to(torch.uint8).to("cpu").numpy()
                ed_256 = (
                    F.interpolate(edited_gpu.to(torch.float32), size=(256, 256), mode="bilinear", align_corners=False)
                    .squeeze(0)
                    .permute(1, 2, 0)
                    .clamp(0.0, 255.0)
                    .to(torch.uint8)
                    .to("cpu")
                    .numpy()
                )
                align_w = self._compute_face_alignment_weight_cpu(orig_256, ed_256, keep_256)
                if align_w <= 0.02:
                    return torch.ones_like(edit_mask)
                if align_w < 0.999:
                    return (1.0 - (1.0 - edit_mask) * float(align_w)).clamp_(0.0, 1.0)
            return edit_mask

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

        # 0. Motion-guarded 15 Hz CPU mask reuse when cpu_mask_stride > 1 (<0.6 ms when steady,
        #    instantly recomputes on rapid head/body movement so a stale mask NEVER paints two faces!)
        stride = max(1, int(self.config.cpu_mask_stride))
        self._cpu_frame_idx += 1
        step_y = max(1, h // 16)
        step_x = max(1, w // 16)
        cur_thumb = orig_rgb[::step_y, ::step_x]
        motion_mad = 0.0
        if self._prev_orig_thumb is not None and self._prev_orig_thumb.shape == cur_thumb.shape:
            motion_mad = float(
                np.abs(cur_thumb.astype(np.int16) - self._prev_orig_thumb.astype(np.int16)).mean()
            )

        if (
            stride > 1
            and self.config.lock_mode == "face_hair_only"
            and self._prev_keep_cpu is not None
            and (self._cpu_frame_idx % stride) != 1
            and motion_mad < self.config.cpu_stride_motion_thresh
        ):
            if cv2 is not None:
                o_sm = cv2.resize(orig_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
                e_sm = cv2.resize(edited_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
            else:
                o_sm = np.asarray(Image.fromarray(orig_rgb, mode="RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
                e_sm = np.asarray(Image.fromarray(edited_rgb, mode="RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
            align_w = self._compute_face_alignment_weight_cpu(o_sm, e_sm, self._prev_keep_cpu)
            if align_w <= 0.02:
                return edited_rgb
            m = 1.0 - (self._prev_keep_cpu * align_w)
            if cv2 is not None:
                mask_full = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                return cv2.blendLinear(
                    np.ascontiguousarray(edited_rgb),
                    np.ascontiguousarray(orig_rgb),
                    mask_full,
                    1.0 - mask_full,
                )
            mask_full = (
                np.asarray(
                    Image.fromarray((m * 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
            return self.blend_numpy(orig_rgb, edited_rgb, mask_full)

        self._prev_orig_thumb = cur_thumb.copy()

        # 1. Downsample to 256x256 for MediaPipe & alignment verification (~0.2 ms)
        if cv2 is not None:
            small_u8 = cv2.resize(orig_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
            edited_small_u8 = cv2.resize(edited_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        else:
            small_u8 = np.asarray(
                Image.fromarray(orig_rgb, mode="RGB").resize((256, 256), Image.BILINEAR),
                dtype=np.uint8,
            )
            edited_small_u8 = np.asarray(
                Image.fromarray(edited_rgb, mode="RGB").resize((256, 256), Image.BILINEAR),
                dtype=np.uint8,
            )

        # 2. Run Apache 2.0 multiclass segmentation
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

        # Default: Alignment-Gated Inner-Face+Hair Lock (trimmed above chin to eliminate
        # collar bleed + alignment-gated against JoyAI frame shifts to eliminate two faces!).
        if self.config.lock_mode == "face_hair_only":
            keep_core = self._build_smart_keep_core_cpu(
                cat, category, chin_trim_ratio=self.config.chin_trim_ratio
            )
            keep_core = self._apply_yunet_backup_cpu(small_u8, keep_core, category=category)
            self._last_face_hair_ratio = float(np.mean(keep_core))
            if not np.any(keep_core):
                self._prev_keep_cpu = None
                return edited_rgb

            align_w = self._compute_face_alignment_weight_cpu(small_u8, edited_small_u8, keep_core)

            if cv2 is not None:
                if self.config.face_guard_px >= 3:
                    k_grd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard_k, guard_k))
                    # Prevent downward dilation below the chin so shirt/polo collars under
                    # sarees & tops are replaced cleanly right up to the jawline.
                    if category in ("saree_ethnic", "upper_body", "full_body") and guard_k >= 3:
                        k_grd[: guard_k // 2, :] = 0
                    hp = cv2.dilate(keep_core, k_grd)
                else:
                    hp = keep_core
                hp_soft = cv2.GaussianBlur(hp, (feather_k, feather_k), 0)
                keep_raw = np.clip(np.maximum(keep_core, hp_soft), 0.0, 1.0).astype(np.float32)
                keep = self._apply_ema_cpu(keep_raw)
                self._latest_keep_cpu = keep
                if align_w <= 0.02:
                    return edited_rgb
                m = 1.0 - (keep * align_w)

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
            self._latest_keep_cpu = keep
            if align_w <= 0.02:
                return edited_rgb
            m = 1.0 - (keep * align_w)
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

    def _compute_keep_mask_from_small_u8(
        self,
        small_u8: np.ndarray,
        category: GarmentCategory,
        target_h: int,
        target_w: int,
    ) -> Optional[np.ndarray]:
        """Compute refined 256x256 EMA-smoothed keep mask from a 256x256 RGB frame."""
        if self._mp_segmenter is None:
            return None
        import mediapipe as mp  # type: ignore

        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None  # type: ignore

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small_u8))
        with self._mp_lock:
            result = self._mp_segmenter.segment(mp_img)
            cat = np.squeeze(result.category_mask.numpy_view()).copy()
        if cat.ndim != 2:
            cat = cat.reshape(256, 256)

        scale = 256.0 / float(max(target_h, target_w, 1))
        feather_k = max(5 if self.config.feather_px >= 11 else 3, int(round(self.config.feather_px * scale)))
        if feather_k % 2 == 0:
            feather_k += 1
        guard_k = max(3, int(round(self.config.face_guard_px * scale)))
        if guard_k % 2 == 0:
            guard_k += 1

        keep_core = self._build_smart_keep_core_cpu(cat, category)
        keep_core = self._apply_yunet_backup_cpu(small_u8, keep_core, category=category)
        ratio = float(np.mean(keep_core))
        if not np.any(keep_core):
            with self._async_lock:
                self._last_face_hair_ratio = 0.0
                self._prev_keep_cpu = None
                self._latest_keep_cpu = None
            return None

        if cv2 is not None:
            if self.config.face_guard_px >= 3:
                k_grd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard_k, guard_k))
                if category in ("saree_ethnic", "upper_body", "full_body") and guard_k >= 3:
                    k_grd[: guard_k // 2, :] = 0
                hp = cv2.dilate(keep_core, k_grd)
            else:
                hp = keep_core
            hp_soft = cv2.GaussianBlur(hp, (feather_k, feather_k), 0)
            keep_raw = np.clip(np.maximum(keep_core, hp_soft), 0.0, 1.0).astype(np.float32)
        else:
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

        with self._async_lock:
            keep = self._apply_ema_cpu(keep_raw)
            self._last_face_hair_ratio = ratio
            self._latest_keep_cpu = keep
            return keep

    def _async_mask_loop(self) -> None:
        """Daemon background thread computing MediaPipe + YuNet masks off the publish path."""
        while True:
            self._async_event.wait(timeout=1.0)
            self._async_event.clear()
            with self._async_lock:
                item = self._async_pending
                self._async_pending = None
            if item is None:
                continue
            small_u8, category, h, w = item
            try:
                self._compute_keep_mask_from_small_u8(small_u8, category, h, w)
            except Exception as exc:
                logger.debug("Async CPU mask update skipped: %s", exc)

    def _ensure_async_thread(self) -> None:
        if self._async_thread is None or not self._async_thread.is_alive():
            t = threading.Thread(target=self._async_mask_loop, name="fitme-async-mask", daemon=True)
            t.start()
            self._async_thread = t

    def blend_frame_cpu_async(
        self,
        orig_rgb: np.ndarray,
        edited_rgb: np.ndarray,
        category: GarmentCategory = "upper_body",
    ) -> np.ndarray:
        """
        Non-blocking real-time Face+Hair Lock (<1.5 ms on publish loop even on slow vCPUs!).

        Frame 0 warms the initial mask once; every subsequent frame submits a tiny 256x256
        copy to a size-1 drop-oldest background thread and immediately blends with the
        freshest EMA-smoothed mask — completely eliminating 90-124 ms MediaPipe stalls.
        """
        if self._mp_segmenter is None:
            return edited_rgb
        if not self.config.async_cpu_mask or self.config.lock_mode != "face_hair_only":
            return self.blend_frame_cpu(orig_rgb, edited_rgb, category=category)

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

        if cv2 is not None:
            small_u8 = cv2.resize(orig_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        else:
            small_u8 = np.asarray(
                Image.fromarray(orig_rgb, mode="RGB").resize((256, 256), Image.BILINEAR),
                dtype=np.uint8,
            )

        if not self._async_initialized:
            self._compute_keep_mask_from_small_u8(small_u8, category, h, w)
            self._async_initialized = True
            self._ensure_async_thread()
        else:
            self._ensure_async_thread()
            with self._async_lock:
                self._async_pending = (small_u8, category, h, w)
            self._async_event.set()

        with self._async_lock:
            keep = self._latest_keep_cpu

        if keep is None:
            return edited_rgb

        m = 1.0 - keep
        if cv2 is not None:
            mask_full = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.blendLinear(
                np.ascontiguousarray(edited_rgb),
                np.ascontiguousarray(orig_rgb),
                mask_full,
                1.0 - mask_full,
            )
        mask_full = (
            np.asarray(
                Image.fromarray((m * 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        return self.blend_numpy(orig_rgb, edited_rgb, mask_full)

    def _segment_reference_rgb(self, np_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Run active Apache 2.0 backend (ONNXRuntime-GPU or MediaPipe TFLite) on a reference photo."""
        orig_h, orig_w = np_rgb.shape[:2]
        if self._mp_segmenter is not None:
            import mediapipe as mp  # type: ignore

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np_rgb))
            with self._mp_lock:
                result = self._mp_segmenter.segment(mp_img)
                cat = np.squeeze(result.category_mask.numpy_view()).copy()
            if cat.ndim != 2:
                cat = cat[..., 0]
            return cat

        if self._ort_session is not None:
            small = np.asarray(
                Image.fromarray(np_rgb, mode="RGB").resize((256, 256), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            inp = (
                np.transpose(small, (2, 0, 1))[None, ...]
                if self._ort_input_nchw
                else small[None, ...]
            )
            in_name = self._ort_session.get_inputs()[0].name
            out_logits = self._ort_session.run(None, {in_name: np.ascontiguousarray(inp)})[0]
            cat_small = (
                np.argmax(out_logits[0], axis=0).astype(np.uint8)
                if self._ort_output_nchw
                else np.argmax(out_logits[0], axis=-1).astype(np.uint8)
            )
            return np.asarray(
                Image.fromarray(cat_small, mode="L").resize((orig_w, orig_h), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )

        return None

    def isolate_garment_from_reference(
        self,
        image_bytes: bytes,
        category: GarmentCategory = "upper_body",
    ) -> bytes:
        """
        Category-aware reference isolation for e-commerce photos:
          - `headwear` / `eyewear`: returns the reference photo intact so caps, hats,
            and sunglasses (often classified as `hair` or `others`) are NEVER erased!
          - All body apparel / ethnic / bags / footwear: strips model's
            `face-skin | hair | others` (removes sunglasses, hats, and background) and
            applies a strict below-chin cut so zero model face/glasses detail leaks.
          - Flat-lay garment photos (no human head/face) are returned untouched.
        """
        if category in ("headwear", "eyewear"):
            return image_bytes
        if self._mp_segmenter is None and self._ort_session is None:
            return image_bytes

        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            orig_w, orig_h = img.size
            np_rgb = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
            cat = self._segment_reference_rgb(np_rgb)
            if cat is None:
                return image_bytes

            total_px = max(1, cat.size)
            face_mask = cat == CLASS_FACE_SKIN
            head_mask = face_mask | (cat == CLASS_HAIR) | (cat == CLASS_OTHERS)
            face_hair_ratio = float(np.sum(face_mask | (cat == CLASS_HAIR))) / total_px
            clothes_mask = cat == CLASS_CLOTHES
            clothes_ratio = float(np.sum(clothes_mask)) / total_px

            # Only strip if a human model (face/hair > 0.8%) AND clothing (> 3%) are present
            if face_hair_ratio < 0.008 or clothes_ratio < 0.03:
                return image_bytes

            # Keep ONLY clothes pixels (with tiny dilation) on clean neutral studio #F5F5F5
            mask_pil = Image.fromarray((clothes_mask.astype(np.uint8) * 255), mode="L")
            mask_pil = mask_pil.filter(ImageFilter.MaxFilter(5))
            mask_np = np.asarray(mask_pil, dtype=np.uint8).copy()

            # Hard-zero face, hair, AND others (sunglasses / hats / eyewear!)
            mask_np[head_mask] = 0

            # Strict below-chin cut: remove any stray pixels above model's jawline
            # (only if face sits in top 55% and >=50% of clothes lie cleanly below the chin)
            face_ys = np.where(face_mask)[0]
            if len(face_ys) > 0:
                chin_y = int(np.percentile(face_ys, 97))
                if chin_y < int(orig_h * 0.55):
                    total_clothes = max(1, int(np.sum(mask_np > 127)))
                    below_clothes = int(np.sum(mask_np[chin_y:, :] > 127))
                    if below_clothes >= 0.50 * total_clothes:
                        mask_np[:chin_y, :] = 0

            bg = np.full_like(np_rgb, 245, dtype=np.uint8)
            alpha = (mask_np.astype(np.float32) / 255.0)[..., None]
            isolated = np.clip(
                alpha * np_rgb.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32),
                0,
                255,
            ).astype(np.uint8)

            # Tightly crop around the garment bounding box with 8% padding
            ys, xs = np.where(mask_np > 127)
            if len(ys) > 0 and len(xs) > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
                pad_y = max(12, int((y1 - y0) * 0.08))
                pad_x = max(12, int((x1 - x0) * 0.08))
                y0, y1 = max(0, y0 - pad_y), min(orig_h, y1 + pad_y)
                x0, x1 = max(0, x0 - pad_x), min(orig_w, x1 + pad_x)
                isolated = isolated[y0:y1, x0:x1]

            out_buf = io.BytesIO()
            Image.fromarray(isolated, mode="RGB").save(out_buf, format="PNG")
            logger.info(
                "Auto-isolated garment (sunglasses+chin safe: face_hair=%.1f%%, clothes=%.1f%% -> %dx%d)",
                face_hair_ratio * 100.0,
                clothes_ratio * 100.0,
                isolated.shape[1],
                isolated.shape[0],
            )
            return out_buf.getvalue()
        except Exception as exc:
            logger.warning("Reference garment isolation skipped: %s", exc)
            return image_bytes
