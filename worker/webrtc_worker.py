#!/usr/bin/env python3
"""
Milestone 2 & 3 — LiveKit WebRTC GPU Worker (JoyOmniRuntime + Face/Bg Lock).

Real-time streaming pipeline (100% ephemeral in GPU VRAM, zero disk writes):
  LiveKit Cloud WebRTC (UDP, 5 Mbps H.264 MAINTAIN_RESOLUTION, no simulcast)
    -> Async Ingest Loop (resizes incoming camera frames to target 720p)
    -> JoyOmniV2VStreamingSession (FP8 30 FPS chunked GPU pipeline, raw RGB out)
    -> TorsoMaskBlender (Apache 2.0 <2ms GPU Face & Background Lock in VRAM)
    -> LiveKit Return Track (paced smoothly at 30 FPS, zero TCP proxy bottleneck!)

Can run in two ways:
  1. In-process (Production RunPod): `api/main.py` loads `JoyAIEngine` +
     `TorsoMaskBlender` ONCE at startup and spawns `LiveVTONWorker.run()` as an
     `asyncio.Task` per session — zero 3-minute model reload!
  2. Standalone CLI subprocess (Local Mac passthrough dry-run):
     `python -m worker.webrtc_worker --url ... --token ... --room ... --mode passthrough`
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import importlib.util
import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from worker.garment_prep import GarmentPreparer, upgrade_weak_prompt
from worker.joyai_engine import (
    JoyAIConfig,
    JoyAIEngine,
    JoyAIStreamingHandle,
    validate_positive_prompt,
)
from worker.torso_mask import ALL_GARMENT_CATEGORIES, GarmentCategory, MaskConfig, TorsoMaskBlender
from worker.video_enhancer import EnhancerConfig, VideoEnhancer

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("fitme.vton.webrtc_worker")


@dataclass(frozen=True)
class WorkerOptions:
    livekit_url: str
    worker_token: str
    room_name: str
    garment_prompt: str
    garment_id: Optional[str] = None
    garment_category: GarmentCategory = "upper_body"
    reference_image_bytes: Optional[bytes] = None
    back_reference_image_bytes: Optional[bytes] = None
    width: int = 1248
    height: int = 720
    target_fps: int = 30
    max_seconds: int = 25
    mode: str = "joyai"
    enable_mask: bool = False
    enable_enhancer: bool = True
    enhance_prompt: bool = False


class HardwareCodecBridge:
    """
    Single-process zero-copy NVDEC / NVENC, DLPack & pinned-CUDA DMA helper
    for RTX 5090 (32 GB) / L40S (48 GB).

    High-Fidelity WebRTC Publish Profile:
      - H.264 High Profile, 6-8 Mbps (default 7 Mbps), BT.709 full color range
      - MAINTAIN_RESOLUTION, 0 B-frames, GOP 30-60, no simulcast, audio=False
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 30,
        bitrate_bps: int = int(os.getenv("VTON_PUBLISH_BITRATE_BPS", "7000000")),
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.bitrate_bps = bitrate_bps
        self.color_range = "bt709-full"
        self.h264_profile = "high"
        self.gop_size = min(60, max(30, fps))
        self.bframes = 0
        self.audio_enabled = False
        self.has_pynv = importlib.util.find_spec("PyNvVideoCodec") is not None

    @staticmethod
    def detect_zero_copy_capabilities() -> dict[str, bool]:
        """Inspect single-process zero-copy readiness (PyNvVideoCodec, DLPack, CUDA, TensorRT)."""
        cuda_ok = bool(torch is not None and torch.cuda.is_available())
        dlpack_ok = bool(torch is not None and hasattr(torch, "from_dlpack"))
        pynv_ok = importlib.util.find_spec("PyNvVideoCodec") is not None
        trt_ok = False
        if importlib.util.find_spec("onnxruntime") is not None:
            try:
                import onnxruntime as ort  # type: ignore

                trt_ok = "TensorrtExecutionProvider" in ort.get_available_providers()
            except Exception:
                trt_ok = False
        return {
            "pynvcodec_available": pynv_ok,
            "dlpack_supported": dlpack_ok,
            "cuda_available": cuda_ok,
            "trt_available": trt_ok,
            "single_process_pipeline": True,
        }

    @staticmethod
    def gstreamer_pipeline_spec(
        width: int,
        height: int,
        fps: int = 30,
        bitrate_kbps: int = 7000,
        gop_size: Optional[int] = None,
    ) -> str:
        """
        Reference GStreamer NVDEC -> NVENC zero-latency H.264 High Profile pipeline string
        (6-8 Mbps, BT.709 full color range, GOP 30-60, 0 B-frames, audio disabled).
        """
        gop = min(60, max(30, gop_size or fps))
        return (
            f"nvh264dec ! video/x-raw(memory:CUDAMemory),width={width},height={height},framerate={fps}/1,"
            f"colorimetry=bt709,range=full "
            f"! nvh264enc preset=low-latency-hq rc-mode=cbr bitrate={bitrate_kbps} "
            f"gop-size={gop} bframes=0 zerolatency=true "
            f"! video/x-h264,profile=high"
        )

    def build_publish_options(self, force_h264: Optional[bool] = None) -> Any:
        """
        Build LiveKit `TrackPublishOptions` locked to high-fidelity video-only parameters:
        H.264, 7 Mbps (6-8 Mbps), MAINTAIN_RESOLUTION, no simulcast, target FPS.
        """
        from livekit import rtc

        use_h264 = (os.getenv("VTON_FORCE_H264", "1") == "1") if force_h264 is None else force_h264
        pub_kwargs: dict[str, Any] = {
            "source": rtc.TrackSource.SOURCE_CAMERA,
            "simulcast": False,
            "degradation_preference": rtc.DegradationPreference.MAINTAIN_RESOLUTION,
            "video_encoding": rtc.VideoEncoding(
                max_bitrate=self.bitrate_bps,
                max_framerate=self.fps,
            ),
        }
        if use_h264:
            pub_kwargs["video_codec"] = rtc.VideoCodec.H264
        return rtc.TrackPublishOptions(**pub_kwargs)

    @staticmethod
    def decode_nvdec_dlpack_hook(frame_or_capsule: Any) -> Optional[Any]:
        """
        Zero-copy NVDEC -> PyTorch DLPack hook for RTX 5090 / L40S benchmarks.
        Accepts any object implementing `__dlpack__` (e.g. PyNvVideoCodec DecodedFrame).
        """
        if torch is None or frame_or_capsule is None or not hasattr(frame_or_capsule, "__dlpack__"):
            return None
        return torch.from_dlpack(frame_or_capsule)

    @staticmethod
    def rgb_hwc_to_cuda_nchw(rgb_hwc: np.ndarray) -> Any:
        """Upload RGB (H, W, 3) uint8 to CUDA (1, 3, H, W) uint8 without per-frame cudaHostAlloc stalls."""
        assert torch is not None
        cpu_t = torch.from_numpy(np.ascontiguousarray(rgb_hwc))
        gpu_hwc = cpu_t.to("cuda", non_blocking=True)
        return gpu_hwc.permute(2, 0, 1).unsqueeze(0).contiguous()

    @staticmethod
    def cuda_nchw_to_rgba_bytes(rgb_nchw: Any) -> bytes:
        """Convert CUDA (1, 3, H, W) uint8 tensor to tightly packed RGBA bytes for LiveKit."""
        assert torch is not None
        hwc = rgb_nchw.squeeze(0).permute(1, 2, 0).contiguous()
        alpha = torch.full((hwc.shape[0], hwc.shape[1], 1), 255, dtype=torch.uint8, device=hwc.device)
        rgba = torch.cat((hwc, alpha), dim=2).contiguous()
        return rgba.to("cpu", non_blocking=False).numpy().tobytes()

    @staticmethod
    def rgb_hwc_to_rgba_bytes(rgb_hwc: np.ndarray) -> bytes:
        """Fast RGBA packing (uses OpenCV C++ SIMD when available)."""
        try:
            import cv2  # type: ignore

            return cv2.cvtColor(np.ascontiguousarray(rgb_hwc), cv2.COLOR_RGB2RGBA).tobytes()
        except ImportError:
            h, w, _ = rgb_hwc.shape
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = rgb_hwc
            rgba[:, :, 3] = 255
            return rgba.tobytes()


class SceneCutDetector:
    """
    Smart scene-cut & walk-out detector (<0.1 ms/frame on 16x-strided thumbnails).

    Triggers a sliding-window KV cache reset ONLY on:
      1. Major scene cut (huge global histogram + luminance jump — e.g. camera switch
         or room lighting swap), NEVER on normal torso turns / 180-degree spins.
      2. Walk-out & re-entry (user completely exits frame for >= `walkout_frames`
         consecutive frames and walks back in).
    """

    def __init__(
        self,
        hist_threshold: float = 0.75,
        mad_threshold: float = 55.0,
        walkout_frames: int = 24,
        min_reset_interval_s: float = 3.0,
        confirm_frames: int = 1,
        enable_face_walkout: bool = True,
    ) -> None:
        self.hist_threshold = hist_threshold
        self.mad_threshold = mad_threshold
        self.walkout_frames = walkout_frames
        self.min_reset_interval_s = min_reset_interval_s
        self.confirm_frames = max(1, int(confirm_frames))
        self.enable_face_walkout = bool(enable_face_walkout)
        self._prev_thumb: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._cut_streak: int = 0
        self._seen_user: bool = False
        self._absent_streak: int = 0
        self._walked_out: bool = False
        self._last_reset_at: float = 0.0

    def reset(self) -> None:
        self._prev_thumb = None
        self._prev_hist = None
        self._cut_streak = 0
        self._seen_user = False
        self._absent_streak = 0
        self._walked_out = False

    @staticmethod
    def _color_hist(thumb: np.ndarray) -> np.ndarray:
        """Compute fast 16-bin normalized per-channel RGB histogram (48 floats)."""
        bins = (thumb >> 4).reshape(-1, 3)
        n = max(1, bins.shape[0])
        h_r = np.bincount(bins[:, 0], minlength=16).astype(np.float32) / n
        h_g = np.bincount(bins[:, 1], minlength=16).astype(np.float32) / n
        h_b = np.bincount(bins[:, 2], minlength=16).astype(np.float32) / n
        return np.concatenate((h_r, h_g, h_b))

    def update(
        self,
        frame_rgb: np.ndarray,
        face_present: Optional[bool] = None,
        now: Optional[float] = None,
    ) -> tuple[bool, str]:
        """
        Inspect the current un-mirrored camera frame.
        Returns `(should_reset, reason)` where reason is "", "scene_cut", or "walkout_reentry".
        """
        ts = time.monotonic() if now is None else now
        step_y = max(1, frame_rgb.shape[0] // 24)
        step_x = max(1, frame_rgb.shape[1] // 32)
        thumb = frame_rgb[::step_y, ::step_x]
        hist = self._color_hist(thumb)

        reason = ""
        # 1. Walk-out & re-entry check (disabled in live worker when head can be temporarily
        #    cropped at top of frame — prevents false mid-session resets!)
        if self.enable_face_walkout and face_present is not None:
            if face_present:
                if self._walked_out and (ts - self._last_reset_at) >= self.min_reset_interval_s:
                    reason = "walkout_reentry"
                    self._last_reset_at = ts
                self._seen_user = True
                self._absent_streak = 0
                self._walked_out = False
            elif self._seen_user:
                self._absent_streak += 1
                if self._absent_streak >= self.walkout_frames:
                    self._walked_out = True

        # 2. Major scene-cut check (requires BOTH global color-histogram shift AND pixel MAD jump
        #    for `confirm_frames` consecutive frames so 1-frame ceiling glare never resets KV!)
        if not reason and self._prev_thumb is not None and self._prev_hist is not None:
            if thumb.shape == self._prev_thumb.shape:
                hist_dist = float(np.abs(hist - self._prev_hist).sum()) / 3.0
                global_mad = float(
                    np.abs(thumb.astype(np.int16) - self._prev_thumb.astype(np.int16)).mean()
                )
                if (
                    hist_dist >= self.hist_threshold
                    and global_mad >= self.mad_threshold
                    and (ts - self._last_reset_at) >= self.min_reset_interval_s
                ):
                    self._cut_streak += 1
                    if self._cut_streak >= self.confirm_frames:
                        reason = "scene_cut"
                        self._last_reset_at = ts
                        self._cut_streak = 0
                        self._prev_thumb = thumb.copy()
                        self._prev_hist = hist
                    # Keep pre-cut anchor while confirming streak so frame 2 compares to pre-cut scene
                    return (bool(reason), reason)
                self._cut_streak = 0

        self._prev_thumb = thumb.copy()
        self._prev_hist = hist
        return (bool(reason), reason)


class LiveVTONWorker:
    """
    Single-process Async LiveKit room participant running:
      WebRTC Video Ingest (un-mirrored, audio=False)
        -> Pre-Enhance (gentle auto-exposure + CLAHE) + Smart Scene-Cut Detector
        -> JoyAI 1.1 FP8 (SageAttention/FA4 + Permanent Global Attention Sink)
        -> Post-Enhance (VAE Luminance/WB Lock + AMD CAS)
        -> Apache 2.0 Face+Hair-Only Lock + EMA Temporal Smoothing (CPU SIMD or 2nd CUDA Stream)
        -> High-Fidelity WebRTC Publish (H.264 High Profile, 6-8 Mbps, BT.709, MAINTAIN_RESOLUTION)
    """

    def __init__(
        self,
        opts: WorkerOptions,
        shared_engine: Optional[JoyAIEngine] = None,
        shared_mask_blender: Optional[TorsoMaskBlender] = None,
        shared_enhancer: Optional[VideoEnhancer] = None,
        shared_garment_preparer: Optional[GarmentPreparer] = None,
    ) -> None:
        self.opts = opts
        self._owns_engine = shared_engine is None
        self.engine = shared_engine or JoyAIEngine(
            JoyAIConfig(
                mode=opts.mode,
                width=opts.width,
                height=opts.height,
                target_fps=opts.target_fps,
            )
        )
        self.mask_blender = shared_mask_blender or TorsoMaskBlender(MaskConfig())
        self.enhancer = shared_enhancer or VideoEnhancer(EnhancerConfig(enabled=opts.enable_enhancer))
        self.garment_preparer = shared_garment_preparer
        self.codec_bridge = HardwareCodecBridge(opts.width, opts.height, opts.target_fps)
        # Hardened live SceneCutDetector: never triggers on cropped heads or 1-frame ceiling glare!
        self.scene_cut_detector = SceneCutDetector(
            hist_threshold=float(os.getenv("VTON_SCENECUT_HIST_THRESH", "0.95")),
            mad_threshold=float(os.getenv("VTON_SCENECUT_MAD_THRESH", "75.0")),
            confirm_frames=int(os.getenv("VTON_SCENECUT_CONFIRM_FRAMES", "2")),
            enable_face_walkout=os.getenv("VTON_ENABLE_FACE_WALKOUT", "0") == "1",
        )

        self._category: GarmentCategory = opts.garment_category
        self._enable_mask: bool = opts.enable_mask
        self._enable_enhancer: bool = opts.enable_enhancer
        self._enhance_prompt: bool = opts.enhance_prompt
        self._active_garment_id: Optional[str] = opts.garment_id
        self._active_ref_bytes: Optional[bytes] = opts.reference_image_bytes
        self._active_back_ref_bytes: Optional[bytes] = opts.back_reference_image_bytes
        self._active_prompt: str = validate_positive_prompt(
            upgrade_weak_prompt(
                opts.garment_prompt,
                category=opts.garment_category,
                has_ref=opts.reference_image_bytes is not None,
            )
        )

        self._session_handle: Optional[JoyAIStreamingHandle] = None
        self._session_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._session_started_at: Optional[float] = None
        self._ingest_task: Optional[asyncio.Task[None]] = None
        self._feeder_task: Optional[asyncio.Task[None]] = None
        self._publish_task: Optional[asyncio.Task[None]] = None
        # Size-1 drop-oldest latest-frame slot (prevents growing frame queues & latency drift)
        self._latest_frame_rgb: Optional[np.ndarray] = None
        self._latest_frame_event = asyncio.Event()
        self._dropped_frames: int = 0
        # Keep 2 chunks inflight so JoyAI's temporal Causal VAE never starves or jumps across dropped frames!
        self._max_inflight_chunks: int = int(os.getenv("VTON_MAX_INFLIGHT_CHUNKS", "2"))
        self._room: Any = None
        self._video_source: Any = None
        self._mask_stream: Any = None
        self._last_enhancer_ms: float = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    async def _create_or_reset_handle(self) -> None:
        async with self._session_lock:
            old = self._session_handle
            self._session_handle = None
            if old is not None:
                await asyncio.to_thread(old.close)
            self.mask_blender.reset_temporal_state()
            self.scene_cut_detector.reset()

            ref_bytes = self._active_ref_bytes
            back_ref_bytes = self._active_back_ref_bytes
            can_isolate = self.mask_blender.backend in ("mediapipe-tflite", "onnxruntime-gpu")
            if ref_bytes is not None and can_isolate:
                ref_bytes = await asyncio.to_thread(
                    self.mask_blender.isolate_garment_from_reference,
                    ref_bytes,
                    self._category,
                )
            if back_ref_bytes is not None and can_isolate:
                back_ref_bytes = await asyncio.to_thread(
                    self.mask_blender.isolate_garment_from_reference,
                    back_ref_bytes,
                    self._category,
                )
            self._session_handle = await asyncio.to_thread(
                self.engine.create_session,
                self._active_prompt,
                self.opts.width,
                self.opts.height,
                ref_bytes,
                back_ref_bytes,
            )

    async def run(self) -> None:
        from livekit import rtc

        if not self.engine.is_loaded:
            await asyncio.to_thread(self.engine.load)
        # Always load mask_blender once on GPU for zero-cost Reference Garment Isolation
        # (stripping catalog model faces/sunglasses even when per-frame Face+Hair Lock is OFF!)
        if self.engine.is_gpu_mode and self.mask_blender.backend == "uninitialized":
            await asyncio.to_thread(self.mask_blender.load)

        await self._create_or_reset_handle()

        room = rtc.Room()
        self._room = room

        @room.on("track_subscribed")
        def on_track_subscribed(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ) -> None:
            _ = publication
            # Strictly video-only (audio=False)
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                logger.info("Subscribed to user camera track from %s", participant.identity)
                if self._session_started_at is None:
                    self._session_started_at = time.monotonic()
                if self._ingest_task and not self._ingest_task.done():
                    self._ingest_task.cancel()
                self._ingest_task = asyncio.create_task(self._ingest_video_stream(track))

        @room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
            logger.info("User %s disconnected — ending ephemeral VTON session.", participant.identity)
            self._stop_event.set()

        @room.on("data_received")
        def on_data_received(packet: rtc.DataPacket) -> None:
            asyncio.create_task(self._handle_control_message(packet.data))

        @room.on("disconnected")
        def on_disconnected() -> None:
            self._stop_event.set()

        logger.info("Connecting worker to LiveKit room=%s (%s)...", self.opts.room_name, self.opts.livekit_url)
        await room.connect(self.opts.livekit_url, self.opts.worker_token)
        logger.info("Connected to LiveKit room=%s as %s", self.opts.room_name, room.local_participant.identity)

        # High-Fidelity WebRTC Publish (H.264 High Profile, 7 Mbps, BT.709, MAINTAIN_RESOLUTION, no simulcast, audio=False)
        self._video_source = rtc.VideoSource(self.opts.width, self.opts.height)
        local_track = rtc.LocalVideoTrack.create_video_track("vton-output", self._video_source)
        pub_opts = self.codec_bridge.build_publish_options()
        await room.local_participant.publish_track(local_track, pub_opts)
        logger.info(
            "Published VTON return track (%dx%d @ %d FPS, %d bps, %s, audio=False)",
            self.opts.width,
            self.opts.height,
            self.opts.target_fps,
            self.codec_bridge.bitrate_bps,
            self.codec_bridge.color_range,
        )

        self._feeder_task = asyncio.create_task(self._joyai_feeder_loop())
        self._publish_task = asyncio.create_task(self._publish_output_loop())
        timer_task = asyncio.create_task(self._session_timer_watchdog())

        try:
            await self._stop_event.wait()
        finally:
            timer_task.cancel()
            for task in (self._ingest_task, self._feeder_task, self._publish_task):
                if task and not task.done():
                    task.cancel()
            if self._session_handle is not None:
                await asyncio.to_thread(self._session_handle.close)
                self._session_handle = None
            self.mask_blender.reset_temporal_state()
            await room.disconnect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(
                "Ephemeral VTON session closed and GPU VRAM purged (dropped_stale_frames=%d).",
                self._dropped_frames,
            )

    async def _session_timer_watchdog(self) -> None:
        """Enforce max_seconds try-on duration (and 60s idle timeout if user never joins)."""
        idle_deadline = time.monotonic() + 60.0
        while not self._stop_event.is_set():
            now = time.monotonic()
            if self._session_started_at is None:
                if now >= idle_deadline:
                    logger.info("No user video received within 60s; shutting down idle worker.")
                    self._stop_event.set()
                    return
            else:
                elapsed = now - self._session_started_at
                if elapsed >= self.opts.max_seconds:
                    logger.info("Session timer expired (%ds); ending VTON stream.", self.opts.max_seconds)
                    await self._publish_telemetry(
                        fps=0.0, inference_ms=0.0, mask_ms=0.0, remaining_s=0.0, status="expired"
                    )
                    self._stop_event.set()
                    return
            await asyncio.sleep(0.25)

    @staticmethod
    def _decode_b64_image(raw_b64: Optional[str]) -> Optional[bytes]:
        if not raw_b64:
            return None
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        return base64.b64decode(raw_b64)

    async def _handle_control_message(self, raw_bytes: bytes) -> None:
        """
        Handle atomic garment switches & live toggles over LiveKit DataChannel.

        Atomic garment switch packet schema:
          {
            "type": "switch_garment",
            "garment_id": "...",               # optional cached preset ID (<100 ms switch!)
            "prompt": "...",                   # positive-only garment prompt
            "category": "upper_body",          # optional garment category
            "reference_image_b64": "...",      # optional front garment photo
            "back_reference_image_b64": "...", # optional back garment photo (180-deg recall)
            "enhance": false                   # false = pre-tuned prompt; true = VLM enhance
          }
        """
        try:
            msg = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            return

        msg_type = msg.get("type")
        if msg_type == "switch_garment":
            t_switch = time.perf_counter()
            garment_id = msg.get("garment_id")
            prompt = msg.get("prompt")
            category = msg.get("category", self._category)
            ref_b64 = msg.get("reference_image_b64")
            back_ref_b64 = msg.get("back_reference_image_b64")
            enhance = bool(msg.get("enhance", False))

            try:
                new_ref_bytes = self._active_ref_bytes
                new_back_ref_bytes = self._active_back_ref_bytes
                resolved_prompt = prompt if prompt else self._active_prompt

                # Fast <100 ms preset cache lookup by garment_id when no inline upload overrides it
                cached_preset = (
                    self.garment_preparer.get_cached(garment_id)
                    if (garment_id and self.garment_preparer is not None)
                    else None
                )
                if cached_preset is not None and not ref_b64:
                    new_ref_bytes = cached_preset.cutout_png_bytes
                    new_back_ref_bytes = cached_preset.back_cutout_png_bytes
                    if not prompt:
                        resolved_prompt = cached_preset.positive_prompt
                    if msg.get("category") is None or category == "auto":
                        category = cached_preset.garment_category

                if ref_b64:
                    new_ref_bytes = self._decode_b64_image(ref_b64)
                elif msg.get("clear_reference"):
                    new_ref_bytes = None
                    new_back_ref_bytes = None

                if back_ref_b64:
                    new_back_ref_bytes = self._decode_b64_image(back_ref_b64)
                elif msg.get("clear_back_reference"):
                    new_back_ref_bytes = None

                if category == "auto" and new_ref_bytes is not None and self.garment_preparer is not None:
                    category, auto_prompt = await self.garment_preparer.auto_classify_and_prompt(
                        new_ref_bytes,
                        fallback_category="upper_body",
                        fallback_prompt=prompt or None,
                    )
                    if not prompt:
                        resolved_prompt = auto_prompt

                if enhance and new_ref_bytes is not None and self.garment_preparer is not None:
                    resolved_prompt = await self.garment_preparer.generate_positive_prompt(
                        new_ref_bytes,
                        fallback_prompt=resolved_prompt,
                        garment_category=category,
                    )

                # Auto-upgrade weak generic prompts (e.g. "try on this garment") into rich
                # category-aware universal prompts so JoyAI never reverts or drapes like a bib.
                resolved_prompt = upgrade_weak_prompt(
                    resolved_prompt,
                    category=category,
                    has_ref=new_ref_bytes is not None,
                )

                # Atomic state commit before resetting JoyAI streaming handle once
                self._active_garment_id = garment_id or self._active_garment_id
                self._active_prompt = validate_positive_prompt(resolved_prompt)
                if category in ALL_GARMENT_CATEGORIES:
                    self._category = category  # type: ignore[assignment]
                self._active_ref_bytes = new_ref_bytes
                self._active_back_ref_bytes = new_back_ref_bytes
                self._enhance_prompt = enhance

                await self._create_or_reset_handle()
                switch_ms = (time.perf_counter() - t_switch) * 1000.0
                logger.info(
                    "Atomic garment switch in %.1f ms -> garment_id=%s, category=%s, has_ref=%s, has_back=%s, enhance=%s",
                    switch_ms,
                    self._active_garment_id,
                    self._category,
                    self._active_ref_bytes is not None,
                    self._active_back_ref_bytes is not None,
                    self._enhance_prompt,
                )
                await self._publish_telemetry(
                    fps=0.0,
                    inference_ms=0.0,
                    mask_ms=0.0,
                    remaining_s=self._remaining_seconds(),
                    status="garment_switched",
                )
            except Exception as exc:
                logger.warning("Rejected switch_garment command: %s", exc)
        elif msg_type == "toggle_mask":
            self._enable_mask = bool(msg.get("enabled", True))
            if not self._enable_mask:
                self.mask_blender.reset_temporal_state()
            logger.info("Face+Hair Lock toggled -> %s", self._enable_mask)
        elif msg_type == "toggle_enhancer":
            self._enable_enhancer = bool(msg.get("enabled", True))
            logger.info("Bright/CAS Video Enhancer toggled -> %s", self._enable_enhancer)
        elif msg_type == "stop_session":
            self._stop_event.set()

    def _remaining_seconds(self) -> float:
        if self._session_started_at is None:
            return float(self.opts.max_seconds)
        return max(0.0, self.opts.max_seconds - (time.monotonic() - self._session_started_at))

    async def _publish_telemetry(
        self,
        fps: float,
        inference_ms: float,
        mask_ms: float,
        remaining_s: float,
        status: str = "streaming",
    ) -> None:
        if self._room is None:
            return
        payload = json.dumps(
            {
                "type": "telemetry",
                "status": status,
                "mode": self.opts.mode,
                "fps": round(fps, 1),
                "inference_ms": round(inference_ms, 2),
                "mask_ms": round(mask_ms, 2),
                "enhancer_ms": round(self._last_enhancer_ms, 2),
                "enhancer_enabled": self._enable_enhancer,
                "remaining_seconds": round(remaining_s, 1),
                "mask_backend": self.mask_blender.backend if self._enable_mask else "disabled",
                "face_visible": (
                    self.mask_blender.last_face_hair_ratio > 0.002
                    if self._enable_mask and self.mask_blender.backend not in ("uninitialized", "noop")
                    else True
                ),
                "sink_pinned": bool(self._session_handle and self._session_handle.global_sink_pinned),
                "has_back_ref": bool(self._session_handle and self._session_handle.has_back_ref),
                "scene_cut_resets": (
                    self._session_handle.scene_cut_reset_count if self._session_handle else 0
                ),
            }
        ).encode("utf-8")
        try:
            await self._room.local_participant.publish_data(payload, reliable=False, topic="vton_control")
        except Exception:
            pass

    def _resize_rgba_to_rgb(self, rgba_bytes: memoryview, src_w: int, src_h: int) -> np.ndarray:
        """Convert LiveKit RGBA buffer to contiguous (H, W, 3) uint8 RGB at target resolution."""
        arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape((src_h, src_w, 4))
        rgb = np.ascontiguousarray(arr[:, :, :3])
        if src_w == self.opts.width and src_h == self.opts.height:
            return rgb
        img = Image.fromarray(rgb, mode="RGB").resize(
            (self.opts.width, self.opts.height), Image.Resampling.BILINEAR
        )
        return np.asarray(img, dtype=np.uint8)

    def _submit_latest_frame(self, rgb_hwc: np.ndarray) -> None:
        """Store freshest un-mirrored camera frame in size-1 slot, dropping any stale frame."""
        if self._latest_frame_rgb is not None:
            self._dropped_frames += 1
        self._latest_frame_rgb = rgb_hwc
        self._latest_frame_event.set()

    async def _ingest_video_stream(self, track: Any) -> None:
        """
        Non-blocking LiveKit camera drain (strictly un-mirrored, logo-safe ingest).
        Always overwrites the size-1 latest-frame slot so stale frames are dropped
        immediately instead of queuing up latency.
        """
        from livekit import rtc

        stream = rtc.VideoStream(track)
        try:
            async for event in stream:
                if self._stop_event.is_set():
                    break
                frame: rtc.VideoFrame = event.frame
                rgba_frame = frame.convert(rtc.VideoBufferType.RGBA)
                rgb_hwc = self._resize_rgba_to_rgb(rgba_frame.data, rgba_frame.width, rgba_frame.height)
                self._submit_latest_frame(rgb_hwc)
        except asyncio.CancelledError:
            pass
        finally:
            await stream.aclose()

    async def _joyai_feeder_loop(self) -> None:
        """
        Decoupled feeder that pulls only the freshest frame from the size-1 slot,
        checks smart scene-cut / walk-out detection (resetting KV cache ONLY on major
        scene cuts while preserving the pinned garment attention sink), applies gentle
        input pre-enhancement, and submits to JoyAI whenever inflight_chunks <= max.
        """
        try:
            while not self._stop_event.is_set():
                await self._latest_frame_event.wait()
                if self._stop_event.is_set():
                    break

                handle = self._session_handle
                if handle is None:
                    self._latest_frame_event.clear()
                    await asyncio.sleep(0.01)
                    continue

                # Backpressure guard: drop oldest frames while GPU pipeline is busy
                if handle.inflight_chunks() > self._max_inflight_chunks:
                    await asyncio.sleep(0.005)
                    continue

                rgb_hwc = self._latest_frame_rgb
                self._latest_frame_rgb = None
                self._latest_frame_event.clear()
                if rgb_hwc is not None:
                    # Smart scene-cut / walk-out detection (never fires on normal turns!)
                    face_present = (
                        self.mask_blender.last_face_hair_ratio > 0.004
                        if self._enable_mask and self.mask_blender.backend not in ("uninitialized", "noop")
                        else None
                    )
                    should_reset, reason = self.scene_cut_detector.update(
                        rgb_hwc, face_present=face_present
                    )
                    if should_reset:
                        logger.info("Detected %s — resetting JoyAI sliding-window KV cache.", reason)
                        self.mask_blender.reset_temporal_state()
                        await asyncio.to_thread(handle.reset_kv_on_scene_cut)

                    if self._enable_enhancer:
                        rgb_hwc = await asyncio.to_thread(self.enhancer.pre_enhance_input, rgb_hwc)

                    await asyncio.to_thread(handle.push_frame, rgb_hwc)
        except asyncio.CancelledError:
            pass

    def _apply_face_bg_lock(
        self,
        edited_rgb: np.ndarray,
        orig_rgb: Optional[np.ndarray],
    ) -> tuple[bytes, float]:
        """
        Post-process JoyAI frame inside the single GPU worker process:
          1. Optional VideoEnhancer (VAE Luminance/WB Lock + AMD CAS, <1 ms GPU / <5 ms CPU).
          2. Apache 2.0 Face+Hair-Only Lock with EMA temporal smoothing (`0.7 * raw + 0.3 * prev`):
             - MediaPipe TFLite: CPU + OpenCV SIMD (~6-8 ms), ZERO CUDA default-stream stalls!
             - ONNXRuntime-GPU / TensorRT FP16: Dedicated 2nd CUDA stream (<1.5 ms in VRAM!).
        Returns tightly packed RGBA bytes + mask latency in ms.
        """
        mask_active = (
            self._enable_mask
            and orig_rgb is not None
            and self.mask_blender.backend not in ("uninitialized", "noop")
        )

        # Pure-VRAM 2nd CUDA stream path when ONNXRuntime-GPU / TensorRT FP16 is active
        if (
            mask_active
            and self.mask_blender.backend == "onnxruntime-gpu"
            and self.engine.is_gpu_mode
            and torch is not None
            and torch.cuda.is_available()
        ):
            t0 = time.perf_counter()
            if self._mask_stream is None:
                self._mask_stream = torch.cuda.Stream()
            with torch.cuda.stream(self._mask_stream):
                orig_gpu = self.codec_bridge.rgb_hwc_to_cuda_nchw(orig_rgb)
                edited_gpu = self.codec_bridge.rgb_hwc_to_cuda_nchw(edited_rgb)
                if self._enable_enhancer:
                    t_enh = time.perf_counter()
                    edited_gpu = self.enhancer.enhance_output_gpu(edited_gpu, orig_gpu)
                    self._last_enhancer_ms = (time.perf_counter() - t_enh) * 1000.0
                else:
                    self._last_enhancer_ms = 0.0
                mask_gpu = self.mask_blender.compute_torso_mask_gpu(orig_gpu, category=self._category)
                final_gpu = self.mask_blender.blend_gpu(orig_gpu, edited_gpu, mask_gpu)
                rgba_bytes = self.codec_bridge.cuda_nchw_to_rgba_bytes(final_gpu)
            self._mask_stream.synchronize()
            mask_ms = (time.perf_counter() - t0) * 1000.0
            return rgba_bytes, mask_ms

        # Enhancer path:
        #   - On full-VRAM GPUs (LOW_VRAM=0, e.g. RTX PRO 6000 / H100 / B200): run FULL GPU
        #     Torso-Excluded Luma/WB Lock + Highlight-Safe Shadow Lift + AMD CAS in <1 ms VRAM!
        #   - On LOW_VRAM=1 GPUs (where PCIe offloading can stall CUDA streams): run the ~0.25 ms
        #     uint8 CPU LUT (Torso-Excluded Luma/WB + Shadow Lift, zero float32 CAS vCPU stall!).
        if self._enable_enhancer:
            if (
                self.engine.is_gpu_mode
                and not self.engine.config.low_vram
                and torch is not None
                and torch.cuda.is_available()
            ):
                t_enh = time.perf_counter()
                if self._mask_stream is None:
                    self._mask_stream = torch.cuda.Stream()
                with torch.cuda.stream(self._mask_stream):
                    edited_gpu = self.codec_bridge.rgb_hwc_to_cuda_nchw(edited_rgb)
                    orig_gpu = self.codec_bridge.rgb_hwc_to_cuda_nchw(orig_rgb) if orig_rgb is not None else None
                    enh_gpu = self.enhancer.enhance_output_gpu(edited_gpu, orig_gpu)
                    edited_rgb = enh_gpu.squeeze(0).permute(1, 2, 0).contiguous().to("cpu").numpy()
                self._mask_stream.synchronize()
                self._last_enhancer_ms = (time.perf_counter() - t_enh) * 1000.0
            else:
                edited_rgb, enh_ms = self.enhancer.enhance_output(edited_rgb, orig_rgb, run_cas=False)
                self._last_enhancer_ms = enh_ms
        else:
            self._last_enhancer_ms = 0.0

        if not mask_active:
            return self.codec_bridge.rgb_hwc_to_rgba_bytes(edited_rgb), 0.0

        t0 = time.perf_counter()
        if self.mask_blender.backend == "mediapipe-tflite":
            # Exact-frame motion-guarded mask (NEVER stamps a stale async mask onto a moving face!)
            blended_rgb = self.mask_blender.blend_frame_cpu(
                orig_rgb, edited_rgb, category=self._category
            )
            rgba_bytes = self.codec_bridge.rgb_hwc_to_rgba_bytes(blended_rgb)
            mask_ms = (time.perf_counter() - t0) * 1000.0
            return rgba_bytes, mask_ms

        return self.codec_bridge.rgb_hwc_to_rgba_bytes(edited_rgb), 0.0

    async def _publish_output_loop(self) -> None:
        """Drain completed JoyAI chunks, apply Enhancer + Face+Hair Lock, and pace smoothly."""
        from livekit import rtc

        frame_interval = 1.0 / max(1, self.opts.target_fps)
        last_telemetry = time.monotonic()
        window_start = time.monotonic()
        frames_in_window = 0

        try:
            while not self._stop_event.is_set():
                handle = self._session_handle
                if handle is None:
                    await asyncio.sleep(0.02)
                    continue

                chunk = await asyncio.to_thread(handle.wait_chunk, 0.05)
                if chunk is None:
                    continue

                n = len(chunk.edited_frames)
                per_frame_inf_ms = chunk.elapsed_ms / max(1, n)

                for idx, edited_rgb in enumerate(chunk.edited_frames):
                    if self._stop_event.is_set():
                        break
                    t_frame = time.monotonic()
                    orig_rgb = chunk.orig_frames[idx] if idx < len(chunk.orig_frames) else None

                    rgba_bytes, mask_ms = await asyncio.to_thread(
                        self._apply_face_bg_lock, edited_rgb, orig_rgb
                    )
                    out_frame = rtc.VideoFrame(
                        self.opts.width, self.opts.height, rtc.VideoBufferType.RGBA, rgba_bytes
                    )
                    self._video_source.capture_frame(out_frame)
                    frames_in_window += 1

                    # Pace multi-frame chunks smoothly at target_fps (e.g., 30 FPS = 33.3ms)
                    if n > 1 and idx < n - 1:
                        spent = time.monotonic() - t_frame
                        wait_s = frame_interval - spent
                        if wait_s > 0.002:
                            await asyncio.sleep(wait_s)

                    now = time.monotonic()
                    if now - last_telemetry >= 0.5:
                        elapsed_win = max(1e-3, now - window_start)
                        fps = frames_in_window / elapsed_win
                        frames_in_window = 0
                        window_start = now
                        last_telemetry = now
                        await self._publish_telemetry(
                            fps=fps,
                            inference_ms=per_frame_inf_ms,
                            mask_ms=mask_ms,
                            remaining_s=self._remaining_seconds(),
                        )
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Fatal error in _publish_output_loop")
            self._stop_event.set()


def parse_args() -> WorkerOptions:
    parser = argparse.ArgumentParser(description="FitMe Real-Time Live VTON WebRTC Worker")
    parser.add_argument("--url", default=os.getenv("LIVEKIT_URL", ""), help="LiveKit WebSocket URL")
    parser.add_argument("--token", required=True, help="Worker LiveKit JWT")
    parser.add_argument("--room", required=True, help="LiveKit room name")
    parser.add_argument(
        "--prompt",
        default="Tailored beige wool bomber jacket with matte finish and structured collar",
        help="Positive-only garment description prompt",
    )
    parser.add_argument(
        "--category",
        choices=ALL_GARMENT_CATEGORIES,
        default="upper_body",
    )
    parser.add_argument("--width", type=int, default=int(os.getenv("VTON_DEFAULT_WIDTH", "1248")))
    parser.add_argument("--height", type=int, default=int(os.getenv("VTON_DEFAULT_HEIGHT", "720")))
    parser.add_argument("--fps", type=int, default=int(os.getenv("VTON_TARGET_FPS", "30")))
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=int(os.getenv("VTON_SESSION_MAX_SECONDS", "25")),
    )
    parser.add_argument(
        "--mode",
        choices=("joyai", "passthrough"),
        default=os.getenv("VTON_WORKER_MODE", "joyai"),
    )
    parser.add_argument("--no-mask", action="store_true", help="Disable Face+Hair Lock mask")
    parser.add_argument("--no-enhancer", action="store_true", help="Disable Bright/CAS video enhancer")
    args = parser.parse_args()

    if not args.url:
        parser.error("--url or LIVEKIT_URL is required.")

    return WorkerOptions(
        livekit_url=args.url,
        worker_token=args.token,
        room_name=args.room,
        garment_prompt=validate_positive_prompt(args.prompt),
        garment_category=args.category,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        max_seconds=args.max_seconds,
        mode=args.mode,
        enable_mask=not args.no_mask,
        enable_enhancer=not args.no_enhancer,
    )


def main() -> int:
    opts = parse_args()
    worker = LiveVTONWorker(opts)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, worker.request_stop)
        except NotImplementedError:
            pass

    try:
        loop.run_until_complete(worker.run())
    finally:
        loop.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
