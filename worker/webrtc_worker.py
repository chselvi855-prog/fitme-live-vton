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

from worker.joyai_engine import (
    JoyAIConfig,
    JoyAIEngine,
    JoyAIStreamingHandle,
    validate_positive_prompt,
)
from worker.torso_mask import GarmentCategory, MaskConfig, TorsoMaskBlender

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
    garment_category: GarmentCategory = "upper_body"
    reference_image_bytes: Optional[bytes] = None
    width: int = 1248
    height: int = 720
    target_fps: int = 30
    max_seconds: int = 30
    mode: str = "joyai"
    enable_mask: bool = True


class HardwareCodecBridge:
    """
    Zero-copy NVDEC / NVENC & pinned-CUDA DMA helper for L40S / RTX 5090.
    """

    def __init__(self, width: int, height: int, fps: int = 30, bitrate_bps: int = 5_000_000) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.bitrate_bps = bitrate_bps
        self.has_pynv = False

    @staticmethod
    def gstreamer_pipeline_spec(width: int, height: int, fps: int = 30, bitrate_kbps: int = 3500) -> str:
        """Reference GStreamer NVDEC -> NVENC zero-latency H.264 pipeline string."""
        return (
            f"nvh264dec ! video/x-raw(memory:CUDAMemory),width={width},height={height},framerate={fps}/1 "
            f"! nvh264enc preset=low-latency-hq rc-mode=cbr bitrate={bitrate_kbps} gop-size={fps} bframes=0 zerolatency=true "
            f"! video/x-h264,profile=constrained-baseline"
        )

    @staticmethod
    def rgb_hwc_to_cuda_nchw(rgb_hwc: np.ndarray) -> Any:
        """Upload RGB (H, W, 3) uint8 via pinned memory async DMA to CUDA (1, 3, H, W) uint8."""
        assert torch is not None
        cpu_t = torch.from_numpy(np.ascontiguousarray(rgb_hwc)).pin_memory()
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


class LiveVTONWorker:
    """
    Async LiveKit room participant running real-time JoyAI 1.1 FP8 + GPU Face/Bg Lock.
    Supports sharing a preloaded `JoyAIEngine` + `TorsoMaskBlender` in-process!
    """

    def __init__(
        self,
        opts: WorkerOptions,
        shared_engine: Optional[JoyAIEngine] = None,
        shared_mask_blender: Optional[TorsoMaskBlender] = None,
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
        self.codec_bridge = HardwareCodecBridge(opts.width, opts.height, opts.target_fps)

        self._category: GarmentCategory = opts.garment_category
        self._enable_mask: bool = opts.enable_mask
        self._active_prompt: str = opts.garment_prompt
        self._active_ref_bytes: Optional[bytes] = opts.reference_image_bytes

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
        self._max_inflight_chunks: int = int(os.getenv("VTON_MAX_INFLIGHT_CHUNKS", "2"))
        self._room: Any = None
        self._video_source: Any = None
        self._mask_stream: Any = None

    def request_stop(self) -> None:
        self._stop_event.set()

    async def _create_or_reset_handle(self) -> None:
        async with self._session_lock:
            old = self._session_handle
            self._session_handle = None
            if old is not None:
                await asyncio.to_thread(old.close)
            ref_bytes = self._active_ref_bytes
            if ref_bytes is not None and self.mask_blender.backend == "mediapipe-tflite":
                ref_bytes = await asyncio.to_thread(
                    self.mask_blender.isolate_garment_from_reference, ref_bytes
                )
            self._session_handle = await asyncio.to_thread(
                self.engine.create_session,
                self._active_prompt,
                self.opts.width,
                self.opts.height,
                ref_bytes,
            )

    async def run(self) -> None:
        from livekit import rtc

        if not self.engine.is_loaded:
            await asyncio.to_thread(self.engine.load)
        if self._enable_mask and self.engine.is_gpu_mode and self.mask_blender.backend == "uninitialized":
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

        # Publish return VTON video track (crisp 5 Mbps, MAINTAIN_RESOLUTION, no simulcast)
        self._video_source = rtc.VideoSource(self.opts.width, self.opts.height)
        local_track = rtc.LocalVideoTrack.create_video_track("vton-output", self._video_source)
        pub_kwargs: dict[str, Any] = {
            "source": rtc.TrackSource.SOURCE_CAMERA,
            "simulcast": False,
            "degradation_preference": rtc.DegradationPreference.MAINTAIN_RESOLUTION,
            "video_encoding": rtc.VideoEncoding(
                max_bitrate=5_000_000,
                max_framerate=self.opts.target_fps,
            ),
        }
        if os.getenv("VTON_FORCE_H264", "0") == "1":
            pub_kwargs["video_codec"] = rtc.VideoCodec.H264
        pub_opts = rtc.TrackPublishOptions(**pub_kwargs)
        await room.local_participant.publish_track(local_track, pub_opts)
        logger.info("Published VTON return track (%dx%d @ %d FPS)", self.opts.width, self.opts.height, self.opts.target_fps)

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

    async def _handle_control_message(self, raw_bytes: bytes) -> None:
        """Handle live garment switch & mask toggle commands over LiveKit Data Channel."""
        try:
            msg = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            return

        msg_type = msg.get("type")
        if msg_type == "switch_garment":
            prompt = msg.get("prompt", self._active_prompt)
            category = msg.get("category", self._category)
            ref_b64 = msg.get("reference_image_b64")
            try:
                self._active_prompt = validate_positive_prompt(prompt)
                if category in ("upper_body", "lower_body", "full_body"):
                    self._category = category
                if ref_b64:
                    # Strip optional data URL prefix (e.g. "data:image/png;base64,...")
                    if "," in ref_b64:
                        ref_b64 = ref_b64.split(",", 1)[1]
                    self._active_ref_bytes = base64.b64decode(ref_b64)
                elif msg.get("clear_reference"):
                    self._active_ref_bytes = None
                await self._create_or_reset_handle()
                logger.info(
                    "Switched garment live -> category=%s, has_ref=%s, prompt=%r",
                    self._category,
                    self._active_ref_bytes is not None,
                    self._active_prompt[:80],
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
            logger.info("Face & Background Lock toggled -> %s", self._enable_mask)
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
                "remaining_seconds": round(remaining_s, 1),
                "mask_backend": self.mask_blender.backend if self._enable_mask else "disabled",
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
        """Store freshest camera frame in size-1 slot, dropping any unconsumed older frame."""
        if self._latest_frame_rgb is not None:
            self._dropped_frames += 1
        self._latest_frame_rgb = rgb_hwc
        self._latest_frame_event.set()

    async def _ingest_video_stream(self, track: Any) -> None:
        """
        Non-blocking LiveKit camera drain.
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
        Decoupled feeder that pulls only the freshest frame from the size-1 slot
        and submits it to JoyAI whenever in-flight GPU chunks <= max_inflight_chunks.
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

                # Backpressure guard: if JoyAI's GPU pipeline already has max chunks in flight,
                # yield briefly while _ingest_video_stream keeps overwriting _latest_frame_rgb
                # with the newest frame (drop-oldest behavior).
                if handle.inflight_chunks() > self._max_inflight_chunks:
                    await asyncio.sleep(0.005)
                    continue

                rgb_hwc = self._latest_frame_rgb
                self._latest_frame_rgb = None
                self._latest_frame_event.clear()
                if rgb_hwc is not None:
                    await asyncio.to_thread(handle.push_frame, rgb_hwc)
        except asyncio.CancelledError:
            pass

    def _apply_face_bg_lock(
        self,
        edited_rgb: np.ndarray,
        orig_rgb: Optional[np.ndarray],
    ) -> tuple[bytes, float]:
        """
        Apply Apache 2.0 Face & Background Lock:
          final = M * edited + (1 - M) * original
        Returns tightly packed RGBA bytes + mask latency in ms.

        For MediaPipe TFLite (CPU XNNPACK), runs entirely on CPU + OpenCV SIMD (~5-8 ms)
        with ZERO CUDA calls so it never stalls behind JoyAI's concurrent 16B DiT chunks!
        For ONNXRuntime-GPU, uses a dedicated non-blocking CUDA stream.
        """
        if (
            not self._enable_mask
            or orig_rgb is None
            or self.mask_blender.backend in ("uninitialized", "noop")
        ):
            return self.codec_bridge.rgb_hwc_to_rgba_bytes(edited_rgb), 0.0

        t0 = time.perf_counter()

        # Fast zero-CUDA-contention path for MediaPipe TFLite (~5-8 ms, never blocks JoyAI GPU)
        if self.mask_blender.backend == "mediapipe-tflite":
            blended_rgb = self.mask_blender.blend_frame_cpu(
                orig_rgb, edited_rgb, category=self._category
            )
            rgba_bytes = self.codec_bridge.rgb_hwc_to_rgba_bytes(blended_rgb)
            mask_ms = (time.perf_counter() - t0) * 1000.0
            return rgba_bytes, mask_ms

        # Pure-VRAM path for ONNXRuntime-GPU (dedicated stream so it never syncs JoyAI's stream)
        if not self.engine.is_gpu_mode or torch is None or not torch.cuda.is_available():
            return self.codec_bridge.rgb_hwc_to_rgba_bytes(edited_rgb), 0.0

        if self._mask_stream is None:
            self._mask_stream = torch.cuda.Stream()
        with torch.cuda.stream(self._mask_stream):
            orig_gpu = self.codec_bridge.rgb_hwc_to_cuda_nchw(orig_rgb)
            edited_gpu = self.codec_bridge.rgb_hwc_to_cuda_nchw(edited_rgb)
            mask_gpu = self.mask_blender.compute_torso_mask_gpu(orig_gpu, category=self._category)
            final_gpu = self.mask_blender.blend_gpu(orig_gpu, edited_gpu, mask_gpu)
            rgba_bytes = self.codec_bridge.cuda_nchw_to_rgba_bytes(final_gpu)
        self._mask_stream.synchronize()
        mask_ms = (time.perf_counter() - t0) * 1000.0
        return rgba_bytes, mask_ms

    async def _publish_output_loop(self) -> None:
        """Drain completed JoyAI chunks, apply GPU Face/Bg Lock, and pace smoothly to LiveKit."""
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
        choices=("upper_body", "lower_body", "full_body"),
        default="upper_body",
    )
    parser.add_argument("--width", type=int, default=int(os.getenv("VTON_DEFAULT_WIDTH", "1248")))
    parser.add_argument("--height", type=int, default=int(os.getenv("VTON_DEFAULT_HEIGHT", "720")))
    parser.add_argument("--fps", type=int, default=int(os.getenv("VTON_TARGET_FPS", "30")))
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=int(os.getenv("VTON_SESSION_MAX_SECONDS", "30")),
    )
    parser.add_argument(
        "--mode",
        choices=("joyai", "passthrough"),
        default=os.getenv("VTON_WORKER_MODE", "joyai"),
    )
    parser.add_argument("--no-mask", action="store_true", help="Disable GPU face/background lock mask")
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
