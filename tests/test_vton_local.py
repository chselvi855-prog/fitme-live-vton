"""
Local verification suite for Milestones 1-3 (runs on Mac without GPU/RunPod credits).
"""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from worker.garment_prep import GarmentPreparer
from worker.joyai_engine import JoyAIConfig, JoyAIEngine, validate_positive_prompt
from worker.torso_mask import TorsoMaskBlender
from worker.webrtc_worker import HardwareCodecBridge


def test_positive_prompt_validation() -> None:
    ok = validate_positive_prompt("  Beige wool bomber jacket with matte finish  ")
    assert ok == "Beige wool bomber jacket with matte finish"

    for bad in (
        "Wear red jacket, don't change face",
        "Blue blazer, do not alter background",
        "Never modify hair or eyes",
        "try on this garment without changing face and background",
        "Green hoodie and keep face identical",
        "   ",
    ):
        with pytest.raises(ValueError):
            validate_positive_prompt(bad)


def test_torso_mask_blender_preserves_face_and_background() -> None:
    # Original frame = blue (0, 0, 200), JoyAI edited = red (220, 0, 0)
    orig = np.zeros((64, 64, 3), dtype=np.uint8)
    orig[:, :, 2] = 200
    edited = np.zeros((64, 64, 3), dtype=np.uint8)
    edited[:, :, 0] = 220

    # Mask = 1 in torso center, 0 on face (top) & background (edges)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[24:56, 16:48] = 1.0

    blended = TorsoMaskBlender.blend_numpy(orig, edited, mask)
    # Face/background pixels (M=0) must be 100% pixel-perfect identical to original
    assert np.array_equal(blended[0:20, :, :], orig[0:20, :, :])
    assert np.array_equal(blended[:, 0:12, :], orig[:, 0:12, :])
    # Torso pixels (M=1) must match JoyAI output
    assert np.array_equal(blended[24:56, 16:48, :], edited[24:56, 16:48, :])


def test_torso_mask_defaults_include_body_skin_and_generous_dilation() -> None:
    from worker.torso_mask import MaskConfig

    cfg = MaskConfig()
    assert cfg.lock_mode == "face_hair_only"
    assert cfg.include_body_skin is True
    assert cfg.dilate_px >= 21
    assert cfg.feather_px >= 11
    assert cfg.face_guard_px >= 3


def test_blend_frame_cpu_face_hair_only_lock_prevents_sleeve_and_waist_clipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    # Minimal mock mediapipe module so blend_frame_cpu runs cleanly on Mac without TFLite
    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _FakeSeg:
        def __init__(self, include_head: bool = True) -> None:
            self.include_head = include_head

        def segment(self, _img: object) -> object:
            # 256x256x1 class map:
            #   y=0..25   -> hair (1)
            #   y=25..60  -> face-skin (3)
            #   y=80..256 -> clothes (4) in center, PLUS missed side-turn sleeve as bg (0)
            #                on the left/right edges and earphone/collar as others (5)!
            cat = np.zeros((256, 256, 1), dtype=np.uint8)
            if self.include_head:
                cat[0:25, 80:176, 0] = 1     # hair
                cat[25:60, 80:176, 0] = 3    # face-skin
            cat[80:256, 80:176, 0] = 4       # clothes down to bottom edge (past 78%!)
            cat[100:160, 110:140, 0] = 5     # others (collar/earphone cord over chest)
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    blender = TorsoMaskBlender()
    blender._mp_segmenter = _FakeSeg(include_head=True)
    blender._backend = "mediapipe-tflite"

    orig = np.zeros((240, 320, 3), dtype=np.uint8)
    orig[:, :, 2] = 200  # blue original (old shirt + real face/hair)
    edited = np.zeros((240, 320, 3), dtype=np.uint8)
    edited[:, :, 0] = 220  # red VTON garment

    out = blender.blend_frame_cpu(orig, edited, category="upper_body")
    # Hair (top center) stays 100% pixel-locked to original (blue=200, red=0)
    assert int(out[10, 160, 2]) == 200 and int(out[10, 160, 0]) == 0
    # Face-skin (upper center) stays 100% pixel-locked to original (blue=200, red=0)
    assert int(out[38, 160, 2]) == 200 and int(out[38, 160, 0]) == 0
    # Lower torso / waist hem (y=225 > 78% of 240=187) takes 100% JoyAI garment (no waist bar!)
    assert int(out[225, 160, 0]) == 220 and int(out[225, 160, 2]) == 0
    # Side-turned sleeve missed by MediaPipe (class=0 background at x=20, y=140) MUST still take
    # 100% JoyAI output — NEVER clips back to the user's old shirt!
    assert int(out[140, 20, 0]) == 220 and int(out[140, 20, 2]) == 0
    # Chest accessory / earphone cord (class=5 others) also owned by JoyAI (no chest holes!)
    assert int(out[120, 160, 0]) == 220 and int(out[120, 160, 2]) == 0

    # Early exit when no face/hair is present in frame returns JoyAI output untouched
    blender._mp_segmenter = _FakeSeg(include_head=False)
    out_no_head = blender.blend_frame_cpu(orig, edited, category="upper_body")
    assert np.array_equal(out_no_head, edited)


def test_webrtc_worker_drop_oldest_frame_slot() -> None:
    from worker.webrtc_worker import LiveVTONWorker, WorkerOptions

    worker = LiveVTONWorker(
        WorkerOptions(
            livekit_url="wss://example.livekit.cloud",
            worker_token="dummy",
            room_name="room-1",
            garment_prompt="Tailored beige wool bomber jacket with matte finish",
            mode="passthrough",
        )
    )
    f1 = np.full((16, 16, 3), 10, dtype=np.uint8)
    f2 = np.full((16, 16, 3), 20, dtype=np.uint8)
    f3 = np.full((16, 16, 3), 30, dtype=np.uint8)

    worker._submit_latest_frame(f1)
    worker._submit_latest_frame(f2)
    worker._submit_latest_frame(f3)

    assert worker._dropped_frames == 2
    assert worker._latest_frame_rgb is not None
    assert int(worker._latest_frame_rgb[0, 0, 0]) == 30


def test_joyai_engine_passthrough_mode() -> None:
    engine = JoyAIEngine(JoyAIConfig(mode="passthrough"))
    engine.load()
    engine.reset_session("Structured charcoal wool overcoat with notch lapels")
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    out, latency_ms = engine.process_frame(frame)
    assert np.array_equal(out, frame)
    assert latency_ms >= 0.0

    # Verify new JoyAIStreamingHandle chunked API in passthrough mode
    handle = engine.create_session(
        prompt="Tailored beige wool bomber jacket with matte finish",
        width=64,
        height=64,
    )
    handle.push_frame(frame)
    chunk = handle.wait_chunk(timeout=0.1)
    assert chunk is not None
    assert len(chunk.edited_frames) == 1
    assert np.array_equal(chunk.edited_frames[0], frame)
    handle.close()
    engine.release_session()


def test_livekit_track_publish_options_maintain_resolution() -> None:
    from livekit import rtc

    opts = rtc.TrackPublishOptions(
        source=rtc.TrackSource.SOURCE_CAMERA,
        simulcast=False,
        video_codec=rtc.VideoCodec.H264,
        degradation_preference=rtc.DegradationPreference.MAINTAIN_RESOLUTION,
        video_encoding=rtc.VideoEncoding(max_bitrate=5_000_000, max_framerate=30),
    )
    assert opts.simulcast is False
    assert opts.video_encoding.max_bitrate == 5_000_000


def test_gstreamer_pipeline_spec_has_zero_bframes() -> None:
    spec = HardwareCodecBridge.gstreamer_pipeline_spec(720, 1248, 30, 2800)
    assert "nvh264dec" in spec
    assert "nvh264enc" in spec
    assert "bframes=0" in spec
    assert "zerolatency=true" in spec


@pytest.mark.asyncio
async def test_garment_preparer_caches_cutout() -> None:
    img = Image.new("RGB", (200, 300), color=(180, 150, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()

    prep = GarmentPreparer(gemini_api_key="")
    res1 = await prep.prepare_from_bytes(
        garment_id="sku-bomber-01",
        image_bytes=raw,
        override_prompt="Beige cotton bomber jacket with ribbed hem",
    )
    res2 = await prep.prepare_from_bytes(garment_id="sku-bomber-01", image_bytes=raw)
    assert res1.content_hash == res2.content_hash
    assert res1.positive_prompt == "Beige cotton bomber jacket with ribbed hem"
    assert res1.width == 200 and res1.height == 300


def test_control_plane_api_security_and_session_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VTON_API_KEY", "test-secret-key-1234567890abcdef")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APItestkey123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "testsecret123456789012345678901234567890")
    monkeypatch.setenv("VTON_ENABLE_TEST_CLIENT", "1")

    from api.main import app

    client = TestClient(app)

    # 1. Health check
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["livekit_configured"] is True
    assert r_health.json()["api_key_configured"] is True

    # 2. Unauthorized without X-API-Key
    r_unauth = client.post(
        "/v1/sessions",
        json={"garment_id": "g1", "garment_prompt": "Navy wool blazer with matte buttons"},
    )
    assert r_unauth.status_code == 401

    # 3. Negative prompt rejected (422)
    r_bad_prompt = client.post(
        "/v1/sessions",
        headers={"X-API-Key": "test-secret-key-1234567890abcdef"},
        json={"garment_id": "g1", "garment_prompt": "Red jacket, don't change face"},
    )
    assert r_bad_prompt.status_code == 422

    # 4. Valid session creation mints real LiveKit JWT
    r_create = client.post(
        "/v1/sessions",
        headers={"X-API-Key": "test-secret-key-1234567890abcdef"},
        json={
            "garment_id": "sku-jacket-1",
            "garment_prompt": "Tailored beige bomber jacket with soft wool texture",
            "orientation": "portrait",
            "session_seconds": 25,
        },
    )
    assert r_create.status_code == 201, r_create.text
    body = r_create.json()
    assert body["width"] == 720 and body["height"] == 1248
    assert body["session_seconds"] == 25
    assert body["token"].count(".") == 2  # Valid JWT structure

    # 5. Session status & deletion
    sid = body["session_id"]
    r_get = client.get(f"/v1/sessions/{sid}", headers={"X-API-Key": "test-secret-key-1234567890abcdef"})
    assert r_get.status_code == 200
    assert r_get.json()["status"] == "active"

    r_del = client.delete(f"/v1/sessions/{sid}", headers={"X-API-Key": "test-secret-key-1234567890abcdef"})
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "terminated"

    # 6. Test client served with zero-buffer WebRTC, native camera, and Sprint 3 controls
    r_ui = client.get("/test-client")
    assert r_ui.status_code == 200
    assert "FitMe Live VTON" in r_ui.text
    for marker in (
        "playoutDelayHint",
        "jitterBufferTarget",
        "facingMode: 'user'",
        "audio: false",
        "enableEnhancer",
        "mirrorPreview",
        "snapHdFrame",
        "back_reference_image_b64",
    ):
        assert marker in r_ui.text, f"Missing Sprint 1/3 marker in test-client: {marker}"


def test_video_enhancer_clahe_luma_wb_lock_cas_and_speed() -> None:
    import time

    from worker.video_enhancer import EnhancerConfig, VideoEnhancer

    enh = VideoEnhancer(EnhancerConfig())
    # 1. Input pre-enhancement (YCrCb CLAHE + backlit lift) is ON by default to fix backlit rooms
    dim_frame = np.full((240, 320, 3), 45, dtype=np.uint8)
    lifted = enh.pre_enhance_input(dim_frame)
    assert lifted.shape == dim_frame.shape and lifted.dtype == np.uint8
    assert float(lifted.mean()) > float(dim_frame.mean()) + 5.0

    # 2. VAE Luminance & White-Balance Lock recovers darkened Causal VAE output & preserves deep blacks
    ref = np.full((240, 320, 3), 150, dtype=np.uint8)
    dark_vae = np.full((240, 320, 3), 102, dtype=np.uint8)
    matched = enh.match_luminance_and_wb(dark_vae, ref)
    assert float(matched.mean()) > float(dark_vae.mean()) + 20.0
    assert abs(float(matched.mean()) - float(ref.mean())) < 25.0
    # Deep blacks (shadow_lift=0.0, brightness_gamma=1.0) are NEVER washed out into milky gray
    enh.reset_temporal_state()
    dark_hair = np.full((240, 320, 3), 25, dtype=np.uint8)
    kept_deep = enh.match_luminance_and_wb(dark_hair, dark_hair)
    assert abs(float(kept_deep.mean()) - 25.0) <= 2.0

    # 3. AMD CAS sharpens fabric-edge contrast while keeping flat regions artifact-free
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)
    flat_cas = enh.apply_cas(flat)
    assert int(np.abs(flat_cas.astype(int) - flat.astype(int)).max()) == 0

    ribbed = np.full((128, 128, 3), 100, dtype=np.uint8)
    ribbed[:, 64:] = 150  # Fabric seam / ribbed edge
    ribbed_cas = enh.apply_cas(ribbed)
    orig_step = int(ribbed[64, 64, 1]) - int(ribbed[64, 63, 1])
    cas_step = int(ribbed_cas[64, 64, 1]) - int(ribbed_cas[64, 63, 1])
    assert cas_step > orig_step, f"Expected CAS to boost edge contrast ({cas_step} <= {orig_step})"

    # 4. Speed budget check on CPU (< 5 ms at 320x240 pure NumPy; < 1 ms on CUDA/cv2)
    sample = np.random.randint(60, 200, (240, 320, 3), dtype=np.uint8)
    enh.enhance_output(sample, sample)  # Warmup
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        _, _ = enh.enhance_output(sample, sample)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert avg_ms < 5.0, f"VideoEnhancer CPU latency too high: {avg_ms:.2f} ms"


def test_ema_temporal_mask_smoothing(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from worker.torso_mask import MaskConfig

    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _ShiftingHeadSeg:
        def __init__(self) -> None:
            self.y_start = 20

        def segment(self, _img: object) -> object:
            cat = np.zeros((256, 256, 1), dtype=np.uint8)
            cat[self.y_start : self.y_start + 40, 80:176, 0] = 3  # face-skin
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    cfg = MaskConfig(ema_alpha=0.7, adaptive_ema=False, face_guard_px=1, feather_px=1)
    blender = TorsoMaskBlender(cfg)
    seg = _ShiftingHeadSeg()
    blender._mp_segmenter = seg
    blender._backend = "mediapipe-tflite"

    orig = np.zeros((256, 256, 3), dtype=np.uint8)
    orig[:, :, 2] = 200  # blue original
    edited = np.zeros((256, 256, 3), dtype=np.uint8)
    edited[:, :, 0] = 200  # red JoyAI garment

    # Frame 1: face at y=20..60 -> keep=1.0 on y=20..60
    out1 = blender.blend_frame_cpu(orig, edited)
    assert int(out1[25, 128, 2]) == 200 and int(out1[25, 128, 0]) == 0
    assert int(out1[75, 128, 0]) == 200 and int(out1[75, 128, 2]) == 0

    # Frame 2: face shifts down to y=40..80 -> EMA (0.7*raw + 0.3*prev):
    # - Overlap core y=50 stays ~100% locked (blue=200)
    # - Newly covered chin edge y=75 blends smoothly (~0.7 orig blue, ~0.3 edited red)
    # - Vacated top edge y=25 decays smoothly (~0.3 orig blue, ~0.7 edited red)
    # - Lower torso y=200 stays 100% JoyAI (red=200)
    seg.y_start = 40
    out2 = blender.blend_frame_cpu(orig, edited)
    assert int(out2[50, 128, 2]) >= 195
    assert 125 <= int(out2[75, 128, 2]) <= 155  # ~0.7 * 200 = 140
    assert 45 <= int(out2[25, 128, 2]) <= 75    # ~0.3 * 200 = 60
    assert int(out2[200, 128, 0]) == 200 and int(out2[200, 128, 2]) == 0

    # Resetting temporal state removes EMA history immediately
    blender.reset_temporal_state()
    out3 = blender.blend_frame_cpu(orig, edited)
    assert int(out3[75, 128, 2]) == 200 and int(out3[25, 128, 0]) == 200


def test_scene_cut_detector_ignores_normal_turns_and_catches_cuts_and_walkouts() -> None:
    from worker.webrtc_worker import SceneCutDetector

    det = SceneCutDetector(walkout_frames=5, min_reset_interval_s=2.0)

    # Base room frame (warm wall + user torso in center)
    base = np.full((240, 320, 3), 130, dtype=np.uint8)
    base[:, :, 0] = 155
    base[60:220, 110:210] = [110, 80, 140]  # purple shirt

    assert det.update(base, face_present=True, now=10.0) == (False, "")

    # 1. Normal 180-degree body turn (torso pixels change slightly, room background unchanged)
    turned = base.copy()
    turned[60:220, 120:200] = [95, 75, 125]
    assert det.update(turned, face_present=True, now=10.5) == (False, "")

    # 2. Major scene cut (completely different dark blue studio scene) -> MUST trigger!
    new_scene = np.full((240, 320, 3), 20, dtype=np.uint8)
    new_scene[:, :, 2] = 220
    should_reset, reason = det.update(new_scene, face_present=True, now=15.0)
    assert should_reset is True and reason == "scene_cut"

    # 3. Cooldown prevents thrashing on immediate next frame
    bright_scene = np.full((240, 320, 3), 245, dtype=np.uint8)
    assert det.update(bright_scene, face_present=True, now=15.5) == (False, "")

    # 4. Walk-out for >= 5 frames then re-entry -> triggers walkout_reentry!
    for i in range(6):
        assert det.update(bright_scene, face_present=False, now=20.0 + i * 0.1) == (False, "")
    should_reset, reason = det.update(bright_scene, face_present=True, now=21.0)
    assert should_reset is True and reason == "walkout_reentry"


def test_attention_fallback_and_multi_angle_global_sink() -> None:
    from worker.joyai_engine import compose_multi_angle_reference, resolve_attention_backend

    # Priority: SageAttention -> FA4 (Blackwell) -> SDPA
    assert resolve_attention_backend(prefer_sage=True, has_sage=True, has_fa4=True)[0] == "sageattention"
    assert resolve_attention_backend(
        prefer_sage=True, has_sage=False, has_fa4=True, compute_capability=(12, 0)
    )[0] == "fa4"
    assert resolve_attention_backend(prefer_sage=True, has_sage=False, has_fa4=False)[0] == "sdpa"

    front = Image.new("RGB", (200, 300), color=(40, 90, 180))
    back = Image.new("RGB", (200, 300), color=(35, 85, 170))
    sheet = compose_multi_angle_reference(front, back)
    assert sheet is not None and sheet.width > front.width

    buf_f, buf_b = io.BytesIO(), io.BytesIO()
    front.save(buf_f, format="PNG")
    back.save(buf_b, format="PNG")

    engine = JoyAIEngine(JoyAIConfig(mode="passthrough"))
    engine.load()
    handle = engine.create_session(
        prompt="Tailored cobalt blue button-down shirt with crisp collar",
        width=840,
        height=480,
        ref_image_bytes=buf_f.getvalue(),
        back_ref_image_bytes=buf_b.getvalue(),
    )
    assert handle.global_sink_pinned is True
    assert handle.has_back_ref is True
    assert handle.effective_ref_image is not None and handle.effective_ref_image.width > 200
    assert handle.reset_kv_on_scene_cut() == 1
    assert handle.global_sink_pinned is True  # Garment reference remains pinned after scene-cut reset
    handle.close()


@pytest.mark.asyncio
async def test_atomic_garment_switch_and_multi_angle_preset_cache() -> None:
    import base64
    import json
    import time

    from worker.webrtc_worker import LiveVTONWorker, WorkerOptions

    front_img = Image.new("RGB", (240, 320), color=(210, 120, 140))
    back_img = Image.new("RGB", (240, 320), color=(190, 110, 130))
    f_buf, b_buf = io.BytesIO(), io.BytesIO()
    front_img.save(f_buf, format="PNG")
    back_img.save(b_buf, format="PNG")

    prep = GarmentPreparer(gemini_api_key="")
    preset = await prep.prepare_from_bytes(
        garment_id="sku-multi-angle-01",
        image_bytes=f_buf.getvalue(),
        back_image_bytes=b_buf.getvalue(),
        override_prompt="Replace outfit with coral linen shirt with button placket",
        enhance=False,
    )
    assert preset.has_back_view is True
    assert preset.multi_angle_png_bytes is not None
    assert preset.enhanced is False
    assert preset.lighting_normalized is True

    # Cached preset switch hits RAM in << 100 ms
    worker = LiveVTONWorker(
        WorkerOptions(
            livekit_url="wss://example.livekit.cloud",
            worker_token="dummy",
            room_name="room-atomic",
            garment_prompt="Tailored beige wool bomber jacket with matte texture",
            mode="passthrough",
        ),
        shared_garment_preparer=prep,
    )
    worker.engine.load()
    await worker._create_or_reset_handle()

    t0 = time.perf_counter()
    packet_cached = json.dumps(
        {
            "type": "switch_garment",
            "garment_id": "sku-multi-angle-01",
            "enhance": False,
        }
    ).encode("utf-8")
    await worker._handle_control_message(packet_cached)
    switch_ms = (time.perf_counter() - t0) * 1000.0
    assert switch_ms < 100.0, f"Preset cache switch took {switch_ms:.1f} ms (target < 100 ms)"
    assert worker._active_prompt == "Replace outfit with coral linen shirt with button placket"
    assert worker._session_handle is not None and worker._session_handle.has_back_ref is True

    # Inline atomic packet with front + back base64 + enhance flag
    packet_inline = json.dumps(
        {
            "type": "switch_garment",
            "prompt": "Structured charcoal wool blazer with peak lapels",
            "reference_image_b64": base64.b64encode(f_buf.getvalue()).decode("ascii"),
            "back_reference_image_b64": base64.b64encode(b_buf.getvalue()).decode("ascii"),
            "enhance": False,
        }
    ).encode("utf-8")
    await worker._handle_control_message(packet_inline)
    assert worker._active_prompt == "Structured charcoal wool blazer with peak lapels"
    assert worker._session_handle is not None and worker._session_handle.has_back_ref is True

    # Live enhancer toggle
    await worker._handle_control_message(
        json.dumps({"type": "toggle_enhancer", "enabled": False}).encode("utf-8")
    )
    assert worker._enable_enhancer is False


def test_90k_tokens_per_sec_kpi_and_high_fidelity_webrtc_publish() -> None:
    from worker.benchmark_fp8 import compute_token_kpi

    kpi_pass = compute_token_kpi(width=1248, height=720, total_frame_ms=31.0)
    assert kpi_pass["tokens_per_frame"] == 3510
    assert kpi_pass["tokens_per_sec"] >= 90_000.0
    assert kpi_pass["kpi_pass"] is True

    kpi_fail = compute_token_kpi(width=1248, height=720, total_frame_ms=42.0)
    assert kpi_fail["meets_frame_budget"] is False
    assert kpi_fail["kpi_pass"] is False

    bridge = HardwareCodecBridge(1248, 720, fps=30)
    assert 6_000_000 <= bridge.bitrate_bps <= 8_000_000
    assert bridge.audio_enabled is False
    pub_opts = bridge.build_publish_options(force_h264=True)
    assert pub_opts.simulcast is False
    assert pub_opts.video_encoding.max_bitrate == bridge.bitrate_bps
    spec = bridge.gstreamer_pipeline_spec(1248, 720, fps=30, bitrate_kbps=7000)
    assert "profile=high" in spec and "colorimetry=bt709" in spec and "bframes=0" in spec


def test_smart_session_queue_pro_skip_the_line_and_roi_events(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VTON_API_KEY", "test-secret-key-1234567890abcdef")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APItestkey123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "testsecret123456789012345678901234567890")
    monkeypatch.setenv("VTON_MAX_CONCURRENT_SESSIONS", "1")

    from api.main import app, reset_control_plane_state

    reset_control_plane_state()
    client = TestClient(app)
    headers = {"X-API-Key": "test-secret-key-1234567890abcdef"}

    try:
        # 1. User 1 (free) admitted immediately with default 25s session cap
        r1 = client.post(
            "/v1/sessions",
            headers=headers,
            json={"garment_id": "g1", "garment_prompt": "Crisp white linen overshirt with chest pockets"},
        )
        assert r1.status_code == 201, r1.text
        b1 = r1.json()
        assert b1["status"] == "active"
        assert b1["session_seconds"] == 25
        assert b1["queue_position"] == 0
        assert b1["estimated_wait_sec"] == 0.0

        # 2. User 2 (free) queued at position #1
        r2 = client.post(
            "/v1/sessions",
            headers=headers,
            json={"garment_id": "g2", "garment_prompt": "Navy cotton crewneck sweater with ribbed cuffs", "tier": "free"},
        )
        assert r2.status_code == 202, r2.text
        b2 = r2.json()
        assert b2["status"] == "queued"
        assert b2["queue_position"] == 1
        assert b2["estimated_wait_sec"] > 0

        # 3. User 3 (free) queued at position #2
        r3 = client.post(
            "/v1/sessions",
            headers=headers,
            json={"garment_id": "g3", "garment_prompt": "Olive utility overshirt with matte buttons", "tier": "free"},
        )
        assert r3.status_code == 202
        b3 = r3.json()
        assert b3["queue_position"] == 2
        assert b3["estimated_wait_sec"] > b2["estimated_wait_sec"]

        # 4. User 4 (PRO) SKIPS THE LINE straight to position #1 ahead of User 2 & User 3!
        r4 = client.post(
            "/v1/sessions",
            headers=headers,
            json={"garment_id": "g4", "garment_prompt": "Tailored black wool blazer with silk lapels", "tier": "pro"},
        )
        assert r4.status_code == 202
        b4 = r4.json()
        assert b4["status"] == "queued"
        assert b4["tier"] == "pro"
        assert b4["queue_position"] == 1

        # Verify free User 2 shifted to position #2
        g2 = client.get(f"/v1/sessions/{b2['session_id']}", headers=headers)
        assert g2.status_code == 200 and g2.json()["queue_position"] == 2

        # 5. Ending User 1 promotes PRO User 4 FIRST (before free User 2 & User 3)!
        d1 = client.delete(f"/v1/sessions/{b1['session_id']}", headers=headers)
        assert d1.status_code == 200
        assert d1.json()["promoted"] == [b4["session_id"]]

        g4 = client.get(f"/v1/sessions/{b4['session_id']}", headers=headers)
        assert g4.status_code == 200
        assert g4.json()["status"] == "active"
        assert g4.json()["token"].count(".") == 2

        # 6. ROI Analytics: POST /v1/events (requires X-API-Key) + GET /v1/events/summary
        r_ev_unauth = client.post(
            "/v1/events",
            json={"session_id": b1["session_id"], "garment_id": "g1", "event_type": "tryon_start"},
        )
        assert r_ev_unauth.status_code == 401

        for ev_type, dur in (
            ("tryon_start", 0.0),
            ("garment_switch", 8.5),
            ("snap_hd", 12.0),
            ("add_to_cart", 18.2),
            ("purchase", 24.0),
        ):
            rev = client.post(
                "/v1/events",
                headers=headers,
                json={
                    "session_id": b1["session_id"],
                    "garment_id": "g1",
                    "event_type": ev_type,
                    "duration_sec": dur,
                    "tier": "pro",
                    "storefront_id": "flagship-mirror-01",
                },
            )
            assert rev.status_code == 201, rev.text
            assert rev.json()["status"] == "recorded"

        summary = client.get("/v1/events/summary", headers=headers)
        assert summary.status_code == 200
        sbody = summary.json()
        assert sbody["total_events"] == 5
        assert sbody["counts_by_type"]["snap_hd"] == 1
        assert sbody["tryon_to_cart_rate"] == 1.0
        assert sbody["tryon_to_purchase_rate"] == 1.0
        assert sbody["return_rate"] == 0.0
    finally:
        reset_control_plane_state()


def test_motion_adaptive_ema_and_cpu_stride_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from worker.torso_mask import MaskConfig

    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _CountingSeg:
        def __init__(self) -> None:
            self.y_start = 20
            self.calls = 0

        def segment(self, _img: object) -> object:
            self.calls += 1
            cat = np.zeros((256, 256, 1), dtype=np.uint8)
            cat[self.y_start : self.y_start + 50, 80:176, 0] = 3
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    orig = np.zeros((256, 256, 3), dtype=np.uint8)
    orig[:, :, 2] = 200
    edited = np.zeros((256, 256, 3), dtype=np.uint8)
    edited[:, :, 0] = 200

    # 1. Motion-adaptive EMA: tiny 2px wobble stays smooth (0.7); rapid 50px jump snaps to 0.95!
    blender = TorsoMaskBlender(
        MaskConfig(ema_alpha=0.7, adaptive_ema=True, ema_fast_alpha=0.95, face_guard_px=1, feather_px=1)
    )
    seg = _CountingSeg()
    blender._mp_segmenter = seg
    blender._backend = "mediapipe-tflite"

    blender.blend_frame_cpu(orig, edited)
    seg.y_start = 22  # Tiny 2px wobble -> high IoU (>0.9) -> keeps smooth alpha=0.7
    blender.blend_frame_cpu(orig, edited)
    assert abs(blender.last_ema_alpha - 0.7) < 0.01

    seg.y_start = 75  # Rapid stand-up jump -> IoU=0 -> snaps straight to 0.95 (zero ghost halo!)
    out_fast = blender.blend_frame_cpu(orig, edited)
    assert blender.last_ema_alpha >= 0.94
    assert int(out_fast[30, 128, 2]) <= 15  # Old head position almost completely cleared!
    assert int(out_fast[95, 128, 2]) >= 185  # New head position immediately locked!

    # 2. CPU stride=2 reuses cached mask on alternating frames (2x faster CPU fallback)
    blender_s2 = TorsoMaskBlender(MaskConfig(cpu_mask_stride=2, face_guard_px=1, feather_px=1))
    seg2 = _CountingSeg()
    blender_s2._mp_segmenter = seg2
    blender_s2._backend = "mediapipe-tflite"
    for _ in range(4):
        blender_s2.blend_frame_cpu(orig, edited)
    assert seg2.calls == 2


def test_isolate_garment_strips_sunglasses_and_cuts_above_chin(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _ModelWithSunglassesSeg:
        def segment(self, _img: object) -> object:
            # 200x200 model photo: hair(1), face(3), sunglasses(5), stray clothes pixel above chin,
            # and main striped shirt(4) cleanly below chin (y=70..190)
            cat = np.zeros((200, 200, 1), dtype=np.uint8)
            cat[5:25, 70:130, 0] = 1     # hair
            cat[25:65, 75:125, 0] = 3    # face
            cat[35:45, 78:122, 0] = 5    # sunglasses (CLASS_OTHERS)
            cat[20:26, 95:105, 0] = 4    # stray misclassified pixel above chin
            cat[70:190, 50:150, 0] = 4   # actual garment below chin
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    # Create synthetic image: bright red sunglasses at y=35..45, green shirt at y=70..190
    arr = np.full((200, 200, 3), 245, dtype=np.uint8)
    arr[35:45, 78:122] = [255, 0, 0]    # bright red sunglasses
    arr[70:190, 50:150] = [20, 140, 60]  # green garment
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")

    blender = TorsoMaskBlender()
    blender._mp_segmenter = _ModelWithSunglassesSeg()
    blender._backend = "mediapipe-tflite"

    isolated_bytes = blender.isolate_garment_from_reference(buf.getvalue())
    isolated = np.asarray(Image.open(io.BytesIO(isolated_bytes)).convert("RGB"))
    # Must contain the green garment and ZERO red sunglasses pixels!
    red_sunglasses_px = np.sum((isolated[:, :, 0] > 200) & (isolated[:, :, 1] < 50))
    green_garment_px = np.sum((isolated[:, :, 1] > 110) & (isolated[:, :, 0] < 60))
    assert red_sunglasses_px == 0
    assert green_garment_px > 5000


@pytest.mark.asyncio
async def test_category_aware_saree_ethnic_prompt() -> None:
    from worker.garment_prep import get_universal_prompt

    saree_prompt = get_universal_prompt("saree_ethnic")
    assert "saree" in saree_prompt.lower()
    assert "pallu" in saree_prompt.lower()
    assert "blouse" in saree_prompt.lower()
    assert "person's top" not in saree_prompt.lower()

    img = Image.new("RGB", (200, 320), color=(230, 150, 165))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    prep = GarmentPreparer(gemini_api_key="")
    res = await prep.prepare_from_bytes(
        garment_id="sku-saree-pink-01",
        image_bytes=buf.getvalue(),
        garment_category="saree_ethnic",
        enhance=False,
    )
    assert "saree" in res.positive_prompt.lower() and "pallu" in res.positive_prompt.lower()


def test_admin_hot_reload_preserves_engine_and_enforces_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VTON_API_KEY", "test-secret-key-1234567890abcdef")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APItestkey123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "testsecret123456789012345678901234567890")
    monkeypatch.setenv("VTON_ENABLE_TEST_CLIENT", "1")

    import api.main as api_main

    api_main.reset_control_plane_state()
    client = TestClient(api_main.app)
    headers = {"X-API-Key": "test-secret-key-1234567890abcdef"}

    try:
        # 1. Requires X-API-Key
        assert client.post("/v1/admin/hot-reload").status_code == 401

        # 2. Blocks reload with 409 while an active session is streaming
        r_sess = client.post(
            "/v1/sessions",
            headers=headers,
            json={
                "garment_id": "sku-saree-1",
                "garment_prompt": "Draped pink Indian saree with pleated pallu and embroidered border",
                "garment_category": "saree_ethnic",
            },
        )
        assert r_sess.status_code == 201
        sid = r_sess.json()["session_id"]

        r_busy = client.post("/v1/admin/hot-reload", headers=headers)
        assert r_busy.status_code == 409

        # 3. End session -> hot-reload succeeds cleanly in <500ms without touching shared_engine!
        client.delete(f"/v1/sessions/{sid}", headers=headers)
        r_ok = client.post("/v1/admin/hot-reload", headers=headers)
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        assert body["status"] == "reloaded"
        assert body["gpu_engine_preserved"] is True
        assert "worker.torso_mask" in body["reloaded_modules"]
        assert "worker.video_enhancer" in body["reloaded_modules"]
        assert "worker.webrtc_worker" in body["reloaded_modules"]

        # 4. Test client includes saree_ethnic & head-and-shoulders framing guide
        r_ui = client.get("/test-client")
        assert "saree_ethnic" in r_ui.text and "framingGuide" in r_ui.text
    finally:
        api_main.reset_control_plane_state()


def test_smart_anything_mask_zones_and_category_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from worker.torso_mask import MaskConfig

    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _HeadAndBodySeg:
        def segment(self, _img: object) -> object:
            # 256x256:
            #   y=0..25   -> hair (1)
            #   y=25..85  -> face-skin (3) [eye-bridge band is 25+11..25+33 = y=36..58, chin = y=65..85]
            #   y=90..250 -> clothes (4)
            cat = np.zeros((256, 256, 1), dtype=np.uint8)
            cat[0:25, 80:176, 0] = 1
            cat[25:85, 80:176, 0] = 3
            cat[90:250, 60:196, 0] = 4
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    blender = TorsoMaskBlender(MaskConfig(adaptive_ema=False, face_guard_px=1, feather_px=1))
    blender._mp_segmenter = _HeadAndBodySeg()
    blender._backend = "mediapipe-tflite"

    orig = np.zeros((256, 256, 3), dtype=np.uint8)
    orig[:, :, 2] = 200  # blue original
    edited = np.zeros((256, 256, 3), dtype=np.uint8)
    edited[:, :, 0] = 200  # red JoyAI wearable

    # 1. HEADWEAR (caps/hats): hair UNLOCKED (red), face-skin 100% LOCKED (blue)!
    blender.reset_temporal_state()
    out_hat = blender.blend_frame_cpu(orig, edited, category="headwear")
    assert int(out_hat[10, 128, 0]) == 200 and int(out_hat[10, 128, 2]) == 0    # hair gets JoyAI cap!
    assert int(out_hat[55, 128, 2]) == 200 and int(out_hat[55, 128, 0]) == 0    # face stays 100% locked!

    # 2. EYEWEAR (sunglasses/glasses): hair LOCKED, lower face/chin LOCKED, eye-bridge UNLOCKED!
    blender.reset_temporal_state()
    out_eye = blender.blend_frame_cpu(orig, edited, category="eyewear")
    assert int(out_eye[10, 128, 2]) == 200 and int(out_eye[10, 128, 0]) == 0    # hair locked!
    assert int(out_eye[46, 128, 0]) == 200 and int(out_eye[46, 128, 2]) == 0    # eye-bridge gets JoyAI glasses!
    assert int(out_eye[76, 128, 2]) == 200 and int(out_eye[76, 128, 0]) == 0    # chin/mouth stays 100% locked!

    # 3. FOOTWEAR & BAG_ACCESSORY: face + hair BOTH 100% LOCKED, body/bags/shoes 100% JoyAI!
    for cat_name in ("footwear", "bag_accessory", "saree_ethnic", "lower_body", "full_body"):
        blender.reset_temporal_state()
        out_body = blender.blend_frame_cpu(orig, edited, category=cat_name)
        assert int(out_body[10, 128, 2]) == 200  # hair locked
        assert int(out_body[55, 128, 2]) == 200  # face locked
        assert int(out_body[180, 128, 0]) == 200  # garment/bag/shoe owned by JoyAI

    # 4. Reference isolation NEVER strips caps/hats or sunglasses for headwear/eyewear
    dummy_png = io.BytesIO()
    Image.new("RGB", (128, 128), color=(30, 30, 30)).save(dummy_png, format="PNG")
    raw = dummy_png.getvalue()
    assert blender.isolate_garment_from_reference(raw, category="headwear") is raw
    assert blender.isolate_garment_from_reference(raw, category="eyewear") is raw


@pytest.mark.asyncio
async def test_anything_categories_api_and_atomic_mask_zone_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    monkeypatch.setenv("VTON_API_KEY", "test-secret-key-1234567890abcdef")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APItestkey123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "testsecret123456789012345678901234567890")
    monkeypatch.setenv("VTON_MAX_CONCURRENT_SESSIONS", "10")

    import api.main as api_main
    from worker.garment_prep import VALID_CONCRETE_CATEGORIES, get_universal_prompt
    from worker.webrtc_worker import LiveVTONWorker, WorkerOptions

    # Every concrete category has a valid positive-only universal prompt
    for cat in VALID_CONCRETE_CATEGORIES:
        p = get_universal_prompt(cat)
        assert validate_positive_prompt(p) == p

    # Cached preset carries its category so atomic switch flips Smart Mask Zone automatically
    buf = io.BytesIO()
    Image.new("RGB", (160, 160), color=(20, 40, 80)).save(buf, format="PNG")
    prep = GarmentPreparer(gemini_api_key="")
    await prep.prepare_from_bytes("sku-cap-01", buf.getvalue(), garment_category="headwear", enhance=False)
    await prep.prepare_from_bytes("sku-shades-01", buf.getvalue(), garment_category="eyewear", enhance=False)

    worker = LiveVTONWorker(
        WorkerOptions(
            livekit_url="wss://example.livekit.cloud",
            worker_token="dummy",
            room_name="room-any",
            garment_prompt="Tailored beige wool bomber jacket with matte texture",
            mode="passthrough",
        ),
        shared_garment_preparer=prep,
    )
    worker.engine.load()
    await worker._create_or_reset_handle()

    await worker._handle_control_message(
        json.dumps({"type": "switch_garment", "garment_id": "sku-cap-01"}).encode("utf-8")
    )
    assert worker._category == "headwear"

    await worker._handle_control_message(
        json.dumps({"type": "switch_garment", "garment_id": "sku-shades-01"}).encode("utf-8")
    )
    assert worker._category == "eyewear"

    # Control Plane API accepts ALL 9 categories (including headwear, eyewear, footwear, bag_accessory, auto)
    api_main.reset_control_plane_state()
    client = TestClient(api_main.app)
    headers = {"X-API-Key": "test-secret-key-1234567890abcdef"}
    try:
        for cat in ("headwear", "eyewear", "footwear", "bag_accessory", "auto"):
            resp = client.post(
                "/v1/sessions",
                headers=headers,
                json={
                    "garment_id": f"sku-{cat}",
                    "garment_prompt": get_universal_prompt(cat),
                    "garment_category": cat,
                },
            )
            assert resp.status_code == 201, f"{cat}: {resp.text}"
            expected_cat = "upper_body" if cat == "auto" else cat
            assert resp.json()["garment_category"] == expected_cat

        r_ui = client.get("/test-client")
        for marker in ("headwear", "eyewear", "footwear", "bag_accessory", 'value="auto"'):
            assert marker in r_ui.text, f"Missing {marker} in test-client"
    finally:
        api_main.reset_control_plane_state()


def test_async_cpu_mask_zero_stall_and_weak_prompt_and_hardened_scenecut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import time
    import types

    from worker.garment_prep import upgrade_weak_prompt
    from worker.torso_mask import MaskConfig, TorsoMaskBlender
    from worker.webrtc_worker import LiveVTONWorker, SceneCutDetector, WorkerOptions

    # 1. Async non-blocking CPU mask: even if MediaPipe takes 80ms on slow vCPU,
    #    frames 2..N return IMMEDIATELY without waiting for MediaPipe!
    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _SlowVcpuSeg:
        def __init__(self) -> None:
            self.calls = 0

        def segment(self, _img: object) -> object:
            self.calls += 1
            if self.calls > 1:
                time.sleep(0.08)  # Simulate 80 ms slow RunPod vCPU MediaPipe call
            cat = np.zeros((256, 256, 1), dtype=np.uint8)
            cat[30:90, 90:166, 0] = 3  # face-skin
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    blender = TorsoMaskBlender(MaskConfig(async_cpu_mask=True, face_guard_px=3, feather_px=5))
    blender._mp_segmenter = _SlowVcpuSeg()
    blender._backend = "mediapipe-tflite"

    orig = np.zeros((240, 320, 3), dtype=np.uint8)
    orig[:, :, 2] = 210
    edited = np.zeros((240, 320, 3), dtype=np.uint8)
    edited[:, :, 0] = 210

    # Frame 0 warms initial mask synchronously
    out0 = blender.blend_frame_cpu_async(orig, edited, category="saree_ethnic")
    assert int(out0[50, 160, 2]) >= 180  # Face locked

    # Frames 1..4 must NEVER block on the 80 ms MediaPipe call (<25 ms even on slow CI!)
    t0 = time.perf_counter()
    for _ in range(4):
        out_n = blender.blend_frame_cpu_async(orig, edited, category="saree_ethnic")
        assert int(out_n[50, 160, 2]) >= 180
        assert int(out_n[200, 160, 0]) >= 180
    per_frame_ms = ((time.perf_counter() - t0) * 1000.0) / 4.0
    assert per_frame_ms < 25.0, f"Async CPU mask blocked! {per_frame_ms:.1f} ms/frame"

    # 2. Weak generic prompts auto-upgrade into rich posture-preserving universal prompts
    upgraded_saree = upgrade_weak_prompt("try on this garment", category="saree_ethnic", has_ref=True)
    assert "blouse" in upgraded_saree.lower() and "pallu" in upgraded_saree.lower()
    assert "posture" in upgraded_saree.lower() and "orientation" in upgraded_saree.lower()

    upgraded_top = upgrade_weak_prompt("try on this garment", category="upper_body", has_ref=True)
    assert "collar" in upgraded_top.lower() and "sleeves" in upgraded_top.lower()

    custom = "Tailored emerald silk kurta with gold brocade neckline and cuffed sleeves"
    assert upgrade_weak_prompt(custom, category="saree_ethnic", has_ref=True) == custom

    # 3. Restored smooth temporal defaults: max_inflight_chunks=2, async_cpu_mask=False,
    #    ultra-fast CPU LUT enhancer (run_cas=False), and anti-false-positive SceneCutDetector
    from worker.video_enhancer import EnhancerConfig, VideoEnhancer

    assert MaskConfig().async_cpu_mask is False

    enh = VideoEnhancer(EnhancerConfig(enabled=True))
    dark_ed = np.full((240, 320, 3), 80, dtype=np.uint8)
    bright_ref = np.full((240, 320, 3), 130, dtype=np.uint8)
    lut_out, lut_ms = enh.enhance_output(dark_ed, bright_ref, run_cas=False)
    assert float(lut_out.mean()) > float(dark_ed.mean()) + 10.0
    assert lut_ms < 5.0, f"CPU LUT-only enhancer too slow: {lut_ms:.2f} ms"

    # Motion-guarded stride=2 recomputes immediately on rapid movement (prevents two-face ghost!)
    stride_blender = TorsoMaskBlender(
        MaskConfig(cpu_mask_stride=2, cpu_stride_motion_thresh=14.0, face_guard_px=1, feather_px=1)
    )
    motion_seg = _SlowVcpuSeg()
    stride_blender._mp_segmenter = motion_seg
    stride_blender._backend = "mediapipe-tflite"
    steady_a = np.full((240, 320, 3), 100, dtype=np.uint8)
    steady_b = np.full((240, 320, 3), 102, dtype=np.uint8)
    jumped = np.full((240, 320, 3), 180, dtype=np.uint8)
    stride_blender.blend_frame_cpu(steady_a, edited)
    assert motion_seg.calls == 1
    stride_blender.blend_frame_cpu(steady_b, edited)  # Steady -> reuses mask cleanly!
    assert motion_seg.calls == 1
    stride_blender.blend_frame_cpu(jumped, edited)  # Rapid move -> recomputes exact mask immediately!
    assert motion_seg.calls == 2

    worker = LiveVTONWorker(
        WorkerOptions(
            livekit_url="wss://example.livekit.cloud",
            worker_token="dummy",
            room_name="room-hardened",
            garment_prompt="try on this garment",
            garment_category="saree_ethnic",
            reference_image_bytes=b"fake-png-bytes",
            mode="passthrough",
        )
    )
    assert worker._max_inflight_chunks == 2
    assert "pallu" in worker._active_prompt.lower()
    assert worker.scene_cut_detector.enable_face_walkout is False
    assert worker.scene_cut_detector.confirm_frames >= 2

    # Verify cropped-head (face_present=False) & 1-frame ceiling glare NEVER reset live worker
    det = worker.scene_cut_detector
    room_frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    glare_frame = np.full((240, 320, 3), 250, dtype=np.uint8)
    assert det.update(room_frame, face_present=True, now=1.0) == (False, "")
    for i in range(35):
        assert det.update(room_frame, face_present=False, now=2.0 + i * 0.1) == (False, "")
    assert det.update(room_frame, face_present=True, now=6.0) == (False, "")
    # 1-frame glare flash followed by normal room frame -> NO reset!
    assert det.update(glare_frame, face_present=True, now=10.0) == (False, "")
    assert det.update(room_frame, face_present=True, now=10.1) == (False, "")
    # 2 consecutive extreme cut frames -> DOES reset!
    assert det.update(glare_frame, face_present=True, now=15.0) == (False, "")
    assert det.update(glare_frame, face_present=True, now=15.1) == (True, "scene_cut")


def test_alignment_gated_inner_face_lock_and_torso_excluded_brightness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from worker.torso_mask import MaskConfig, TorsoMaskBlender
    from worker.video_enhancer import EnhancerConfig, VideoEnhancer

    # 1. Torso-excluded luminance lock: dark shirt on torso must NOT over-brighten or dim wall/face
    enh = VideoEnhancer(EnhancerConfig(enabled=True))
    ref = np.full((240, 320, 3), 140, dtype=np.uint8)
    ref[120:, 80:240] = [215, 225, 225]  # Original bright pale-mint polo
    edited = np.full((240, 320, 3), 120, dtype=np.uint8)  # Slightly VAE-darkened room/face
    edited[120:, 80:240] = [18, 35, 32]  # Dark forest-green/navy rugby polo
    luma_out, _ = enh.enhance_output(edited, ref, run_cas=False)
    # Wall/face lifted back cleanly toward ref=140 (and dark fabric shadows gently lifted!)
    assert float(luma_out[:80, :, :].mean()) > float(edited[:80, :, :].mean()) + 10.0
    assert float(luma_out[:80, :, :].mean()) <= 165.0  # Not blown out by dark torso!

    # 2. Alignment-gated inner-face lock prevents two-face ghosting + trims chin collar rim
    class _FakeMask:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy_view(self) -> np.ndarray:
            return self._arr

    class _FaceSeg:
        def segment(self, _img: object) -> object:
            cat = np.zeros((256, 256, 1), dtype=np.uint8)
            cat[40:140, 80:176, 0] = 3  # face-skin (height=100; chin trim 8% removes y=132..139)
            return types.SimpleNamespace(category_mask=_FakeMask(cat))

    fake_mp = types.SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=types.SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    blender = TorsoMaskBlender(
        MaskConfig(chin_trim_ratio=0.08, alignment_gated_lock=True, face_guard_px=1, feather_px=1)
    )
    blender._mp_segmenter = _FaceSeg()
    blender._backend = "mediapipe-tflite"

    # Build realistic textured face pattern (eyes + mustache bars) in orig_rgb
    orig = np.full((256, 256, 3), 150, dtype=np.uint8)
    orig[65:75, 95:115] = [30, 25, 25]    # Left eye
    orig[65:75, 140:160] = [30, 25, 25]   # Right eye
    orig[105:114, 108:148] = [25, 20, 20] # Mustache
    orig[134:140, 90:166] = [180, 230, 225]  # Pale mint collar right at bottom chin edge

    # Case A: Aligned edited frame (same eye/mustache coords, green tint difference) -> LOCKS real face,
    #         while trimmed bottom chin rim (y=136) stays JoyAI's new dark shirt!
    aligned_edit = orig.copy()
    aligned_edit[132:180, 70:186] = [20, 50, 40]  # New dark polo right up to jawline
    out_aligned = blender.blend_frame_cpu(orig, aligned_edit, category="upper_body")
    assert blender._last_alignment_weight == 1.0
    # Chin collar rim y=136 is NOT contaminated by pale mint orig collar!
    assert int(out_aligned[136, 128, 1]) < 80

    # Case B: Shifted edited frame (face shifted down by 6 px!) -> alignment gate FADES TO 0.0 -> ZERO two faces!
    shifted_edit = np.full((256, 256, 3), 150, dtype=np.uint8)
    shifted_edit[6:, :, :] = orig[:-6, :, :]
    blender.reset_temporal_state()
    out_shifted = blender.blend_frame_cpu(orig, shifted_edit, category="upper_body")
    assert blender._last_alignment_weight == 0.0
    assert np.array_equal(out_shifted, shifted_edit)

    # 3. Verify final permanent defaults:
    #    - Pure CPU SIMD enhancer (~2ms, ZERO CUDA calls, +15% backlit brightness lift)
    #    - Mirror Preview ON, Face+Hair Lock OFF, Framing Guide OFF
    #    - Fast Landscape (840x480) default on SDPA + auto-HD 720p recommendation on SageAttn/FA4
    #    - VLM Auto-Enhance auto-ON when GEMINI_API_KEY configured + explicit sleeve-length prompt
    from pathlib import Path
    import api.main as api_main
    from worker.garment_prep import get_universal_prompt
    from worker.webrtc_worker import WorkerOptions

    assert enh.backend in ("cv2-simd", "numpy")
    # Default Image-3 CLAHE + Luma Lock + fixed-point 5-tap AMD CAS: brightens dim input cleanly
    # while preserving deep blacks (zero milky gray wash!)
    dim_in = np.full((240, 320, 3), 50, dtype=np.uint8)
    assert float(enh.pre_enhance_input(dim_in).mean()) > 55.0
    enh.reset_temporal_state()
    same_dark = np.full((240, 320, 3), 30, dtype=np.uint8)
    out_same, _ = enh.enhance_output(same_dark, same_dark)
    assert abs(float(out_same.mean()) - 30.0) <= 2.0

    top_prompt = get_universal_prompt("upper_body").lower()
    assert "full-length long sleeves" in top_prompt and "short sleeves" in top_prompt

    req = api_main.CreateSessionRequest(
        garment_id="sku-1",
        garment_prompt=get_universal_prompt("upper_body"),
    )
    assert req.enable_mask is False
    assert req.orientation == "fast_landscape"
    assert req.enhance is None  # Auto-resolves to True when GEMINI_API_KEY is present
    assert MaskConfig().enable_yunet_backup is False
    assert WorkerOptions(livekit_url="wss://x", worker_token="t", room_name="r", garment_prompt="p").enable_mask is False

    client = TestClient(api_main.app)
    h = client.get("/health").json()
    assert "gemini_configured" in h
    assert h["recommended_orientation"] == "fast_landscape"

    html = (Path(__file__).resolve().parent.parent / "test-client" / "index.html").read_text(encoding="utf-8")
    assert '<option value="fast_landscape" selected>' in html
    assert '<input id="enableMask" type="checkbox" onchange="onToggleMask()" />' in html
    assert '<input id="mirrorPreview" type="checkbox" checked onchange="onToggleMirrorPreview()" />' in html
    assert '<input id="showGuide" type="checkbox" onchange="onToggleGuide()" />' in html
    assert "syncServerCapabilities" in html


def test_phase1_temporal_gain_smoothing_deterministic_seed_and_dockerfile_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses
    import sys
    import types
    from pathlib import Path

    from worker.joyai_engine import JoyAIConfig, JoyAIEngine
    from worker.video_enhancer import EnhancerConfig, VideoEnhancer

    # 1. Enhancer temporal gain smoothing eliminates sudden dark<->bright exposure flicker
    enh = VideoEnhancer(EnhancerConfig(enabled=True, gain_ema_alpha=0.25))
    ed = np.full((120, 160, 3), 100, dtype=np.uint8)
    ref_same = np.full((120, 160, 3), 100, dtype=np.uint8)
    ref_bright = np.full((120, 160, 3), 160, dtype=np.uint8)

    # Frame 1 sets baseline luma_gain ~ 1.0
    out1 = enh.match_luminance_and_wb(ed, ref_same)
    g1 = float(enh._prev_luma_gain or 1.0)
    assert abs(g1 - 1.0) < 0.05

    # Frame 2 sudden webcam exposure jump -> smoothed (moves smoothly ~25% toward target, NOT 100% snap!)
    out2 = enh.match_luminance_and_wb(ed, ref_bright)
    g2 = float(enh._prev_luma_gain or 1.0)
    assert g1 < g2 < 1.15
    assert float(out2.mean()) > float(out1.mean())

    # reset_temporal_state() lets new session/scene adapt immediately on frame 1
    enh.reset_temporal_state()
    assert enh._prev_luma_gain is None
    _ = enh.match_luminance_and_wb(ed, ref_bright)
    assert float(enh._prev_luma_gain or 1.0) > 1.20

    # 2. JoyAIConfig deterministic default seed=42 & safe StreamingSettings seed inspection
    cfg = JoyAIConfig(mode="passthrough")
    assert cfg.seed == 42

    @dataclasses.dataclass
    class _SettingsWithSeed:
        height: int
        width: int
        num_inference_steps: int
        freeze_kv_on_static: bool
        store_clean_self_only: bool
        profile_timings: bool
        output_codec: str
        seed: int = 0

    @dataclasses.dataclass
    class _SettingsNoSeed:
        height: int
        width: int
        num_inference_steps: int
        freeze_kv_on_static: bool
        store_clean_self_only: bool
        profile_timings: bool
        output_codec: str

    captured_settings: list[object] = []

    class _DummyRuntime:
        def create_v2v_session(self, *, prompt: str, settings: object, ref_image: object = None) -> object:
            _ = prompt, ref_image
            captured_settings.append(settings)
            return types.SimpleNamespace(global_sink_chunk=True, close=lambda timeout=1.0: None)

    eng = JoyAIEngine(JoyAIConfig(mode="joyai", seed=42))
    eng._loaded = True
    eng._runtime = _DummyRuntime()
    monkeypatch.setattr(JoyAIEngine, "is_gpu_mode", property(lambda _self: True))

    # Accepts seed when StreamingSettings defines `seed`
    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.joyomni_streaming",
        types.SimpleNamespace(StreamingSettings=_SettingsWithSeed),
    )
    h1 = eng.create_session("Tailored olive button-down shirt with long sleeves", 840, 480)
    assert getattr(captured_settings[-1], "seed") == 42
    assert h1.seed == 42

    # Never raises TypeError when upstream StreamingSettings omits `seed`
    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.joyomni_streaming",
        types.SimpleNamespace(StreamingSettings=_SettingsNoSeed),
    )
    h2 = eng.create_session("Tailored olive button-down shirt with long sleeves", 840, 480)
    assert h2.seed == 42

    # 3. Dockerfile synced for pre-baked Serverless production (CUDA 12.8 ORT + SageAttention + Seed)
    dockerfile = (Path(__file__).resolve().parent.parent / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert '"onnxruntime-gpu==1.26.0"' in dockerfile
    assert "pip install sageattention" in dockerfile
    assert "JOYOMNI_SAGE_ATTN=1" in dockerfile
    assert "JOYOMNI_SEED=42" in dockerfile
