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

    # 6. Test client served
    r_ui = client.get("/test-client")
    assert r_ui.status_code == 200
    assert "FitMe Live VTON" in r_ui.text
