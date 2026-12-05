"""
Milestone 3 — FitMe Live VTON Secure REST Control Plane API.

Strict Isolation Boundary:
  - Main FitMe backend (`fitmefinal_git`) communicates ONLY via these REST endpoints
    using the server-to-server `X-API-Key` header (`VTON_API_KEY`).
  - Mints short-lived (2-5 min) LiveKit WebRTC tokens and enforces configurable
    session durations (default 30s).
  - In production (`VTON_WORKER_MODE=joyai`), preloads `JoyOmniRuntime` (FP8) and
    `TorsoMaskBlender` (Apache 2.0 Face/Bg Lock) ONCE at startup and runs each
    user's `LiveVTONWorker` as an ephemeral in-process asyncio task — zero 3-min
    model reload per session, zero video bytes ever stored on disk.
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import hmac
import logging
import os
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from worker.garment_prep import GarmentPreparer
from worker.joyai_engine import JoyAIConfig, JoyAIEngine, validate_positive_prompt
from worker.torso_mask import MaskConfig, TorsoMaskBlender
from worker.webrtc_worker import LiveVTONWorker, WorkerOptions

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("fitme.vton.api")

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_CLIENT_HTML = REPO_ROOT / "test-client" / "index.html"


# -----------------------------------------------------------------------------
# Configuration & Auth Helpers
# -----------------------------------------------------------------------------

def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Constant-time server-to-server X-API-Key authentication."""
    expected = _env("VTON_API_KEY")
    if not expected or expected == "replace_with_strong_random_secret_min_32_chars":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="VTON_API_KEY is not configured on the server.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key.",
        )


def _mint_livekit_token(
    room_name: str,
    identity: str,
    ttl_seconds: int,
    is_worker: bool = False,
) -> str:
    """Mint a short-lived LiveKit JWT for either the end user or the GPU worker."""
    from livekit import api as lk_api

    api_key = _env("LIVEKIT_API_KEY")
    api_secret = _env("LIVEKIT_API_SECRET")
    if not api_key or not api_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LIVEKIT_API_KEY / LIVEKIT_API_SECRET not configured.",
        )

    grants = lk_api.VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )
    token = (
        lk_api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name("vton-gpu-worker" if is_worker else "fitme-user")
        .with_grants(grants)
        .with_ttl(datetime.timedelta(seconds=ttl_seconds))
    )
    return token.to_jwt()


# -----------------------------------------------------------------------------
# Request / Response Schemas
# -----------------------------------------------------------------------------

class CreateSessionRequest(BaseModel):
    user_id: Optional[str] = Field(default=None, max_length=128, description="Opaque caller user ID")
    garment_id: str = Field(..., min_length=1, max_length=128)
    garment_prompt: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Positive-only garment description (color, fabric, cut, fit)",
    )
    garment_category: Literal["upper_body", "lower_body", "full_body"] = "upper_body"
    reference_image_url: Optional[str] = Field(default=None, max_length=2048)
    reference_image_b64: Optional[str] = Field(
        default=None,
        max_length=12_000_000,
        description="Optional base64 PNG/JPEG clothing reference image for Reference Try-On",
    )
    orientation: Literal["fast_landscape", "fast_portrait", "portrait", "landscape"] = "fast_landscape"
    session_seconds: int = Field(
        default=30,
        ge=10,
        le=120,
        description="Hard server-enforced try-on session duration (seconds)",
    )
    enable_mask: bool = Field(
        default=True,
        description="Enable Apache 2.0 GPU Face & Background Lock",
    )
    spawn_local_worker: bool = Field(
        default=False,
        description="Spawn worker automatically (in-process on RunPod GPU, subprocess on local Mac)",
    )

    @field_validator("garment_prompt")
    @classmethod
    def check_positive_prompt(cls, v: str) -> str:
        return validate_positive_prompt(v)


class CreateSessionResponse(BaseModel):
    session_id: str
    room_name: str
    livekit_url: str
    token: str
    expires_at_epoch: int
    session_seconds: int
    width: int
    height: int
    worker_dispatched: bool


class SessionStatusResponse(BaseModel):
    session_id: str
    room_name: str
    garment_id: str
    status: str
    remaining_seconds: float
    width: int
    height: int


class PrepareGarmentRequest(BaseModel):
    garment_id: str = Field(..., min_length=1, max_length=128)
    image_url: str = Field(..., min_length=8, max_length=2048)
    override_prompt: Optional[str] = Field(default=None, max_length=500)


class PrepareGarmentResponse(BaseModel):
    garment_id: str
    content_hash: str
    positive_prompt: str
    width: int
    height: int
    cutout_backend: str


# -----------------------------------------------------------------------------
# Shared Hot GPU Runtime & Ephemeral In-Memory Session Registry
# -----------------------------------------------------------------------------

@dataclass
class ActiveSession:
    session_id: str
    room_name: str
    garment_id: str
    width: int
    height: int
    session_seconds: int
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    worker_proc: Optional[subprocess.Popen[bytes]] = None
    worker_instance: Optional[LiveVTONWorker] = None
    worker_task: Optional[asyncio.Task[Any]] = None

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.expires_at - time.time())


sessions: dict[str, ActiveSession] = {}
garment_preparer = GarmentPreparer()
shared_engine: Optional[JoyAIEngine] = None
shared_mask_blender: Optional[TorsoMaskBlender] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload JoyOmniRuntime (FP8) + Apache 2.0 Face/Bg Lock ONCE in GPU mode."""
    global shared_engine, shared_mask_blender
    mode = _env("VTON_WORKER_MODE", "passthrough").lower()
    if mode == "joyai" and _env("VTON_PRELOAD_GPU", "1") == "1":
        logger.info("Preloading JoyAIEngine (FP8) + TorsoMaskBlender (Apache 2.0) into GPU VRAM...")
        shared_engine = JoyAIEngine(JoyAIConfig(mode="joyai"))
        await asyncio.to_thread(shared_engine.load)
        shared_mask_blender = TorsoMaskBlender(MaskConfig())
        await asyncio.to_thread(shared_mask_blender.load)
        logger.info(
            "Hot GPU runtime ready! (mask_backend=%s)",
            shared_mask_blender.backend,
        )
    yield
    # Graceful shutdown of any active sessions
    for sess in list(sessions.values()):
        if sess.worker_instance is not None:
            sess.worker_instance.request_stop()
        if sess.worker_proc and sess.worker_proc.poll() is None:
            sess.worker_proc.terminate()


# -----------------------------------------------------------------------------
# FastAPI Application
# -----------------------------------------------------------------------------

app = FastAPI(
    title="FitMe Live VTON Control Plane",
    version="1.1.0",
    description="Standalone REST Control API for ephemeral real-time virtual try-on sessions.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock down to FitMe origins in production
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, object]:
    """Readiness probe (never exposes secrets)."""
    return {
        "status": "ok",
        "livekit_configured": bool(_env("LIVEKIT_URL") and _env("LIVEKIT_API_KEY") and _env("LIVEKIT_API_SECRET")),
        "api_key_configured": bool(_env("VTON_API_KEY") and _env("VTON_API_KEY") != "replace_with_strong_random_secret_min_32_chars"),
        "worker_mode": _env("VTON_WORKER_MODE", "passthrough"),
        "gpu_engine_loaded": bool(shared_engine and shared_engine.is_loaded),
        "mask_backend": shared_mask_blender.backend if shared_mask_blender else "uninitialized",
        "active_sessions": sum(1 for s in sessions.values() if s.remaining_seconds > 0),
    }


@app.get("/test-client")
async def serve_test_client() -> FileResponse:
    """Serve local/RunPod browser WebRTC test UI when VTON_ENABLE_TEST_CLIENT=1."""
    if _env("VTON_ENABLE_TEST_CLIENT", "1") != "1":
        raise HTTPException(status_code=404, detail="Test client disabled.")
    if not TEST_CLIENT_HTML.is_file():
        raise HTTPException(status_code=404, detail="test-client/index.html not found.")
    return FileResponse(TEST_CLIENT_HTML, media_type="text/html")


async def _resolve_reference_bytes(req: CreateSessionRequest) -> Optional[bytes]:
    if req.reference_image_b64:
        raw = req.reference_image_b64
        if "," in raw:
            raw = raw.split(",", 1)[1]
        try:
            return base64.b64decode(raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid reference_image_b64: {exc}") from exc
    if req.reference_image_url:
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(req.reference_image_url)
                resp.raise_for_status()
                return resp.content
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not fetch reference_image_url: {exc}") from exc
    cached = garment_preparer.get_cached(req.garment_id)
    if cached is not None:
        return cached.cutout_png_bytes
    return None


@app.post(
    "/v1/sessions",
    response_model=CreateSessionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
async def create_session(req: CreateSessionRequest) -> CreateSessionResponse:
    """
    Create an ephemeral Live VTON session and return a short-lived LiveKit WebRTC
    token + Room URL. The main FitMe backend forwards this to the client app.
    """
    livekit_url = _env("LIVEKIT_URL")
    if not livekit_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LIVEKIT_URL is not configured.",
        )

    session_id = f"vton_{uuid.uuid4().hex[:16]}"
    room_name = f"fitme-{session_id}"
    ttl_seconds = max(req.session_seconds + 60, int(_env("VTON_TOKEN_TTL_SECONDS", "180")))
    ORIENTATION_DIMS = {
        "fast_landscape": (840, 480),
        "fast_portrait": (480, 840),
        "landscape": (1248, 720),
        "portrait": (720, 1248),
    }
    width, height = ORIENTATION_DIMS[req.orientation]

    user_identity = f"user-{req.user_id or uuid.uuid4().hex[:8]}"
    worker_identity = f"worker-{session_id}"

    user_token = _mint_livekit_token(room_name, user_identity, ttl_seconds, is_worker=False)
    worker_token = _mint_livekit_token(room_name, worker_identity, ttl_seconds, is_worker=True)

    ref_bytes = await _resolve_reference_bytes(req)

    worker_proc: Optional[subprocess.Popen[bytes]] = None
    worker_instance: Optional[LiveVTONWorker] = None
    worker_task: Optional[asyncio.Task[Any]] = None
    worker_dispatched = False

    mode = _env("VTON_WORKER_MODE", "passthrough").lower()
    should_dispatch = req.spawn_local_worker or _env("VTON_AUTO_SPAWN_LOCAL_WORKER", "0") == "1" or (
        mode == "joyai" and shared_engine is not None and shared_engine.is_loaded
    )

    if should_dispatch:
        if mode == "joyai" and shared_engine is not None and shared_engine.is_loaded:
            # Production RunPod GPU path: reuse hot in-process JoyOmniRuntime (instant start!)
            opts = WorkerOptions(
                livekit_url=livekit_url,
                worker_token=worker_token,
                room_name=room_name,
                garment_prompt=req.garment_prompt,
                garment_category=req.garment_category,
                reference_image_bytes=ref_bytes,
                width=width,
                height=height,
                target_fps=int(_env("VTON_TARGET_FPS", "30")),
                max_seconds=req.session_seconds,
                mode="joyai",
                enable_mask=req.enable_mask,
            )
            worker_instance = LiveVTONWorker(
                opts,
                shared_engine=shared_engine,
                shared_mask_blender=shared_mask_blender,
            )
            worker_task = asyncio.create_task(worker_instance.run())
            worker_dispatched = True
            logger.info("Dispatched in-process GPU VTON worker for room=%s (has_ref=%s)", room_name, ref_bytes is not None)
        else:
            # Local Mac passthrough path: lightweight subprocess
            cmd = [
                sys.executable,
                "-m",
                "worker.webrtc_worker",
                "--url",
                livekit_url,
                "--token",
                worker_token,
                "--room",
                room_name,
                "--prompt",
                req.garment_prompt,
                "--category",
                req.garment_category,
                "--width",
                str(width),
                "--height",
                str(height),
                "--max-seconds",
                str(req.session_seconds),
                "--mode",
                mode,
            ]
            if not req.enable_mask:
                cmd.append("--no-mask")
            worker_proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            worker_dispatched = True
            logger.info("Spawned local VTON worker (pid=%d, mode=%s) for room=%s", worker_proc.pid, mode, room_name)

    now = time.time()
    expires_at = now + ttl_seconds
    sessions[session_id] = ActiveSession(
        session_id=session_id,
        room_name=room_name,
        garment_id=req.garment_id,
        width=width,
        height=height,
        session_seconds=req.session_seconds,
        created_at=now,
        expires_at=expires_at,
        worker_proc=worker_proc,
        worker_instance=worker_instance,
        worker_task=worker_task,
    )

    return CreateSessionResponse(
        session_id=session_id,
        room_name=room_name,
        livekit_url=livekit_url,
        token=user_token,
        expires_at_epoch=int(expires_at),
        session_seconds=req.session_seconds,
        width=width,
        height=height,
        worker_dispatched=worker_dispatched,
    )


@app.get(
    "/v1/sessions/{session_id}",
    response_model=SessionStatusResponse,
    dependencies=[Depends(require_api_key)],
)
async def get_session(session_id: str) -> SessionStatusResponse:
    sess = sessions.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    rem = sess.remaining_seconds
    return SessionStatusResponse(
        session_id=sess.session_id,
        room_name=sess.room_name,
        garment_id=sess.garment_id,
        status="active" if rem > 0 else "expired",
        remaining_seconds=round(rem, 1),
        width=sess.width,
        height=sess.height,
    )


@app.delete(
    "/v1/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
async def delete_session(session_id: str) -> dict[str, str]:
    sess = sessions.pop(session_id, None)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")

    if sess.worker_instance is not None:
        sess.worker_instance.request_stop()
    if sess.worker_proc and sess.worker_proc.poll() is None:
        sess.worker_proc.terminate()

    # Best-effort LiveKit room cleanup
    try:
        from livekit import api as lk_api

        lk_url = _env("LIVEKIT_URL").replace("wss://", "https://").replace("ws://", "http://")
        async with lk_api.LiveKitAPI(lk_url, _env("LIVEKIT_API_KEY"), _env("LIVEKIT_API_SECRET")) as lk:
            await lk.room.delete_room(lk_api.DeleteRoomRequest(room=sess.room_name))
    except Exception as exc:
        logger.debug("LiveKit room cleanup skipped for %s: %s", sess.room_name, exc)

    return {"status": "terminated", "session_id": session_id}


@app.post(
    "/v1/garments/prepare",
    response_model=PrepareGarmentResponse,
    dependencies=[Depends(require_api_key)],
)
async def prepare_garment_endpoint(req: PrepareGarmentRequest) -> PrepareGarmentResponse:
    """Pre-compute and cache garment cutout + VLM positive conditioning prompt."""
    try:
        prepared = await garment_preparer.prepare_from_url(
            garment_id=req.garment_id,
            image_url=req.image_url,
            override_prompt=req.override_prompt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Garment preparation failed: {exc}") from exc

    return PrepareGarmentResponse(
        garment_id=prepared.garment_id,
        content_hash=prepared.content_hash,
        positive_prompt=prepared.positive_prompt,
        width=prepared.width,
        height=prepared.height,
        cutout_backend=prepared.cutout_backend,
    )
