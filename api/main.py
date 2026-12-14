"""
Milestone 3 + Sprint 3 — FitMe Live VTON Secure REST Control Plane API.

Strict Isolation Boundary:
  - Main FitMe backend (`fitmefinal_git`) and B2B smart storefront mirrors communicate
    ONLY via these REST endpoints using the server-to-server `X-API-Key` header.
  - Mints short-lived LiveKit WebRTC tokens and enforces a 25s default session cap
    with instant GPU VRAM purge (~$0.006/session target).
  - Smart In-Memory Session Queue (`max_concurrent_sessions`) with Priority
    "Skip the Line" (`tier="pro"` jumps ahead of `"free"` users in the queue).
  - ROI & Commerce Analytics (`POST /v1/events` + `GET /v1/events/summary`) tracking
    `tryon_start`, `garment_switch`, `snap_hd`, `add_to_cart`, `purchase`, and `return`.
  - 100% ephemeral GPU-VRAM video processing — zero user video bytes ever stored on disk.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import datetime
import hmac
import importlib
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
from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from worker.garment_prep import GarmentPreparer
from worker.joyai_engine import JoyAIConfig, JoyAIEngine, validate_positive_prompt
from worker.torso_mask import GarmentCategory, MaskConfig, TorsoMaskBlender
from worker.video_enhancer import EnhancerConfig, VideoEnhancer
from worker.webrtc_worker import LiveVTONWorker, WorkerOptions

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("fitme.vton.api")

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_CLIENT_HTML = REPO_ROOT / "test-client" / "index.html"

ORIENTATION_DIMS = {
    "fast_landscape": (840, 480),
    "fast_portrait": (480, 840),
    "landscape": (1248, 720),
    "portrait": (720, 1248),
}

ROIEventType = Literal[
    "tryon_start",
    "garment_switch",
    "snap_hd",
    "add_to_cart",
    "purchase",
    "return",
]


# -----------------------------------------------------------------------------
# Configuration & Auth Helpers
# -----------------------------------------------------------------------------

def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _max_concurrent_sessions() -> int:
    try:
        return max(1, int(_env("VTON_MAX_CONCURRENT_SESSIONS", "1")))
    except ValueError:
        return 1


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
    garment_category: GarmentCategory = "upper_body"
    reference_image_url: Optional[str] = Field(default=None, max_length=2048)
    reference_image_b64: Optional[str] = Field(
        default=None,
        max_length=12_000_000,
        description="Optional base64 PNG/JPEG front clothing reference image",
    )
    back_reference_image_url: Optional[str] = Field(default=None, max_length=2048)
    back_reference_image_b64: Optional[str] = Field(
        default=None,
        max_length=12_000_000,
        description="Optional base64 PNG/JPEG back clothing image for 180-degree turn recall",
    )
    enhance: Optional[bool] = Field(
        default=None,
        description="None = auto-enable VLM prompt enhancement when GEMINI_API_KEY is configured; false = instant preset; true = force VLM enhance",
    )
    orientation: Literal["fast_landscape", "fast_portrait", "portrait", "landscape"] = "fast_landscape"
    session_seconds: int = Field(
        default=25,
        ge=10,
        le=120,
        description="Hard server-enforced try-on session duration (default 25s -> ~$0.006/session)",
    )
    tier: Literal["free", "pro"] = Field(
        default="free",
        description="Priority tier: 'pro' skips ahead of 'free' users in the session queue",
    )
    enable_mask: bool = Field(
        default=False,
        description="Optional per-frame Face+Hair Lock (default False: uses JoyAI 1.1 face++ + one-time reference isolation for 0ms mask overhead & zero double-faces)",
    )
    enable_enhancer: bool = Field(
        default=True,
        description="Enable Bright/CAS video enhancer (highlight-safe brightness lift + GPU AMD CAS)",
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
    garment_category: str = "upper_body"
    status: Literal["active", "queued"] = "active"
    tier: Literal["free", "pro"] = "free"
    queue_position: int = 0
    estimated_wait_sec: float = 0.0


class SessionStatusResponse(BaseModel):
    session_id: str
    room_name: str
    garment_id: str
    status: str
    tier: Literal["free", "pro"] = "free"
    remaining_seconds: float
    width: int
    height: int
    queue_position: int = 0
    estimated_wait_sec: float = 0.0
    token: Optional[str] = None
    livekit_url: Optional[str] = None


class PrepareGarmentRequest(BaseModel):
    garment_id: str = Field(..., min_length=1, max_length=128)
    image_url: str = Field(..., min_length=8, max_length=2048)
    back_image_url: Optional[str] = Field(default=None, max_length=2048)
    override_prompt: Optional[str] = Field(default=None, max_length=500)
    garment_category: GarmentCategory = "upper_body"
    enhance: bool = Field(default=False)


class PrepareGarmentResponse(BaseModel):
    garment_id: str
    content_hash: str
    positive_prompt: str
    garment_category: str = "upper_body"
    width: int
    height: int
    cutout_backend: str
    has_back_view: bool = False
    enhanced: bool = False


class ROIEventRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    garment_id: str = Field(..., min_length=1, max_length=128)
    event_type: ROIEventType
    duration_sec: float = Field(default=0.0, ge=0.0, le=3600.0)
    tier: Optional[Literal["free", "pro"]] = None
    storefront_id: Optional[str] = Field(default=None, max_length=128)
    metadata: Optional[dict[str, Any]] = None


class ROIEventResponse(BaseModel):
    event_id: str
    status: Literal["recorded"] = "recorded"
    session_id: str
    garment_id: str
    event_type: ROIEventType
    duration_sec: float
    recorded_at_epoch: int


# -----------------------------------------------------------------------------
# Shared Hot GPU Runtime, Smart Priority Queue & Ephemeral ROI Analytics Store
# -----------------------------------------------------------------------------

@dataclass
class ActiveSession:
    session_id: str
    room_name: str
    garment_id: str
    width: int
    height: int
    session_seconds: int
    tier: Literal["free", "pro"] = "free"
    livekit_url: str = ""
    user_token: str = ""
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    worker_proc: Optional[subprocess.Popen[bytes]] = None
    worker_instance: Optional[LiveVTONWorker] = None
    worker_task: Optional[asyncio.Task[Any]] = None

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.expires_at - time.time())


@dataclass
class QueuedSession:
    session_id: str
    room_name: str
    user_identity: str
    worker_identity: str
    req: CreateSessionRequest
    width: int
    height: int
    ref_bytes: Optional[bytes]
    back_ref_bytes: Optional[bytes]
    resolved_prompt: str
    resolved_category: GarmentCategory
    livekit_url: str
    enqueued_at: float = field(default_factory=time.time)

    @property
    def tier(self) -> Literal["free", "pro"]:
        return self.req.tier


@dataclass(frozen=True)
class RecordedROIEvent:
    event_id: str
    session_id: str
    garment_id: str
    event_type: ROIEventType
    duration_sec: float
    tier: Optional[str]
    storefront_id: Optional[str]
    recorded_at: float
    metadata: Optional[dict[str, Any]] = None


sessions: dict[str, ActiveSession] = {}
wait_queue: list[QueuedSession] = []
roi_events: deque[RecordedROIEvent] = deque(maxlen=10_000)

garment_preparer = GarmentPreparer()
shared_engine: Optional[JoyAIEngine] = None
shared_mask_blender: Optional[TorsoMaskBlender] = None
shared_enhancer: VideoEnhancer = VideoEnhancer(EnhancerConfig())


def reset_control_plane_state() -> None:
    """Clear ephemeral in-memory sessions, queue, and ROI events (used by tests)."""
    for sess in list(sessions.values()):
        if sess.worker_instance is not None:
            sess.worker_instance.request_stop()
        if sess.worker_proc and sess.worker_proc.poll() is None:
            sess.worker_proc.terminate()
    sessions.clear()
    wait_queue.clear()
    roi_events.clear()


def _reap_expired_sessions() -> None:
    """Remove expired active sessions so GPU slots free immediately."""
    now = time.time()
    expired_ids = [sid for sid, s in sessions.items() if s.expires_at <= now]
    for sid in expired_ids:
        sess = sessions.pop(sid, None)
        if sess is None:
            continue
        if sess.worker_instance is not None:
            sess.worker_instance.request_stop()
        if sess.worker_proc and sess.worker_proc.poll() is None:
            sess.worker_proc.terminate()


def _enqueue_with_priority(ticket: QueuedSession) -> int:
    """
    Insert into wait_queue with Priority 'Skip the Line':
      - 'pro' users jump strictly ahead of ALL 'free' users (placed right after
        any already-waiting 'pro' users).
      - 'free' users join the back of the queue.
    Returns 1-based queue position.
    """
    if ticket.tier == "pro":
        insert_idx = 0
        while insert_idx < len(wait_queue) and wait_queue[insert_idx].tier == "pro":
            insert_idx += 1
        wait_queue.insert(insert_idx, ticket)
        return insert_idx + 1
    wait_queue.append(ticket)
    return len(wait_queue)


def _queue_position_and_eta(session_id: str) -> tuple[int, float]:
    """Return 1-based queue position and estimated wait seconds for a queued session."""
    idx = next((i for i, q in enumerate(wait_queue) if q.session_id == session_id), -1)
    if idx < 0:
        return 0, 0.0
    pos = idx + 1
    cap = _max_concurrent_sessions()
    active_rems = sorted(s.remaining_seconds for s in sessions.values() if s.remaining_seconds > 0)
    # Use session_seconds (capped at active session budget) rather than JWT TTL for realistic ETA
    if active_rems:
        base_wait = min(active_rems[0], float(min(s.session_seconds for s in sessions.values())))
    else:
        base_wait = 0.0
    ahead_duration = sum(q.req.session_seconds for q in wait_queue[:idx])
    eta = base_wait + (ahead_duration / float(cap))
    return pos, round(max(1.0, eta), 1)


def _dispatch_worker_for_session(
    *,
    session_id: str,
    room_name: str,
    worker_token: str,
    livekit_url: str,
    req: CreateSessionRequest,
    resolved_prompt: str,
    resolved_category: GarmentCategory,
    width: int,
    height: int,
    ref_bytes: Optional[bytes],
    back_ref_bytes: Optional[bytes],
) -> tuple[Optional[subprocess.Popen[bytes]], Optional[LiveVTONWorker], Optional[asyncio.Task[Any]], bool]:
    worker_proc: Optional[subprocess.Popen[bytes]] = None
    worker_instance: Optional[LiveVTONWorker] = None
    worker_task: Optional[asyncio.Task[Any]] = None
    worker_dispatched = False

    mode = _env("VTON_WORKER_MODE", "passthrough").lower()
    should_dispatch = (
        req.spawn_local_worker
        or _env("VTON_AUTO_SPAWN_LOCAL_WORKER", "0") == "1"
        or (mode == "joyai" and shared_engine is not None and shared_engine.is_loaded)
    )

    if should_dispatch:
        if mode == "joyai" and shared_engine is not None and shared_engine.is_loaded:
            opts = WorkerOptions(
                livekit_url=livekit_url,
                worker_token=worker_token,
                room_name=room_name,
                garment_id=req.garment_id,
                garment_prompt=resolved_prompt,
                garment_category=resolved_category,
                reference_image_bytes=ref_bytes,
                back_reference_image_bytes=back_ref_bytes,
                width=width,
                height=height,
                target_fps=int(_env("VTON_TARGET_FPS", "30")),
                max_seconds=req.session_seconds,
                mode="joyai",
                enable_mask=req.enable_mask,
                enable_enhancer=req.enable_enhancer,
                enhance_prompt=bool(
                    garment_preparer.gemini_api_key if req.enhance is None else req.enhance
                ),
            )
            worker_instance = LiveVTONWorker(
                opts,
                shared_engine=shared_engine,
                shared_mask_blender=shared_mask_blender,
                shared_enhancer=shared_enhancer,
                shared_garment_preparer=garment_preparer,
            )
            worker_task = asyncio.create_task(worker_instance.run())
            worker_dispatched = True
            logger.info(
                "Dispatched in-process GPU VTON worker for room=%s (cat=%s, tier=%s, has_ref=%s, has_back=%s)",
                room_name,
                resolved_category,
                req.tier,
                ref_bytes is not None,
                back_ref_bytes is not None,
            )
        else:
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
                resolved_prompt,
                "--category",
                resolved_category,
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
            if not req.enable_enhancer:
                cmd.append("--no-enhancer")
            worker_proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            worker_dispatched = True
            logger.info("Spawned local VTON worker (pid=%d, mode=%s) for room=%s", worker_proc.pid, mode, room_name)

    return worker_proc, worker_instance, worker_task, worker_dispatched


def _admit_ticket(ticket: QueuedSession) -> tuple[ActiveSession, bool]:
    """Promote a QueuedSession into an ActiveSession, minting tokens & dispatching worker."""
    ttl_seconds = max(ticket.req.session_seconds + 60, int(_env("VTON_TOKEN_TTL_SECONDS", "180")))
    user_token = _mint_livekit_token(ticket.room_name, ticket.user_identity, ttl_seconds, is_worker=False)
    worker_token = _mint_livekit_token(ticket.room_name, ticket.worker_identity, ttl_seconds, is_worker=True)

    worker_proc, worker_instance, worker_task, worker_dispatched = _dispatch_worker_for_session(
        session_id=ticket.session_id,
        room_name=ticket.room_name,
        worker_token=worker_token,
        livekit_url=ticket.livekit_url,
        req=ticket.req,
        resolved_prompt=ticket.resolved_prompt,
        resolved_category=ticket.resolved_category,
        width=ticket.width,
        height=ticket.height,
        ref_bytes=ticket.ref_bytes,
        back_ref_bytes=ticket.back_ref_bytes,
    )

    now = time.time()
    expires_at = now + ttl_seconds
    active = ActiveSession(
        session_id=ticket.session_id,
        room_name=ticket.room_name,
        garment_id=ticket.req.garment_id,
        width=ticket.width,
        height=ticket.height,
        session_seconds=ticket.req.session_seconds,
        tier=ticket.tier,
        livekit_url=ticket.livekit_url,
        user_token=user_token,
        created_at=now,
        expires_at=expires_at,
        worker_proc=worker_proc,
        worker_instance=worker_instance,
        worker_task=worker_task,
    )
    sessions[ticket.session_id] = active
    return active, worker_dispatched


def _promote_waiting_sessions() -> list[str]:
    """Promote head-of-queue sessions ('pro' first!) whenever GPU capacity frees up."""
    _reap_expired_sessions()
    promoted: list[str] = []
    cap = _max_concurrent_sessions()
    while wait_queue and len(sessions) < cap:
        ticket = wait_queue.pop(0)
        _admit_ticket(ticket)
        promoted.append(ticket.session_id)
        logger.info("Promoted queued session %s (tier=%s) to active.", ticket.session_id, ticket.tier)
    return promoted


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload JoyOmniRuntime (FP8) + Apache 2.0 Face+Hair Lock ONCE in GPU mode."""
    global shared_engine, shared_mask_blender
    mode = _env("VTON_WORKER_MODE", "passthrough").lower()
    if mode == "joyai" and _env("VTON_PRELOAD_GPU", "1") == "1":
        logger.info("Preloading JoyAIEngine (FP8) + TorsoMaskBlender (Apache 2.0) into GPU VRAM...")
        shared_engine = JoyAIEngine(JoyAIConfig(mode="joyai"))
        await asyncio.to_thread(shared_engine.load)
        shared_mask_blender = TorsoMaskBlender(MaskConfig())
        await asyncio.to_thread(shared_mask_blender.load)
        garment_preparer.set_mask_blender(shared_mask_blender)
        logger.info(
            "Hot GPU runtime ready! (attn=%s, mask_backend=%s, enhancer=%s)",
            shared_engine.attention_backend,
            shared_mask_blender.backend,
            shared_enhancer.backend,
        )
    yield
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
    version="2.0.0",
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
    _reap_expired_sessions()
    attn = shared_engine.attention_backend if shared_engine else "uninitialized"
    recommended_orientation = "landscape" if attn in ("sageattention", "fa4") else "fast_landscape"
    return {
        "status": "ok",
        "livekit_configured": bool(_env("LIVEKIT_URL") and _env("LIVEKIT_API_KEY") and _env("LIVEKIT_API_SECRET")),
        "api_key_configured": bool(_env("VTON_API_KEY") and _env("VTON_API_KEY") != "replace_with_strong_random_secret_min_32_chars"),
        "gemini_configured": bool(garment_preparer.gemini_api_key or _env("GEMINI_API_KEY")),
        "worker_mode": _env("VTON_WORKER_MODE", "passthrough"),
        "gpu_engine_loaded": bool(shared_engine and shared_engine.is_loaded),
        "attention_backend": attn,
        "recommended_orientation": recommended_orientation,
        "mask_backend": shared_mask_blender.backend if shared_mask_blender else "uninitialized",
        "enhancer_backend": shared_enhancer.backend,
        "active_sessions": len(sessions),
        "max_concurrent_sessions": _max_concurrent_sessions(),
        "queued_sessions": len(wait_queue),
        "cached_garments": len(garment_preparer.list_cached_ids()),
        "recorded_roi_events": len(roi_events),
    }


@app.get("/test-client")
async def serve_test_client() -> FileResponse:
    """Serve local/RunPod browser WebRTC test UI when VTON_ENABLE_TEST_CLIENT=1."""
    if _env("VTON_ENABLE_TEST_CLIENT", "1") != "1":
        raise HTTPException(status_code=404, detail="Test client disabled.")
    if not TEST_CLIENT_HTML.is_file():
        raise HTTPException(status_code=404, detail="test-client/index.html not found.")
    return FileResponse(TEST_CLIENT_HTML, media_type="text/html")


async def _fetch_or_decode_image(
    b64_data: Optional[str],
    url: Optional[str],
    field_name: str,
) -> Optional[bytes]:
    if b64_data:
        raw = b64_data.split(",", 1)[1] if "," in b64_data else b64_data
        try:
            return base64.b64decode(raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid {field_name}_b64: {exc}") from exc
    if url:
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                return resp.content
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not fetch {field_name}_url: {exc}") from exc
    return None


async def _resolve_reference_images(req: CreateSessionRequest) -> tuple[Optional[bytes], Optional[bytes]]:
    front = await _fetch_or_decode_image(req.reference_image_b64, req.reference_image_url, "reference_image")
    back = await _fetch_or_decode_image(
        req.back_reference_image_b64, req.back_reference_image_url, "back_reference_image"
    )
    cached = garment_preparer.get_cached(req.garment_id)
    if cached is not None:
        if front is None:
            front = cached.cutout_png_bytes
        if back is None:
            back = cached.back_cutout_png_bytes
    return front, back


@app.post(
    "/v1/sessions",
    response_model=CreateSessionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
async def create_session(req: CreateSessionRequest, response: Response) -> CreateSessionResponse:
    """
    Create an ephemeral Live VTON session (or enqueue if GPU slots are full).
    Priority 'pro' users automatically skip ahead of 'free' users in the queue.
    """
    livekit_url = _env("LIVEKIT_URL")
    if not livekit_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LIVEKIT_URL is not configured.",
        )

    _promote_waiting_sessions()

    session_id = f"vton_{uuid.uuid4().hex[:16]}"
    room_name = f"fitme-{session_id}"
    width, height = ORIENTATION_DIMS[req.orientation]
    user_identity = f"user-{req.user_id or uuid.uuid4().hex[:8]}"
    worker_identity = f"worker-{session_id}"

    ref_bytes, back_ref_bytes = await _resolve_reference_images(req)
    resolved_category: GarmentCategory = req.garment_category
    resolved_prompt = req.garment_prompt
    effective_enhance = bool(
        (garment_preparer.gemini_api_key or _env("GEMINI_API_KEY"))
        if req.enhance is None
        else req.enhance
    )

    # Auto-detect category + tailored prompt when caller passes garment_category='auto'
    if resolved_category == "auto":
        cached = garment_preparer.get_cached(req.garment_id)
        if cached is not None:
            resolved_category = cached.garment_category  # type: ignore[assignment]
        elif ref_bytes is not None:
            detected_cat, auto_prompt = await garment_preparer.auto_classify_and_prompt(
                ref_bytes, fallback_category="upper_body", fallback_prompt=req.garment_prompt
            )
            resolved_category = detected_cat  # type: ignore[assignment]
            if effective_enhance:
                resolved_prompt = auto_prompt
        else:
            resolved_category = "upper_body"
    elif effective_enhance and ref_bytes is not None:
        resolved_prompt = await garment_preparer.generate_positive_prompt(
            ref_bytes,
            fallback_prompt=req.garment_prompt,
            garment_category=resolved_category,
        )

    ticket = QueuedSession(
        session_id=session_id,
        room_name=room_name,
        user_identity=user_identity,
        worker_identity=worker_identity,
        req=req,
        width=width,
        height=height,
        ref_bytes=ref_bytes,
        back_ref_bytes=back_ref_bytes,
        resolved_prompt=resolved_prompt,
        resolved_category=resolved_category,
        livekit_url=livekit_url,
    )

    # Smart Budget Queue: enforce max_concurrent_sessions; 'pro' skips ahead of 'free'!
    if len(sessions) >= _max_concurrent_sessions():
        _enqueue_with_priority(ticket)
        pos, eta = _queue_position_and_eta(session_id)
        response.status_code = status.HTTP_202_ACCEPTED
        logger.info(
            "Queued session %s (cat=%s, tier=%s, pos=%d, eta=%.1fs, active=%d/%d)",
            session_id,
            resolved_category,
            req.tier,
            pos,
            eta,
            len(sessions),
            _max_concurrent_sessions(),
        )
        return CreateSessionResponse(
            session_id=session_id,
            room_name=room_name,
            livekit_url=livekit_url,
            token="",
            expires_at_epoch=0,
            session_seconds=req.session_seconds,
            width=width,
            height=height,
            worker_dispatched=False,
            garment_category=resolved_category,
            status="queued",
            tier=req.tier,
            queue_position=pos,
            estimated_wait_sec=eta,
        )

    active, worker_dispatched = _admit_ticket(ticket)
    response.status_code = status.HTTP_201_CREATED
    return CreateSessionResponse(
        session_id=active.session_id,
        room_name=active.room_name,
        livekit_url=livekit_url,
        token=active.user_token,
        expires_at_epoch=int(active.expires_at),
        session_seconds=active.session_seconds,
        width=active.width,
        height=active.height,
        worker_dispatched=worker_dispatched,
        garment_category=resolved_category,
        status="active",
        tier=active.tier,
        queue_position=0,
        estimated_wait_sec=0.0,
    )


@app.get(
    "/v1/sessions/{session_id}",
    response_model=SessionStatusResponse,
    dependencies=[Depends(require_api_key)],
)
async def get_session(session_id: str) -> SessionStatusResponse:
    _promote_waiting_sessions()

    sess = sessions.get(session_id)
    if sess is not None:
        rem = sess.remaining_seconds
        return SessionStatusResponse(
            session_id=sess.session_id,
            room_name=sess.room_name,
            garment_id=sess.garment_id,
            status="active" if rem > 0 else "expired",
            tier=sess.tier,
            remaining_seconds=round(rem, 1),
            width=sess.width,
            height=sess.height,
            queue_position=0,
            estimated_wait_sec=0.0,
            token=sess.user_token,
            livekit_url=sess.livekit_url,
        )

    queued = next((q for q in wait_queue if q.session_id == session_id), None)
    if queued is not None:
        pos, eta = _queue_position_and_eta(session_id)
        return SessionStatusResponse(
            session_id=queued.session_id,
            room_name=queued.room_name,
            garment_id=queued.req.garment_id,
            status="queued",
            tier=queued.tier,
            remaining_seconds=float(queued.req.session_seconds),
            width=queued.width,
            height=queued.height,
            queue_position=pos,
            estimated_wait_sec=eta,
        )

    raise HTTPException(status_code=404, detail="Session not found.")


@app.delete(
    "/v1/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
async def delete_session(session_id: str) -> dict[str, Any]:
    # Allow cancelling a queued ticket cleanly
    queued_idx = next((i for i, q in enumerate(wait_queue) if q.session_id == session_id), -1)
    if queued_idx >= 0:
        wait_queue.pop(queued_idx)
        return {"status": "cancelled_from_queue", "session_id": session_id, "promoted": []}

    sess = sessions.pop(session_id, None)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")

    if sess.worker_instance is not None:
        sess.worker_instance.request_stop()
    if sess.worker_proc and sess.worker_proc.poll() is None:
        sess.worker_proc.terminate()

    # Instant VRAM purge if running in-process on GPU
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    # Best-effort LiveKit room cleanup
    try:
        from livekit import api as lk_api

        lk_url = _env("LIVEKIT_URL").replace("wss://", "https://").replace("ws://", "http://")
        async with lk_api.LiveKitAPI(lk_url, _env("LIVEKIT_API_KEY"), _env("LIVEKIT_API_SECRET")) as lk:
            await lk.room.delete_room(lk_api.DeleteRoomRequest(room=sess.room_name))
    except Exception as exc:
        logger.debug("LiveKit room cleanup skipped for %s: %s", sess.room_name, exc)

    promoted = _promote_waiting_sessions()
    return {"status": "terminated", "session_id": session_id, "promoted": promoted}


@app.post(
    "/v1/garments/prepare",
    response_model=PrepareGarmentResponse,
    dependencies=[Depends(require_api_key)],
)
async def prepare_garment_endpoint(req: PrepareGarmentRequest) -> PrepareGarmentResponse:
    """Pre-compute and cache garment cutout (+ optional back angle & VLM prompt)."""
    try:
        prepared = await garment_preparer.prepare_from_url(
            garment_id=req.garment_id,
            image_url=req.image_url,
            back_image_url=req.back_image_url,
            override_prompt=req.override_prompt,
            enhance=req.enhance,
            garment_category=req.garment_category,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Garment preparation failed: {exc}") from exc

    return PrepareGarmentResponse(
        garment_id=prepared.garment_id,
        content_hash=prepared.content_hash,
        positive_prompt=prepared.positive_prompt,
        garment_category=prepared.garment_category,
        width=prepared.width,
        height=prepared.height,
        cutout_backend=prepared.cutout_backend,
        has_back_view=prepared.has_back_view,
        enhanced=prepared.enhanced,
    )


@app.post(
    "/v1/events",
    response_model=ROIEventResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
async def record_roi_event(req: ROIEventRequest) -> ROIEventResponse:
    """
    Record ephemeral commerce & ROI analytics events (zero video/PII) so FitMe
    and B2B smart storefront mirrors track conversion lift & return reduction from Day 1.
    """
    now = time.time()
    event_id = f"evt_{uuid.uuid4().hex[:14]}"
    rec = RecordedROIEvent(
        event_id=event_id,
        session_id=req.session_id,
        garment_id=req.garment_id,
        event_type=req.event_type,
        duration_sec=req.duration_sec,
        tier=req.tier,
        storefront_id=req.storefront_id,
        recorded_at=now,
        metadata=req.metadata,
    )
    roi_events.append(rec)
    logger.info(
        "ROI_EVENT event_id=%s type=%s session=%s garment=%s duration=%.1fs tier=%s storefront=%s",
        event_id,
        req.event_type,
        req.session_id,
        req.garment_id,
        req.duration_sec,
        req.tier or "n/a",
        req.storefront_id or "fitme",
    )
    return ROIEventResponse(
        event_id=event_id,
        session_id=req.session_id,
        garment_id=req.garment_id,
        event_type=req.event_type,
        duration_sec=req.duration_sec,
        recorded_at_epoch=int(now),
    )


@app.get(
    "/v1/events/summary",
    dependencies=[Depends(require_api_key)],
)
async def roi_events_summary() -> dict[str, Any]:
    """Aggregate ROI conversion lift & return reduction metrics across recorded events."""
    counts: dict[str, int] = {
        "tryon_start": 0,
        "garment_switch": 0,
        "snap_hd": 0,
        "add_to_cart": 0,
        "purchase": 0,
        "return": 0,
    }
    durations: list[float] = []
    for ev in roi_events:
        counts[ev.event_type] = counts.get(ev.event_type, 0) + 1
        if ev.duration_sec > 0:
            durations.append(ev.duration_sec)

    starts = counts["tryon_start"]
    purchases = counts["purchase"]
    return {
        "total_events": len(roi_events),
        "counts_by_type": counts,
        "avg_duration_sec": round(sum(durations) / len(durations), 2) if durations else 0.0,
        "tryon_to_cart_rate": round(counts["add_to_cart"] / starts, 4) if starts > 0 else 0.0,
        "tryon_to_purchase_rate": round(purchases / starts, 4) if starts > 0 else 0.0,
        "return_rate": round(counts["return"] / purchases, 4) if purchases > 0 else 0.0,
    }


@app.post(
    "/v1/admin/hot-reload",
    dependencies=[Depends(require_api_key)],
)
async def hot_reload_worker_modules(force: bool = False) -> dict[str, Any]:
    """
    0.2-second live Python hot-reload for `video_enhancer`, `torso_mask`, `garment_prep`,
    and `webrtc_worker` WITHOUT touching `shared_engine` (`JoyOmniRuntime` 47 GB stays
    100% hot in GPU VRAM — zero 20-minute model reloads!).
    """
    global GarmentPreparer, MaskConfig, TorsoMaskBlender, EnhancerConfig, VideoEnhancer
    global LiveVTONWorker, WorkerOptions, shared_mask_blender, shared_enhancer, garment_preparer

    _reap_expired_sessions()
    if sessions and not force:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{len(sessions)} active session(s) running. End sessions or pass ?force=true.",
        )

    t0 = time.perf_counter()
    reloaded: list[str] = []

    import worker.garment_prep as gp_mod
    import worker.torso_mask as tm_mod
    import worker.video_enhancer as ve_mod
    import worker.webrtc_worker as ww_mod

    for name, mod in (
        ("worker.video_enhancer", ve_mod),
        ("worker.torso_mask", tm_mod),
        ("worker.garment_prep", gp_mod),
        ("worker.webrtc_worker", ww_mod),
    ):
        importlib.reload(mod)
        reloaded.append(name)

    EnhancerConfig = ve_mod.EnhancerConfig
    VideoEnhancer = ve_mod.VideoEnhancer
    MaskConfig = tm_mod.MaskConfig
    TorsoMaskBlender = tm_mod.TorsoMaskBlender
    GarmentPreparer = gp_mod.GarmentPreparer
    LiveVTONWorker = ww_mod.LiveVTONWorker
    WorkerOptions = ww_mod.WorkerOptions

    shared_enhancer = VideoEnhancer(EnhancerConfig())

    prev_cache = getattr(garment_preparer, "_cache", {})
    garment_preparer = GarmentPreparer()
    garment_preparer._cache.update(prev_cache)

    was_mask_loaded = shared_mask_blender is not None and shared_mask_blender.backend != "uninitialized"
    if was_mask_loaded:
        shared_mask_blender = TorsoMaskBlender(MaskConfig())
        await asyncio.to_thread(shared_mask_blender.load)
        garment_preparer.set_mask_blender(shared_mask_blender)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "Hot-reloaded %s in %.2f ms (gpu_engine_preserved=%s, mask=%s, enhancer=%s)",
        reloaded,
        elapsed_ms,
        bool(shared_engine and shared_engine.is_loaded),
        shared_mask_blender.backend if shared_mask_blender else "uninitialized",
        shared_enhancer.backend,
    )
    return {
        "status": "reloaded",
        "reloaded_modules": reloaded,
        "elapsed_ms": elapsed_ms,
        "gpu_engine_preserved": True,
        "gpu_engine_loaded": bool(shared_engine and shared_engine.is_loaded),
        "mask_backend": shared_mask_blender.backend if shared_mask_blender else "uninitialized",
        "enhancer_backend": shared_enhancer.backend,
    }
