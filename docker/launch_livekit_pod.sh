#!/usr/bin/env bash
# =============================================================================
# One-Command RunPod RTX 5090 / L40S / Blackwell LiveKit + JoyAI 1.1 FP8 Launcher
#
# Restores saved FP8 joyomni_ops + 49/49 compiled VAE Triton/Inductor caches
# from your Global Volume (/workspace/saved_build), installs locked deps with
# zero torch/triton/fastapi breakage, supports optional regional NVMe / Tensorizer
# checkpoints (`VTON_NVME_CHECKPOINT_DIR`) for <45s cold boot, wires native
# SageAttention (`JOYOMNI_SAGE_ATTN=1` with automatic FA4/SDPA fallback), and
# boots the Control Plane API + Hot JoyOmniRuntime (FP8) + Enhancer + Face+Hair
# Lock on Port 8000!
#
# Usage on a fresh RunPod RTX 5090 / L40S (CUDA 12.8.1) pod with fitme-vton-weights:
#   export LIVEKIT_URL="wss://..."
#   export LIVEKIT_API_KEY="API..."
#   export LIVEKIT_API_SECRET="..."
#   export VTON_API_KEY="fitme-local-test-secret-1234567890"
#   bash /app/docker/launch_livekit_pod.sh
# =============================================================================

set -euo pipefail

: "${LIVEKIT_URL:?Set LIVEKIT_URL before running launch_livekit_pod.sh}"
: "${LIVEKIT_API_KEY:?Set LIVEKIT_API_KEY before running launch_livekit_pod.sh}"
: "${LIVEKIT_API_SECRET:?Set LIVEKIT_API_SECRET before running launch_livekit_pod.sh}"
export VTON_API_KEY="${VTON_API_KEY:-fitme-local-test-secret-1234567890}"

echo "==================================================================="
echo " FitMe Live VTON — One-Command GPU LiveKit + JoyAI 1.1 FP8 Boot"
echo "==================================================================="

# 1. Local NVMe cache dirs (NEVER write frequent caches to Global Volume)
export LOCAL_CACHE_DIR=/tmp/vton_caches
export HF_HOME=/tmp/vton_caches/huggingface
export TRITON_CACHE_DIR=/tmp/vton_caches/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/vton_caches/torchinductor
export TRT_ENGINE_CACHE_DIR=/tmp/vton_caches/tensorrt
export JOYOMNI_RECORD_DIR=/tmp/vton_recordings

# Optional regional NVMe / Tensorizer fast checkpoint directory (<45s load!)
if [[ -n "${VTON_NVME_CHECKPOINT_DIR:-}" && -f "${VTON_NVME_CHECKPOINT_DIR}/JoyAI-Video-Edit/dit/joyai_video_edit_dit_1101_face++.pth" ]]; then
    echo "[NVMe] Using fast regional NVMe checkpoints: ${VTON_NVME_CHECKPOINT_DIR}"
    export CHECKPOINTS_DIR="${VTON_NVME_CHECKPOINT_DIR}"
    export JOYOMNI_CKPT_ROOT="${VTON_NVME_CHECKPOINT_DIR}"
else
    export CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-/workspace/checkpoints}"
    export JOYOMNI_CKPT_ROOT="${JOYOMNI_CKPT_ROOT:-$CHECKPOINTS_DIR}"
fi

mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRT_ENGINE_CACHE_DIR" "$JOYOMNI_RECORD_DIR"

# 2. Restore saved FP8 joyomni_ops + 49/49 compiled VAE caches (~5 sec)
if [[ -f /workspace/saved_build/joyomni_ops_py312_cu128.tar.gz ]]; then
    echo "[1/4] Restoring precompiled FP8 joyomni_ops..."
    tar -xzf /workspace/saved_build/joyomni_ops_py312_cu128.tar.gz -C /usr/local/lib/python3.12/dist-packages
fi
if [[ -f /workspace/saved_build/vton_triton_inductor_cache.tar.gz ]]; then
    echo "[1/4] Restoring 49/49 compiled Triton/Inductor VAE caches..."
    tar -xzf /workspace/saved_build/vton_triton_inductor_cache.tar.gz -C /tmp/vton_caches
fi

# 3. Clone JoyAI-Video-Edit (if missing) & link checkpoints (NVMe or Global Volume)
if [[ ! -d /opt/JoyAI-Video-Edit ]]; then
    echo "[2/4] Cloning JoyAI-Video-Edit deploy code..."
    git clone --depth 1 https://github.com/jd-opensource/JoyAI-Video-Edit.git /opt/JoyAI-Video-Edit
fi
mkdir -p /opt/JoyAI-Video-Edit/deploy/deps
ln -sfn "$CHECKPOINTS_DIR" /opt/JoyAI-Video-Edit/deploy/deps/checkpoints

# 3b. Ensure libegl1 / libgles2 exist so Apache 2.0 MediaPipe Face+Hair Lock loads cleanly
if ! ldconfig -p 2>/dev/null | grep -q "libEGL.so.1"; then
    echo "[2.5/4] Installing libegl1 + libgles2 for Apache 2.0 Face+Hair Lock..."
    apt-get update -qq && apt-get install -y -qq libegl1 libgles2 >/dev/null 2>&1 || true
fi

# 4. Install locked dependencies (prevents torch/triton/fastapi ABI mismatch!)
echo "[3/4] Installing locked Python dependencies..."
export PIP_CACHE_DIR=/tmp/vton_caches/pip
mkdir -p "$PIP_CACHE_DIR"
printf "torch==2.8.0+cu128\ntriton==3.4.0\nfastapi==0.117.1\nstarlette==0.48.0\n" > /tmp/vton_constraints.txt
grep -viE "^(torch|torchaudio|torchvision|torchao)" /opt/JoyAI-Video-Edit/deploy/requirements.txt > /tmp/joyai_reqs.txt
pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 \
    -c /tmp/vton_constraints.txt --ignore-installed PyJWT \
    -r /tmp/joyai_reqs.txt \
    livekit livekit-api pydantic-settings python-dotenv mediapipe "onnxruntime-gpu==1.26.0"
pip uninstall -y torchaudio torchao >/dev/null 2>&1 || true

# 4b. Ensure Apache 2.0 selfie_multiclass_256x256.onnx exists on persistent volume for ~1.5 ms GPU mask!
if [[ ! -f "${CHECKPOINTS_DIR}/selfie_multiclass_256x256.onnx" ]]; then
    echo "[3.5/4] Ensuring Apache 2.0 selfie_multiclass_256x256.onnx for ~1.5 ms GPU Face+Hair Lock..."
    python3 /app/worker/convert_mask_onnx.py --checkpoints-dir "$CHECKPOINTS_DIR" || true
fi

# Optional native SageAttention install (set VTON_INSTALL_SAGE_ATTN=1)
if [[ "${VTON_INSTALL_SAGE_ATTN:-0}" == "1" ]]; then
    echo "[3.6/4] Installing SageAttention for maximum 30 FPS throughput..."
    pip install -q sageattention || true
fi

# 5. Auto-select JOYOMNI_LOW_VRAM if caller did not explicitly set it
#    (>=60 GB VRAM: LOW_VRAM=0; 32 GB RTX 5090 / 48 GB L40S: LOW_VRAM=1 avoids 47 GB staging OOM)
if [[ -z "${JOYOMNI_LOW_VRAM:-}" ]]; then
    VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo "0")
    if [[ "${VRAM_MB:-0}" -ge 60000 ]]; then
        export JOYOMNI_LOW_VRAM=0
    else
        export JOYOMNI_LOW_VRAM=1
    fi
fi

# 6. Launch Control Plane API + Hot JoyOmniRuntime (FP8) + Enhancer + Face+Hair Lock
echo "[4/4] Starting FitMe Live VTON Control Plane + Hot GPU Engine on Port 8000..."
export PYTHONPATH="/app:/opt/JoyAI-Video-Edit:/opt/JoyAI-Video-Edit/deploy:${PYTHONPATH:-}"
export VTON_WORKER_MODE=joyai
export VTON_PRELOAD_GPU=1
export VTON_ENABLE_TEST_CLIENT=1
export VTON_DEFAULT_WIDTH="${VTON_DEFAULT_WIDTH:-1248}"
export VTON_DEFAULT_HEIGHT="${VTON_DEFAULT_HEIGHT:-720}"
export VTON_TARGET_FPS="${VTON_TARGET_FPS:-30}"
export VTON_SESSION_MAX_SECONDS="${VTON_SESSION_MAX_SECONDS:-25}"
export VTON_PUBLISH_BITRATE_BPS="${VTON_PUBLISH_BITRATE_BPS:-7000000}"
export VTON_MAX_INFLIGHT_CHUNKS="${VTON_MAX_INFLIGHT_CHUNKS:-2}"
export VTON_CPU_MASK_STRIDE="${VTON_CPU_MASK_STRIDE:-2}"
export VTON_FAST_BOOT="${VTON_FAST_BOOT:-1}"
export JOYOMNI_SKIP_LOAD_WARMUP="${JOYOMNI_SKIP_LOAD_WARMUP:-1}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOYOMNI_FP8_IMG=1
export JOYOMNI_FP8_TXT=1
export JOYOMNI_FP8_FAST_ACCUM=0
export JOYOMNI_CUDA_GRAPH=1
export JOYOMNI_SAGE_ATTN="${JOYOMNI_SAGE_ATTN:-1}"
export JOYOMNI_FA4_ATTN="${JOYOMNI_FA4_ATTN:-0}"
export JOYOMNI_PE_BACKEND=api

pkill -9 -f "uvicorn api.main:app" || true
cd /app
nohup uvicorn api.main:app --host 0.0.0.0 --port 8000 > /tmp/vton_server.log 2>&1 &
echo ""
echo "[OK] FitMe Live VTON launching in background (LOW_VRAM=$JOYOMNI_LOW_VRAM, SAGE_ATTN=$JOYOMNI_SAGE_ATTN)!"
echo "     Watch logs:  tail -f /tmp/vton_server.log"
echo "     Hot reload:  cd /app && git pull && curl -s -X POST -H \"X-API-Key: \$VTON_API_KEY\" http://127.0.0.1:8000/v1/admin/hot-reload"
echo "     Benchmark:   PYTHONPATH=/app python3 worker/benchmark_fp8.py --width 1248 --height 720"
echo "     Test Mirror: https://<YOUR_POD_ID>-8000.proxy.runpod.net/test-client"
