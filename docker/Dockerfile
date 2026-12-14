# =============================================================================
# FitMe Real-Time Live VTON — Production GPU Worker Container
#
# Target GPUs   : NVIDIA L40S (sm_89, 48GB) | RTX 5090 (sm_120, 32GB)
# CUDA          : 12.8 (strictly aligned with PyTorch cu128 for joyomni_ops FP8)
# Global Volume : Read-heavy static checkpoints ONLY (/workspace/checkpoints)
# Local NVMe    : Frequent-write caches (/tmp/vton_caches: Triton, Inductor, TRT)
# Video I/O     : GStreamer + NVIDIA Video Codec SDK (NVDEC/NVENC) + PyNvVideoCodec
# Transport     : LiveKit WebRTC SDK
# Licensing     : 100% Apache 2.0 / MIT (NO Ultralytics YOLOv8 / AGPL)
# =============================================================================

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda-12.8 \
    PATH="/usr/local/cuda-12.8/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH}" \
    # Target Ada Lovelace (L40S = 8.9), Hopper (9.0), Blackwell (RTX 5090 = 12.0)
    TORCH_CUDA_ARCH_LIST="8.9;9.0;10.0;12.0" \
    # JoyAI-Video-Edit 1.1 FP8 battle-tested L40S / RTX 5090 defaults
    JOYOMNI_LOW_VRAM=1 \
    JOYOMNI_FP8_IMG=1 \
    JOYOMNI_FP8_TXT=1 \
    JOYOMNI_FP8_FAST_ACCUM=0 \
    JOYOMNI_CUDA_GRAPH=1 \
    JOYOMNI_FA4_ATTN=0 \
    JOYOMNI_SAGE_ATTN=1 \
    JOYOMNI_SEED=42 \
    JOYOMNI_PE_BACKEND=api \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    VTON_WORKER_MODE=joyai \
    VTON_PRELOAD_GPU=1 \
    # RunPod Global Volume (read-only static checkpoints)
    VOLUME_ROOT=/workspace \
    CHECKPOINTS_DIR=/workspace/checkpoints \
    # Fast local NVMe container disk (frequent-write caches — NEVER on Global Volume)
    LOCAL_CACHE_DIR=/tmp/vton_caches \
    HF_HOME=/tmp/vton_caches/huggingface \
    TRITON_CACHE_DIR=/tmp/vton_caches/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/vton_caches/torchinductor \
    TRT_ENGINE_CACHE_DIR=/tmp/vton_caches/tensorrt

# 1. System dependencies, Python 3.10, GStreamer (NVDEC/NVENC)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    git \
    git-lfs \
    curl \
    wget \
    ca-certificates \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libgl1 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    ffmpeg \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-nice \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer-plugins-bad1.0-dev \
    python3-gi \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

RUN python -m pip install --upgrade pip setuptools wheel packaging ninja

# 2. Install PyTorch strictly matching CUDA 12.8 (cu128) + exact Triton 3.4.0
#    IMPORTANT: Do NOT install torchaudio or torchao — prevents transformers
#    `audio_utils` -> `undefined symbol: torch_library_impl` ABI crash.
RUN python -m pip install \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install --no-deps triton==3.4.0

# 3. Clone JoyAI-Video-Edit (Apache 2.0) + NVIDIA CUTLASS (required for fp8_gemm.cu)
WORKDIR /opt
RUN git clone --depth 1 https://github.com/jd-opensource/JoyAI-Video-Edit.git /opt/JoyAI-Video-Edit \
    && git clone --depth 1 https://github.com/NVIDIA/cutlass.git /opt/cutlass

WORKDIR /opt/JoyAI-Video-Edit
RUN printf "torch==2.8.0+cu128\ntriton==3.4.0\nfastapi==0.117.1\nstarlette==0.48.0\n" > /tmp/vton_constraints.txt \
    && grep -viE "^(torch|torchaudio|torchvision|torchao)" deploy/requirements.txt > /tmp/joyai_reqs.txt \
    && python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
       -c /tmp/vton_constraints.txt -r /tmp/joyai_reqs.txt \
    && python -m pip uninstall -y torchaudio torchao || true

# 4. Compile joyomni_ops WITH FP8 ENABLED (do NOT set JOYOMNI_OPS_NO_FP8=1)
RUN CUTLASS_DIR=/opt/cutlass CUTLASS_PATH=/opt/cutlass \
    CPLUS_INCLUDE_PATH="/opt/cutlass/include:/opt/cutlass/tools/util/include" \
    MAX_JOBS=8 python -m pip install --no-build-isolation ./deploy/joyomni_ops

# 5. Install LiveKit WebRTC SDK, FastAPI Control Plane, and Milestone 3 Apache/MIT deps
RUN python -m pip install -c /tmp/vton_constraints.txt \
    livekit \
    livekit-api \
    fastapi==0.117.1 \
    starlette==0.48.0 \
    "uvicorn[standard]" \
    pydantic-settings \
    python-dotenv \
    httpx \
    pillow \
    numpy \
    "huggingface_hub[cli]" \
    hf_transfer \
    mediapipe \
    "onnxruntime-gpu==1.26.0" \
    timm \
    google-genai

# Native SageAttention kernel (unlocks <33.3ms / 25-30 FPS at HD 1248x720 with automatic FA4/SDPA fallback)
RUN python -m pip install sageattention || echo "[WARN] sageattention build skipped; will fall back to FA4/SDPA."

# Optional NVIDIA PyNvVideoCodec (zero-copy NVDEC/NVENC DLPack path; GStreamer fallback is also installed above)
RUN python -m pip install PyNvVideoCodec || echo "[WARN] PyNvVideoCodec wheel unavailable; will use GStreamer/pinned-DMA path."

# 6. Copy FitMe Live VTON microservice code
WORKDIR /app
COPY worker/ /app/worker/
COPY api/ /app/api/
COPY test-client/ /app/test-client/
COPY docker/setup_volume.sh /app/docker/setup_volume.sh
COPY docker/launch_livekit_pod.sh /app/docker/launch_livekit_pod.sh
RUN chmod +x /app/docker/setup_volume.sh /app/docker/launch_livekit_pod.sh

ENV PYTHONPATH="/app:/opt/JoyAI-Video-Edit:/opt/JoyAI-Video-Edit/deploy:${PYTHONPATH}"

# Entrypoint: create local NVMe cache dirs, symlink Global Volume checkpoints read-only,
# and ensure Apache 2.0 GPU ONNX segmentation model is ready
RUN printf '%s\n' \
    '#!/usr/bin/env bash' \
    'set -euo pipefail' \
    'VOL="${VOLUME_ROOT:-/workspace}"' \
    'if [[ ! -d "${VOL}" && -d "/runpod-volume" ]]; then VOL="/runpod-volume"; fi' \
    'CACHE="${LOCAL_CACHE_DIR:-/tmp/vton_caches}"' \
    'mkdir -p /opt/JoyAI-Video-Edit/deploy/deps "${CACHE}/triton" "${CACHE}/torchinductor" "${CACHE}/huggingface" "${CACHE}/tensorrt"' \
    'if [[ -d "${VOL}/checkpoints" ]]; then' \
    '    ln -sfn "${VOL}/checkpoints" /opt/JoyAI-Video-Edit/deploy/deps/checkpoints' \
    '    if [[ ! -f "${VOL}/checkpoints/selfie_multiclass_256x256.onnx" ]]; then' \
    '        python /app/worker/convert_mask_onnx.py --checkpoints-dir "${VOL}/checkpoints" || true' \
    '    fi' \
    'fi' \
    'exec "$@"' \
    > /usr/local/bin/vton-entrypoint.sh \
    && chmod +x /usr/local/bin/vton-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/vton-entrypoint.sh"]
CMD ["python", "/app/worker/benchmark_fp8.py"]
