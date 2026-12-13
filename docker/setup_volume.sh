#!/usr/bin/env bash
# =============================================================================
# One-Time RunPod Global Volume Setup (~50 GB Read-Heavy Static Checkpoints)
#
# Global Volume : fitme-vton-weights (ID: cmx8nstmu000007jq962p70wm)
#
# Global Volume Best Practice:
#   - ONLY static, read-heavy model checkpoints are stored on the Global Volume.
#   - HuggingFace download staging/locks and all runtime caches (Triton,
#     TorchInductor, TensorRT) live on fast local NVMe (/tmp/vton_caches) to
#     avoid frequent-write IOPS charges on the Global Volume.
#
# Usage (run once inside a RunPod Pod with Global Volume attached):
#   chmod +x docker/setup_volume.sh
#   ./docker/setup_volume.sh
# =============================================================================

set -euo pipefail

# Detect RunPod Volume mount point
if [[ -n "${VOLUME_ROOT:-}" ]]; then
    VOL="$VOLUME_ROOT"
elif [[ -d "/runpod-volume" ]]; then
    VOL="/runpod-volume"
elif [[ -d "/workspace" ]]; then
    VOL="/workspace"
else
    echo "[ERROR] Could not find /runpod-volume or /workspace. Set VOLUME_ROOT explicitly."
    exit 1
fi

CKPT_DIR="${VOL}/checkpoints"
LOCAL_TMP_HF="/tmp/vton_hf_download_cache"

echo "==================================================================="
echo " FitMe Live VTON — RunPod Global Volume Bootstrap (Weights Only)"
echo " Global Volume Root : ${VOL}"
echo " Static Checkpoints : ${CKPT_DIR}"
echo " Temp Download Cache: ${LOCAL_TMP_HF} (local NVMe, cleaned up after)"
echo "==================================================================="

# Check available disk space (require at least 60 GB free for ~50 GB weights)
AVAIL_KB=$(df -k "${VOL}" | awk 'NR==2 {print $4}')
AVAIL_GB=$((AVAIL_KB / 1024 / 1024))
echo "[INFO] Available space on ${VOL}: ${AVAIL_GB} GB"
if (( AVAIL_GB < 60 )); then
    echo "[WARN] Less than 60 GB free on ${VOL}. Recommended free space is >= 60 GB."
fi

# Create ONLY static checkpoint directories on the Global Volume
mkdir -p \
    "${CKPT_DIR}/JoyAI-Video-Edit" \
    "${CKPT_DIR}/MiMo-VL-7B-RL-2508" \
    "${LOCAL_TMP_HF}"

# Keep HF cache/locks on fast local NVMe so we don't burn Global Volume write IOPS
export HF_HOME="${LOCAL_TMP_HF}"
export HF_HUB_ENABLE_HF_TRANSFER=1

# Ensure huggingface_hub + hf_transfer are available for high-speed parallel downloads
if ! command -v hf >/dev/null 2>&1 && ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "[INFO] Installing huggingface_hub[cli] and hf_transfer..."
    python3 -m pip install --no-cache-dir -U "huggingface_hub[cli]" hf_transfer
else
    python3 -m pip install --no-cache-dir -U hf_transfer >/dev/null 2>&1 || true
fi

hf_download() {
    local repo_id="$1"
    local local_dir="$2"
    if command -v hf >/dev/null 2>&1; then
        hf download "${repo_id}" --repo-type model --local-dir "${local_dir}"
    else
        huggingface-cli download "${repo_id}" --repo-type model --local-dir "${local_dir}"
    fi
}

# 1. JoyAI-Video-Edit 1.1 ONLY (single DiT 1101_face++ + Causal VAE = ~34 GB, NOT all 132 GB!)
echo ""
echo "[1/4] Downloading jdopensource/JoyAI-Video-Edit (1.1 only: ~34 GB) -> ${CKPT_DIR}/JoyAI-Video-Edit"
if command -v hf >/dev/null 2>&1; then
    hf download jdopensource/JoyAI-Video-Edit --repo-type model \
        --include "config.json" "meta.yaml" "vae/*" "dit/joyai_video_edit_dit_1101_face++.pth" \
        --local-dir "${CKPT_DIR}/JoyAI-Video-Edit"
else
    huggingface-cli download jdopensource/JoyAI-Video-Edit --repo-type model \
        --include "config.json" "meta.yaml" "vae/*" "dit/joyai_video_edit_dit_1101_face++.pth" \
        --local-dir "${CKPT_DIR}/JoyAI-Video-Edit"
fi

# 2. MiMo-VL-7B-RL-2508 (Vision/Text Encoder) — MIT
echo ""
echo "[2/4] Downloading XiaomiMiMo/MiMo-VL-7B-RL-2508 -> ${CKPT_DIR}/MiMo-VL-7B-RL-2508"
hf_download "XiaomiMiMo/MiMo-VL-7B-RL-2508" "${CKPT_DIR}/MiMo-VL-7B-RL-2508"

# 3. YuNet Face Detector ONNX — OpenCV / MIT
YUNET_PATH="${CKPT_DIR}/face_detection_yunet_2023mar.onnx"
echo ""
echo "[3/4] Downloading YuNet face detector -> ${YUNET_PATH}"
if [[ -s "${YUNET_PATH}" ]]; then
    echo "[INFO] YuNet already exists, skipping."
else
    curl -fL --retry 3 --retry-delay 2 -o "${YUNET_PATH}" \
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
fi

# 4. MediaPipe Multiclass Selfie Segmentation — Apache 2.0 (TFLite + GPU ONNX for ~1.5 ms VRAM Lock)
SEG_PATH="${CKPT_DIR}/selfie_multiclass_256x256.tflite"
SEG_ONNX_PATH="${CKPT_DIR}/selfie_multiclass_256x256.onnx"
echo ""
echo "[4/4] Downloading MediaPipe selfie_multiclass_256x256 (Apache 2.0 TFLite + GPU ONNX)..."
if [[ -s "${SEG_PATH}" ]]; then
    echo "[INFO] selfie_multiclass_256x256.tflite already exists, skipping."
else
    curl -fL --retry 3 --retry-delay 2 -o "${SEG_PATH}" \
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
fi
if [[ -s "${SEG_ONNX_PATH}" ]]; then
    echo "[INFO] selfie_multiclass_256x256.onnx already exists, skipping."
else
    curl -fL --retry 3 --retry-delay 2 -o "${SEG_ONNX_PATH}" \
        "https://huggingface.co/FreeHugsForRobots/ps-skin-seg/resolve/main/selfie_multiclass_256x256.onnx"
fi

# Clean up temporary local NVMe download cache
rm -rf "${LOCAL_TMP_HF}"

echo ""
echo "==================================================================="
echo " Verification Summary (Static Checkpoints on Global Volume)"
echo "==================================================================="
du -sh \
    "${CKPT_DIR}/JoyAI-Video-Edit" \
    "${CKPT_DIR}/MiMo-VL-7B-RL-2508" \
    "${YUNET_PATH}" \
    "${SEG_PATH}"
echo ""
echo "[OK] Global Volume populated! Runtime caches (Triton/Inductor/TensorRT)"
echo "     will stay on each pod's local NVMe (/tmp/vton_caches)."
