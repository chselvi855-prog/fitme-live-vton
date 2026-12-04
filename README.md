# FitMe Real-Time Live Virtual Try-On (VTON) Microservice

Standalone, ephemeral, commercial-grade real-time live video try-on microservice targeting **720p @ 30 FPS**, **<100ms end-to-end latency**, and **zero face/background distortion**.

## Strict Rules
1. **100% Decoupled:** Completely independent from the main FitMe app repo (`fitmefinal_git`). Integration happens strictly over the REST Control API (`POST /v1/sessions` with `X-API-Key`).
2. **Ephemeral Privacy:** All user video frames live strictly in GPU VRAM—never recorded or written to disk.
3. **Commercial Licensing:** Apache 2.0 / MIT components only (`JoyAI-Video-Edit 1.1`, `MiMo-VL-7B-RL-2508`, `YuNet`, permissive human-parsing segmentation). **No AGPL/GPL dependencies** (no Ultralytics YOLOv8).

## Architecture Overview
- **GPU:** RunPod NVIDIA L40S (48 GB) or RTX 5090 (32 GB) — native FP8 Tensor Cores + hardware NVDEC/NVENC.
- **Persistent Storage:** 100 GB RunPod Network Volume (`fitme-vton-weights`) holding ~50 GB checkpoints + Triton/Inductor/TensorRT caches.
- **Transport:** LiveKit Cloud WebRTC (UDP, H.264 `zerolatency`, no B-frames).
- **Inference:** JoyAI-Video-Edit 1.1 (`JOYOMNI_LOW_VRAM=0`, `JOYOMNI_FP8_IMG=1`, `JOYOMNI_FP8_TXT=1`, `JOYOMNI_CUDA_GRAPH=1`).

## Roadmap
- **Milestone 1 (Current):** Repo scaffold, LiveKit Cloud + RunPod 100 GB Volume setup, `docker/setup_volume.sh`, `docker/Dockerfile`, and `worker/benchmark_fp8.py` (30 FPS FP8 verification).
- **Milestone 2:** `worker/webrtc_worker.py` (zero-copy NVDEC → GPU → NVENC → LiveKit) + `test-client/index.html`.
- **Milestone 3:** `worker/torso_mask.py` (2ms GPU face/background lock), `worker/garment_prep.py` (cutout + VLM auto-prompting), and `api/main.py` (`/v1/sessions`).
- **Milestone 4:** Production integration into FitMe (Two-Tier Funnel + RunPod autoscaling).
