# FitMe Live VTON — Step-by-Step Local Test & RunPod Deployment Guide

---

## Part 1: Local Mac LiveKit WebRTC Test (\$0 RunPod Cost)

> **Mac Resource Impact:** Almost zero (~10% CPU, ~150 MB RAM, like a 30-second Zoom call). `VTON_WORKER_MODE=passthrough` loads **zero AI models** and writes **zero files** to disk.

### Step 1: Paste Your 3 LiveKit Cloud Keys into `.env`
Open `.env` in this folder and replace ONLY these 3 lines with your real LiveKit Cloud credentials (from https://cloud.livekit.io → Settings → Keys):
```env
LIVEKIT_URL=wss://your-actual-project.livekit.cloud
LIVEKIT_API_KEY=APIyouractualkey
LIVEKIT_API_SECRET=youractualsecret
```
Everything else (`VTON_API_KEY=fitme-local-test-secret-1234567890` and `VTON_WORKER_MODE=passthrough`) is already set for you.

### Step 2: Start the Control Plane API
Run in your terminal inside `/Users/selvi.none/Desktop/vton live`:
```bash
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```
**What happens:** FastAPI starts locally at `http://127.0.0.1:8000` (~30 MB RAM). Press `Ctrl + C` anytime to stop it.

### Step 3: Open the Browser Test Mirror
Open **http://127.0.0.1:8000/test-client** in Chrome or Safari:
1. Paste `fitme-local-test-secret-1234567890` into **X-API-Key**.
2. Leave **"Spawn local worker subprocess"** checked.
3. Click **Start Live Try-On**.

### What Happens When You Click "Start Live Try-On"
1. **API Auth & Token Mint:** Browser calls `POST /v1/sessions` with `X-API-Key`. The API validates your key and mints short-lived LiveKit Cloud JWTs for your browser and the local worker.
2. **Camera Permission:** Browser asks for webcam access → your live camera appears in the **left pane (`Mac Webcam (Input)`)**.
3. **LiveKit Cloud WebRTC Round-Trip:** Your webcam streams over LiveKit Cloud UDP to the local worker, which immediately echoes frames back into the **right pane (`Live VTON Output (WebRTC)`)** (no clothing swap yet in `passthrough` mode).
4. **Live Telemetry & Garment Switch:** The top HUD displays `Timer` (`30s → 0s`), `VTON FPS` (~25–30 FPS), `Inference` (`~0.01 ms`), and `Mode` (`passthrough`). Clicking preset chips sends real LiveKit Data Channel `switch_garment` messages to the worker.
5. **Clean Auto-Shutdown:** At `0s` (or when you click **End Session**), both ends disconnect, the LiveKit room is deleted, and your webcam light turns off.

---

## Part 2: RunPod L40S / RTX 5090 Deployment (Real 720p @ 30 FPS Try-On)

Once Part 1 works cleanly on your Mac, load RunPod credits and deploy:

1. **Create Pod:**
   - **GPU:** `1× NVIDIA L40S (48 GB)` (recommended) or `1× RTX 5090 (32 GB)`
   - **Global Volume:** Attach `fitme-vton-weights` (ID: `cmx8nstmu000007jq962p70wm`) at `/workspace`
   - **Container Disk:** `30 GB` (fast local NVMe for `/tmp/vton_caches`: Triton, Inductor, TensorRT)
2. **One-Time Checkpoint Download (~50 GB onto Global Volume):**
   ```bash
   ./docker/setup_volume.sh
   ```
3. **Verify FP8 Tensor Cores, `joyomni_ops`, & NVDEC/NVENC:**
   ```bash
   python /app/worker/benchmark_fp8.py --width 720 --height 1248
   ```
4. **Run Production Mode:**
   Set `VTON_WORKER_MODE=joyai` in `.env` on the pod, start `uvicorn api.main:app --host 0.0.0.0 --port 8000`, and point `test-client/index.html` at your pod's API URL!
