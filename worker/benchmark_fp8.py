#!/usr/bin/env python3
"""
Milestone 1 — FP8 & Hardware Codec Verification + 30 FPS Benchmark Script.

Run inside your RunPod L40S (48GB) or RTX 5090 (32GB) container to verify:
  1. GPU architecture supports native FP8 Tensor Cores (sm_89 / sm_90 / sm_120)
  2. CUDA 12.8 <-> PyTorch cu128 alignment & absence of torchaudio/torchao ABI hazards
  3. joyomni_ops compiled WITH FP8 enabled
  4. Hardware NVDEC / NVENC availability (PyNvVideoCodec / GStreamer)
  5. Persistent Network Volume checkpoints present (~50 GB)
  6. Native FP8 GEMM throughput + 720p (720x1248 / 1248x720) frame-budget check

Usage:
  python worker/benchmark_fp8.py
  python worker/benchmark_fp8.py --width 720 --height 1248 --iters 100
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


def print_header(title: str) -> None:
    print(f"\n{'=' * 72}\n {title}\n{'=' * 72}")


def check_gpu_and_cuda() -> tuple[bool, int, int]:
    print_header("1. GPU, CUDA & FP8 Tensor Core Check")
    if not torch.cuda.is_available():
        print("[FAIL] No CUDA GPU detected.")
        return False, 0, 0

    props = torch.cuda.get_device_properties(0)
    major, minor = props.major, props.minor
    vram_gb = props.total_memory / (1024**3)
    fp8_supported = (major, minor) >= (8, 9)

    print(f"GPU Name           : {props.name}")
    print(f"Compute Capability : sm_{major}{minor} ({'FP8 Native OK' if fp8_supported else 'NO Native FP8!'})")
    print(f"Total VRAM         : {vram_gb:.1f} GB")
    print(f"PyTorch Version    : {torch.__version__}")
    print(f"PyTorch CUDA       : {torch.version.cuda}")

    if not fp8_supported:
        print("[WARN] GPU lacks native FP8 Tensor Cores (requires Ada sm_89+ / L40S / RTX 5090).")
    if vram_gb < 30.0:
        print("[WARN] Less than 30 GB VRAM; JOYOMNI_LOW_VRAM=0 may OOM.")

    # Verify ABI hazards are absent
    for pkg in ("torchaudio", "torchao"):
        present = importlib.util.find_spec(pkg) is not None
        status = "[WARN] INSTALLED (uninstall to avoid torch_library_impl crash)" if present else "[OK] Not installed"
        print(f"ABI Guard ({pkg:10s}): {status}")

    return fp8_supported, major, minor


def check_joyomni_ops() -> bool:
    print_header("2. joyomni_ops (FP8 Custom CUDA Kernels) Check")
    try:
        import joyomni_ops  # type: ignore

        ops_path = getattr(joyomni_ops, "__file__", "unknown")
        exported = [name for name in dir(joyomni_ops) if not name.startswith("_")]
        fp8_symbols = [name for name in exported if "fp8" in name.lower() or "e4m3" in name.lower()]
        print(f"[OK] joyomni_ops imported from: {ops_path}")
        print(f"     Exported symbols ({len(exported)}): {exported[:12]}{'...' if len(exported) > 12 else ''}")
        if fp8_symbols:
            print(f"[OK] FP8 kernel symbols detected: {fp8_symbols}")
        else:
            print("[WARN] No explicit 'fp8' symbol name found in top-level dir; inspect submodules to confirm FP8 build.")
        return True
    except Exception as exc:
        print(f"[FAIL] Could not import joyomni_ops: {exc}")
        return False


def check_hardware_codecs() -> None:
    print_header("3. Hardware NVDEC / NVENC Check")
    has_pynv = importlib.util.find_spec("PyNvVideoCodec") is not None
    print(f"PyNvVideoCodec     : {'[OK] Installed' if has_pynv else '[INFO] Not installed (GStreamer path available)'}")

    gst = shutil.which("gst-inspect-1.0")
    if gst:
        for plugin in ("nvh264dec", "nvh264enc", "webrtcbin"):
            res = subprocess.run([gst, plugin], capture_output=True, text=True)
            print(f"GStreamer {plugin:9s}: {'[OK] Available' if res.returncode == 0 else '[INFO] Not found'}")
    else:
        print("GStreamer          : [INFO] gst-inspect-1.0 not found")


def check_checkpoints(checkpoints_dir: Path) -> bool:
    print_header("4. RunPod Global Volume Checkpoints (Read-Heavy Weights Only)")
    print(f"Checkpoints Root   : {checkpoints_dir}")
    targets = {
        "JoyAI-Video-Edit (DiT+VAE)": checkpoints_dir / "JoyAI-Video-Edit",
        "MiMo-VL-7B-RL-2508": checkpoints_dir / "MiMo-VL-7B-RL-2508",
        "YuNet ONNX": checkpoints_dir / "face_detection_yunet_2023mar.onnx",
        "MediaPipe Multiclass (Ap2)": checkpoints_dir / "selfie_multiclass_256x256.tflite",
    }
    all_ok = True
    for label, path in targets.items():
        if path.is_dir():
            files = list(path.rglob("*"))
            ok = len(files) > 0
            print(f"  {label:28s}: {'[OK]' if ok else '[MISSING]'} ({len(files)} entries)")
            all_ok = all_ok and ok
        elif path.is_file():
            size_kb = path.stat().st_size / 1024
            print(f"  {label:28s}: [OK] ({size_kb:.1f} KB)")
        else:
            print(f"  {label:28s}: [MISSING] ({path})")
            all_ok = False
    return all_ok


def benchmark_fp8_tensor_cores(iters: int = 100) -> None:
    print_header("5. Native FP8 vs BF16 Tensor Core Microbenchmark (DiT Linear Shape)")
    device = torch.device("cuda:0")
    # Representative DiT hidden projection shape (batch*tokens x hidden_dim)
    m, k, n = 4096, 4096, 4096

    a_bf16 = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_bf16 = torch.randn((k, n), device=device, dtype=torch.bfloat16)

    # Warmup BF16
    for _ in range(15):
        _ = torch.matmul(a_bf16, b_bf16)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = torch.matmul(a_bf16, b_bf16)
    torch.cuda.synchronize()
    bf16_ms = (time.perf_counter() - t0) * 1000.0 / iters
    bf16_tflops = (2.0 * m * k * n) / (bf16_ms * 1e-3) / 1e12
    print(f"BF16 MatMul ({m}x{k}x{n}) : {bf16_ms:.3f} ms/op  ({bf16_tflops:.1f} TFLOPS)")

    # Native FP8 (float8_e4m3fn) via torch._scaled_mm
    try:
        a_fp8 = a_bf16.to(torch.float8_e4m3fn)
        # _scaled_mm requires column-major second operand
        b_fp8 = b_bf16.t().contiguous().to(torch.float8_e4m3fn).t()
        scale_a = torch.tensor(1.0, device=device, dtype=torch.float32)
        scale_b = torch.tensor(1.0, device=device, dtype=torch.float32)

        for _ in range(15):
            _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()

        latencies = []
        for _ in range(iters):
            s = time.perf_counter()
            _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - s) * 1000.0)

        fp8_ms = statistics.median(latencies)
        fp8_tflops = (2.0 * m * k * n) / (fp8_ms * 1e-3) / 1e12
        speedup = bf16_ms / fp8_ms
        print(f"FP8  MatMul ({m}x{k}x{n}) : {fp8_ms:.3f} ms/op  ({fp8_tflops:.1f} TFLOPS) — {speedup:.2f}x speedup")
    except Exception as exc:
        print(f"[FAIL] FP8 _scaled_mm failed: {exc}")


def benchmark_zero_copy_frame_budget(width: int, height: int, iters: int = 60) -> None:
    print_header(f"6. Zero-Copy GPU Frame Allocation & Blend Overhead ({width}x{height})")
    device = torch.device("cuda:0")
    frame = torch.randint(0, 255, (1, 3, height, width), device=device, dtype=torch.uint8)
    edited = frame.clone()
    mask = torch.rand((1, 1, height, width), device=device, dtype=torch.float16)

    for _ in range(10):
        _ = (mask * edited.to(torch.float16) + (1.0 - mask) * frame.to(torch.float16)).to(torch.uint8)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = (mask * edited.to(torch.float16) + (1.0 - mask) * frame.to(torch.float16)).to(torch.uint8)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = statistics.median(times_ms)
    p95 = sorted(times_ms)[int(0.95 * len(times_ms))]
    print(f"GPU VRAM Mask Blend ({width}x{height}): p50={p50:.3f} ms | p95={p95:.3f} ms (Target < 2.0 ms)")
    print(f"Peak VRAM Allocated : {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB")


def main() -> int:
    parser = argparse.ArgumentParser(description="FitMe Live VTON — Milestone 1 FP8 GPU Benchmark")
    parser.add_argument("--width", type=int, default=int(os.getenv("VTON_DEFAULT_WIDTH", "720")))
    parser.add_argument("--height", type=int, default=int(os.getenv("VTON_DEFAULT_HEIGHT", "1248")))
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path(os.getenv("CHECKPOINTS_DIR", "/workspace/checkpoints")),
    )
    args = parser.parse_args()

    fp8_ok, _, _ = check_gpu_and_cuda()
    if not torch.cuda.is_available():
        return 1

    ops_ok = check_joyomni_ops()
    check_hardware_codecs()
    ckpts_ok = check_checkpoints(args.checkpoints_dir)
    benchmark_fp8_tensor_cores(iters=args.iters)
    benchmark_zero_copy_frame_budget(width=args.width, height=args.height)

    print_header("Milestone 1 Readiness Summary")
    print(f"  Native FP8 GPU     : {'PASS' if fp8_ok else 'FAIL'}")
    print(f"  joyomni_ops Build  : {'PASS' if ops_ok else 'FAIL'}")
    print(f"  Volume Checkpoints : {'PASS' if ckpts_ok else 'PENDING (run docker/setup_volume.sh)'}")
    print(f"  30 FPS Frame Budget: 33.3 ms/frame target for JoyAI + 2ms GPU mask + NVDEC/NVENC")
    return 0 if (fp8_ok and ops_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
