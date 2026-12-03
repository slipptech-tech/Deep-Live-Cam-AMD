"""Verify that ONNX inference really runs on the selected GPU.

This is not a "DML is in the provider list" check.  It runs the real face
swapper model, then on Windows samples the per-process GPU counters
(``GPU Engine`` utilization and ``GPU Process Memory`` dedicated usage) while
inference is looping, so you can see the GPU actually doing work.

Usage (from the project root):

    python tools/verify_directml.py                # auto backend
    python tools/verify_directml.py --backend directml
    python tools/verify_directml.py --backend cpu  # CPU baseline for comparison

Exit code 0 means: the requested accelerator is active and (on Windows) the
GPU consumed measurable work.  Any other code means the check failed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402

import modules.globals as globals_  # noqa: E402
from modules import ort_providers, platform_info  # noqa: E402

DEFAULT_MODEL = os.path.join(ROOT, "models", "inswapper_128.onnx")


def _random_feed(session):
    feed = {}
    for tensor in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in tensor.shape]
        # inswapper source embedding is (1, 512); keep it realistic-sized.
        feed[tensor.name] = np.random.rand(*shape).astype(np.float32)
    return feed


def _run_loop(session, feed, stop, latencies):
    """Run inference until ``stop`` is set, honoring the DirectML DML lock."""
    use_dml = ort_providers.DML in session.get_providers()
    while not stop.is_set():
        t0 = time.perf_counter()
        if use_dml:
            with ort_providers.dml_lock():
                session.run(None, feed)
        else:
            session.run(None, feed)
        latencies.append((time.perf_counter() - t0) * 1000.0)


def _sample_gpu(pid, seconds):
    """Return (peak 3d engine %, peak dedicated MB) for ``pid`` on Windows."""
    peak_util = 0.0
    peak_mem = 0.0

    def _ps(counter, divisor, extract):
        nonlocal peak_util, peak_mem
        script = (
            "$ErrorActionPreference='SilentlyContinue';"
            f"$c = Get-Counter -Counter '{counter}' -MaxSamples "
            f"{max(2, int(seconds))} -SampleInterval 1;"
            "foreach ($s in $c) { $s.CounterSamples | "
            f"Where-Object {{ $_.InstanceName -like '*pid_{pid}_*' }} | "
            "ForEach-Object { $_.CookedValue } }"
        )
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True, text=True, timeout=seconds + 30,
            ).stdout
        except Exception:
            return
        for line in out.splitlines():
            line = line.strip().replace(",", ".")
            try:
                value = float(line)
            except ValueError:
                continue
            extract(value / divisor)

    def up(v):
        nonlocal peak_util
        peak_util = max(peak_util, v)

    def mp(v):
        nonlocal peak_mem
        peak_mem = max(peak_mem, v)

    _ps(r"\GPU Engine(*)\Utilization Percentage", 1.0, up)
    _ps(r"\GPU Process Memory(*)\Dedicated Usage", 1024.0 * 1024.0, mp)
    return peak_util, peak_mem


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto",
                        help="auto | directml | cuda | tensorrt | cpu")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seconds", type=float, default=6.0,
                        help="how long to loop inference while sampling GPU")
    args = parser.parse_args()

    print("=" * 68)
    print("Deep Live Cam - GPU execution verification")
    print("=" * 68)

    flavors = ort_providers._installed_ort_flavors()
    print("Installed ONNX Runtime:", ", ".join(flavors) or "none")
    print("Available providers:", onnxruntime.get_available_providers())
    name, vendor = platform_info.primary_gpu()
    print(f"Detected GPU: {name} ({vendor})")

    if not os.path.isfile(args.model):
        print(f"ERROR: model not found: {args.model}")
        return 2

    try:
        chain = ort_providers.resolve_chain(args.backend)
    except ort_providers.ProviderSelectionError as error:
        print(f"\nBackend '{args.backend}' is not usable: {error}")
        print("\nRESULT: FAIL - requested accelerator unavailable.")
        return 3

    print()
    ort_providers.print_selection_banner(chain)
    print()

    config = ort_providers.build_provider_config(chain)
    options = ort_providers.build_session_options(config)
    print(f"Creating session for {os.path.basename(args.model)} ...")
    t0 = time.perf_counter()
    session = onnxruntime.InferenceSession(
        args.model, sess_options=options, providers=config
    )
    print("Session created in %.2f s" % (time.perf_counter() - t0))
    active = session.get_providers()
    print("Active session providers:", active)

    try:
        ort_providers.verify_session(session, config, "verification")
    except RuntimeError as error:
        print(f"\nRESULT: FAIL - {error}")
        return 4

    requested_gpu = [p for p in ort_providers.provider_names(config)
                     if p != ort_providers.CPU]

    feed = _random_feed(session)
    # Warm up so the first-run graph/compilation cost is not measured.
    for _ in range(2):
        ort_providers.run_session(session, None, feed)

    use_gpu = bool(requested_gpu)
    latencies = []
    stop = threading.Event()
    worker = threading.Thread(
        target=_run_loop, args=(session, feed, stop, latencies), daemon=True
    )

    peak_util = peak_mem = 0.0
    if use_gpu and platform_info.IS_WINDOWS:
        print(f"\nSampling GPU counters for {args.seconds:.0f}s while inference loops ...")
        worker.start()
        try:
            peak_util, peak_mem = _sample_gpu(os.getpid(), args.seconds)
        finally:
            stop.set()
            worker.join(timeout=30)
    else:
        # No sampling target (CPU, or non-Windows GPU): just time the loop.
        worker.start()
        time.sleep(args.seconds)
        stop.set()
        worker.join(timeout=30)

    if not latencies:
        print("\nRESULT: FAIL - no inference completed.")
        return 5

    avg = sum(latencies) / len(latencies)
    print("\nIterations: %d | avg %.2f ms | min %.2f ms | max %.2f ms"
          % (len(latencies), avg, min(latencies), max(latencies)))

    if use_gpu:
        print(f"Peak GPU 3D engine utilization (pid {os.getpid()}): {peak_util:.1f}%")
        print(f"Peak GPU dedicated memory (pid {os.getpid()}): {peak_mem:.1f} MB")
        if platform_info.IS_WINDOWS:
            ok = peak_util > 5.0 or peak_mem > 50.0
            print("\nRESULT: " + ("PASS - real GPU compute confirmed."
                                  if ok else "FAIL - GPU counters stayed idle."))
            return 0 if ok else 6
        print("\nRESULT: PASS - GPU provider active (counters not sampled on this OS).")
        return 0

    print("\nRESULT: PASS - CPU baseline completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
