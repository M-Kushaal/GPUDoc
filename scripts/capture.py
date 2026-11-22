"""Record a controlled GPU matmul workload with an optional input delay, on one GPU."""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import torch

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--duration", type=int, default=96)
    p.add_argument("--interval", type=float, default=1)
    p.add_argument("--delay-ms", type=float, default=0)
    p.add_argument("--gpu-uuid", required=True, help="UUID of the GPU visible as cuda:0")
    args = p.parse_args()
    if args.interval <= 0 or args.duration < 4 * args.interval or args.delay_ms < 0:
        p.error("Use positive interval and duration with at least four samples and nonnegative delay.")
    if not torch.cuda.is_available():
        p.error("CUDA required")
    args.out.mkdir(parents=True, exist_ok=False)
    # Start the sampler independently; its timestamps are actual driver sample times.
    command = ["nvidia-smi", "-i", args.gpu_uuid,
               "--query-gpu=timestamp,utilization.gpu,power.draw,temperature.gpu,clocks.sm",
               "--format=csv,noheader,nounits", "-lms", str(round(args.interval * 1000))]
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    for _ in range(10):
        torch.mm(a, a, out=b)
    torch.cuda.synchronize()
    with (args.out / "gpu.csv").open("w", newline="") as telemetry:
        telemetry.write("timestamp,util_pct,power_W,temp_C,clock_MHz\n")
        telemetry.flush()
        sampler = subprocess.Popen(command, stdout=telemetry)
        try:
            start = time.monotonic()
            with (args.out / "steps.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch_s", "step_ms", "delay_active"])
                while time.monotonic() - start < args.duration:
                    if sampler.poll() is not None:
                        raise RuntimeError("nvidia-smi sampler exited; check GPU UUID and counters")
                    tick = time.monotonic()
                    active = args.duration / 3 <= tick - start < 2 * args.duration / 3 and args.delay_ms > 0
                    if active:
                        time.sleep(args.delay_ms / 1000)
                    torch.mm(a, a, out=b)
                    torch.cuda.synchronize()
                    writer.writerow([time.time(), (time.monotonic() - tick)*1000, int(active)])
        finally:
            sampler.terminate()
            sampler.wait()
    (args.out / "protocol.json").write_text(json.dumps({"intervention_ms": args.delay_ms,
        "duration_s": args.duration, "gpu_uuid": args.gpu_uuid}), encoding="utf-8")
