#!/usr/bin/env python
"""Latency benchmark for the captioning API.

Usage:
    python scripts/benchmark.py --url http://localhost:8000 --image dog.jpg --n 100

Reports p50/p90/p95/p99 latency and throughput.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import requests


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--image", required=True, help="Path to test image")
    p.add_argument("--n", type=int, default=100, help="Number of requests")
    p.add_argument("--warmup", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    img_path = Path(args.image)
    if not img_path.exists():
        raise SystemExit(f"Image not found: {img_path}")

    img_bytes = img_path.read_bytes()

    print(f"Warming up ({args.warmup} requests)...")
    for _ in range(args.warmup):
        requests.post(
            f"{args.url}/caption",
            files={"image": (img_path.name, img_bytes, "image/jpeg")},
            timeout=30,
        )

    print(f"Running {args.n} requests...")
    latencies: list[float] = []
    server_latencies: list[float] = []
    start_total = time.perf_counter()

    for i in range(args.n):
        t0 = time.perf_counter()
        res = requests.post(
            f"{args.url}/caption",
            files={"image": (img_path.name, img_bytes, "image/jpeg")},
            timeout=30,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        if res.ok:
            server_latencies.append(res.json().get("latency_ms", 0.0))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{args.n}", flush=True)

    total_s = time.perf_counter() - start_total

    def pct(data: list[float], p: float) -> float:
        return statistics.quantiles(data, n=100)[int(p) - 1] if len(data) >= 100 else max(data)

    print("\n=== Client-observed latency (ms) ===")
    print(f"  mean : {statistics.mean(latencies):8.2f}")
    print(f"  p50  : {statistics.median(latencies):8.2f}")
    print(f"  p90  : {pct(latencies, 90):8.2f}")
    print(f"  p95  : {pct(latencies, 95):8.2f}")
    print(f"  p99  : {pct(latencies, 99):8.2f}")
    print(f"  max  : {max(latencies):8.2f}")

    if server_latencies:
        print("\n=== Server-reported inference latency (ms) ===")
        print(f"  mean : {statistics.mean(server_latencies):8.2f}")
        print(f"  p50  : {statistics.median(server_latencies):8.2f}")
        print(f"  p95  : {pct(server_latencies, 95):8.2f}")

    print(f"\n=== Throughput ===")
    print(f"  total time : {total_s:.2f} s")
    print(f"  rps        : {args.n / total_s:.2f}")


if __name__ == "__main__":
    main()
