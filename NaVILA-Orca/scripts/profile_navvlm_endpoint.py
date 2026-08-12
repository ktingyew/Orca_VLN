#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
"""Profile a remote NaVILA inference endpoint end-to-end.

Unlike ``check_navvlm_endpoint.py`` (which only does the no-inference health
handshake), this sends real inference requests with 8 mock frames + an
instruction and times each round trip, so you can measure per-step latency,
tail spikes, and drift under sustained load.

Speaks the exact NaVILA TCP protocol used by ``scripts/navila_vlm_server.py``:
  8-byte big-endian length prefix + UTF-8 JSON.
  Request:  {"images": [<base64 jpeg> x8], "query": "<instruction>"}
  Response: <json string>  (the action, e.g. "The next action is move forward 25 cm.")

The 8 mock frames are 512x512 (the OrcaLab camera default), gradient + noise so
the JPEG payload size is realistic (~80 KiB/frame), and encoded exactly as the
real client (``src/navila_orca/frames.py``).

Run (needs numpy + pillow, pulled in automatically by uv):
  ./scripts/profile_navvlm_endpoint.py --host 127.0.0.1 --port 54321 --iters 40
or explicitly:
  uv run scripts/profile_navvlm_endpoint.py --iters 40

Point --host/--port at the local end of your SSH / SSM tunnel to the server.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import statistics
import time

import numpy as np
from PIL import Image

NUM_VIDEO_FRAMES = 8


def make_mock_frame(seed: int, size: int = 512) -> Image.Image:
    """Structured gradient + noise so JPEG payload size is realistic."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 255, size, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, size, dtype=np.float32)[None, :]
    r = (x + seed * 8) % 256
    g = (y + seed * 4) % 256
    b = ((x + y) / 2) % 256
    arr = np.stack([np.broadcast_to(r, (size, size)),
                    np.broadcast_to(g, (size, size)),
                    np.broadcast_to(b, (size, size))], axis=-1)
    arr = arr + rng.normal(0, 18, arr.shape)  # noise -> realistic JPEG size
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def encode_jpeg_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks, remaining = [], size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise RuntimeError(f"connection closed after {size - remaining}/{size} bytes")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def one_request(host: str, port: int, payload: bytes, timeout: float) -> tuple[str, dict]:
    t = {}
    t0 = time.perf_counter()
    sock = socket.create_connection((host, port), timeout=timeout)
    t["connect_s"] = time.perf_counter() - t0
    with sock:
        sock.settimeout(timeout)
        t1 = time.perf_counter()
        sock.sendall(len(payload).to_bytes(8, "big"))
        sock.sendall(payload)
        t["send_s"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        size = int.from_bytes(recv_exact(sock, 8), "big")
        body = recv_exact(sock, size)
        t["wait_recv_s"] = time.perf_counter() - t2
    t["total_s"] = time.perf_counter() - t0
    resp = json.loads(body.decode("utf-8"))
    return resp, t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=54321)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--instruction", default="Walk forward past the shelves and stop at the door.")
    args = ap.parse_args()

    print(f"Building {NUM_VIDEO_FRAMES} mock frames (512x512)...")
    frames = [make_mock_frame(i) for i in range(NUM_VIDEO_FRAMES)]
    encoded = [encode_jpeg_base64(f) for f in frames]
    request = {"images": encoded, "query": args.instruction}
    payload = json.dumps(request).encode("utf-8")
    print(f"Payload: {len(payload)/1024:.1f} KiB  ({len(payload)} bytes)  "
          f"~{len(payload)/NUM_VIDEO_FRAMES/1024:.1f} KiB/frame")
    print(f"Instruction: {args.instruction!r}")
    print(f"Target: {args.host}:{args.port}   iters={args.iters}   timeout={args.timeout}s\n")

    totals = []
    fails = 0
    wall0 = time.perf_counter()
    for i in range(args.iters):
        try:
            resp, t = one_request(args.host, args.port, payload, args.timeout)
        except Exception as exc:
            fails += 1
            print(f"[{i:>3}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        totals.append(t["total_s"])
        # Compact per-iteration line; flag outliers.
        flag = ""
        if len(totals) > 3:
            med_so_far = statistics.median(totals[:-1])
            if t["total_s"] > 1.25 * med_so_far:
                flag = "  <-- SLOW"
        print(f"[{i:>3}] total={t['total_s']:.2f}s  "
              f"(net={ (t['connect_s']+t['send_s'])*1000:.0f}ms  infer+recv={t['wait_recv_s']:.2f}s)"
              f"{flag}", flush=True)
    wall = time.perf_counter() - wall0

    if not totals:
        return 1

    def pct(data, p):
        s = sorted(data)
        k = (len(s) - 1) * p / 100.0
        lo = int(k)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    warm = totals[1:] if len(totals) > 1 else totals
    print("\n" + "=" * 64)
    print(f"Requests OK: {len(totals)}/{args.iters}   failures: {fails}")
    print(f"Wall clock: {wall:.1f}s   throughput: {len(totals)/wall:.3f} req/s "
          f"({wall/len(totals):.2f}s/req incl. all overhead)")
    print(f"Cold (1st) total : {totals[0]:.2f}s")
    print("Warm totals (s)  : "
          f"min={min(warm):.2f}  p50={pct(warm,50):.2f}  p90={pct(warm,90):.2f}  "
          f"p95={pct(warm,95):.2f}  p99={pct(warm,99):.2f}  max={max(warm):.2f}  "
          f"mean={statistics.mean(warm):.2f}  stdev={statistics.pstdev(warm):.3f}")
    # Drift: compare first vs second half of warm samples.
    if len(warm) >= 6:
        half = len(warm) // 2
        m1 = statistics.mean(warm[:half])
        m2 = statistics.mean(warm[half:])
        print(f"Drift check      : 1st-half mean={m1:.2f}s  2nd-half mean={m2:.2f}s  "
              f"delta={(m2-m1)*1000:+.0f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
