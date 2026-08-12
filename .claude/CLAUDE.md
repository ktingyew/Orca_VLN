# CLAUDE.md

I run this project; I don't develop it. Keep help focused on **running**, not refactoring.

## Branches

- **`dev`** is the important branch — it's where upstream changes land. Treat it as the
  source of truth; don't commit my own work directly onto it.
- **`dev-kty`** is my personal branch (kty = my initials). It *follows* `dev`: my local
  additions live here, and I pull new `dev` changes into it as they come (merge/rebase
  `dev` onto `dev-kty`). My commits and pushes go to `dev-kty` on `origin`.
- `origin` is my fork (`git@github.com:ktingyew/Orca_VLN.git`).

## Layout

The active subproject is `NaVILA-Orca/`. Run every command from there
(`cd NaVILA-Orca`). Deployment docs: `NaVILA-Orca/docs/` (see `REMOTE_INFERENCE.md`
for the split OrcaLab-client / remote-GPU setup).

Split setup at a glance: OrcaLab GUI + navigation loop run locally; NaVILA runs on
a remote GPU (EC2), reached over an SSH or AWS SSM tunnel that forwards
`127.0.0.1:54321` → the remote NaVILA port.

## Remote NaVILA endpoint tools

Both talk the NaVILA TCP protocol (8-byte big-endian length prefix + UTF-8 JSON).
Point them at the local end of the tunnel (default `127.0.0.1:54321`).

- **`scripts/check_navvlm_endpoint.py`** — quick liveness. Sends `{"type":"health"}`,
  no inference. Stdlib only, run with `python3`.
  ```bash
  python3 scripts/check_navvlm_endpoint.py --host 127.0.0.1 --port 54321
  ```

- **`scripts/profile_navvlm_endpoint.py`** — real latency profiling. Sends actual
  inference requests (8 mock 512×512 frames + an instruction, encoded exactly like
  the real client) and reports per-request time plus cold vs warm, p50/p90/p95/p99,
  stdev, and drift. Needs numpy + pillow, so run with **`uv`** (auto-installs deps
  via the PEP 723 header); do not use system `python3`.
  ```bash
  uv run scripts/profile_navvlm_endpoint.py --host 127.0.0.1 --port 54321 --iters 40
  ```
  Flags: `--iters`, `--timeout` (s), `--instruction`. Latency is dominated by
  server-side GPU inference; tunnel/network cost is ~1–3 ms.

  Reference run (2026-08-12, model warm): ~2.71 s/request, stdev ~10 ms, no tail
  spikes or drift over 40 back-to-back requests. Use this as the baseline — a big
  jump means cold start (model still loading) or a server/instance problem.
