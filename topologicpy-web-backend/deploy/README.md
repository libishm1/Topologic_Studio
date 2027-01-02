# Running the backend on latest TopologicPy

The backend now runs on TopologicPy 0.9.98 from PyPI, pinned exactly in
`requirements.txt`. Its geometry kernel, pythonocc-core 8.0.1, comes from
conda-forge through `runtime-env.yml`, because it is not on PyPI.

## Hosts

Measured 2026-12-19 on TopologicPy 0.9.97, with each host's CPU and memory enforced through a Linux
cgroup. The app is this backend, unchanged. The graph is a 2,652-node,
5,201-edge lattice, Studio's egress size.

| Step | Render Free (0.1 CPU, 512 MB) | One full core |
|---|---|---|
| Boot, cold | 6.0 to 13.6 s | 1.0 to 3.8 s |
| Route, TopologicPy engine, warm | 0.20 s | 0.03 s |
| 5 alternatives (`method=yen`), TopologicPy engine | 4.5 s | 0.41 s |
| 5 alternatives, built-in engine | 5.2 s, only 2 routes | 2.04 s |
| Legacy export, 27-cell model | 25 s | 2.4 s |
| Peak memory | 315 MB | 313 MB |

The CPU is what matters. Free hosts that give a full core:

- **Modal** (`deploy/modal/studio_modal.py`). The $0 plan has $30 of compute
  credit a month and scales to zero. A memory snapshot restores an imported,
  warmed TopologicPy on a cold start.
  1. `pip install modal`, then `modal setup`.
  2. From this folder, run `modal deploy deploy/modal/studio_modal.py`.
  3. Set `VITE_API_BASE` to the printed URL.
- **Google Cloud Run**, with this folder's Dockerfile. The free tier covers
  about 50 to 66 busy vCPU-hours a month:
  `gcloud run deploy studio-backend --source . --cpu 1 --memory 1Gi --cpu-boost --min-instances 0 --max-instances 1 --concurrency 16 --set-env-vars CORS_ORIGINS=https://libishm1.github.io --allow-unauthenticated`
- **Oracle Cloud Always Free (ARM VM)**, with the same Dockerfile; it is
  always on. pythonocc-core and ifcopenshell both publish linux-aarch64 builds.

Keep one instance (`max_containers=1`, `--max-instances 1`). Graphs live in an
in-process store, so a second instance would not know the first one's graph ids.

Render still works with this Dockerfile, at 0.1 CPU. The size limits are set for
its 512 MB; on a host with more memory, raise them (see `../README.md`).

## Measuring

    python deploy/bench_coldstart.py .

It prints one JSON line covering:
- boot;
- graph import;
- each engine's first and second route;
- five alternatives per engine;
- `/health`;
- the legacy export.

To get the table above, run it under a CPU quota and a memory cap, for example
`systemd-run --scope -p CPUQuota=10% -p MemoryMax=512M`.
