"""Topologic Studio's FastAPI backend on Modal, running latest TopologicPy on conda-forge pythonocc-core.

Why Modal: the Starter plan is $0 a month with $30 of compute credit, the image is built from conda-forge
natively (so pythonocc works without the pip problem), and the service scales to zero between visits.
The container keeps a whole CPU core while it runs, where Render Free gives a tenth of one.

Deploy (after `pip install modal` and `modal setup` once), from topologicpy-web-backend:

    modal deploy deploy/modal/studio_modal.py

Modal prints the HTTPS URL. Point Studio's VITE_API_BASE at it and add the Pages origin to CORS_ORIGINS.

Choices that matter for Studio:
- max_containers=1. Studio keeps graphs in an in-process store, so a graph id is valid only on the container
  that built it. One container that takes concurrent requests keeps the store correct; more would not.
- scaledown_window=900. The container lives 15 idle minutes, like Render Free, so one session stays warm.
- enable_memory_snapshot=True. TopologicPy and OCC are imported and warmed once, at snapshot time, so a cold
  start restores memory instead of paying the import and first-call cost again (about 11 s on Render Free).
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# topologicpy-web-backend: requirements.txt (which pins TopologicPy to a commit) and the app come from here.
BACKEND_DIR = HERE.parent.parent

image = (
    modal.Image.micromamba(python_version="3.12")
    # Same packages as runtime-env.yml, which the Dockerfile uses.
    .micromamba_install("pythonocc-core=8.0.1", "numpy", "scipy", "pandas", "shapely>=2.0", channels=["conda-forge"])
    .apt_install("git")
    .pip_install_from_requirements(str(BACKEND_DIR / "requirements.txt"))
    .env({"PYTHONUNBUFFERED": "1", "CORS_ORIGINS": os.environ.get("CORS_ORIGINS", "https://libishm1.github.io")})
    # Last step, so a code change does not rebuild the conda layers.
    .add_local_dir(BACKEND_DIR / "app", "/root/app")
)

app = modal.App("topologic-studio-backend", image=image)

with image.imports():
    # Imported at snapshot time: these run once, then every cold start restores them from memory.
    import topologicpy.Topology  # noqa: F401
    from topologicpy.CellComplex import CellComplex
    from topologicpy.TGraph import TGraph  # noqa: F401


@app.cls(cpu=1.0, memory=1024, max_containers=1, scaledown_window=900, timeout=600,
         enable_memory_snapshot=True)
@modal.concurrent(max_inputs=16)
class StudioBackend:
    @modal.enter(snap=True)
    def load(self) -> None:
        """Runs once, before the memory snapshot. Every later cold start restores this state instead of redoing it."""
        # One tiny geometry call, so OCC's lazily loaded backend is in the snapshot too.
        CellComplex.Prism(width=1, length=1, height=1, uSides=1, vSides=1, wSides=1)
        from app.main import app as fastapi_app

        self.fastapi_app = fastapi_app

    @modal.asgi_app()
    def web(self):
        return self.fastapi_app
