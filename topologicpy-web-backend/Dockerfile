# Two stages. The first solves the runtime: Python and pythonocc-core from
# conda-forge (runtime-env.yml), then the pip packages from requirements.txt.
# The second copies only that environment into a plain Ubuntu base, so the
# image carries no package cache, no micromamba and no git. The environment
# lives at /opt/env in both stages, so it needs no relocation.
#
# Why conda: TopologicPy 0.9.87+ runs on pythonocc-core, which is published on
# conda-forge only. Everything else still comes from PyPI wheels, so there is no
# build toolchain in either stage.

FROM mambaorg/micromamba:2.10.0-ubuntu24.04 AS build
USER root
COPY runtime-env.yml requirements.txt /tmp/
RUN micromamba create -y -p /opt/env -f /tmp/runtime-env.yml \
 && /opt/env/bin/python -m pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.txt \
 && micromamba clean -a -y \
 && find /opt/env -name '*.a' -delete \
 && rm -rf /opt/env/include /opt/env/share/doc /opt/env/share/man \
 && find /opt/env -name __pycache__ -type d -prune -exec rm -rf {} +

FROM ubuntu:24.04
ENV PATH=/opt/env/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000
COPY --from=build /opt/env /opt/env

WORKDIR /app
COPY app ./app

# Compile the app's and TopologicPy's bytecode now, so the first boot after a
# spin-down does not.
RUN python -m compileall -q app /opt/env/lib/python3.12/site-packages/topologicpy

EXPOSE 8000

# Fail the build rather than the first request if the geometry kernel or the IFC
# reader is missing: version_info(), one tiny geometry call and the import that
# /upload-ifc makes in its own process.
RUN python -c "from app.graphs.topologic_engine import version_info; \
info = version_info(); print(info); \
from topologicpy.CellComplex import CellComplex; \
assert CellComplex.Prism(width=1, length=1, height=1, uSides=1, vSides=1, wSides=1) is not None, 'no geometry'; \
import ifcopenshell.geom; \
raise SystemExit(0 if info['usable'] else 'topologicpy backend unusable')"

# The API and the native file parsers it calls do not run as root.
RUN useradd --system --create-home --shell /usr/sbin/nologin studio
USER studio

# Render probes healthCheckPath itself and ignores this; it is for local
# `docker run`. Kept infrequent so it does not compete with requests on a
# small instance.
HEALTHCHECK --interval=120s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f\"http://127.0.0.1:{os.getenv('PORT','8000')}/health\")"

# One worker on purpose: graphs live in an in-process store, so a second
# worker would not see the first one's graph ids.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
