# Topologic Studio: the optional server

A FastAPI service around TopologicPy. The app works without it; it adds the
TopologicPy `TGraph` route engine, the Navigation cross-check and the
Topology JSON viewer. See the [main README](../README.md) for what runs where
and for the API table.

Needs Python 3.12. From the repository root:

```bash
python -m venv .venv-next
.venv-next/Scripts/python -m pip install -r topologicpy-web-backend/requirements-dev.txt   # bin/python on macOS and Linux

cd topologicpy-web-backend
../.venv-next/Scripts/python -m uvicorn app.main:app --reload --port 8000
../.venv-next/Scripts/python -m pytest tests -q
```

<http://localhost:8000/api/capabilities> should report `"usable": true`, and
<http://localhost:8000/docs> lists every route. If you run it on another port,
set `VITE_API_BASE` in `topologicpy-web-frontend/.env`.

`Dockerfile` is the image Render runs (`render.yaml` at the repository root).
Allowed browser origins are set with `CORS_ORIGINS`.

## Limits

The defaults fit a host with 512 MB of memory and a tenth of a processor. On a
larger machine, raise them with environment variables:

| Variable | Default | What it limits |
|---|---|---|
| `MAX_UPLOAD_MIB` | 15 | An IFC file. A cross-check takes about 21 times its size. |
| `MAX_TOPOLOGY_MIB` | 4 | A TopologicPy export. It takes about 50 times its size. |
| `MAX_JSON_MIB` | 8 | Any other request, such as a graph from the browser. |
| `MAX_IFC_TRIANGLES` | 100000 | The triangles of an IFC processed on the server. |
| `MAX_IFC_SECONDS` | 300 | The time to process one. |
| `MAX_IFC_MEMORY_MIB` | 300 | The memory the process that reads it may hold (Linux). |

The page reads the file sizes from `/api/capabilities` and refuses a larger file
before sending it. One large model is worked on at a time: a second one gets 503
and is asked to try again.

`/upload-ifc` reads the file in a process of its own (`app/legacy/ifc_process.py`).
A file that stops the native reader ends that process and its own request only.
