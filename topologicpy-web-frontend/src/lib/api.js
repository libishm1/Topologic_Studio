/**
 * Backend client.
 *
 * Plain `fetch` rather than axios: one less dependency, and the streaming and
 * abort behaviour the fire simulation needs is native. Every call returns
 * parsed JSON or throws an `ApiError` carrying the server's `detail`, so the
 * UI can show what actually went wrong instead of "Request failed".
 */

export const API_BASE = (
  import.meta.env?.VITE_API_BASE || "http://localhost:8000"
).replace(/\/$/, "");

export class ApiError extends Error {
  /**
   * @param kind "network" when the server could not be reached at all,
   *             "http" when it answered with an error status, "timeout" when
   *             it did not answer in time, "aborted" when the caller cancelled.
   *             The UI needs the difference: only an unreachable server should
   *             flip the status indicator.
   */
  constructor(message, { status = 0, detail = null, url = "", kind = "http" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.url = url;
    this.kind = kind;
  }
}

/**
 * The server no longer has the graph a request named: it sleeps and restarts
 * empty, and keeps a few graphs for an hour (backend/app/store.py).
 */
export const isGraphGone = (error) =>
  error instanceof ApiError && error.status === 400 && /no (navigation )?graph/i.test(String(error.detail ?? error.message));

async function request(path, { method = "GET", body, signal, timeout = 120000 } = {}) {
  const url = `${API_BASE}${path}`;
  const controller = new AbortController();
  const timer = timeout ? setTimeout(() => controller.abort(), timeout) : null;
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", () => controller.abort(), { once: true });
  }

  // FormData goes as multipart; fetch sets the boundary header itself.
  const form = body instanceof FormData;
  let response;
  try {
    response = await fetch(url, {
      method,
      headers: body && !form ? { "Content-Type": "application/json" } : undefined,
      body: body ? (form ? body : JSON.stringify(body)) : undefined,
      signal: controller.signal,
    });
  } catch (error) {
    // A timeout or a caller's cancel is not a server gone away: only "network"
    // marks the backend offline (wiki/architecture/state-machines.md, SM-6).
    if (error.name === "AbortError") {
      throw signal?.aborted
        ? new ApiError("Request cancelled.", { url, kind: "aborted" })
        : new ApiError("The backend took too long to answer.", { url, kind: "timeout" });
    }
    throw new ApiError(
      `Cannot reach the backend at ${API_BASE}. Is it running?`,
      { url, kind: "network" },
    );
  } finally {
    if (timer) clearTimeout(timer);
  }

  if (!response.ok) {
    let detail = null;
    try {
      const payload = await response.json();
      detail = payload?.detail ?? payload;
    } catch {
      detail = await response.text().catch(() => null);
    }
    const message =
      typeof detail === "string" && detail
        ? detail
        : `Request failed with status ${response.status}.`;
    throw new ApiError(message, { status: response.status, detail, url, kind: "http" });
  }

  if (response.status === 204) return null;
  return response.json();
}

/** Decode a base64 payload into a typed array without an intermediate string copy. */
function decodeBase64(b64, TypedArray) {
  if (!b64) return new TypedArray(0);
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new TypedArray(bytes.buffer);
}

/** Encode a typed array's bytes as base64, in chunks so large graphs do not
 *  overflow the argument limit of String.fromCharCode. */
export function encodeBase64(typed) {
  const bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/**
 * Turn a graph response into typed arrays.
 *
 * The server sends nodes and edges as base64 float32/uint32 rather than JSON
 * numbers: about a sixth of the bytes, and no per-number parse on the main
 * thread. On a 20k-node graph that is the difference between a visible stall
 * and an instant overlay.
 */
export function decodeGraph(payload) {
  return {
    graphId: payload.graph_id,
    stats: payload.stats,
    upAxis: payload.up_axis,
    bounds: payload.bounds,
    timings: payload.timings || {},
    nodes: decodeBase64(payload.nodes_b64, Float32Array),
    edges: decodeBase64(payload.edges_b64, Uint32Array),
    kinds: decodeBase64(payload.kinds_b64, Uint8Array),
  };
}

export const api = {
  health: (signal) => request("/health", { signal, timeout: 8000 }),
  capabilities: (signal, timeout = 8000) =>
    request("/api/capabilities", { signal, timeout }),

  buildGraph: (payload, signal) =>
    request("/api/ifc/graph", { method: "POST", body: payload, signal }).then(decodeGraph),

  /** Upload a graph the browser built, for the features that still run on
   *  the server. Returns its id and the server's statistics. */
  importGraph: (graph, signal) =>
    request("/api/ifc/graph/import", {
      method: "POST",
      body: {
        nodes_b64: encodeBase64(graph.points),
        edges_b64: encodeBase64(graph.edges),
        kinds_b64: encodeBase64(graph.kinds),
        blocked_b64: encodeBase64(graph.blocked),
        up_axis: graph.upAxis,
        agent_height: graph.agentHeight,
        spacing: graph.spacing,
        angle_deg: (graph.angle * 180) / Math.PI,
        wall_segments: graph.stats.walls,
      },
      signal,
    }),

  getGraph: (graphId, signal) =>
    request(`/api/ifc/graph/${graphId}`, { signal }).then(decodeGraph),

  deleteGraph: (graphId, signal) =>
    request(`/api/ifc/graph/${graphId}`, { method: "DELETE", signal }),

  findPath: (payload, signal) =>
    request("/api/ifc/path", { method: "POST", body: payload, signal }),

  comparePath: (payload, signal) =>
    request("/api/ifc/path/compare", { method: "POST", body: payload, signal }),

  alternatives: (payload, signal) =>
    request("/api/ifc/path/alternatives", { method: "POST", body: payload, signal }),

  /**
   * Build TopologicPy's Navigation graph of `file` on the server and compare it
   * with the graph `graph_id`. Uploads the IFC, and the server parses it from
   * scratch, so this is seconds locally and can be a minute on a small host.
   */
  navigationCheck: (file, { graphId, spacing, startPoint, endPoint, useWalls, coordination }, signal) => {
    const form = new FormData();
    form.append("file", file);
    form.append("graph_id", graphId);
    form.append("spacing", String(spacing));
    form.append("use_walls", String(useWalls));
    if (startPoint && endPoint) {
      form.append("start_point", JSON.stringify(startPoint));
      form.append("end_point", JSON.stringify(endPoint));
    }
    if (coordination) form.append("coordination", JSON.stringify(coordination));
    return request("/api/ifc/navigation-check", {
      method: "POST",
      body: form,
      signal,
      timeout: 300000,
    }).then((payload) => ({
      ...payload,
      nodes: decodeBase64(payload.nodes_b64, Float32Array),
      edges: decodeBase64(payload.edges_b64, Uint32Array),
    }));
  },

  fireTimeline: (payload, signal) =>
    request("/api/fire/timeline", { method: "POST", body: payload, signal }),

  trainRl: (payload, signal) =>
    request("/api/rl/train", { method: "POST", body: payload, signal, timeout: 300000 }),
};

/**
 * Refuse what the server would not take before sending it. Its limits come with
 * /api/capabilities, in MiB; a server that names none is asked as it is.
 * `sent` is a number of bytes, or a text, whose letters may take several.
 */
export function fitsServer(sent, most, instead) {
  const bytes = typeof sent === "string" ? new Blob([sent]).size : sent;
  const size = (bytes || 0) / 1048576;
  if (!(most > 0) || size <= most) return;
  // Rounded up, so that a file just over the limit does not read as the limit.
  const shown = (Math.ceil(size * 10) / 10).toFixed(1);
  throw new ApiError(`This is ${shown} MB to send, and the server reads at most ${most} MB. ${instead}`, { status: 413 });
}

/**
 * Open the fire simulation SSE stream.
 *
 * Returns a handle with `close()`. `EventSource` reconnects automatically on
 * error, which for a one-shot simulation means it silently restarts from step
 * zero; the guard below closes it instead and reports the failure once.
 */
export function openFireStream(params, handlers = {}) {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== null && value !== undefined && value !== "") {
      query.set(key, String(value));
    }
  });

  const source = new EventSource(`${API_BASE}/api/fire/stream?${query.toString()}`);
  let finished = false;

  const close = () => {
    if (!finished) {
      finished = true;
      source.close();
    }
  };

  source.onmessage = (event) => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch {
      return;
    }
    if (message.type === "done") {
      close();
      handlers.onDone?.();
      return;
    }
    handlers.onMessage?.(message);
  };

  source.onerror = () => {
    if (finished) return;
    close();
    handlers.onError?.(new ApiError("The fire simulation stream was interrupted."));
  };

  return { close, get closed() { return finished; } };
}

/**
 * Legacy TopologicPy JSON-contract endpoints.
 *
 * Multipart and raw-JSON shapes that predate the IFC egress pipeline. Kept
 * because the backend still serves them and they are how TopologicPy exports
 * are inspected.
 */
export const legacyApi = {
  uploadTopology: (json, signal) =>
    request("/upload-topology", { method: "POST", body: json, signal, timeout: 300000 }),

  async uploadIfc(file, { includePath = false, tiltMin, maxZSpan, minFloorArea } = {}, signal) {
    const query = new URLSearchParams({ include_path: String(includePath) });
    if (includePath) {
      query.set("tilt_min", String(tiltMin));
      query.set("max_z_span", String(maxZSpan));
      query.set("min_floor_area", String(minFloorArea));
    }
    const form = new FormData();
    form.append("file", file);

    const response = await fetch(`${API_BASE}/upload-ifc?${query}`, {
      method: "POST",
      body: form,
      signal,
    });
    if (!response.ok) {
      let detail = null;
      try {
        detail = (await response.json())?.detail;
      } catch {
        detail = await response.text().catch(() => null);
      }
      throw new ApiError(
        typeof detail === "string" && detail
          ? detail
          : `Server-side IFC processing failed (${response.status}).`,
        { status: response.status, detail },
      );
    }
    return response.json();
  },
};
