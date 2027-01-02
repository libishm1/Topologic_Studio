/**
 * Imperative wrapper around the That Open engine.
 *
 * React owns none of the 3D lifecycle. The component mounts a div, hands it to
 * this class once, and afterwards only calls methods. Classic drove the engine
 * from a dozen `useEffect` hooks whose dependency arrays included `upAxis`,
 * `flipY` and `flipZ`, so changing a checkbox tore down and rebuilt the whole
 * IFC model. Here a transform change is a matrix update.
 */

import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import {
  Components,
  FragmentsManager,
  IfcLoader,
  Raycasters,
  RendererMode,
  SimpleCamera,
  SimpleRenderer,
  SimpleScene,
  Worlds,
} from "@thatopen/components";

import { nameSchema, wholeFile } from "../core/stepFile.js";
import { fillStars } from "../core/stepStars.js";
import { hashFile, readCached, writeCached, writeCachedSemantics } from "../lib/fragmentCache.js";
import { PhaseTimer, mark } from "../lib/perf.js";
import { AIR_TERMINAL_NAME, aggregatedParts, collectCategoryIds, elementRecords, extractMeshes, withPredefinedType } from "./categories.js";
import { SCENE_COLOURS, heatColor, paintDeadlines } from "./heat.js";
import { heatMapSVG } from "./heatFigure.js";
import { addOutline } from "./outlines.js";
import { coreItems } from "../core/cores.js";
import { centroidOf } from "../core/centroid.js";
import { linkMatrix } from "../core/federation.js";
import { gridStrength } from "../core/gridStrength.js";
import { pickFloor, pickNode } from "../core/pickNode.js";
import { classifyWalkableElement } from "../core/walkableFilter.js";
import { buildingBox, framedBox, pastFrame } from "./buildingBox.js";
import { applyClip, clippedObjects } from "./clip.js";
import { crowdObject } from "./crowd.js";
import { DrawRest, REST_FPS } from "./drawRest.js";
import { ModelReloader, tilesCome, watchGraphics } from "./graphicsReset.js";
import { anyWarm, paintPlaces, temperatureOf, warmPlaces } from "./nodeColours.js";
import { TileRest } from "./tileRest.js";

/** Categories that are not building elements: the spatial structure, openings, annotations. */
const NOT_ELEMENTS = /^IFC(PROJECT|SITE|BUILDING|BUILDINGSTOREY|OPENINGELEMENT|ANNOTATION|GRID|VIRTUALELEMENT|GRIDAXIS)$|TYPE$/i;

/** Self-hosted by default; `npm run sync-assets` keeps these matching the
 *  installed package versions. Both are served from public/, under the
 *  site's base path: GitHub Pages serves the app from /Topologic_Studio/,
 *  where the root-relative "/wasm/" was a 404 and no IFC would open. The
 *  WASM path is made a full URL so web-ifc takes it as absolute. */
const BASE = import.meta.env.BASE_URL || "/";
const WASM_PATH =
  import.meta.env.VITE_WEBIFC_WASM_PATH ||
  (typeof window !== "undefined" ? new URL(`${BASE}wasm/`, window.location.href).href : `${BASE}wasm/`);
const WORKER_PATH = import.meta.env.VITE_FRAGMENTS_WORKER || `${BASE}fragments/worker.mjs`;

/**
 * The height each graph node is drawn at: a floor or door node (kind 0 or 2)
 * within 0.3 m of its storey's level is drawn at that level, so the drawn grid
 * is flat where the walked one follows small steps in the slabs; stairs, lifts
 * and real level changes keep their heights. A level is a height, to the
 * centimetre, that at least 5 % as many floor nodes hold as the busiest one,
 * with no busier level within 0.1 m: rounding to 10 cm drew floors up to 5 cm
 * off their doors, and floors 1 cm apart as two levels 10 cm apart.
 */
export function graphDrawHeights(nodes, kinds) {
  const n = nodes.length / 3;
  const count = new Map();
  for (let i = 0; i < n; i += 1) {
    if ((kinds?.[i] ?? 0) !== 0) continue;
    const y = Math.round(nodes[i * 3 + 1] * 100) / 100;
    count.set(y, (count.get(y) || 0) + 1);
  }
  const busiest = [...count].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const levels = [];
  for (const [y, c] of busiest) {
    if (c < 0.05 * busiest[0][1]) break;
    if (!levels.some((l) => Math.abs(l - y) < 0.1)) levels.push(y);
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const y = nodes[i * 3 + 1];
    out[i] = y;
    const kind = kinds?.[i] ?? 0;
    if (kind !== 0 && kind !== 2) continue;
    let best = null;
    for (const l of levels) if (Math.abs(y - l) <= 0.3 && (best === null || Math.abs(y - l) < Math.abs(y - best))) best = l;
    if (best !== null) out[i] = best;
  }
  return out;
}

/**
 * Diagonal links of a grid graph: floor-to-floor links (both ends kind 0)
 * longer in plan than 1.2 times the grid step. On an 8-connected grid these
 * are the X's. `step` is the graph's own spacing; guessed, without it, as the
 * 10th percentile of the floor links' plan lengths, which is too short where
 * many links end at a wall face (0.27 to 0.42 m): every link was then hidden.
 */
export function diagonalLinks(nodes, edges, kinds, spacing = null) {
  const m = edges.length / 2;
  const plan = new Float64Array(m);
  const floor = [];
  for (let e = 0; e < m; e += 1) {
    const a = edges[e * 2], b = edges[e * 2 + 1];
    plan[e] = Math.hypot(nodes[a * 3] - nodes[b * 3], nodes[a * 3 + 2] - nodes[b * 3 + 2]);
    if ((kinds?.[a] ?? 0) === 0 && (kinds?.[b] ?? 0) === 0 && plan[e] > 1e-6) floor.push(plan[e]);
  }
  const hidden = new Uint8Array(m);
  if (!floor.length) return hidden;
  floor.sort((p, q) => p - q);
  const step = spacing > 0 ? spacing : floor[Math.floor(floor.length * 0.1)];
  for (let e = 0; e < m; e += 1) {
    const a = edges[e * 2], b = edges[e * 2 + 1];
    if ((kinds?.[a] ?? 0) === 0 && (kinds?.[b] ?? 0) === 0 && plan[e] > 1.2 * step) hidden[e] = 1;
  }
  return hidden;
}

const OVERLAY = {
  path: "path",
  dynamicPath: "dynamicPath",
  graph: "graph",
  rlPath: "rlPath",
  navGraph: "navGraph",
  navRoute: "navRoute",
  outlines: "outlines",
  flames: "flames",
  embers: "embers",
  smoke: "smoke",
  exits: "exits",
  sprinklers: "sprinklers",
  spray: "spray",
  extinguishers: "extinguishers",
  systems: "systems",
  crowd: "crowd",
  stairRunner: "stairRunner",
};

// Route lines are drawn a fixed number of screen pixels wide (Dr Jabi, 2026-11-25:
// "the paths are too thick"), with a dark casing 2 px wider so they read on any surface.
const ROUTE_PX = 3;

// Rooms flooded with clean agent or blanketed with foam (core/suppressionSystems.js), and their own extinguishers.
const SYSTEM_COLOUR = { "clean-agent": 0x0d9488, foam: 0xca8a04 };
const SPECIAL_UNIT_COLOUR = { "co2-2": 0x1f2937, "foam-9.5": 0xca8a04, "wet-chemical-6": 0x64748b };

// The spray drawn under each open head: droplets per head, their fall speed
// on screen (m/s; real drops fall at about 5 m/s, TERMINAL_SPEED) and the
// cone's spread (radius per metre fallen; a standard pendent throws about
// 45 degrees either side).
const SPRAY_DROPLETS = 320;
const SPRAY_SPEED = 3.5;
const SPRAY_SPREAD = 0.9;

/** Droplets falling from `position` (a head) through `drop` metres, placed by their shader from the time alone. */
const SPRAY_VERTEX = `
#include <clipping_planes_pars_vertex>
uniform float time;
uniform float speed;
uniform float spread;
attribute vec3 seed;
attribute float drop;
varying float vFade;
void main() {
  float f = fract(seed.z + time * speed / max(drop, 0.5));
  float d = f * drop;
  float r = seed.y * spread * d;
  vec3 p = position + vec3(cos(seed.x) * r, -d, sin(seed.x) * r);
  vFade = 1.0 - 0.7 * f;
  vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = clamp(120.0 / -mvPosition.z, 2.5, 8.0);
  gl_Position = projectionMatrix * mvPosition;
  #include <clipping_planes_vertex>
}`;
const SPRAY_FRAGMENT = `
uniform vec3 colour;
varying float vFade;
#include <clipping_planes_pars_fragment>
void main() {
  #include <clipping_planes_fragment>
  vec2 c = gl_PointCoord - 0.5;
  if (dot(c, c) > 0.25) discard;
  gl_FragColor = vec4(colour, 0.9 * vFade);
}`;

/** A soft round sprite for glowing particles, drawn once on a canvas. */
function glowTexture() {
  const size = 64;
  const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(size, size) : Object.assign(document.createElement("canvas"), { width: size, height: size });
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.35, "rgba(255,255,255,0.6)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  return texture;
}

/** Glow colour of a particle at T kelvin: dull red to yellow-white, as hot bodies look. */
const GLOW_STOPS = [0x7f1d1d, 0xdc2626, 0xf97316, 0xfacc15, 0xfef3c7].map((hex) => new THREE.Color(hex));
function glowColor(target, T) {
  const x = Math.min(1, Math.max(0, (T - 800) / 1000)) * (GLOW_STOPS.length - 1);
  const i = Math.min(GLOW_STOPS.length - 2, Math.floor(x));
  return target.copy(GLOW_STOPS[i]).lerp(GLOW_STOPS[i + 1], x - i);
}

// An IFC2x3 flow segment or fitting that is a duct or a cable tray, by name.
const OVERHEAD_FLOW_NAME = /duct|cable ?tray|cable ?carrier|trunking|kanal|luftkanal/i;

/** Overlays the storey cut clips as it does the model; routes and the start, exit and fire markers stay whole. */
const CLIPPED = new Set([OVERLAY.outlines, OVERLAY.graph, OVERLAY.navGraph, OVERLAY.exits, OVERLAY.crowd, OVERLAY.stairRunner, "egressFine", "accessAudit"]);
/** Of these, drawn at the graph's nodes, which stand the agent height over their floor: cut that much higher, or a floor under the cut lost its grid. */
const LIFTED = new Set([OVERLAY.graph, OVERLAY.exits]);
/** What fills a storey up to its ceiling, or marks it: cut at the next floor, or the storey cut open would lose its own smoke and sprinklers. */
const BY_STOREY = new Set([
  OVERLAY.smoke, OVERLAY.flames, OVERLAY.embers, OVERLAY.sprinklers, OVERLAY.spray, OVERLAY.systems, OVERLAY.extinguishers,
  "accessIssues", "egressCritical", "egressContours", "egressDeadEnds", "slimeMedial", "slimeDead", "slimeAbandoned", "slimeBottlenecks",
]);
/** Set a little under the next floor, m, so what lies on it is cut too. */
const UNDER_FLOOR = 0.02;


/** The near plane the engine's camera starts with, m. */
const OWN_NEAR = 1;

/** Alternative routes are drawn as overlays alt0, alt1, ... */
const ALT_PREFIX = "alt";

/** A LOD1 room's tint by class (core/lod1.js); rooms nobody walks in are grey. */
const LOD1_ROOM_COLOURS = {
  Unit: 0xcbd5e1,
  Office: 0xc7d2fe,
  Commercial: 0xfbcfe8,
  Corridor: 0xfde68a,
  Arcade: 0xfde68a,
  Stair: 0xfdba74,
  Ramp: 0xfdba74,
  Toilet: 0x93c5fd,
  Service: 0xd6d3d1,
  Parking: 0xe5e7eb,
};
const LOD1_DOOR_COLOURS = { exit: 0x16a34a, door: 0x92400e };

/**
 * One flat-shaded geometry from many extracted meshes ({positions, indices}),
 * unindexed so each face keeps its own normal; `colourOf(mesh)` gives a
 * per-mesh colour (vertex colours), or none.
 */
function mergedMeshes(meshes, colourOf = null) {
  let count = 0;
  for (const m of meshes) count += m.indices.length;
  const positions = new Float32Array(count * 3);
  const colours = colourOf ? new Float32Array(count * 3) : null;
  const colour = new THREE.Color();
  let o = 0;
  for (const m of meshes) {
    if (colourOf) colour.setHex(colourOf(m));
    for (let k = 0; k < m.indices.length; k += 1, o += 3) {
      const v = m.indices[k] * 3;
      positions[o] = m.positions[v];
      positions[o + 1] = m.positions[v + 1];
      positions[o + 2] = m.positions[v + 2];
      if (colours) {
        colours[o] = colour.r;
        colours[o + 1] = colour.g;
        colours[o + 2] = colour.b;
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  if (colours) geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
  geometry.computeVertexNormals();
  return geometry;
}

export class ViewerManager {
  constructor() {
    this.components = null;
    this.world = null;
    this.fragments = null;
    this.ifcLoader = null;
    this.raycaster = null;

    this.model = null;
    this.modelObject = null;
    this.modelId = null;
    this.categoryIds = null;
    // A LOD1 model drawn without an IFC (loadLod1): its egress geometry.
    this.lod1 = null;
    // Second models in the first one's frame (loadLinkedIfc), by id.
    this.linked = new Map();

    this.overlays = new Map();
    this.markers = {};
    this.disposed = false;
    this.ready = false;

    this._container = null;
    this._pickMode = null;
    this._onPick = null;
    this._pointerDown = null;
    this._pointerStart = null;
    this._resizeObserver = null;
    this._theme = "dark";
    // The layer colouring the graph, if any: { opacity, redraw? }.
    this._colouring = null;
    // The storey cut's plane, and the lowest floor it cuts away.
    this._section = null;
    this._nextFloor = null;
    // The graph's step, and how far its nodes stand over their floors.
    this._graphStep = null;
    this._graphLift = 0;
    // The box of the walls, floors, stairs and doors (setOutlines).
    this._building = null;
    /** Told "lost", "back" or "gone" when the graphics card resets (graphicsReset.js). */
    this.onGraphics = null;
  }

  // ------------------------------------------------------------- lifecycle

  async init(container, { theme = "dark", onPick } = {}) {
    if (this.components) return;
    this._container = container;
    this._onPick = onPick;
    this._theme = theme;

    const components = new Components();
    this.components = components;

    const worlds = components.get(Worlds);
    const world = worlds.create();
    world.scene = new SimpleScene(components);
    world.renderer = new SimpleRenderer(components, container);
    // No engine logo over the model (the engine's own switch); That Open
    // Engine is credited in the README and on the Methods page (MIT).
    world.renderer.showLogo = false;
    world.camera = new SimpleCamera(components);
    this.world = world;

    const scene = world.scene.three;
    scene.up.set(0, 1, 0);
    if (world.camera.three?.up) world.camera.three.up.set(0, 1, 0);

    this._buildEnvironment(scene);
    this._buildMarkers(scene);

    components.init();

    // Phones report a device pixel ratio of 3 and more; the engine caps it at
    // 2, which on a touch screen still shades 4x the pixels of 1x for little
    // visible gain. 1.5 keeps edges crisp and frames fast.
    if (window.matchMedia?.("(pointer: coarse)").matches) {
      world.renderer.three?.setPixelRatio?.(Math.min(window.devicePixelRatio || 1, 1.5));
    }

    this.raycaster = components.get(Raycasters).get(world);

    world.camera.controls?.setLookAt(12, 10, 12, 0, 0, 0);
    world.camera.controls?.update?.(0);

    this._attachPointer(container);
    this._attachResize(container);
    this._attachRest(container);
    watchGraphics({ renderer: world.renderer, reload: () => this._reloadTiles(), tell: (state) => this.onGraphics?.(state), alive: () => !this.disposed });
    this.applyTheme(theme);

    const fragments = components.get(FragmentsManager);
    this._fragmentsWorkerUrl = await resolveWorkerUrl();
    fragments.init(this._fragmentsWorkerUrl);
    this.fragments = fragments;
    const { core } = fragments;
    this._tiles = new TileRest({ pending: () => core.models.requests.arePending, flush: () => void core.update() });
    this._reloader = new ModelReloader(core);

    const ifcLoader = components.get(IfcLoader);
    await ifcLoader.setup({
      autoSetWasm: false,
      wasm: { path: WASM_PATH, absolute: WASM_PATH.startsWith("http") },
    });
    ifcLoader.settings.webIfc.COORDINATE_TO_ORIGIN = true;
    this.ifcLoader = ifcLoader;

    this.ready = true;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.setDrawRate(0);
    this._detachRest?.();
    this._glowSprite?.dispose();
    this._glowSprite = null;
    this.ready = false;
    this._abortImport?.();
    this._warmImport?.worker.terminate();
    this._warmImport = null;

    this._resizeObserver?.disconnect();
    this._resizeObserver = null;

    if (this._container && this._pointerDown) {
      this._container.removeEventListener("pointerdown", this._pointerStart);
      this._container.removeEventListener("pointerup", this._pointerDown);
    }

    this.overlays.forEach((object) => this._destroyObject(object));
    this.overlays.clear();

    try {
      this.components?.dispose();
    } catch {
      /* the engine is going away regardless */
    }

    this.components = null;
    this.world = null;
    this.fragments = null;
    this.ifcLoader = null;
    this.model = null;
    this.modelObject = null;
    this._tiles = null;
  }

  // ------------------------------------------------------------ scene setup

  _buildEnvironment(scene) {
    scene.add(new THREE.AmbientLight(0xffffff, 1.6));

    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(12, 20, 14);
    scene.add(key);

    const fill = new THREE.DirectionalLight(0xffffff, 0.7);
    fill.position.set(-14, 8, -10);
    scene.add(fill);

    this.grid = new THREE.GridHelper(60, 60);
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.35;
    this.grid.userData.pickIgnore = true;
    scene.add(this.grid);
  }

  _buildMarkers(scene) {
    // Exit and fire origin sit close together in hue, so they are also
    // distinguished by shape: a sphere for the two egress endpoints, a spiked
    // octahedron for the ignition point. Colour alone would not separate them
    // for a colour-blind viewer either.
    const make = (color, shape = "sphere") => {
      const geometry =
        shape === "spike"
          ? new THREE.OctahedronGeometry(0.3, 0)
          : new THREE.SphereGeometry(0.22, 20, 20);
      const mesh = new THREE.Mesh(
        geometry,
        new THREE.MeshBasicMaterial({ color, depthTest: false, depthWrite: false }),
      );
      // A white outline keeps the marker legible against the graph, which is
      // itself a dense field of saturated colour. BackSide means only the far
      // hemisphere draws, so it reads as a rim rather than a veil over the
      // marker's own colour.
      const halo = new THREE.Mesh(
        shape === "spike"
          ? new THREE.OctahedronGeometry(0.38, 0)
          : new THREE.SphereGeometry(0.3, 20, 20),
        new THREE.MeshBasicMaterial({
          color: 0xffffff,
          side: THREE.BackSide,
          transparent: true,
          opacity: 0.85,
          depthTest: false,
          depthWrite: false,
        }),
      );
      mesh.add(halo);
      mesh.renderOrder = 999;
      halo.renderOrder = 998;
      mesh.visible = false;
      mesh.userData.pickIgnore = true;
      scene.add(mesh);
      return mesh;
    };
    this.markers.start = make(0x22c55e);
    this.markers.exit = make(0xf97316);
    this.markers.fire = make(0xff2d00, "spike");
  }

  applyTheme(theme) {
    this._theme = theme;
    if (!this.world) return;
    const dark = theme === "dark";
    this.world.scene.three.background = new THREE.Color(dark ? 0x0d1219 : 0xeef2f7);
    if (this.grid) {
      this.grid.material.color = new THREE.Color(dark ? 0x223049 : 0xcbd5e1);
      this.grid.material.needsUpdate = true;
    }
    const outlines = this.overlays.get(OVERLAY.outlines);
    if (outlines) outlines.material.color = new THREE.Color(this._outlineColor());
    this._paintExitRings();
    // Heat and deadline colours have a ramp per background.
    this._colouring?.redraw?.();
  }

  _outlineColor() {
    return this._theme === "dark" ? 0xcbd5e1 : 0x334155;
  }

  // ------------------------------------------------------ outlines, section

  /**
   * The building's edges as lines. Ghosted, the model was flat translucent
   * faces with no shading, which read as a 2D diagram, especially on a phone;
   * outlining walls, slabs, stairs, doors and openings makes the 3D form read
   * in every appearance. Built from the meshes extracted for the graph, so
   * they sit exactly on it; faces meeting at under 30 degrees are merged.
   */
  setOutlines(meshes) {
    if (!this.world) return;
    this._building = buildingBox(meshes);
    const lineEnds = [];
    for (const mesh of meshes || []) if (mesh?.positions?.length && mesh.indices?.length) addOutline(mesh.positions, mesh.indices, lineEnds);
    if (!lineEnds.length) {
      this._setOverlay(OVERLAY.outlines, null);
      return;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(lineEnds), 3));
    const material = new THREE.LineBasicMaterial({
      color: this._outlineColor(),
      transparent: true,
      opacity: 0.6,
    });
    const lines = new THREE.LineSegments(geometry, material);
    lines.renderOrder = 2;
    this._setOverlay(OVERLAY.outlines, lines);
    this._updateGraphEmphasis();
  }

  /**
   * Cut the building above `height` (scene units, up is +y), as a plan view
   * does, or show it whole with null. The model, any linked ones, their
   * outlines, the graph and the pictures on the floors are clipped; smoke,
   * flames, sprinklers and result markers are clipped at `nextFloor`, the
   * lowest floor cut away (null over the top storey); routes are not.
   */
  setSectionHeight(height, { nextFloor = null } = {}) {
    this._section = Number.isFinite(height) ? new THREE.Plane(new THREE.Vector3(0, -1, 0), height) : null;
    this._nextFloor = this._section && Number.isFinite(nextFloor) ? nextFloor : null;
    for (const object of clippedObjects({ main: this.modelObject, linked: this.linked })) this._applyClip(object);
    for (const [name, object] of this.overlays) this._clipOverlay(name, object);
    // A cut seen from eye level is just a facade: look from above at an
    // angle unless the view already looks down by more than 20 degrees.
    const camera = this.world?.camera?.three;
    const target = this.world?.camera?.controls?.getTarget?.(new THREE.Vector3());
    if (this._section && camera && target) {
      const dir = camera.position.clone().sub(target).normalize();
      if (dir.y < Math.sin(THREE.MathUtils.degToRad(20))) this.setStandardView("iso");
    }
  }

  _applyClip(object) {
    applyClip(object, this._section);
  }

  /** Cut one overlay as the storey cut asks (CLIPPED, LIFTED, BY_STOREY). */
  _clipOverlay(name, object) {
    const at = (height) => new THREE.Plane(new THREE.Vector3(0, -1, 0), height);
    if (LIFTED.has(name)) applyClip(object, this._section && at(this._section.constant + this._graphLift));
    else if (CLIPPED.has(name)) applyClip(object, this._section);
    else if (BY_STOREY.has(name)) applyClip(object, this._nextFloor === null ? null : at(this._nextFloor - UNDER_FLOOR));
  }

  // ------------------------------------------------------------------ input

  _attachPointer(container) {
    // Distinguish a click from an orbit drag: firing a raycast on every
    // pointerup made rotating the model reposition the start marker.
    let downAt = null;

    this._pointerStart = (event) => {
      downAt = { x: event.clientX, y: event.clientY, t: performance.now() };
    };

    this._pointerDown = async (event) => {
      if (!this._pickMode || !downAt) return;
      const moved = Math.hypot(event.clientX - downAt.x, event.clientY - downAt.y);
      const elapsed = performance.now() - downAt.t;
      downAt = null;
      if (moved > 5 || elapsed > 600) return;

      // With a graph built, picks land on the graph only: a ray into the model
      // hits a wall or the roof as often as a floor, and the point then has to
      // be snapped to the graph anyway.
      if (this._graphNodes?.length) {
        const point = this._pickGraphNode(event);
        if (point) this._onPick?.(this._pickMode, point, null);
        return;
      }
      try {
        const hit = await this.raycaster?.castRay();
        if (!hit?.point) return;
        const point = [hit.point.x, hit.point.y, hit.point.z];
        this._onPick?.(this._pickMode, point, hit);
      } catch {
        /* a missed ray is not an error worth surfacing */
      }
    };

    container.addEventListener("pointerdown", this._pointerStart);
    container.addEventListener("pointerup", this._pointerDown);
  }

  /**
   * Let the view rest while nothing moves (drawRest.js). The camera, the
   * pointer, a resize and every call that changes the scene (below the class)
   * wake it; people walking, the spray and a recording keep it awake.
   */
  _attachRest(container) {
    const renderer = this.world?.renderer;
    if (!renderer) return;
    let slow = null;
    const change = (resting) => {
      clearInterval(slow);
      slow = resting ? setInterval(() => (renderer.needsUpdate = true), 1000 / REST_FPS) : null;
      renderer.mode = resting ? RendererMode.MANUAL : RendererMode.AUTO;
      renderer.needsUpdate = true;
    };
    const moving = () => this._watchers > 0 || [OVERLAY.crowd, OVERLAY.stairRunner, OVERLAY.spray].some((name) => this.overlays.get(name)?.visible);
    this._rest = new DrawRest({ change, moving });
    const stir = () => this._rest.stir();
    const moved = () => this._stirAll();
    const events = ["pointerdown", "pointermove", "wheel", "touchmove", "keydown"];
    for (const name of events) container.addEventListener(name, stir, { passive: true });
    const controls = this.world.camera?.controls;
    controls?.addEventListener?.("update", moved);
    const look = setInterval(() => {
      this._rest.look();
      this._tiles?.look();
    }, 500);
    this._detachRest = () => {
      clearInterval(look);
      clearInterval(slow);
      for (const name of events) container.removeEventListener(name, stir);
      controls?.removeEventListener?.("update", moved);
      this._rest = null;
      this._detachRest = null;
    };
  }

  /** The camera moved, or the model changed: every frame drawn again (drawRest.js), and the model's tiles rechecked (tileRest.js). */
  _stirAll() {
    this._rest?.stir();
    this._tiles?.stir();
  }

  /** Have the engine recheck the tiles, and wait until they are drawn. Woken first: a frozen model would never answer. */
  _freshTiles() {
    this._tiles?.stir();
    return this.fragments.core.update(true);
  }

  /**
   * The graph node under the pointer (core/pickNode.js), left out where the
   * storey cut hides its floor: the first floor the pointer's ray meets, or in
   * a side view, where it meets none, the node drawn nearest the pointer.
   */
  _pickGraphNode(event, tolerancePx = 12) {
    const nodes = this._graphNodes;
    const camera = this.world?.camera?.three;
    if (!nodes || !camera || !this._container) return null;
    const rect = this._container.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    const v = new THREE.Vector3();
    const onScreen = (x, y, z) => {
      v.set(x, y, z).project(camera);
      return [((v.x + 1) / 2) * rect.width, ((1 - v.y) / 2) * rect.height, v.z];
    };
    const cut = this._section;
    const lift = this._graphLift;
    const hidden = cut ? (x, y, z) => cut.distanceToPoint(v.set(x, y, z)) < 0 : null;
    const origin = camera.getWorldPosition(new THREE.Vector3());
    const dir = v.set((px / rect.width) * 2 - 1, 1 - (py / rect.height) * 2, 0.5).unproject(camera).sub(origin).toArray();
    const onGrid = Boolean(this.overlays.get(OVERLAY.graph)?.visible);
    let i = pickFloor(nodes, { origin: origin.toArray(), dir }, { step: this._graphStep, lift, onGrid, hidden });
    if (i < 0) i = pickNode(nodes, onScreen, px, py, { tolerance: tolerancePx, hidden: hidden && ((x, y, z) => hidden(x, y - lift, z)) });
    return i < 0 ? null : [nodes[i * 3], nodes[i * 3 + 1], nodes[i * 3 + 2]];
  }

  _attachResize(container) {
    // SimpleRenderer listens to window resize, which misses the panel being
    // collapsed or the window being split.
    this._resizeObserver = new ResizeObserver(() => {
      this.world?.renderer?.resize?.();
      this.world?.camera?.updateAspect?.();
      this._stirAll();
    });
    this._resizeObserver.observe(container);
  }

  setPickMode(mode) {
    this._pickMode = mode || null;
  }

  // --------------------------------------------------------- graphics resets

  /** After a graphics reset (graphicsReset.js): the first model and the linked ones loaded again, each drawn as it was. */
  async _reloadTiles() {
    const hideSpaces = (model, ids) => (ids?.spaces?.length && model.setVisible ? model.setVisible(ids.spaces, false) : null);
    const old = this.model;
    const fresh = old && (await this._reloader.again(old));
    if (fresh) {
      this._tiles?.forget(old);
      this._adoptModel(fresh);
      await hideSpaces(fresh, this.categoryIds);
    }
    for (const entry of [...this.linked.values()]) {
      const second = await this._reloader.again(entry.model);
      if (!second) continue;
      this._tiles?.forget(entry.model);
      Object.assign(entry, { model: second, object: second.object });
      this._showLinked(second);
      await hideSpaces(second, entry.categoryIds);
    }
    if (this.model) await tilesCome(this.model, () => this._freshTiles());
  }

  /** A linked model in the scene, at full quality, seen from the view's camera. */
  _showLinked(model) {
    model.graphicsQuality = 1;
    model.frozen = false;
    if (this.world.camera.three && model.useCamera) model.useCamera(this.world.camera.three);
    this._followTiles(model);
    this.world.scene.three.add(model.object);
    if (this._section) this._applyClip(model.object);
  }

  /** A model is about to leave the engine. */
  _closing(model) {
    this._tiles?.forget(model);
    this._reloader?.drop(model);
  }

  /**
   * A model's tiles come when the view needs them, some long after the model
   * was ghosted or cut: each is drawn as the rest are. And the engine rests
   * once they have all come (tileRest.js).
   */
  _followTiles(model) {
    this._tiles?.watch(model);
    model.tiles?.onItemSet?.add(({ value: tile }) => {
      const materials = [tile.material].flat().filter(Boolean);
      if (model === this.model && (this._ghost || materials.some((m) => m.userData.__originalOpacity !== undefined))) this._drawGhosted(tile);
      if (this._section || materials.some((m) => m.clippingPlanes?.length)) this._applyClip(tile);
    });
  }

  // ------------------------------------------------------------------- load

  /**
   * Load an IFC file, using the fragment cache when the same bytes have been
   * seen before.
   *
   * `prepared`: {fragments, semantics} converted ahead of time (the examples,
   * scripts/prepare-examples.mjs). The file is then not read: only its name
   * and size are used, and nothing is converted or cached.
   *
   * @returns {Promise<{cached: boolean, phases: object, stats: object,
   *          semantics: Promise<object>|null}>}  semantics: what the IFC says
   *          about egress (core/ifcSemantics.js), from the cache or read by
   *          the import worker; they may come after the model is drawn. Null
   *          when no worker could read them.
   */
  async loadIfc(file, { onProgress, signal, prepared = null } = {}) {
    if (!this.ready) throw new Error("Viewer is still starting up.");
    // The page stays responsive while a model converts, so another file can
    // be opened meanwhile; the older load is dropped ("cancelled"). Its
    // conversion is aborted, and every step after an await checks that it is
    // still the latest load: a model it finishes loading after a newer load
    // has begun is disposed, not added to the scene beside the new one.
    this._abortImport?.();
    const token = (this._loadToken = (this._loadToken || 0) + 1);
    const current = () => {
      if (signal?.aborted || token !== this._loadToken || this.disposed) throw new Error("cancelled");
    };

    const timer = new PhaseTimer("ifc.load");
    const report = (stage, detail) => onProgress?.({ stage, detail });

    let key = null;
    let buffer = null;
    if (!prepared) {
      report("reading", file.name);
      ({ key, buffer } = await timer.run("hash", () => hashFile(file)));
      current();
    }

    this.clearModel();
    // Before the cache too: a cut file opened by an older version is kept there.
    if (buffer) wholeFile(new Uint8Array(buffer), file.name);

    const record = prepared
      ? { buffer: prepared.fragments, semantics: prepared.semantics }
      : await timer.run("cacheLookup", () => readCached(key));
    current();
    let fragmentBytes = record?.buffer ?? null;
    const cached = Boolean(fragmentBytes);
    let semantics = null;

    if (!cached) {
      report("converting", "Converting IFC to fragments");
      fragmentBytes = await timer.run("convert", async () => {
        const job = await this._importJob(buffer, file.name, {
          onProgress: (p) => report("converting", p),
          signal,
        });
        current();
        const { fragments: converted, ifc } = job;
        if (converted) {
          semantics = job.semantics;
          // What IfcLoader.load sets and names a model it converted. The id
          // must differ from the cached path's: clearModel does not wait for
          // the old model's disposal, whose last step drops the thread route
          // by id, so reopening the file from the cache under the same id
          // could lose the new model's route and never finish loading.
          this.fragments.core.settings.autoCoordinate = false;
          // Loading transfers the buffer to the fragments worker; the copy
          // is what gets cached.
          const model = await this.fragments.core.load(converted.slice(), {
            modelId: file.name,
            raw: false,
          });
          this._adoptIfCurrent(model, current);
          return converted;
        }
        // No worker could convert it here: convert on this thread, as before.
        const bytes = new Uint8Array(ifc);
        fillStars(bytes);
        nameSchema(bytes);
        const model = await this.ifcLoader.load(
          bytes,
          false,
          file.name,
          { processData: { progressCallback: (p) => report("converting", p) } },
        );
        this._adoptIfCurrent(model, current);
        // Serialise what we just built so the next load skips the parse.
        return model.getBuffer(false);
      });

      report("caching", "Saving to local cache");
      // The fragments now; the semantics when the worker has read them.
      const reading = semantics;
      void timer
        .run("cacheWrite", () =>
          writeCached(key, fragmentBytes, {
            name: file.name,
            bytes: file.size,
          }),
        )
        .then((written) => written && reading?.then((s) => writeCachedSemantics(key, s)))
        .catch(() => {});
    } else {
      report("cached", prepared ? "Loading the model" : "Loading cached fragments");
      if (record.semantics) {
        semantics = Promise.resolve(record.semantics);
      } else if (buffer) {
        // Cached without them: read them beside the model's load.
        semantics = (await this._importJob(buffer, file.name, { signal, convert: false })).semantics;
        void semantics.then((s) => writeCachedSemantics(key, s)).catch(() => {});
      }
      const model = await timer.run("loadFragments", () =>
        this.fragments.core.load(fragmentBytes, {
          // A prepared model has no hash; the load's own number keeps
          // its id apart from a model of the same name still being disposed.
          modelId: prepared ? `${file.name}#${token}` : `${file.name}-${key.slice(0, 8)}`,
          raw: false,
        }),
      );
      this._adoptIfCurrent(model, current);
    }

    current();
    // From here on the model is the one adopted above; a newer load's
    // clearModel removes it if this one is overtaken.
    const model = this.model;

    report("rendering", "Drawing the model");
    await timer.run("firstFrame", async () => {
      await this._freshTiles();
      this.fitToModel();
    });
    current();

    // Categories come from the fragments model, not a second IFC parse.
    report("indexing", "Reading IFC categories");
    const categoryIds = await timer.run("categories", () => collectCategoryIds(model));
    current();
    this.categoryIds = categoryIds;

    // IfcSpace volumes are rooms, not built fabric: drawn, they wrap the
    // building in tinted boxes (the Duplex had one above its roof). Hidden
    // from view only; the graph still reads their floors.
    if (categoryIds.spaces?.length && model.setVisible) {
      try {
        // this.model: a graphics reset meanwhile has loaded it again (_reloadTiles).
        await this.model.setVisible(categoryIds.spaces, false);
        await this._freshTiles();
      } catch (error) {
        console.warn("[viewer] Could not hide IfcSpace volumes:", error);
      }
      current();
    }

    const phases = timer.finish({
      cached,
      prepared: Boolean(prepared),
      file: file.name,
      bytes: file.size,
    });

    this.semantics = semantics;
    return {
      cached,
      prepared: Boolean(prepared),
      semantics,
      phases: phases.detail,
      totalMs: phases.ms,
      stats: {
        floors: this.categoryIds.floors.length,
        stairs: this.categoryIds.stairs.length,
        doors: this.categoryIds.doors.length,
        walls: this.categoryIds.walls.length,
        spaces: this.categoryIds.spaces.length,
        storeys: this.categoryIds.storeys.length,
      },
    };
  }

  /**
   * A second model beside the first (core/federation.js): an MEP model's
   * sprinklers and ducts, or a structural model's beams. Converted and
   * cached as the first is, and drawn in the first one's frame: through
   * their coordination matrices, and through the files' map conversions
   * when both have one (`relativeFor(semantics)` returns that alignment).
   * It is never walked on: the graph, the fire's walls and the picks stay
   * the first model's. Several can be linked; all go with the first model.
   *
   * @returns {{id, name, semantics, box, categoryIds, how, relative}}
   */
  async loadLinkedIfc(file, { onProgress, signal, relativeFor = null } = {}) {
    if (!this.ready || !this.model || this.lod1) throw new Error("Open an IFC model first: a second model is placed in its frame.");
    const owner = this.model;
    const current = () => {
      if (signal?.aborted || this.model !== owner || this.disposed) throw new Error("cancelled");
    };
    const report = (stage, detail) => onProgress?.({ stage, detail });
    report("reading", file.name);
    const { key, buffer } = await hashFile(file);
    current();
    wholeFile(new Uint8Array(buffer), file.name);
    const record = await readCached(key);
    current();
    let bytes = record?.buffer ?? null;
    let semantics;
    let load;
    if (!bytes) {
      report("converting", "Converting the second model");
      const job = await this._importJob(buffer, file.name, { onProgress: (p) => report("converting", p), signal });
      current();
      if (!job.fragments) throw new Error("This browser cannot convert a second model in a worker; try a desktop browser.");
      bytes = job.fragments;
      semantics = job.semantics;
      load = bytes.slice();
      const reading = semantics;
      void writeCached(key, bytes, { name: file.name, bytes: file.size })
        .then((written) => written && reading?.then((s) => writeCachedSemantics(key, s)))
        .catch(() => {});
    } else {
      load = bytes;
      semantics = record.semantics
        ? Promise.resolve(record.semantics)
        : (await this._importJob(buffer, file.name, { signal, convert: false })).semantics;
    }
    const id = `linked:${file.name}-${key.slice(0, 8)}`;
    this.removeLinked(id);
    report("rendering", "Drawing the second model");
    const model = await this.fragments.core.load(load, { modelId: id, raw: false });
    try {
      current();
    } catch (error) {
      Promise.resolve().then(() => this.fragments?.core?.disposeModel?.(id)).catch(() => {});
      throw error;
    }
    const read = await semantics.catch(() => null);
    const [mainMatrix, linkedMatrix] = await Promise.all([this.getCoordinationMatrix(), model.getCoordinationMatrix().then((m) => (m?.elements ? Array.from(m.elements) : null)).catch(() => null)]);
    const { how, relative } = relativeFor ? relativeFor(read) : { how: "placements", relative: null };
    const matrix = linkMatrix(mainMatrix, linkedMatrix, relative || undefined);
    const object = model.object;
    object.matrixAutoUpdate = false;
    object.matrix.fromArray(matrix);
    object.updateMatrixWorld(true);
    this._showLinked(model);
    let categoryIds;
    try {
      categoryIds = await collectCategoryIds(model).catch(() => ({}));
      if (categoryIds.spaces?.length && model.setVisible) await model.setVisible(categoryIds.spaces, false).catch(() => {});
      await this._freshTiles();
      current();
    } catch (error) {
      // The main model was replaced meanwhile: this one, already drawn but
      // not yet listed, stayed in the scene for good
      // (wiki/architecture/state-machines.md, SM-7).
      this.world.scene?.three?.remove(object);
      Promise.resolve().then(() => this.fragments?.core?.disposeModel?.(id)).catch(() => {});
      throw error;
    }
    const entry = { id, name: file.name, model, object, semantics: read, categoryIds, how, matrix };
    this.linked.set(id, entry);
    const box = model.box;
    return { id, name: file.name, semantics: read, categoryIds, how, relative: relative || undefined, box: box && !box.isEmpty() ? { min: box.min.toArray(), max: box.max.toArray() } : null };
  }

  /** Move a linked model by a translation in the viewer frame (aligning it by hand). */
  shiftLinked(id, [dx, dy, dz]) {
    const entry = this.linked.get(id);
    if (!entry) return null;
    entry.matrix[12] += dx;
    entry.matrix[13] += dy;
    entry.matrix[14] += dz;
    entry.object.matrix.fromArray(entry.matrix);
    entry.object.updateMatrixWorld(true);
    void this._freshTiles();
    const box = entry.model.box;
    return box && !box.isEmpty() ? { min: box.min.toArray(), max: box.max.toArray() } : null;
  }

  removeLinked(id) {
    const entry = this.linked.get(id);
    if (!entry) return;
    this.world?.scene?.three?.remove(entry.object);
    this._closing(entry.model);
    try {
      this.fragments?.core?.disposeModel?.(entry.model.modelId);
    } catch {
      /* already gone */
    }
    this.linked.delete(id);
  }

  /**
   * The first model's box in the viewer frame, for the federation check:
   * the fragments model's whole box, as a linked model's is measured (the
   * drawn meshes are only those streamed so far).
   */
  mainBox() {
    const whole = this.model?.box;
    const box = whole && !whole.isEmpty() ? whole : this._modelBox();
    return box ? { min: box.min.toArray(), max: box.max.toArray() } : null;
  }

  /**
   * Run a job in src/workers/ifc-import.worker.js, with the importer settings
   * `init` gave the IfcLoader.
   *
   * Converting (`convert` true), resolves to `{ fragments, semantics }` once
   * the fragments are back: `semantics` is a promise for what the same worker
   * reads next (core/ifcSemantics.js), and the worker ends when it settles.
   * Resolves to `{ ifc }` when no worker can run the conversion here (no
   * module workers, its script failed to load, or web-ifc could not start in
   * it); `ifc` is then the IFC buffer, still whole, for the caller to convert
   * on this thread. The buffer is only transferred once the worker has
   * loaded, and comes back if web-ifc fails to start. Rejects with a message
   * for the user when the conversion itself fails.
   *
   * With `convert` false, only reads the semantics: resolves to
   * `{ semantics }` at once.
   *
   * The conversion, or else the semantics, reject with "cancelled" when
   * `signal` aborts, another load starts or the viewer is disposed.
   */
  _importJob(buffer, name, { onProgress, signal, convert = true } = {}) {
    if (signal?.aborted) return Promise.reject(new Error("cancelled"));

    let resolveJob, rejectJob, resolveSemantics, rejectSemantics;
    const job = new Promise((resolve, reject) => {
      resolveJob = resolve;
      rejectJob = reject;
    });
    const semantics = new Promise((resolve, reject) => {
      resolveSemantics = resolve;
      rejectSemantics = reject;
    });
    // Not every caller reads them.
    semantics.catch(() => {});

    const noWorker = (reason) => {
      rejectSemantics(new Error(`The IFC reader could not start in a worker (${reason}).`));
      resolveJob(convert ? { ifc: buffer } : { semantics });
      return job;
    };
    if (typeof Worker === "undefined") return noWorker("no module workers");

    // Take the worker warmed while the page was idle, if it loaded; its
    // "ready" may already have come, or still be on its way to the handler
    // set below.
    let worker;
    let ready = false;
    const warm = this._warmImport;
    this._warmImport = null;
    if (warm && !warm.failed) {
      worker = warm.worker;
      ready = warm.ready;
    } else {
      warm?.worker.terminate();
      try {
        worker = this._newImportWorker();
      } catch (error) {
        console.warn("[viewer] IFC import worker unavailable; converting on the main thread.", error);
        return noWorker(error?.message || "it did not start");
      }
    }

    const wasm = this._wasmSettings();
    const webIfc = { ...this.ifcLoader.settings.webIfc };

    let started = false;
    // The fragments are back, or none were asked for: what fails from here
    // on is the semantics.
    let converted = !convert;
    let ended = false;
    const end = () => {
      if (ended) return;
      ended = true;
      worker.terminate();
      signal?.removeEventListener("abort", abort);
      if (this._abortImport === abort) this._abortImport = null;
      this._scheduleWarmImport();
    };
    const fail = (error) => {
      end();
      if (!converted) rejectJob(error);
      rejectSemantics(error);
    };
    const abort = () => fail(new Error("cancelled"));
    const unavailable = (reason, ifc) => {
      if (convert) console.warn(`[viewer] IFC import worker unavailable (${reason}); converting on the main thread.`);
      end();
      buffer = ifc;
      noWorker(reason);
    };
    const post = () => {
      started = true;
      if (convert) worker.postMessage({ type: "convert", bytes: buffer, name, wasm, webIfc }, [buffer]);
      else worker.postMessage({ type: "semantics", bytes: buffer, wasm }, [buffer]);
    };

    worker.onmessage = ({ data }) => {
      switch (data?.type) {
        case "ready":
          post();
          break;
        case "unavailable":
          unavailable(data.reason, data.bytes);
          break;
        case "progress":
          onProgress?.(data.value);
          break;
        case "done":
          converted = true;
          resolveJob({ fragments: data.bytes, semantics });
          break;
        case "failed":
          // Its kind ("memory") kept for the page's notice (core/memoryNotice.js).
          fail(Object.assign(new Error(data.message), data.kind ? { kind: data.kind } : {}));
          break;
        case "semantics":
          end();
          resolveSemantics(data.result);
          break;
        case "semanticsFailed":
          end();
          rejectSemantics(new Error(data.message));
          break;
        default:
          break;
      }
    };
    worker.onerror = (event) => {
      event.preventDefault?.();
      if (!started) {
        unavailable(event.message || "its script did not load", buffer);
      } else {
        fail(
          new Error(
            `The IFC ${converted ? "reader" : "converter"} stopped while reading ${name}, usually because the ` +
              "browser ran out of memory. Close other tabs and try again, or open the file on a desktop browser.",
          ),
        );
      }
    };
    worker.onmessageerror = () =>
      fail(new Error(`What the IFC worker read from ${name} could not be passed back to the page. Try again.`));

    signal?.addEventListener("abort", abort, { once: true });
    this._abortImport = abort;
    if (ready) post();
    if (!convert) resolveJob({ semantics });
    return job;
  }

  /** web-ifc's WASM directory, as a full URL: the worker's own URL is under
   *  assets/, against which a relative path would be read. */
  _wasmSettings() {
    const { path, absolute } = this.ifcLoader.settings.wasm;
    return absolute ? { path, absolute } : { path: new URL(path, window.location.href).href, absolute: true };
  }

  _newImportWorker() {
    return new Worker(new URL("../workers/ifc-import.worker.js", import.meta.url), {
      type: "module",
      name: "ifc-import",
    });
  }

  /**
   * Start loading an import worker because a file is about to be opened: the
   * pointer or focus is on a file button or an example, or a file is dragged
   * over the page. Warming at every page load made every visitor download its
   * module, model or not (review m9). Started at once, not when the page is
   * next idle: on a phone the tap comes a moment before the file does.
   */
  warmImport({ convert = true } = {}) {
    if (!this.ready) return;
    this._prefetch(this._fragmentsWorkerUrl);
    if (!convert) return;
    this._prefetch(new URL("web-ifc.wasm", this._wasmSettings().path).href);
    this._scheduleWarmImport({ now: true });
  }

  /**
   * Fetch into the HTTP cache what a first open otherwise asks for one after
   * the other: web-ifc's WASM (477 KB gzipped), which the import worker
   * requests only once its own module has loaded, and the fragments worker
   * (283 KB), which the viewer starts only once the conversion is done. In
   * turn they cost a phone on 4G about a second of each first open.
   */
  _prefetch(url) {
    this._prefetched ||= new Set();
    if (!url || this._prefetched.has(url) || typeof fetch !== "function") return;
    this._prefetched.add(url);
    fetch(url)
      .then((response) => response.arrayBuffer())
      .catch(() => {});
  }

  /**
   * Load an import worker, so its module (about 645 KB gzipped, its own
   * fragments and web-ifc) is in memory before the next file is opened: in a
   * worker the first conversion otherwise paid that download, about 0.2-0.3
   * s on a desktop and more on a phone. Asked for by warmImport, and after
   * each job, when the page is idle, for the next file.
   */
  _scheduleWarmImport({ now = false } = {}) {
    // A start already waiting for idle time is overtaken by one asked for now.
    if (this._warmImport || (this._warmPending && !now) || this.disposed || typeof Worker === "undefined") return;
    this._warmPending = true;
    const start = () => {
      this._warmPending = false;
      if (this._warmImport || this.disposed) return;
      try {
        const worker = this._newImportWorker();
        const warm = { worker, ready: false, failed: false };
        worker.onmessage = ({ data }) => {
          if (data?.type === "ready") warm.ready = true;
        };
        worker.onerror = (event) => {
          event.preventDefault?.();
          warm.failed = true;
        };
        this._warmImport = warm;
      } catch {
        // No module workers here: conversions run on the main thread.
      }
    };
    if (now) start();
    else if (typeof requestIdleCallback === "function") requestIdleCallback(start, { timeout: 4000 });
    else setTimeout(start, 1500);
  }

  /** Adopt a model a load just produced, or dispose of it if that load has
   *  been overtaken (`current` throws "cancelled"). */
  _adoptIfCurrent(model, current) {
    try {
      current();
    } catch (error) {
      const id = model?.modelId;
      if (id !== undefined) {
        Promise.resolve()
          .then(() => this.fragments?.core?.disposeModel?.(id))
          .catch(() => {});
      }
      throw error;
    }
    this._adoptModel(model);
  }

  _adoptModel(model) {
    if (!model) throw new Error("The IFC file produced no fragments model.");
    this.model = model;
    model.graphicsQuality = 1;
    model.frozen = false;

    const object = model.object || (model instanceof THREE.Object3D ? model : null);
    if (!object) throw new Error("The fragments model has no renderable geometry.");

    this.modelObject = object;
    if (this.world.camera.three && model.useCamera) {
      model.useCamera(this.world.camera.three);
    }
    this._followTiles(model);
    this.world.scene.three.add(object);
  }

  /**
   * Draw a LOD1 model with no IFC behind it, from its egress geometry
   * (core/lod1.js lod1ToEgressGeometry, in the viewer frame): the walkable
   * rooms as translucent prisms tinted by class, the rooms nobody walks in
   * grey, and the slabs, walls, stairs and doors (exits green) solid. Each
   * group is merged into one mesh. The geometry is kept, so the graph, the
   * fire and the two-zone model read it as they read an IFC's.
   */
  loadLod1(geometry) {
    if (!this.ready) throw new Error("Viewer is still starting up.");
    // An IFC still converting is dropped, as when another file is opened.
    this._abortImport?.();
    this._loadToken = (this._loadToken || 0) + 1;
    this.clearModel();
    const lod1 = geometry.lod1 || {};
    const classOf = new Map((lod1.rooms || []).map((r) => [r.itemId, r.class]));
    const kindOf = new Map((lod1.doors || []).map((d) => [d.itemId, d.kind]));
    const group = new THREE.Group();
    group.name = "lod1";
    const add = (meshes, material, colourOf = null) => {
      const list = (meshes || []).filter((m) => m?.indices?.length);
      if (!list.length) return;
      const mesh = new THREE.Mesh(mergedMeshes(list, colourOf), material);
      group.add(mesh);
    };
    const solid = (color) => new THREE.MeshLambertMaterial({ color, side: THREE.DoubleSide });
    const glass = (options) =>
      new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide, ...options });
    add(geometry.floors, solid(0xe2e8f0));
    add(geometry.walls, solid(0xf8fafc));
    add(geometry.stairs, solid(0xf59e0b));
    add(
      (geometry.doors || []).filter((m) => (m.kind ?? kindOf.get(m.itemId)) !== "opening"),
      solid(0xffffff),
      (m) => LOD1_DOOR_COLOURS[m.kind ?? kindOf.get(m.itemId)] ?? LOD1_DOOR_COLOURS.door,
    );
    add(geometry.spaces, glass({ vertexColors: true }), (m) => LOD1_ROOM_COLOURS[classOf.get(m.itemId)] ?? LOD1_ROOM_COLOURS.Unit);
    add(lod1.shafts, glass({ color: 0x9ca3af, opacity: 0.25 }));
    this.world.scene.three.add(group);
    this.modelObject = group;
    this.lod1 = geometry;
    // Picked like a model's surfaces before a graph is built (castRay reads them).
    group.children.forEach((mesh) => this.world.meshes?.add?.(mesh));
    this.fitToModel();
  }

  clearModel() {
    for (const id of [...this.linked.keys()]) this.removeLinked(id);
    if (this.lod1 && this.modelObject) {
      for (const mesh of [...this.modelObject.children]) {
        this.world?.meshes?.delete?.(mesh);
        this.modelObject.remove(mesh);
        this._destroyObject(mesh);
      }
    }
    this.lod1 = null;
    if (this.modelObject) {
      this.world?.scene?.three?.remove(this.modelObject);
      this.modelObject = null;
    }
    if (this.model) {
      this._closing(this.model);
      try {
        this.fragments?.core?.disposeModel?.(this.model.modelId);
      } catch {
        /* already gone */
      }
      this.model = null;
    }
    this.categoryIds = null;
    this._building = null;
    // A storey cut is of the model it was made on: the next one's tiles come whole.
    this._section = null;
    this._nextFloor = null;
    this.clearOverlays();
  }

  /**
   * Back to no model (App.jsx backToWelcome): a load still running is dropped,
   * as when another file is opened, and a tour, the storey cut, a lowered draw
   * rate, the model, its second models and every layer go. The viewer stays
   * ready for the next model.
   */
  unloadModel() {
    this._abortImport?.();
    this._loadToken = (this._loadToken || 0) + 1;
    this.stopTour?.();
    this.setDrawRate(0);
    this.setSectionHeight(null);
    this.clearModel();
  }

  /**
   * Pull the geometry the sampler worker needs.
   * One pass per category, straight out of the fragments already in memory.
   */
  async extractEgressGeometry() {
    // A LOD1 model is its egress geometry.
    if (this.lod1) return this.lod1;
    if (!this.model || !this.categoryIds) {
      throw new Error("Load an IFC model first.");
    }
    const done = mark("ifc.extractGeometry");
    const world = this.modelObject?.matrixWorld?.clone() || null;
    const ids = this.categoryIds;

    // A slab, plate or covering may leave its PredefinedType to its type, which
    // only the semantics carry: wait for them when one does.
    const floorRecords = await elementRecords(this.model, ids.floors).catch(() => []);
    const loose = [...floorRecords, ...(await elementRecords(this.model, [...(ids.coverings || []), ...(ids.transport || [])]).catch(() => []))];
    const typed = loose.some((r) => !r.predefined || /^NOTDEFINED$/i.test(r.predefined)) ? ((await Promise.resolve(this.semantics).catch(() => null))?.predefined ?? null) : null;
    if (typed) for (const r of loose) if (typed[r.itemId] && (!r.predefined || /^NOTDEFINED$/i.test(r.predefined))) r.predefined = typed[r.itemId];

    // Coverings join the floors only when typed FLOORING; a failed attribute
    // query just drops them rather than letting ceilings in.
    const flooring = await withPredefinedType(this.model, ids.coverings || [], "FLOORING", typed).catch(
      () => [],
    );
    // Suspended ceilings are not walked on, but the heads hang from them and
    // the fire's hot gas meets them: the sprinklers and the fire solver take
    // them as ceilings (without them a plume rose past the heads to the slab).
    const ceilingIds = await withPredefinedType(this.model, ids.coverings || [], "CEILING", typed).catch(() => []);

    // Walkable surface classification (J1, core/walkableFilter.js): drop IfcRoof,
    // slabs typed ROOF, slabs/plates named as roofs or canopies, non-flooring
    // coverings and glazed curtain panels. Slabs typed LANDING stay walkable and
    // bypass the storey-elevation cut; roof-named slabs still join roofMeshes so
    // the fire solver keeps them as ceilings.
    const explicitRoofs = new Set(await withPredefinedType(this.model, ids.floors, "ROOF", typed).catch(() => []));
    const floorRecById = new Map(floorRecords.map((r) => [r.itemId, r]));
    // Roofing closes a roof for the smoke and the heads; for standing height it is not one (core/walkableFilter.js).
    const roofing = loose.filter((r) => /^IFCCOVERING$/i.test(r.type) && /^ROOFING$/i.test(r.predefined)).map((r) => r.itemId);
    const roofs = new Set([...explicitRoofs, ...roofing]);
    const trueRoofIds = new Set([...explicitRoofs, ...(ids.roofElements || [])]);
    const landingIds = new Set();
    const floorIds = [];
    for (const id of ids.floors) {
      if (explicitRoofs.has(id)) continue;
      const rec = floorRecById.get(id);
      const cls = classifyWalkableElement(rec ? { type: rec.type, predefined: rec.predefined, name: rec.name } : {});
      if (cls.walkable) {
        floorIds.push(id);
        if (cls.landing) landingIds.add(id);
      } else if (cls.bucket === "roof") {
        roofs.add(id);
        if (cls.trueRoof) trueRoofIds.add(id);
      }
    }

    // Parts aggregated into stairs and ramps (IfcRelAggregates) are stair
    // geometry: S_Office's IfcStairs have none of their own, only proxies for
    // flights and landings. Slabs, walls and doors among the parts stay in
    // their own groups, and so do railings: a handrail read as a tread put a
    // step 0.9 m over the flight.
    const partsOf = await aggregatedParts(this.model, ids.stairs).catch(() => new Map());
    const own = new Set([...ids.floors, ...(ids.coverings || []), ...ids.walls, ...ids.doors, ...ids.stairs]);
    const rails = new Set(ids.railings || []);
    const stairPartIds = [...new Set([...partsOf.values()].flat())].filter((id) => !own.has(id) && !rails.has(id));

    // Vertical cores (src/core/cores.js): stairs, lifts and escalators by type,
    // and rooms or proxies by name. Stair and room meshes are extracted
    // anyway; the others are extracted for their footprint.
    const records = await elementRecords(this.model, [
      ...ids.stairs,
      ...(ids.spaces || []),
      ...(ids.transport || []),
      ...(ids.proxies || []),
    ], typed).catch(() => []);
    for (const record of records) record.parts = partsOf.get(record.itemId) || [];
    const cores = coreItems(records);
    const extracted = new Set([...ids.stairs, ...stairPartIds, ...(ids.spaces || [])]);
    const coreMeshIds = cores.map((core) => core.itemId).filter((id) => !extracted.has(id));

    // Layered elements (IfcRelAggregates): IFC4 exports often keep a wall's,
    // slab's or roof's layers as IfcBuildingElementParts and give the element
    // no geometry of its own. Vienna has 226 such walls of 298; without their
    // parts only 72 walls reached the fire grid, and smoke crossed the rest.
    // Walls and roofs take their parts; a slab takes them only when it has no
    // geometry of its own (below), so a layered slab's inner faces never
    // become walking surfaces beside its own top. Two levels down, in one
    // call a level (an IfcRoof holds slabs that hold parts).
    const skipParts = new Set([...own, ...(ids.obstacles || []), ...(ids.spaces || [])]);
    const layersOf = async (parents) => {
      if (!parents.length || !this.model.getItemsChildren) return [];
      const children = (await this.model.getItemsChildren(parents).catch(() => [])) || [];
      const grandchildren = children.length ? (await this.model.getItemsChildren(children).catch(() => [])) || [] : [];
      return [...new Set([...children, ...grandchildren])].filter((id) => !skipParts.has(id));
    };
    const roofIds = [...roofs, ...(ids.roofElements || [])];
    const [wallParts, roofParts] = await Promise.all([layersOf(ids.walls), layersOf(roofIds)]);

    const [floors, stairs, doors, walls, spaces, obstacles, coreMeshes, roofMeshes, ceilings] = await Promise.all([
      extractMeshes(this.model, [...floorIds, ...flooring], world),
      extractMeshes(this.model, [...ids.stairs, ...stairPartIds], world),
      extractMeshes(this.model, ids.doors, world),
      extractMeshes(this.model, [...ids.walls, ...wallParts], world),
      extractMeshes(this.model, ids.spaces || [], world),
      extractMeshes(this.model, ids.obstacles || [], world),
      extractMeshes(this.model, coreMeshIds, world),
      // Roof slabs are not walked on, but the Flamescapes solver needs them
      // as the top storey's ceiling.
      extractMeshes(this.model, [...roofIds, ...roofParts], world),
      extractMeshes(this.model, ceilingIds, world),
    ]);
    // Slabs with no geometry of their own are their parts.
    const slabsWithMeshes = new Set(floors.map((m) => m.itemId));
    const floorParts = await layersOf(floorIds.filter((id) => !slabsWithMeshes.has(id)));
    if (floorParts.length) floors.push(...(await extractMeshes(this.model, floorParts, world)));
    for (const m of floors) if (landingIds.has(m.itemId)) m.landing = true;
    const trueRoofParts = new Set(await layersOf([...trueRoofIds]));
    for (const m of roofMeshes) m.trueRoof = trueRoofIds.has(m.itemId) || trueRoofParts.has(m.itemId);

    done({
      ceilings: ceilings.length,
      floors: floors.length,
      stairs: stairs.length,
      doors: doors.length,
      walls: walls.length,
      spaces: spaces.length,
      obstacles: obstacles.length,
      roofs: roofs.size,
      stairParts: stairPartIds.length,
      wallParts: wallParts.length,
      roofParts: roofParts.length,
      floorParts: floorParts.length,
      cores: cores.length,
    });
    // Air terminals, for the fire solver's ventilation: their centres.
    const flowTerminals = await elementRecords(this.model, ids.flowTerminals || []).catch(() => []);
    const terminalIds = [...(ids.airTerminals || []), ...flowTerminals.filter((r) => AIR_TERMINAL_NAME.test(r.name)).map((r) => r.itemId)];
    const terminals = [...(await this.positionsOf(terminalIds).catch(() => new Map())).values()];
    return { floors, stairs, doors, walls, spaces, obstacles, roofs: roofs.size, roofMeshes, ceilings, cores, coreMeshes, terminals };
  }

  /**
   * Elements and rooms the ignition matcher reads (src/core/ignition.js):
   * names, classes and predefined types of the candidate classes and the
   * proxies, and the rooms' names. Positions come later, for the ranked
   * candidates only (positionsOf).
   */
  async ignitionData() {
    // A LOD1 model has rooms but no furniture or appliances: rooms only.
    if (this.lod1) {
      const rooms = (this.lod1.lod1?.rooms || []).filter((r) => r.walkable).map((r) => ({ itemId: r.itemId, type: "IFCSPACE", name: r.name, longName: r.name }));
      return { records: [], rooms };
    }
    if (!this.model || !this.categoryIds) throw new Error("Load an IFC model first.");
    const ids = this.categoryIds;
    const [records, rooms] = await Promise.all([
      elementRecords(this.model, [...(ids.ignition || []), ...(ids.proxies || [])]).catch(() => []),
      elementRecords(this.model, ids.spaces || []).catch(() => []),
    ]);
    return { records, rooms };
  }

  /**
   * Every element, for identification (src/core/identify.js): class, names
   * and predefined type. Generic elements (IfcBuildingElementProxy and the
   * like) also get their box, its bottom's height above the floor below (the
   * highest door bottom under it), and their meshes, for the shape classifier.
   */
  async identifyData() {
    if (this.lod1) throw new Error("A rooms (LOD1) model has no elements to identify: open an IFC.");
    if (!this.model || !this.categoryIds) throw new Error("Load an IFC model first.");
    // identify.js carries the ignition catalogue's name patterns: loaded when asked for.
    const { GENERIC_CLASSES, boxOf } = await import("../core/identify.js");
    const categories = ((await this.model.getCategories()) || []).filter((c) => !NOT_ELEMENTS.test(c));
    const found = categories.length ? await this.model.getItemsOfCategories(categories.map((c) => new RegExp(`^${c}$`, "i"))) : {};
    const ids = [...new Set(Object.values(found || {}).flat())];
    const records = await elementRecords(this.model, ids);
    const generic = records.filter((r) => GENERIC_CLASSES.has(String(r.type).toUpperCase()));
    const world = this.modelObject?.matrixWorld?.clone() || null;
    const [meshes, doorMeshes] = await Promise.all([
      extractMeshes(this.model, generic.map((r) => r.itemId), world),
      extractMeshes(this.model, this.categoryIds.doors, world),
    ]);
    const group = (list) => {
      const by = new Map();
      for (const mesh of list) {
        if (!by.has(mesh.itemId)) by.set(mesh.itemId, []);
        by.get(mesh.itemId).push(mesh);
      }
      return by;
    };
    const levels = [...group(doorMeshes).values()].map((list) => boxOf(list)?.bottom).filter(Number.isFinite);
    const meshesOf = group(meshes);
    for (const r of generic) {
      const box = boxOf(meshesOf.get(r.itemId));
      if (!box) continue;
      r.dims = box.dims;
      const below = levels.filter((z) => z <= box.bottom + 0.2);
      r.above = below.length ? box.bottom - Math.max(...below) : null;
    }
    return { records, meshesOf };
  }

  /** Centroids (viewer frame) of some items' geometry, as a Map itemId -> [x, y, z]. */
  async positionsOf(itemIds, { linked = null } = {}) {
    const out = new Map();
    if (!itemIds?.length || this.lod1) return out;
    const entry = linked ? this.linked.get(linked) : null;
    if (linked && !entry) return out;
    const model = entry ? entry.model : this.model;
    const world = (entry ? entry.object : this.modelObject)?.matrixWorld?.clone() || null;
    const meshes = await extractMeshes(model, itemIds, world);
    const byItem = new Map();
    for (const mesh of meshes) {
      if (!byItem.has(mesh.itemId)) byItem.set(mesh.itemId, []);
      byItem.get(mesh.itemId).push(mesh);
    }
    for (const [itemId, list] of byItem) {
      const c = centroidOf(list);
      if (c) out.set(itemId, c);
    }
    return out;
  }

  /**
   * What hangs below the ceilings, for the sprinkler obstruction rules and,
   * when asked, the fire grid: the first model's beams, and each linked
   * model's beams, ducts and cable trays (an IFC2x3 flow segment or fitting
   * counts when its name says duct or cable tray). Pipes are left out: in
   * light and ordinary hazard only structural members fall under the three
   * times rule, and a sprinkler's own branch line is a pipe. Meshes in the
   * viewer frame, each with its item id, kind and whether it is structural.
   */
  async overheadMeshes() {
    const out = [];
    const take = async (model, object, ids, source) => {
      const world = object?.matrixWorld?.clone() || null;
      const beams = await extractMeshes(model, ids.beams || [], world).catch(() => []);
      for (const m of beams) out.push({ ...m, kind: "beam", structural: true, source });
      const ducts = await extractMeshes(model, ids.ducts || [], world).catch(() => []);
      for (const m of ducts) out.push({ ...m, kind: "duct", structural: false, source });
      const trays = await extractMeshes(model, ids.cableCarriers || [], world).catch(() => []);
      for (const m of trays) out.push({ ...m, kind: "cable", structural: false, source });
      const flows = await elementRecords(model, ids.flowSegments || []).catch(() => []);
      const named = flows.filter((r) => OVERHEAD_FLOW_NAME.test(r.name || ""));
      const flowMeshes = await extractMeshes(model, named.map((r) => r.itemId), world).catch(() => []);
      const kindOf = new Map(named.map((r) => [r.itemId, /cable/i.test(r.name) ? "cable" : "duct"]));
      for (const m of flowMeshes) out.push({ ...m, kind: kindOf.get(m.itemId) || "duct", structural: false, source });
    };
    if (this.model && this.categoryIds) await take(this.model, this.modelObject, this.categoryIds, "main");
    for (const entry of this.linked.values()) await take(entry.model, entry.object, entry.categoryIds || {}, entry.name);
    return out;
  }

  /**
   * Elements that may be portable extinguishers (core/extinguishers.js
   * extinguisherRecords tells them by name): this model's and each linked
   * model's proxies, flow and fire suppression terminals and furnishings, with their names, and
   * which model they are in (`linked`: its id, or null).
   */
  async extinguisherCandidates() {
    const out = [];
    const take = async (model, ids, linked) => {
      const list = [...new Set([...(ids.proxies || []), ...(ids.flowTerminals || []), ...(ids.suppression || []), ...(ids.ignition || [])])];
      for (const r of await elementRecords(model, list).catch(() => [])) out.push({ ...r, linked });
    };
    if (this.model && this.categoryIds) await take(this.model, this.categoryIds, null);
    for (const entry of this.linked.values()) await take(entry.model, entry.categoryIds || {}, entry.id);
    return out;
  }

  /** Extinguishers as small red markers, or none. */
  setExtinguishers(points) {
    if (!points?.length) {
      this._setOverlay(OVERLAY.extinguishers, null);
      return;
    }
    const marks = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.09, 0.09, 0.5, 10),
      new THREE.MeshBasicMaterial({ color: 0xdc2626, depthTest: false, depthWrite: false, transparent: true, opacity: 0.95 }),
      points.length,
    );
    const matrix = new THREE.Matrix4();
    points.forEach((p, i) => marks.setMatrixAt(i, matrix.makeTranslation(p[0], p[1] + 0.25, p[2])));
    marks.renderOrder = 940;
    this._setOverlay(OVERLAY.extinguishers, marks);
  }

  /**
   * The rooms with a clean-agent or foam system (core/suppressionSystems.js
   * planSystems), each its rectangle from floor to ceiling: outlined while
   * armed, filled once discharged (`discharged`, a set of room ids); and the
   * special rooms' own extinguishers (`units`: {position, unit}), dark for
   * CO2, amber for class B foam, grey for class K. Rebuilt only on a change.
   */
  setSystemRooms(rooms, discharged = null, units = null) {
    const list = (rooms || []).filter((r) => r?.rect && Number.isFinite(r.floor) && Number.isFinite(r.ceiling) && SYSTEM_COLOUR[r.system] !== undefined);
    const marks = (units || []).filter((u) => u?.position);
    const key = `${list.map((r) => `${r.id}:${r.system}:${discharged?.has(r.id) ? 1 : 0}`).join(",")}|${marks.length}`;
    if (key === this._systemsKey && (list.length + marks.length === 0 || this.overlays.has(OVERLAY.systems))) return;
    this._systemsKey = key;
    // _destroyObject frees the group itself, not its members.
    this.overlays.get(OVERLAY.systems)?.children.forEach((o) => {
      o.geometry?.dispose();
      o.material?.dispose();
    });
    if (!list.length && !marks.length) {
      this._setOverlay(OVERLAY.systems, null);
      return;
    }
    const group = new THREE.Group();
    for (const r of list) {
      const height = Math.max(0.1, r.ceiling - r.floor);
      const box = new THREE.BoxGeometry(2 * r.rect.half[0], height, 2 * r.rect.half[1]);
      const colour = SYSTEM_COLOUR[r.system];
      const on = discharged?.has(r.id);
      const at = new THREE.Vector3(r.rect.centre[0], (r.floor + r.ceiling) / 2, r.rect.centre[1]);
      // The rectangle's long axis in plan (x, z), turned about the vertical.
      const turn = -Math.atan2(r.rect.axis[1], r.rect.axis[0]);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box), new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: on ? 0.95 : 0.7, depthTest: false }));
      edges.position.copy(at);
      edges.rotation.y = turn;
      edges.renderOrder = 930;
      group.add(edges);
      if (on) {
        const fill = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.22, depthWrite: false, side: THREE.DoubleSide }));
        fill.position.copy(at);
        fill.rotation.y = turn;
        fill.renderOrder = 929;
        group.add(fill);
      } else {
        box.dispose();
      }
    }
    for (const u of marks) {
      const mark = new THREE.Mesh(
        new THREE.CylinderGeometry(0.09, 0.09, 0.5, 10),
        new THREE.MeshBasicMaterial({ color: SPECIAL_UNIT_COLOUR[u.unit] ?? 0xdc2626, depthTest: false, depthWrite: false, transparent: true, opacity: 0.95 }),
      );
      mark.position.set(u.position[0], u.position[1] - 0.75, u.position[2]);
      mark.renderOrder = 940;
      group.add(mark);
    }
    this._setOverlay(OVERLAY.systems, group);
  }

  // --------------------------------------------------------------- overlays

  _destroyObject(object) {
    if (!object) return;
    this.world?.scene?.three?.remove(object);
    if (object.userData?.disposeChildren) {
      object.children.forEach((c) => {
        c.geometry?.dispose?.();
        c.material?.dispose?.();
      });
    }
    object.geometry?.dispose?.();
    if (Array.isArray(object.material)) {
      object.material.forEach((m) => m.dispose?.());
    } else {
      object.material?.dispose?.();
    }
  }

  _setOverlay(name, object) {
    const previous = this.overlays.get(name);
    if (previous) this._destroyObject(previous);
    if (object) {
      object.userData.pickIgnore = true;
      if (this._section) this._clipOverlay(name, object);
      this.world.scene.three.add(object);
      this.overlays.set(name, object);
    } else {
      this.overlays.delete(name);
    }
  }

  clearOverlays() {
    this.overlays.forEach((object) => this._destroyObject(object));
    this.overlays.clear();
    // Picking reads these; a new model must not be picked against the old graph.
    this._graphNodes = null;
    this._graphEdges = null;
    this._colouring = null;
    this._lastHeat = null;
  }

  /**
   * Draw an egress route.
   *
   * Drawn as a screen-space line (three.js Line2) of fixed pixel width, so it
   * stays thin and legible at every zoom; plain THREE.Line is capped at 1 px.
   */
  setPath(points, { color = 0xff00c8, width = ROUTE_PX, dynamic = false, name = null, orderOffset = 0 } = {}) {
    name = name ?? (dynamic ? OVERLAY.dynamicPath : OVERLAY.path);
    if (!points || points.length < 2) {
      this._setOverlay(name, null);
      this._updateGraphEmphasis();
      return;
    }

    const vectors = points
      .filter((p) => p && p.length >= 3)
      .map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    if (vectors.length < 2) {
      this._setOverlay(name, null);
      this._updateGraphEmphasis();
      return;
    }

    const curve = new THREE.CatmullRomCurve3(vectors, false, "catmullrom", 0.15);
    const segments = Math.min(1200, Math.max(vectors.length * 4, 24));
    const flat = curve.getPoints(segments).flatMap((v) => [v.x, v.y, v.z]);
    const group = new THREE.Group();
    group.userData.disposeChildren = true;
    const order = (dynamic ? 902 : 901) + orderOffset;
    // Casing first, then the coloured line on top.
    // A dark edge, not white: the bright line then reads on the light scene and the dark one.
    [[0x111827, width + 2, order], [color, width, order + 0.5]].forEach(([c, w, ro]) => {
      const geometry = new LineGeometry();
      geometry.setPositions(flat);
      // Transparent at full opacity: drawn in the transparent pass by render order, after the
      // model's glass and slabs, which otherwise blend over the line.
      const material = new LineMaterial({ color: c, linewidth: w, transparent: true, opacity: 1, depthTest: false, depthWrite: false });
      const line = new Line2(geometry, material);
      line.computeLineDistances();
      line.renderOrder = ro;
      group.add(line);
    });
    group.renderOrder = order;
    this._setOverlay(name, group);
    this._updateGraphEmphasis();
  }

  /**
   * Draw alternative routes, replacing any drawn before.
   *
   * @param routes [{ points, color }], best first. The best is drawn 1 px
   *               wider so the ranking reads without a legend.
   */
  setRoutes(routes) {
    for (const name of [...this.overlays.keys()]) {
      if (name.startsWith(ALT_PREFIX)) this._setOverlay(name, null);
    }
    (routes || []).forEach((route, i) => {
      this.setPath(route.points, {
        color: route.color,
        name: `${ALT_PREFIX}${i}`,
        width: i === 0 ? ROUTE_PX : ROUTE_PX - 1,
        orderOffset: -i * 0.01,
      });
    });
    this._updateGraphEmphasis();
  }


  /**
   * Draw another graph over ours - TopologicPy's Navigation graph - so the two
   * estimates of the walkable space can be compared by eye.
   */
  setReferenceGraph(nodes, edges, { color = 0x84cc16 } = {}) {
    if (!nodes?.length || !edges?.length) {
      this._setOverlay(OVERLAY.navGraph, null);
      return;
    }
    const positions = new Float32Array(edges.length * 3);
    for (let i = 0; i < edges.length; i += 1) {
      const n = edges[i] * 3;
      positions[i * 3] = nodes[n];
      positions[i * 3 + 1] = nodes[n + 1];
      positions[i * 3 + 2] = nodes[n + 2];
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const material = new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity: 0.6,
      depthTest: false,
    });
    const segments = new THREE.LineSegments(geometry, material);
    segments.renderOrder = 900;
    this._setOverlay(OVERLAY.navGraph, segments);
  }

  /**
   * The exits out of the building (ifcSemantics.js exitDoors' `final`) as
   * small rings in the exit marker's colour, so a route that moves to another
   * exit as the fire grows is seen to.
   */
  setExitDoors(points) {
    if (!points?.length) {
      this._setOverlay(OVERLAY.exits, null);
      return;
    }
    const rings = new THREE.InstancedMesh(
      new THREE.TorusGeometry(0.34, 0.07, 8, 28),
      new THREE.MeshBasicMaterial({ color: this._exitRingColour(), transparent: true, opacity: 0.9, depthTest: false, depthWrite: false }),
      points.length,
    );
    const flat = new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2, 0, 0));
    const one = new THREE.Vector3(1, 1, 1);
    const matrix = new THREE.Matrix4();
    points.forEach((p, i) => rings.setMatrixAt(i, matrix.compose(new THREE.Vector3(p[0], p[1], p[2]), flat, one)));
    rings.renderOrder = 950;
    this._setOverlay(OVERLAY.exits, rings);
  }

  /**
   * Sprinkler heads (src/core/sprinklers.js), small spheres at their link
   * points: slate while shut, blue once open (`open`, a set of indices).
   * The instances keep their order, so a frame only recolours them.
   */
  setSprinklers(points, open = null, drops = null) {
    if (!points?.length) {
      this._setOverlay(OVERLAY.sprinklers, null);
      this._sprinklers = null;
      this._setSpray(null);
      return;
    }
    const shut = new THREE.Color(0x64748b), opened = new THREE.Color(0x0284c7);
    let heads = this._sprinklers;
    if (!heads || heads.count !== points.length || !heads.parent) {
      heads = new THREE.InstancedMesh(
        new THREE.SphereGeometry(0.11, 12, 8),
        new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, depthWrite: false, transparent: true, opacity: 0.95 }),
        points.length,
      );
      const matrix = new THREE.Matrix4();
      points.forEach((p, i) => heads.setMatrixAt(i, matrix.makeTranslation(p[0], p[1], p[2])));
      heads.renderOrder = 940;
      this._setOverlay(OVERLAY.sprinklers, heads);
      this._sprinklers = heads;
    }
    for (let i = 0; i < points.length; i += 1) heads.setColorAt(i, open?.has(i) ? opened : shut);
    if (heads.instanceColor) heads.instanceColor.needsUpdate = true;
    this._setSpray(points, open, drops);
  }

  /**
   * The spray under the open heads: droplets falling in a cone to the floor
   * below each (`drops`, metres; 2.4 m where not given), moved by their
   * shader from the time alone, so the page does no work per frame. Rebuilt
   * only when the set of open heads changes; nothing while none is open.
   */
  _setSpray(points, open = null, drops = null) {
    const list = points && open?.size ? [...open].filter((i) => points[i]).sort((a, b) => a - b) : [];
    const key = list.join(",");
    if (key === this._sprayKey && (list.length === 0 || this.overlays.has(OVERLAY.spray))) return;
    this._sprayKey = key;
    if (!list.length) {
      this._setOverlay(OVERLAY.spray, null);
      return;
    }
    const n = list.length * SPRAY_DROPLETS;
    const head = new Float32Array(n * 3), seed = new Float32Array(n * 3), drop = new Float32Array(n);
    let q = 0;
    for (const i of list) {
      const fall = drops?.[i] > 0 ? drops[i] : 2.4;
      for (let k = 0; k < SPRAY_DROPLETS; k += 1, q += 1) {
        head.set(points[i], q * 3);
        // A fixed scatter, the same picture every time: Roberts's R3 steps,
        // so a drop's angle, radius and phase are independent and the drops
        // fill the cone (steps from one golden ratio put them on a helix).
        seed[q * 3] = 2 * Math.PI * ((0.5 + k * 0.8191725) % 1);
        seed[q * 3 + 1] = Math.sqrt((0.5 + k * 0.6710436) % 1);
        seed[q * 3 + 2] = (0.5 + k * 0.5497005 + i * 0.137) % 1;
        drop[q] = fall;
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(head, 3));
    geometry.setAttribute("seed", new THREE.BufferAttribute(seed, 3));
    geometry.setAttribute("drop", new THREE.BufferAttribute(drop, 1));
    const material = new THREE.ShaderMaterial({
      uniforms: { time: { value: 0 }, speed: { value: SPRAY_SPEED }, spread: { value: SPRAY_SPREAD }, colour: { value: new THREE.Color(0x0284c7) } },
      vertexShader: SPRAY_VERTEX,
      fragmentShader: SPRAY_FRAGMENT,
      clipping: true,
      transparent: true,
      depthWrite: false,
    });
    const spray = new THREE.Points(geometry, material);
    spray.frustumCulled = false;
    spray.renderOrder = 935;
    spray.onBeforeRender = () => {
      material.uniforms.time.value = performance.now() / 1000;
    };
    this._setOverlay(OVERLAY.spray, spray);
  }

  /**
   * The egress animation's people (core/crowd.js, drawn by viewer/crowd.js):
   * dots or figures, moved on the GPU from `clock()`, the walk's time in
   * seconds, read before each draw. Null clears them.
   */
  setCrowd(crowd, { style = "figures", clock = () => 0 } = {}) {
    this._setOverlay(OVERLAY.crowd, crowd?.people ? crowdObject(crowd, { style, clock }) : null);
  }

  /** The canvas the view is drawn on (for recording). */
  canvas() {
    return this.world?.renderer?.three?.domElement ?? null;
  }

  /**
   * Calls `fn` just after each time the view is drawn, while its picture is
   * still in the canvas (lib/recorder.js); returns the call that stops it.
   */
  onRendered(fn) {
    const event = this.world?.renderer?.onAfterUpdate;
    if (!event) return () => {};
    event.add(fn);
    this._watchers = (this._watchers || 0) + 1;
    this._rest?.stir();
    let watching = true;
    return () => {
      if (!watching) return;
      watching = false;
      event.remove(fn);
      this._watchers -= 1;
    };
  }

  /**
   * The GPU drawing this view, as the browser names it (WebGL's unmasked
   * renderer, e.g. "ANGLE (NVIDIA, Quadro RTX 4000 ... Direct3D11 ...)"), or
   * null where it is hidden: which of a laptop's two GPUs Chrome chose.
   */
  gpuName() {
    try {
      const gl = this.world?.renderer?.three?.getContext?.();
      const info = gl?.getExtension?.("WEBGL_debug_renderer_info");
      return (info && gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) || null;
    } catch {
      return null;
    }
  }

  /** One figure in a high-visibility shirt running down a stair on a loop, in real time (core/crowd.js stairRunner); null clears it. */
  setStairRunner(runner, { clock = null } = {}) {
    const loop = runner?.duration > 0 ? runner.duration : 0;
    // A clock of its own (the forecast's runner keeps the people's), else a loop in real time.
    const time = clock || (() => (performance.now() / 1000) % loop);
    this._setOverlay(OVERLAY.stairRunner, loop ? crowdObject(runner, { style: "figures", clock: time, colours: { walking: 0xf97316 } }) : null);
  }

  /** Navigation's route, drawn like ours in its own overlay. */
  setReferenceRoute(points, { color = 0x65a30d } = {}) {
    this.setPath(points, { color, name: OVERLAY.navRoute });
  }

  /**
   * The loaded model's coordination matrix, as 16 numbers (column-major).
   *
   * web-ifc moves the model near the origin (COORDINATE_TO_ORIGIN) and That
   * Open records the move. The server needs it to put TopologicPy's graph,
   * which lives in IFC world coordinates, into this frame: exactly for an
   * unrotated model, to about 1e-3 for a rotated one, since That Open rounds
   * the rotation (formal/fireegress Frames.lean).
   */
  async getCoordinationMatrix() {
    // A rooms model is moved near zero when it is drawn in map coordinates (core/lod1.js planOrigin).
    if (this.lod1) return this.lod1.coordination ?? null;
    try {
      const matrix = await this.model?.getCoordinationMatrix?.();
      return matrix?.elements ? Array.from(matrix.elements) : null;
    } catch {
      return null;
    }
  }

  /**
   * Fade the graph back when a route is on screen.
   *
   * 17k edges at full strength compete with the one line the user actually
   * asked for, so the graph steps back a little while a route is displayed, and
   * the outlines step back for the graph (gridStrength). A layer that
   * colours the graph (heat, burning, deadlines) is itself what is being
   * read, and keeps its own strength; when it is removed the graph goes back
   * to the strength the routes call for, not always the full one (review m11).
   */
  _updateGraphEmphasis() {
    const segments = this.overlays.get(OVERLAY.graph);
    const outlines = this.overlays.get(OVERLAY.outlines);
    const hasPath = [...this.overlays.keys()].some(
      (name) =>
        name === OVERLAY.path ||
        name === OVERLAY.dynamicPath ||
        name === OVERLAY.navRoute ||
        name.startsWith(ALT_PREFIX),
    );
    const strength = gridStrength({ colouring: this._colouring, hasPath, visible: Boolean(segments?.visible), ghost: this._ghost });
    if (outlines) outlines.material.opacity = strength.outlines;
    if (segments) segments.material.opacity = strength.graph;
  }

  /**
   * Draw the navigation graph from typed arrays.
   *
   * One LineSegments with a vertex-colour attribute, so recolouring for the
   * fire overlay is an in-place buffer write rather than a rebuild.
   *
   * `spacing`: the grid's step as built (after any coarsening); `agentHeight`:
   * how far the nodes stand over their floors. The storey cut
   * and the picks read the floor under a node, not the node.
   */
  setGraph(nodes, edges, kinds, { spacing = null, agentHeight = 0 } = {}) {
    if (!nodes?.length || !edges?.length) {
      this._setOverlay(OVERLAY.graph, null);
      this._graphNodes = null;
      this._graphEdges = null;
      this._lastHeat = null;
      return;
    }

    const edgeCount = edges.length / 2;
    const positions = new Float32Array(edgeCount * 6);
    const colors = new Float32Array(edgeCount * 6);

    const base = new THREE.Color(0x3b82f6);
    const stair = new THREE.Color(0x8b5cf6);
    const door = new THREE.Color(0xf59e0b);
    const lift = new THREE.Color(0x14b8a6);
    const pick = (kind) => (kind === 1 ? stair : kind === 2 ? door : kind === 3 ? lift : base);

    // Drawn plainer than it is walked (Dr Jabi, 2026-11-25; the user, 2026-12-06):
    // floor nodes drawn at their storey's level, and diagonal links not drawn.
    // Drawing only: routing, picking and the crowd use the true nodes and links.
    const drawY = graphDrawHeights(nodes, kinds);
    const hidden = diagonalLinks(nodes, edges, kinds, spacing);
    for (let e = 0; e < edgeCount; e += 1) {
      const a = edges[e * 2];
      // A hidden link keeps its slot (recolouring writes by link index), drawn with no length.
      const b = hidden[e] ? a : edges[e * 2 + 1];
      const o = e * 6;
      positions[o] = nodes[a * 3];
      positions[o + 1] = drawY[a];
      positions[o + 2] = nodes[a * 3 + 2];
      positions[o + 3] = nodes[b * 3];
      positions[o + 4] = drawY[b];
      positions[o + 5] = nodes[b * 3 + 2];

      const ca = pick(kinds?.[a] ?? 0);
      const cb = pick(kinds?.[b] ?? 0);
      colors[o] = ca.r;
      colors[o + 1] = ca.g;
      colors[o + 2] = ca.b;
      colors[o + 3] = cb.r;
      colors[o + 4] = cb.g;
      colors[o + 5] = cb.b;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const material = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.45,
    });
    const segments = new THREE.LineSegments(geometry, material);
    this._graphStep = spacing;
    this._graphLift = agentHeight;
    this._setOverlay(OVERLAY.graph, segments);

    this._graphNodes = nodes;
    this._graphEdges = edges;
    this._graphKinds = kinds;
    this._baseColors = colors.slice();
    // Each place's own colour, and the one it has while cold in a fire layer: there a
    // cold door is drawn as cold floor, since its amber is that of 130 °C on the heat scale.
    this._ownColours = new Float32Array(nodes.length);
    this._coldColours = new Float32Array(nodes.length);
    for (let v = 0; v < nodes.length / 3; v += 1) {
      const kind = kinds?.[v] ?? 0;
      pick(kind).toArray(this._ownColours, v * 3);
      pick(kind === 2 ? 0 : kind).toArray(this._coldColours, v * 3);
    }
    this._colouring = null;
    this._lastHeat = null;
    this._paintExitRings();
    this._updateGraphEmphasis();
  }

  /** The heat ramp and the deadline map's "none" for the scene's background. */
  _sceneColours() {
    return this._theme === "dark" ? SCENE_COLOURS.dark : SCENE_COLOURS.light;
  }

  /**
   * Put the graph back in its own colours, or note the layer now colouring
   * it: its strength, and how to redraw it in the other theme's ramp.
   */
  _setColouring(colouring, colors, attribute) {
    if (!colouring) colors.set(this._baseColors);
    attribute.needsUpdate = true;
    this._colouring = colouring;
    this._paintExitRings();
    this._updateGraphEmphasis();
  }

  /** The exit rings' colour: the exit's orange, which is that of 214 °C on the heat scale, so off the scale while a layer colours the grid. */
  _exitRingColour() {
    return this._colouring ? (this._theme === "dark" ? 0xf8fafc : 0x111827) : 0xf97316;
  }

  _paintExitRings() {
    this.overlays.get(OVERLAY.exits)?.material.color.set(this._exitRingColour());
  }

  /** The heat map last drawn, as a figure on its own (heatFigure.js); null if none. */
  // options.heat ({ temperatures, ambient, peak }) draws the run's own heat, whatever the view shows.
  heatFigure(caption = "", options = {}) {
    const { heat, ...rest } = options;
    const source = heat?.temperatures?.size ? heat : this._lastHeat;
    if (!source || !this._graphNodes || !this._graphEdges) return null;
    const temperatures = ArrayBuffer.isView(source.temperatures) ? warmPlaces(source.temperatures, source) : source.temperatures;
    return heatMapSVG({ nodes: this._graphNodes, edges: this._graphEdges, caption, ...source, temperatures, ...rest });
  }

  /**
   * Recolour the grid by temperature, in place: from a fire step's own array,
   * one value a place, or a Map of place to °C. `cents` reads the array to
   * the hundredth, as the fire's messages give it. null clears.
   */
  setTemperatures(temperatures, { ambient = 20, peak = 120, cents = false } = {}) {
    const array = ArrayBuffer.isView(temperatures);
    const any = array ? anyWarm(temperatures) : Boolean(temperatures?.size);
    // Kept for the figure: a step's array is not written again once the step is out.
    this._lastHeat = any ? { temperatures: array ? temperatures : new Map(temperatures), ambient, peak, cents } : null;
    const segments = this.overlays.get(OVERLAY.graph);
    if (!segments || !this._graphEdges) return;

    const attribute = segments.geometry.getAttribute("color");
    if (!attribute) return;
    const colors = attribute.array;

    if (!any) {
      this._setColouring(null, colors, attribute);
      return;
    }

    const scratch = new THREE.Color();
    const { stops } = this._sceneColours();
    const at = temperatureOf(temperatures, { cents });
    paintPlaces(colors, this._graphEdges, this._coldColours, (v) => {
      const t = at(v);
      return t === undefined || t <= ambient + 1 ? null : heatColor(scratch, t, ambient, peak, stops);
    });
    this._setColouring(
      { opacity: 0.75, redraw: () => this.setTemperatures(temperatures, { ambient, peak, cents }) },
      colors,
      attribute,
    );
  }

  /**
   * Recolour graph edges by each node's escape deadline (seconds): the heat
   * ramp reversed, so little time left reads as hot. Grey: no departure on
   * the grid gets out within the dose limit (-Infinity). null restores the
   * graph's own colours, and so does a map that is not one value per node of
   * this graph (one made before a rebuild: indexed by the new graph's nodes it
   * read past its end and threw, review C1).
   */
  setDeadlines(deadlines, { max = 300 } = {}) {
    this._lastHeat = null;
    const segments = this.overlays.get(OVERLAY.graph);
    if (!segments || !this._graphEdges) return;
    const attribute = segments.geometry.getAttribute("color");
    if (!attribute) return;
    const colors = attribute.array;
    if (!paintDeadlines(colors, this._graphEdges, this._graphNodes.length / 3, deadlines, { max, ...this._sceneColours() })) {
      this._setColouring(null, colors, attribute);
      return;
    }
    this._setColouring({ opacity: 0.8, redraw: () => this.setDeadlines(deadlines, { max }) }, colors, attribute);
  }

  /**
   * Recolour graph edges by the slime mould's weights (core/slimeEgress.js):
   * from the graph's own colour towards Physarum's yellow as a node's weight
   * goes from 0 to 1. null, or weights for another graph, restores the
   * graph's own colours.
   */
  /**
   * Line segments drawn thick (core/skeleton.js: the medial axis, the
   * slime's desire lines): one instanced thin cylinder a segment, in a
   * single draw call, over everything; with `arrows`, a small cone at every
   * third segment's far end pointing along it. `segments` holds six numbers a
   * segment (from x, y, z, to x, y, z), `widths` (optional) a thickness
   * factor a segment; null clears the layer `name`.
   */
  setSkeleton(name, segments, { color = 0x06b6d4, radius = null, arrows = false, widths = null } = {}) {
    for (const layer of [name, `${name}:arrows`]) this._setOverlay(layer, null);
    const count = segments ? segments.length / 6 : 0;
    if (!count) {
      this._updateGraphEmphasis();
      return;
    }
    const box = this._modelBox();
    const extent = box ? Math.max(...box.getSize(new THREE.Vector3()).toArray()) : 20;
    const r = radius ?? Math.max(0.025, Math.min(0.12, extent * 0.0018));
    const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95, depthTest: false, depthWrite: false });
    const rod = new THREE.InstancedMesh(new THREE.CylinderGeometry(r, r, 1, 6, 1, true), material, count);
    const cone = arrows ? new THREE.InstancedMesh(new THREE.ConeGeometry(r * 3, r * 7, 8), material, Math.ceil(count / 3)) : null;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3(), yAxis = new THREE.Vector3(0, 1, 0);
    const q = new THREE.Quaternion(), m = new THREE.Matrix4(), s = new THREE.Vector3();
    let cones = 0;
    for (let i = 0; i < count; i += 1) {
      a.fromArray(segments, i * 6);
      b.fromArray(segments, i * 6 + 3);
      d.subVectors(b, a);
      const length = d.length();
      if (length < 1e-6) {
        m.makeScale(0, 0, 0);
        rod.setMatrixAt(i, m);
        continue;
      }
      d.divideScalar(length);
      q.setFromUnitVectors(yAxis, d);
      const w = widths ? widths[i] : 1;
      m.compose(a.clone().addScaledVector(d, length / 2), q, s.set(w, length, w));
      rod.setMatrixAt(i, m);
      if (cone && i % 3 === 0) {
        m.compose(b.clone().addScaledVector(d, -r * 3.5), q, s.set(w, w, w));
        cone.setMatrixAt(cones, m);
        cones += 1;
      }
    }
    rod.renderOrder = 903;
    rod.frustumCulled = false;
    this._setOverlay(name, rod);
    if (cone) {
      cone.count = cones;
      cone.renderOrder = 904;
      cone.frustumCulled = false;
      this._setOverlay(`${name}:arrows`, cone);
    }
    this._updateGraphEmphasis();
  }

  /**
   * Spheres at points (the slime's bottlenecks): one instanced mesh, over
   * everything, each sized by `sizes` (a factor on a radius scaled to the
   * model); null clears the layer `name`.
   */
  setMarkers(name, points, { color = 0xbe123c, sizes = null } = {}) {
    this._setOverlay(name, null);
    if (!points?.length) return;
    const box = this._modelBox();
    const extent = box ? Math.max(...box.getSize(new THREE.Vector3()).toArray()) : 20;
    const r = Math.max(0.15, Math.min(0.8, extent * 0.008));
    const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, depthTest: false, depthWrite: false });
    const balls = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 16, 12), material, points.length);
    const m = new THREE.Matrix4();
    points.forEach((p, i) => {
      const k = sizes ? sizes[i] : 1;
      m.makeScale(k, k, k).setPosition(p[0], p[1], p[2]);
      balls.setMatrixAt(i, m);
    });
    balls.renderOrder = 905;
    balls.frustumCulled = false;
    this._setOverlay(name, balls);
  }

  /**
   * Images laid on the storeys' floors (the egress map's fine walk, the
   * wheelchair audit): each {a0, b0, cell, w, h, level, rgba}, the grid's
   * plan origin and size on the horizontal axes, its row 0 at b0, a few
   * centimetres over the floor; null clears the layer `name`.
   */
  setFloorImages(name, images, { lift = 0.04, opacity = 0.92 } = {}) {
    // _destroyObject frees the group itself, not its members.
    this.overlays.get(name)?.children?.forEach((o) => {
      o.material?.map?.dispose();
      o.geometry?.dispose();
      o.material?.dispose();
    });
    this._setOverlay(name, null);
    if (!images?.length) return;
    const group = new THREE.Group();
    for (const im of images) {
      if (!im?.rgba || !im.w || !im.h) continue;
      const texture = new THREE.DataTexture(im.rgba, im.w, im.h, THREE.RGBAFormat);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.magFilter = THREE.NearestFilter;
      texture.minFilter = THREE.LinearFilter;
      texture.generateMipmaps = false;
      texture.needsUpdate = true;
      const W = im.w * im.cell, H = im.h * im.cell;
      const material = new THREE.MeshBasicMaterial({ map: texture, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide });
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(W, H), material);
      // The plane's +y turned to the world's +z, so row 0 (v = 0) lies at b0 and column 0 at a0.
      plane.rotation.x = Math.PI / 2;
      plane.position.set(im.a0 + W / 2, im.level + lift, im.b0 + H / 2);
      plane.renderOrder = 880;
      group.add(plane);
    }
    this._setOverlay(name, group);
  }

  setSlimeWeights(weights) {
    const segments = this.overlays.get(OVERLAY.graph);
    if (!segments || !this._graphEdges) return;
    const attribute = segments.geometry.getAttribute("color");
    if (!attribute) return;
    const colors = attribute.array;
    if (!weights || weights.length !== this._graphNodes.length / 3) {
      this._setColouring(null, colors, attribute);
      return;
    }
    const slime = [0.98, 0.8, 0.12];
    const base = this._baseColors;
    const edgeCount = this._graphEdges.length / 2;
    for (let e = 0; e < edgeCount; e += 1) {
      for (let side = 0; side < 2; side += 1) {
        const w = Math.min(1, Math.max(0, weights[this._graphEdges[e * 2 + side]]));
        const offset = e * 6 + side * 3;
        for (let c = 0; c < 3; c += 1) colors[offset + c] = base[offset + c] * (1 - w) + slime[c] * w;
      }
    }
    this._setColouring({ opacity: 0.85, redraw: () => this.setSlimeWeights(weights) }, colors, attribute);
  }

  /**
   * How often the view draws. 0 (the default) draws every frame, and a few
   * times a second while nothing moves (drawRest.js). While the
   * fire solver computes on the GPU it shares it with this view: drawing
   * `fps` times a second, and whenever the camera moves, gives the solver
   * back most of what drawing took (Duplex, 120 s fire on an integrated GPU:
   * 72 s with drawing every frame, 53 s with none).
   */
  setDrawRate(fps) {
    const renderer = this.world?.renderer;
    clearInterval(this._drawTimer);
    this._drawTimer = null;
    if (this._onCameraMove) this.world?.camera?.controls?.removeEventListener?.("update", this._onCameraMove);
    if (!renderer) return;
    this._rest?.stir();
    this._rest?.hold(fps > 0);
    if (!(fps > 0)) {
      renderer.mode = RendererMode.AUTO;
      return;
    }
    renderer.mode = RendererMode.MANUAL;
    this._onCameraMove ||= () => {
      if (this.world?.renderer) this.world.renderer.needsUpdate = true;
    };
    this.world.camera?.controls?.addEventListener?.("update", this._onCameraMove);
    this._drawTimer = setInterval(() => {
      renderer.needsUpdate = true;
    }, 1000 / fps);
    renderer.needsUpdate = true;
  }

  /**
   * The smoke as a cloud (smokeCloud in core/flamescapesRun.js): one soft grey
   * point per block of cells, as opaque as light crossing the block finds it,
   * pale where thin and darker where thick. `strength` scales it: lighter in
   * the heat view, so the graph's colours show through. One layer for the
   * whole run, rewritten in place like the particles.
   */
  setSmokeCloud(cloud, { strength = 1 } = {}) {
    const count = cloud?.opacity?.length || 0;
    if (!count) {
      this._setOverlay(OVERLAY.smoke, null);
      return;
    }
    let points = this.overlays.get(OVERLAY.smoke);
    if (!points || points.userData.capacity < count) {
      const capacity = Math.max(2048, count, 2 * (points?.userData.capacity || 0));
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage));
      // Four components: three.js reads the fourth as each point's alpha.
      geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(capacity * 4), 4).setUsage(THREE.DynamicDrawUsage));
      const material = new THREE.PointsMaterial({
        size: 1,
        map: this._glowSprite || (this._glowSprite = glowTexture()),
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        sizeAttenuation: true,
      });
      points = new THREE.Points(geometry, material);
      points.renderOrder = 9;
      points.frustumCulled = false;
      points.userData.capacity = capacity;
      this._setOverlay(OVERLAY.smoke, points);
    }
    // A sprite fades to its edge, so twice the block and a little more closes the gaps.
    points.material.size = cloud.size * 2.2;
    points.material.opacity = strength;
    const position = points.geometry.getAttribute("position");
    const color = points.geometry.getAttribute("color");
    position.array.set(cloud.positions);
    const colors = color.array;
    for (let q = 0; q < count; q += 1) {
      const alpha = cloud.opacity[q] / 255;
      const shade = 0.6 - 0.4 * alpha;
      colors[q * 4] = shade;
      colors[q * 4 + 1] = shade;
      colors[q * 4 + 2] = shade;
      colors[q * 4 + 3] = alpha;
    }
    position.needsUpdate = true;
    color.needsUpdate = true;
    points.geometry.setDrawRange(0, count);
  }

  /**
   * Recolour graph edges by visibility through smoke (metres, one value per
   * node): clear air keeps the graph's own colour, and the edge greys and
   * darkens as visibility falls from `clear` to `dark` metres.
   */
  setSmoke(visibility, { clear = 30, dark = 1 } = {}) {
    this._lastHeat = null;
    const segments = this.overlays.get(OVERLAY.graph);
    if (!segments || !this._graphEdges) return;
    const attribute = segments.geometry.getAttribute("color");
    if (!attribute) return;
    const colors = attribute.array;
    if (!visibility || visibility.length !== this._graphNodes.length / 3) {
      this._setColouring(null, colors, attribute);
      return;
    }
    const light = this._theme === "dark" ? new THREE.Color(0xd4d4d8) : new THREE.Color(0xa1a1aa);
    const black = this._theme === "dark" ? new THREE.Color(0x52525b) : new THREE.Color(0x18181b);
    const scratch = new THREE.Color();
    const span = Math.log(clear / dark);
    paintPlaces(colors, this._graphEdges, this._ownColours, (v) => {
      const seen = visibility[v];
      if (!(seen < clear)) return null;
      // Darker as visibility falls, on a log scale (10 m is a third of the way).
      const t = Math.min(1, Math.max(0, Math.log(clear / Math.max(seen, dark)) / span));
      return scratch.copy(light).lerp(black, t);
    });
    this._setColouring({ opacity: 0.85, redraw: () => this.setSmoke(visibility, { clear, dark }) }, colors, attribute);
  }

  /**
   * Colour the graph by a level per node, 0 (clear, the graph's own colour)
   * to 1 (at the measure's mark, red) on the heat ramp: the gases and the
   * tenability index (core/measures.js). null clears.
   */
  setNodeLevels(levels) {
    this._lastHeat = null;
    const segments = this.overlays.get(OVERLAY.graph);
    if (!segments || !this._graphEdges) return;
    const attribute = segments.geometry.getAttribute("color");
    if (!attribute) return;
    const colors = attribute.array;
    if (!levels || levels.length !== this._graphNodes.length / 3) {
      this._setColouring(null, colors, attribute);
      return;
    }
    const scratch = new THREE.Color();
    const { stops } = this._sceneColours();
    paintPlaces(colors, this._graphEdges, this._coldColours, (v) => (levels[v] > 0.02 ? heatColor(scratch, Math.min(1, levels[v]), 0, 1, stops) : null));
    this._setColouring({ opacity: 0.8, redraw: () => this.setNodeLevels(levels) }, colors, attribute);
  }

  /**
   * Draw the Flamescapes solver's particles as glowing points: flame-front
   * particles larger and dimmer, embers small and bright, both coloured by
   * temperature from dull red (800 K) to yellow-white (1800 K). null clears.
   */
  setParticles(snapshot) {
    if (!snapshot || !snapshot.temps?.length) {
      this._setOverlay(OVERLAY.flames, null);
      this._setOverlay(OVERLAY.embers, null);
      return;
    }
    const sprite = this._glowSprite || (this._glowSprite = glowTexture());
    for (const [kind, name, size, opacity] of [
      [0, OVERLAY.flames, 0.45, 0.5],
      [1, OVERLAY.embers, 0.12, 1],
    ]) {
      let count = 0;
      for (let q = 0; q < snapshot.kinds.length; q += 1) if (snapshot.kinds[q] === kind) count += 1;
      // One layer per kind for the whole run: a frame rewrites its buffers and
      // reallocates only when the count outgrows them (frames arrive every few
      // seconds of playback, each with thousands of particles).
      let points = this.overlays.get(name);
      if (!points || points.userData.capacity < count) {
        const capacity = Math.max(1024, count, 2 * (points?.userData.capacity || 0));
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage));
        geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage));
        const material = new THREE.PointsMaterial({
          size,
          map: sprite,
          vertexColors: true,
          transparent: true,
          opacity,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
          sizeAttenuation: true,
        });
        points = new THREE.Points(geometry, material);
        points.renderOrder = 10;
        // The particles move every frame; culling would need a new bounding sphere each time.
        points.frustumCulled = false;
        points.userData.capacity = capacity;
        this._setOverlay(name, points);
      }
      const position = points.geometry.getAttribute("position");
      const color = points.geometry.getAttribute("color");
      const positions = position.array;
      const colors = color.array;
      const scratch = new THREE.Color();
      let o = 0;
      for (let q = 0; q < snapshot.kinds.length; q += 1) {
        if (snapshot.kinds[q] !== kind) continue;
        positions.set(snapshot.positions.subarray(q * 3, q * 3 + 3), o * 3);
        glowColor(scratch, snapshot.temps[q]);
        colors[o * 3] = scratch.r;
        colors[o * 3 + 1] = scratch.g;
        colors[o * 3 + 2] = scratch.b;
        o += 1;
      }
      position.needsUpdate = true;
      color.needsUpdate = true;
      points.geometry.setDrawRange(0, count);
    }
  }

  /** Recolour graph edges from a set of burning node indices. */
  setBurningNodes(burning) {
    const segments = this.overlays.get(OVERLAY.graph);
    if (!segments || !this._graphEdges) return;
    const attribute = segments.geometry.getAttribute("color");
    if (!attribute) return;
    const colors = attribute.array;

    if (!burning || burning.size === 0) {
      this._setColouring(null, colors, attribute);
      return;
    }

    const fire = new THREE.Color(0xff4500);
    paintPlaces(colors, this._graphEdges, this._coldColours, (v) => (burning.has(v) ? fire : null));
    this._setColouring({ opacity: 0.7 }, colors, attribute);
  }

  setGraphVisible(visible) {
    const segments = this.overlays.get(OVERLAY.graph);
    if (segments) segments.visible = visible;
    this._updateGraphEmphasis();
  }

  setModelVisible(visible) {
    if (this.modelObject) this.modelObject.visible = visible;
  }

  /**
   * How the IFC geometry is drawn: "solid", "ghost" or "hidden".
   *
   * Ghost mode exists because of a plain usability problem: the navigation
   * graph lives inside the building, so with solid geometry the user builds a
   * graph and sees nothing change - the roof and walls hide all of it. Ghosting
   * keeps the building as context while letting the graph read through.
   */
  setModelAppearance(mode) {
    this._ghost = mode === "ghost";
    this._updateGraphEmphasis();
    const object = this.modelObject;
    if (!object) return;

    if (mode === "hidden") {
      object.visible = false;
      return;
    }
    object.visible = true;
    this._drawGhosted(object);
    if (this._section) this._applyClip(object);
  }

  /** Draw the model, or one of its tiles, ghosted or solid (setModelAppearance). */
  _drawGhosted(object) {
    const ghost = this._ghost;
    object.traverse((child) => {
      if (!child.isMesh && !child.isLineSegments) return;
      const materials = Array.isArray(child.material) ? child.material : [child.material];
      for (const material of materials) {
        if (!material) continue;
        // Remember the material's own settings once, so leaving ghost mode
        // restores exactly what the loader configured rather than a guess.
        if (material.userData.__originalOpacity === undefined) {
          material.userData.__originalOpacity = material.opacity;
          material.userData.__originalTransparent = material.transparent;
          material.userData.__originalDepthWrite = material.depthWrite;
        }
        if (ghost) {
          material.transparent = true;
          material.opacity = 0.18;
          // Without this the ghosted shell still occludes the graph behind it.
          material.depthWrite = false;
        } else {
          material.opacity = material.userData.__originalOpacity;
          material.transparent = material.userData.__originalTransparent;
          material.depthWrite = material.userData.__originalDepthWrite;
        }
        material.needsUpdate = true;
      }
    });
  }

  setMarker(name, point) {
    const marker = this.markers[name];
    if (!marker) return;
    if (!point || point.length < 3) {
      marker.visible = false;
      return;
    }
    marker.position.set(point[0], point[1], point[2]);
    marker.visible = true;
  }

  // ------------------------------------------------------------------ camera

  fitToModel() {
    const box = this._viewBox();
    if (!box) return;
    this._frame(box);
  }

  /** What Fit and the standard views frame (buildingBox.js). */
  _viewBox() {
    return framedBox(this._modelBox(), this._building);
  }

  /** How far (m) something in the model lies from the building when Fit leaves it out, else null. */
  farObjects() {
    return pastFrame(this._modelBox(), this._viewBox());
  }

  fitToPoints(points) {
    if (!points?.length) return;
    const box = new THREE.Box3();
    points.forEach((p) => box.expandByPoint(new THREE.Vector3(p[0], p[1], p[2])));
    if (box.isEmpty()) return;
    box.expandByScalar(2);
    this._frame(box);
  }

  _modelBox() {
    if (this.modelObject) {
      const box = new THREE.Box3().setFromObject(this.modelObject);
      if (!box.isEmpty()) return box;
    }
    if (this.model?.box instanceof THREE.Box3 && !this.model.box.isEmpty()) {
      return this.model.box.clone();
    }
    return null;
  }

  _frame(box) {
    const controls = this.world?.camera?.controls;
    const camera = this.world?.camera?.three;
    if (!camera) return;

    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);
    const extent = Math.max(size.x, size.y, size.z) || 10;

    // Keep the far plane ahead of the model or large sites clip away.
    if (camera.far < extent * 12) {
      camera.far = extent * 12;
      camera.near = Math.max(0.01, extent / 5000);
      camera.updateProjectionMatrix();
    } else if (camera.near > Math.max(OWN_NEAR, extent / 5000)) {
      // Set for a model with something left 100 km away, the near plane cut the building open 20 m off.
      camera.near = Math.max(OWN_NEAR, extent / 5000);
      camera.updateProjectionMatrix();
    }
    if (this.grid) {
      this.grid.position.set(center.x, box.min.y - 0.05, center.z);
    }

    // Keep the current direction (the iso one on first load).
    const dir = camera.position.clone().sub(controls?.getTarget?.(new THREE.Vector3()) || center);
    if (dir.lengthSq() < 1e-9) dir.set(1, 0.8, 1);
    this._fitAlong(box, dir);
  }

  /**
   * Look at the box from `dir` (towards the camera), close enough that every
   * corner is in view. camera-controls' fitToBox snaps the camera to the
   * nearest axis, which turned the iso view into a flat elevation; this keeps
   * the direction and solves the distance from the field of view instead.
   */
  _fitAlong(box, dir) {
    const controls = this.world?.camera?.controls;
    const camera = this.world?.camera?.three;
    if (!camera) return;
    const center = box.getCenter(new THREE.Vector3());
    const back = dir.clone().normalize();
    const forward = back.clone().negate();
    const worldUp = Math.abs(back.y) > 0.999 ? new THREE.Vector3(0, 0, -1) : new THREE.Vector3(0, 1, 0);
    const right = new THREE.Vector3().crossVectors(forward, worldUp).normalize();
    const up = new THREE.Vector3().crossVectors(right, forward).normalize();
    const vHalf = THREE.MathUtils.degToRad(camera.fov || 50) / 2;
    const hHalf = Math.atan(Math.tan(vHalf) * (camera.aspect || 1));
    let distance = 0;
    for (const x of [box.min.x, box.max.x]) {
      for (const y of [box.min.y, box.max.y]) {
        for (const z of [box.min.z, box.max.z]) {
          const v = new THREE.Vector3(x, y, z).sub(center);
          const toward = v.dot(back);
          distance = Math.max(
            distance,
            Math.abs(v.dot(right)) / Math.tan(hHalf) + toward,
            Math.abs(v.dot(up)) / Math.tan(vHalf) + toward,
          );
        }
      }
    }
    distance = Math.max(distance * 1.06, 1);
    const eye = center.clone().addScaledVector(back, distance);
    if (controls?.setLookAt) {
      controls.setLookAt(eye.x, eye.y, eye.z, center.x, center.y, center.z, true);
    } else {
      camera.position.copy(eye);
      camera.lookAt(center);
    }
  }

  /**
   * A slow tour for a demonstration: from the iso view, one turn round the
   * model in `seconds`, ended early by anyone taking the camera
   * (camera-controls' controlstart). Returns the call that stops it.
   */
  tour({ seconds = 60 } = {}) {
    this.stopTour?.();
    const controls = this.world?.camera?.controls;
    if (!controls?.rotate) return () => {};
    this.setStandardView("iso");
    let last = 0, turned = 0, frame = 0, stopped = false;
    const stop = () => {
      stopped = true;
      cancelAnimationFrame(frame);
      controls.removeEventListener?.("controlstart", stop);
      if (this.stopTour === stop) this.stopTour = null;
    };
    const turn = (now) => {
      if (stopped) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
      last = now;
      const step = (2 * Math.PI * dt) / seconds;
      controls.rotate(step, 0, false);
      turned += step;
      if (this.world?.renderer) this.world.renderer.needsUpdate = true;
      if (turned >= 2 * Math.PI) stop();
      else frame = requestAnimationFrame(turn);
    };
    // After the move to the iso view.
    const timer = setTimeout(() => {
      if (!stopped) frame = requestAnimationFrame(turn);
    }, 1200);
    controls.addEventListener?.("controlstart", stop);
    this.stopTour = () => {
      clearTimeout(timer);
      stop();
    };
    return this.stopTour;
  }

  /** Snap to an axis view. `which` is one of top/front/back/left/right/iso. */
  setStandardView(which) {
    const box = this._viewBox() || new THREE.Box3(
      new THREE.Vector3(-5, -5, -5),
      new THREE.Vector3(5, 5, 5),
    );
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);

    const directions = {
      top: [0, 1, 0.0001],
      front: [0, 0, 1],
      back: [0, 0, -1],
      left: [-1, 0, 0],
      right: [1, 0, 0],
      iso: [1, 0.8, 1],
    };
    const dir = directions[which] || directions.iso;
    this._fitAlong(box, new THREE.Vector3(...dir));
  }
}

// What is asked of the view by these names may change the picture, and of these the first also the model or the camera.
const MOVES = /^(fit|clear|load|unload|remove|shift|tour|_adopt)/;
for (const name of Object.getOwnPropertyNames(ViewerManager.prototype)) {
  if (!MOVES.test(name) && !/^(set|apply)/.test(name)) continue;
  const call = ViewerManager.prototype[name];
  ViewerManager.prototype[name] = function (...args) {
    if (MOVES.test(name)) this._stirAll();
    else this._rest?.stir();
    return call.apply(this, args);
  };
}

/**
 * Resolve the fragments worker URL, preferring the self-hosted copy.
 *
 * `FragmentsManager.getWorker()` fetches the worker from
 * `unpkg.com/@thatopen/fragments@<version>/dist/worker/worker.mjs` at runtime.
 * That makes booting the viewer depend on a third-party CDN, breaks offline and
 * air-gapped use, and when the fetch fails the symptom is a bare
 * `Uncaught SyntaxError: Unexpected token '<'` from the worker — because the
 * failed request resolved to an HTML error page.
 *
 * `npm run sync-assets` copies the matching worker into public/, so the normal
 * path is a same-origin fetch. The CDN call is kept only as a last resort.
 */
async function resolveWorkerUrl() {
  try {
    const response = await fetch(WORKER_PATH, { method: "HEAD" });
    const type = response.headers.get("content-type") || "";
    if (response.ok && !type.includes("text/html")) {
      return new URL(WORKER_PATH, window.location.href).href;
    }
    console.warn(
      `[viewer] ${WORKER_PATH} is missing or is not a script. ` +
        "Run `npm run sync-assets`. Falling back to the CDN copy.",
    );
  } catch (error) {
    console.warn(`[viewer] Could not reach ${WORKER_PATH}:`, error);
  }

  const fallback = await FragmentsManager.getWorker();
  if (typeof fallback !== "string" || !fallback) {
    throw new Error(
      "Could not obtain the fragments worker. Run `npm run sync-assets` in " +
        "topologicpy-web-frontend so it is served from /fragments/worker.mjs.",
    );
  }
  return fallback;
}
