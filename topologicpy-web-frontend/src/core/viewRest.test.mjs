/**
 * The 3D view over time: when the engine may rest, what happens when the
 * graphics card goes and comes back, how long a recording's frames are shown,
 * and where the topology viewer stands to see a whole building.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import * as THREE from "three";

// The GIF writer's module build, which the page's bundler takes and Node does not.
registerHooks({
  resolve(name, context, next) {
    return name === "gifenc" ? { ...next("gifenc/dist/gifenc.esm.js", context), format: "module" } : next(name, context);
  },
});

/** The parts of an engine's model the view uses. */
class Model {
  constructor(modelId = "a.ifc") {
    Object.assign(this, { modelId, tiles: new Map(), object: new THREE.Object3D(), thaws: 0, asleep: false, told: [] });
    this.onViewUpdated = { add: (fn) => this.told.push(fn) };
  }
  get frozen() {
    return this.asleep;
  }
  set frozen(value) {
    if (this.asleep && !value) this.thaws += 1;
    this.asleep = value;
  }
  tile(id, ...groups) {
    this.tiles.set(id, { geometry: { groups: groups.map(([start, count]) => ({ start, count })) } });
  }
  rechecked() {
    if (!this.asleep) this.told.forEach((fn) => fn(this));
  }
}

test("the engine rests only when the view is still and two more rechecks have found nothing new", async () => {
  const { STILL_MS, TileRest } = await import("../viewer/tileRest.js");
  let now = 0, waiting = false, flushed = 0;
  const rest = new TileRest({ now: () => now, pending: () => waiting, flush: () => (flushed += 1) });
  const model = new Model();
  model.tile(1, [0, 300]);
  rest.watch(model);
  /** Rechecks 150 ms apart until it rests; how many it took. */
  const until = (most = 40) => {
    for (let k = 1; k <= most; k += 1) {
      now += 150;
      model.rechecked();
      if (model.frozen) return k;
    }
    return null;
  };
  rest.stir();
  const first = until();
  assert.ok(first * 150 >= STILL_MS + 300 && first * 150 <= STILL_MS + 600, `${first} rechecks`);
  // A move wakes it, once, and it rests again only after the same wait.
  rest.stir();
  assert.equal(model.frozen, false);
  rest.stir();
  assert.equal(model.thaws, 1);
  assert.equal(until(), first);
  // Moves that never leave it still for long keep it awake.
  rest.stir();
  for (let k = 0; k < 40; k += 1) {
    now += 150;
    if (k % 6 === 0) rest.stir();
    model.rechecked();
    assert.equal(model.frozen, false);
  }
  // Detail still coming: a new tile, or more of one shown, counts from there.
  now += STILL_MS;
  for (let k = 0; k < 12; k += 1) {
    now += 150;
    if (k % 2) model.tile(2 + k, [0, 60]);
    else model.tile(1, [0, 300 + k]);
    model.rechecked();
    assert.equal(model.frozen, false, "not while the tiles change");
  }
  assert.equal(until(), 2);
  // Tiles that came late are drawn all the same.
  rest.look();
  assert.equal(flushed, 0);
  waiting = true;
  rest.look();
  assert.equal(flushed, 1);
  // Not while some wait to be drawn, and never a model that has gone.
  rest.stir();
  now += STILL_MS;
  assert.equal(until(10), null);
  waiting = false;
  rest.forget(model);
  assert.equal(until(20), null);
});

test("the graphics card taken away and given back: the models are loaded again before anything is drawn", async (t) => {
  const { GIVE_UP_MS, watchGraphics } = await import("../viewer/graphicsReset.js");
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const canvas = new EventTarget();
  const log = [];
  let release = null;
  const renderer = { three: { domElement: canvas }, enabled: true, onContextBack: () => log.push("a second renderer") };
  // What the engine does by itself.
  canvas.addEventListener("webglcontextlost", () => (renderer.enabled = false));
  canvas.addEventListener("webglcontextrestored", renderer.onContextBack, false);
  let fail = false;
  const reload = () => new Promise((resolve, reject) => (log.push("reload"), (release = () => (fail ? reject(new Error("no memory")) : resolve()))));
  watchGraphics({ renderer, reload, tell: (state) => log.push(state) });
  const settle = async () => {
    for (let k = 0; k < 8; k += 1) await null;
  };
  const say = (name) => canvas.dispatchEvent(new Event(name));

  say("webglcontextlost");
  say("webglcontextrestored");
  await settle();
  assert.equal(renderer.enabled, false, "nothing is drawn before the models are back");
  release();
  await settle();
  assert.deepEqual(log.splice(0), ["lost", "lost", "reload", "back"]);
  assert.equal(renderer.enabled, true);

  // Taken away again while the models load: they are loaded once more, one after the other.
  say("webglcontextlost");
  say("webglcontextrestored");
  await settle();
  say("webglcontextlost");
  release();
  await settle();
  assert.equal(renderer.enabled, false);
  assert.ok(!log.includes("back"));
  say("webglcontextrestored");
  await settle();
  release();
  await settle();
  assert.deepEqual(log.splice(0), ["lost", "lost", "reload", "lost", "lost", "reload", "back"]);

  // Never given back, or given back and the models do not load: the view says so.
  say("webglcontextlost");
  t.mock.timers.tick(GIVE_UP_MS - 1);
  assert.deepEqual(log.splice(0), ["lost"]);
  t.mock.timers.tick(1);
  assert.deepEqual(log.splice(0), ["gone"]);
  t.mock.method(console, "error", () => {});
  fail = true;
  say("webglcontextrestored");
  await settle();
  release();
  await settle();
  assert.deepEqual(log.splice(0), ["lost", "reload", "gone"]);
  assert.equal(renderer.enabled, false);
});

test("a model loaded again stands where the old one did, and one closed meanwhile is let go", async (t) => {
  const { ModelReloader } = await import("../viewer/graphicsReset.js");
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const loaded = [], disposed = [];
  const core = {
    load: async (bytes, { modelId }) => {
      const fresh = new Model(modelId);
      loaded.push([modelId, bytes]);
      return fresh;
    },
    disposeModel: async (id) => void disposed.push(id),
  };
  const old = new Model("plan.ifc");
  old.getBuffer = async () => "its fragments";
  old.object.matrixAutoUpdate = false;
  old.object.matrix.makeTranslation(6, 0, 3);
  old.object.visible = false;
  const scene = new THREE.Scene().add(old.object);
  const reloader = new ModelReloader(core);
  const fresh = await reloader.again(old);
  assert.deepEqual(loaded, [["plan.ifc~1", "its fragments"]]);
  assert.deepEqual(fresh.object.matrixWorld.elements, old.object.matrix.elements);
  assert.deepEqual([fresh.object.visible, old.object.parent, scene.children.length], [false, null, 0]);
  assert.deepEqual(disposed, [], "something may still be reading the old one");
  t.mock.timers.tick(60000);
  assert.deepEqual(disposed, ["plan.ifc"]);
  // Its fragments never come, since the file was closed: the wait ends.
  fresh.getBuffer = () => new Promise(() => {});
  const waiting = reloader.again(fresh);
  await null;
  reloader.drop(fresh);
  assert.equal(await waiting, null);
  // The file closed soon after a reset: what was kept of it goes with it, and not later, when
  // the same file may be open again under the same name. Another model's is left.
  disposed.length = 0;
  const again = new Model("plan.ifc"), other = new Model("other.ifc");
  for (const m of [again, other]) m.getBuffer = async () => "its fragments";
  const second = await reloader.again(again);
  await reloader.again(other);
  reloader.drop(second);
  assert.deepEqual(disposed.splice(0), ["plan.ifc"]);
  t.mock.timers.tick(60000);
  assert.deepEqual(disposed, ["other.ifc"]);
});

test("a recording lasts as long as the view did, however few pictures the view drew", async (t) => {
  const { recordView } = await import("../lib/recorder.js");
  const read = (bytes) => {
    let sum = 0, frames = 0; // of the delays in the GIF's graphic control blocks, hundredths of a second
    for (let i = 0; i + 7 < bytes.length; i += 1) if (bytes[i] === 0x21 && bytes[i + 1] === 0xf9 && bytes[i + 2] === 4 && bytes[i + 7] === 0) (sum += bytes[i + 4] + 256 * bytes[i + 5]), (frames += 1);
    return { seconds: sum / 100, frames };
  };
  let now = 0, page = null;
  t.mock.method(performance, "now", () => now);
  globalThis.self = { postMessage: (data) => page.onmessage({ data }) };
  await import("../workers/gif.worker.js");
  globalThis.Worker = class {
    constructor() {
      page = this;
    }
    postMessage(data) {
      globalThis.self.onmessage({ data });
    }
    terminate() {}
  };
  const w = 8, h = 6;
  const ctx = { drawImage() {}, getImageData: () => ({ data: Uint8ClampedArray.from({ length: w * h * 4 }, (_, i) => (i * 37 + now) % 256) }) };
  globalThis.document = { createElement: () => ({ getContext: () => ctx }) };
  for (const rate of [60, 24, 15, 7, 3]) {
    now = 0;
    let drawn = null;
    const rec = recordView({ canvas: () => ({ width: w, height: h }), onRendered: (fn) => ((drawn = fn), () => {}) }, { width: w, fps: 10, maxSeconds: 60 });
    for (let k = 0; k <= 20 * rate; k += 1) {
      now = (k * 1000) / rate;
      drawn();
    }
    const { blob, seconds, frames } = await rec.stop();
    const gif = read(new Uint8Array(await blob.arrayBuffer()));
    assert.ok(Math.abs(gif.seconds - 20) < 0.2, `${rate} pictures a second: the GIF lasts ${gif.seconds} s`);
    assert.ok(Math.abs(seconds - 20) < 0.2, `and says ${seconds} s`);
    assert.equal(gif.frames, frames);
  }
});

test("Fit in the topology viewer sees the whole of any building, from outside it", async () => {
  const { fitSphere } = await import("../viewer/fitSphere.js");
  for (const [w, h, d] of [[3, 3, 3], [45, 14, 45], [90, 60, 20], [400, 12, 30]])
    for (const aspect of [1.6, 0.5]) {
      const box = new THREE.Box3(new THREE.Vector3(100, -5, 0), new THREE.Vector3(100 + w, -5 + h, d));
      const camera = new THREE.PerspectiveCamera(45, aspect, 0.1, 1000);
      const { center, distance, far } = fitSphere(box, camera.fov, aspect);
      camera.up.set(0, 0, 1);
      camera.position.copy(center).addScaledVector(new THREE.Vector3(1, 1, 1).normalize(), distance);
      camera.far = far;
      camera.updateProjectionMatrix();
      camera.lookAt(center);
      camera.updateMatrixWorld(true);
      assert.ok(!box.containsPoint(camera.position));
      let most = 0;
      for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
        const p = new THREE.Vector3(x, y, z).project(camera);
        most = Math.max(most, Math.abs(p.x), Math.abs(p.y));
        assert.ok(p.z < 1, "before the far plane");
      }
      assert.ok(most <= 1 && most > 0.4, `${w} x ${h} x ${d} m at ${aspect}: ${most.toFixed(2)} of the half view`);
    }
});
