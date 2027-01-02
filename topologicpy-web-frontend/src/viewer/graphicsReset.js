/**
 * The graphics card taken away from the page and given back: a driver reset,
 * sleep, or a phone that switches apps. On its own the engine then makes a
 * second renderer, whose first frame throws, because a model's tiles drop
 * their arrays once uploaded; that one error ended the drawing loop for good.
 * Here three.js's own renderer takes the card back (it keeps the clipping, the
 * size and the pixel ratio) and the models are loaded again from their own
 * fragments before anything is drawn. The layers over the model keep their
 * arrays and need nothing.
 */
import { tilesShape } from "./tileRest.js";

/** Not given back within this long, ms, the view says so. */
export const GIVE_UP_MS = 10000;
/** Given back, but the models not loaded again within this long, ms. */
export const RELOAD_LIMIT_MS = 60000;

/**
 * @param {object} o
 *   renderer    the engine's renderer
 *   reload()    loads the models again
 *   tell(state) "lost", "back", or "gone" when it does not come back
 *   alive()     false once the viewer is disposed, which loses its context too
 */
export function watchGraphics({ renderer, reload, tell, alive = () => true }) {
  const canvas = renderer?.three?.domElement;
  if (!canvas) return;
  canvas.removeEventListener("webglcontextrestored", renderer.onContextBack, false);
  let timer = null, losses = 0;
  let reloading = Promise.resolve();
  const giveUpIn = (ms) => {
    clearTimeout(timer);
    timer = setTimeout(() => alive() && tell("gone"), ms);
  };
  canvas.addEventListener("webglcontextlost", () => {
    if (!alive()) return;
    losses += 1;
    giveUpIn(GIVE_UP_MS);
    tell("lost");
  });
  canvas.addEventListener("webglcontextrestored", () => {
    if (!alive()) return;
    const loss = losses;
    giveUpIn(RELOAD_LIMIT_MS);
    tell("lost");
    // One reload after the other: a second loss may come before the first is made good.
    reloading = reloading.then(reload).then(
      () => {
        if (loss !== losses || !alive()) return;
        clearTimeout(timer);
        renderer.enabled = true;
        renderer.needsUpdate = true;
        tell("back");
      },
      (error) => {
        if (loss !== losses || !alive()) return;
        clearTimeout(timer);
        console.error("[viewer] The model could not be drawn again after a graphics reset:", error);
        tell("gone");
      },
    );
  });
}

/** How long a model that was loaded again leaves its old self to those still reading it, ms. */
export const RETIRE_MS = 20000;

/** The id a model had when its file was opened, without the mark of its reloads. */
const openedAs = (model) => String(model.modelId).replace(/~\d+$/, "");

/** Loads models again from their own fragments, each in the old one's place. */
export class ModelReloader {
  constructor(core) {
    this.core = core;
    this.count = 0;
    this.waiting = new Map();
    this.retired = new Map();
  }

  _dispose(id) {
    void Promise.resolve(this.core.disposeModel(id)).catch(() => {});
  }

  _letGo(old) {
    clearTimeout(this.retired.get(old));
    this.retired.delete(old);
    this._dispose(old.modelId);
  }

  /**
   * The model loaded again, or null when it was taken away meanwhile (drop).
   * The old one leaves the scene at once and the engine a little later.
   */
  async again(old) {
    const { core } = this;
    this.count += 1;
    const modelId = `${openedAs(old)}~${this.count}`;
    const loading = (async () => core.load(await old.getBuffer(true), { modelId, raw: true }))();
    const fresh = await Promise.race([loading, new Promise((resolve) => this.waiting.set(old, () => resolve(null)))]);
    this.waiting.delete(old);
    if (!fresh) {
      loading.then((late) => this._dispose(late.modelId)).catch(() => {});
      return null;
    }
    const from = old.object, to = fresh.object;
    to.position.copy(from.position);
    to.quaternion.copy(from.quaternion);
    to.scale.copy(from.scale);
    to.matrix.copy(from.matrix);
    to.matrixAutoUpdate = from.matrixAutoUpdate;
    to.visible = from.visible;
    to.updateMatrixWorld(true);
    from.removeFromParent();
    old.frozen = true;
    this.retired.set(old, setTimeout(() => this._letGo(old), RETIRE_MS));
    return fresh;
  }

  /**
   * A model was closed: its fragments will not come, so a wait for them must
   * end. What was kept of it goes now: later, the same file may be open again
   * under the same id.
   */
  drop(model) {
    this.waiting.get(model)?.();
    for (const old of [...this.retired.keys()]) if (openedAs(old) === openedAs(model)) this._letGo(old);
  }
}

/** Wait until a model's tiles have come, which takes a few rechecks: two in a row that leave them as they were. */
export async function tilesCome(model, recheck) {
  for (let k = 0, shape = null; k < 50; k += 1) {
    await new Promise((resolve) => setTimeout(resolve, 120));
    await recheck();
    const now = tilesShape(model);
    if (model.tiles?.size && now === shape) return;
    shape = now;
  }
}
