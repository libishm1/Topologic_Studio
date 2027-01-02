/**
 * When the engine may stop rechecking the model's tiles. It has its worker go
 * through every element about seven times a second, for its size on screen,
 * whether the view moves or not; with nothing moving that finds nothing, and
 * is a third to a half of what the resting page costs. Each model is frozen
 * once the view has been still for a while and full rechecks since then have
 * left its tiles as they were, so no detail is still to come; whatever moves
 * the camera or changes the model calls `stir`, and the rechecks go on.
 */

/** This long without a stir, ms, before a recheck counts. */
export const STILL_MS = 1000;
/** Rechecks in a row that must find the same tiles, after the first that counts. */
export const SAME_RECHECKS = 2;

/** What a model draws now, as one number: its tiles and the parts of them that are shown. */
export function tilesShape(model) {
  let h = model.tiles?.size ?? 0;
  for (const [id, tile] of model.tiles ?? []) {
    h = Math.imul(h, 31) + (id | 0);
    for (const g of tile.geometry?.groups ?? []) h = Math.imul(Math.imul(h, 31) + (g.start | 0), 31) + (Number.isFinite(g.count) ? g.count : -1);
  }
  return h | 0;
}

export class TileRest {
  /**
   * @param {object} o
   *   pending()   whether tiles have come from the worker that are not drawn yet
   *   flush()     draws them
   *   now()       ms
   */
  constructor({ pending = () => false, flush = () => {}, now = () => performance.now() } = {}) {
    this.pending = pending;
    this.flush = flush;
    this.now = now;
    this.last = now();
    this.models = new Map();
  }

  /** Follow a model the engine has loaded, from its first recheck on. */
  watch(model) {
    if (!model?.onViewUpdated) return;
    this.models.set(model, { shape: null, same: 0 });
    model.onViewUpdated.add(() => this._rechecked(model));
  }

  forget(model) {
    this.models.delete(model);
  }

  /** The camera moved or a model changed, or is about to. */
  stir() {
    this.last = this.now();
    for (const [model, seen] of this.models) {
      seen.shape = null;
      seen.same = 0;
      if (model.frozen) model.frozen = false; // the engine rechecks a model as it is thawed
    }
  }

  /** Asked now and then: while every model rests nothing else would draw a tile that came late. */
  look() {
    for (const model of this.models.keys()) if (!model.frozen) return;
    if (this.pending()) this.flush();
  }

  _rechecked(model) {
    const seen = this.models.get(model);
    if (!seen || this.now() - this.last < STILL_MS) return;
    const shape = tilesShape(model);
    seen.same = shape === seen.shape ? seen.same + 1 : 0;
    seen.shape = shape;
    if (seen.same >= SAME_RECHECKS && !this.pending()) model.frozen = true;
  }
}
