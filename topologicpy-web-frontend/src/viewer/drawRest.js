/**
 * When the 3D view may stop drawing on every frame. With nothing moving, sixty
 * pictures a second of the same scene only warm the machine; the view then
 * draws REST_FPS times a second, so that anything nobody announced (a tile of
 * the model that arrives late) still shows within a quarter of a second.
 * Whatever changes the picture calls `stir`, and every frame is drawn again.
 */
export const REST_FPS = 4;
/** This long without a stir, ms, before the view rests. */
export const REST_AFTER_MS = 1500;

export class DrawRest {
  /**
   * @param {object} o
   *   change(resting)  told when the view starts or stops resting
   *   moving()         whether something in the view moves by itself (people, spray, a recording)
   *   now()            ms
   */
  constructor({ change, moving = () => false, now = () => performance.now() }) {
    this.change = change;
    this.moving = moving;
    this.now = now;
    this.resting = false;
    this.held = false;
    this.last = now();
  }

  /** Something changed, or is about to. */
  stir() {
    this.last = this.now();
    if (this.resting) this._set(false);
  }

  /** Asked now and then: rest, if it has been quiet long enough. */
  look() {
    if (this.held) return;
    if (this.moving()) this.stir();
    else if (!this.resting && this.now() - this.last > REST_AFTER_MS) this._set(true);
  }

  /** While a fire computes the view has a rate of its own (ViewerManager.setDrawRate), and this one stands back. */
  hold(on) {
    this.held = on;
    this.last = this.now();
    this.resting = false;
  }

  _set(resting) {
    this.resting = resting;
    this.change(resting);
  }
}
