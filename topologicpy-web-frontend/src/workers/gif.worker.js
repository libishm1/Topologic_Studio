/**
 * A GIF written as its frames arrive (lib/recorder.js), off the page's
 * thread: each frame is quantised to its own 256 colours and added at once
 * (gifenc, MIT), so only the GIF's bytes are kept, not the frames.
 *
 * Each frame is held until the next one comes, whose time says how long it was
 * on screen: given one length for all, a GIF of a busy view ran up to three
 * times too fast.
 *
 * Messages: { type: "start", delay } (ms, the last frame's), { type: "frame",
 * at, data, width, height } (ms since the first frame; RGBA bytes,
 * transferred), { type: "finish" }; answers
 * { type: "frame", frames } after each and { type: "done", bytes } at the end.
 */
import { GIFEncoder, applyPalette, quantize } from "gifenc";

let gif = null;
let delay = 100;
let frames = 0;
let held = null; // { at, index, width, height, palette }

/** Write the held frame, shown until `until` (ms): both ends rounded to the GIF's hundredths, so the rounding does not add up. */
function write(until) {
  const cs = (ms) => Math.round(ms / 10);
  const shown = Math.max(2, cs(until) - cs(held.at)) * 10;
  // The first frame says to loop for ever.
  gif.writeFrame(held.index, held.width, held.height, { palette: held.palette, delay: shown, ...(frames === 0 ? { repeat: 0 } : {}) });
  frames += 1;
  held = null;
}

self.onmessage = (event) => {
  const { type } = event.data || {};
  if (type === "start") {
    gif = GIFEncoder();
    delay = event.data.delay || 100;
    frames = 0;
    held = null;
    return;
  }
  if (!gif) return;
  if (type === "frame") {
    const { at, data, width, height } = event.data;
    const rgba = new Uint8ClampedArray(data);
    const palette = quantize(rgba, 256, { format: "rgb565" });
    const index = applyPalette(rgba, palette, "rgb565");
    if (held) write(at);
    held = { at, index, width, height, palette };
    self.postMessage({ type: "frame", frames: frames + 1 });
    return;
  }
  if (type === "finish") {
    if (held) write(held.at + delay);
    gif.finish();
    const bytes = gif.bytes().slice();
    gif = null;
    self.postMessage({ type: "done", bytes, frames }, [bytes.buffer]);
  }
};
