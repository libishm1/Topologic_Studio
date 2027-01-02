/**
 * Colouring the drawn grid by its places. A place has about eight link ends,
 * and working its colour out at each of them, with a look-up of its value,
 * took most of the time of a step of a fire's playback: here each place is
 * coloured once and its colour is copied to its link ends.
 */

/**
 * @param {Float32Array} colors      the grid's vertex colours, 6 per link
 * @param {ArrayLike<number>} edges  place pairs
 * @param {Float32Array} own         each place's own colour, 3 per place, kept where `colourOf` gives none
 * @param {(place: number) => ({r: number, g: number, b: number}|null)} colourOf
 */
export function paintPlaces(colors, edges, own, colourOf) {
  const places = own.slice();
  for (let v = 0, o = 0; o < places.length; v += 1, o += 3) {
    const c = colourOf(v);
    if (!c) continue;
    places[o] = c.r;
    places[o + 1] = c.g;
    places[o + 2] = c.b;
  }
  for (let k = 0, o = 0; k < edges.length; k += 1, o += 3) {
    const p = edges[k] * 3;
    colors[o] = places[p];
    colors[o + 1] = places[p + 1];
    colors[o + 2] = places[p + 2];
  }
}

/** A fire step's array shows a place from here up, °C: 1 °C over the 20 °C every fire model starts at. */
const WARM = 21;

/** Whether a fire step's temperatures, one per place, hold anything to draw. */
export function anyWarm(temperatures) {
  for (let v = 0; v < temperatures.length; v += 1) if (temperatures[v] > WARM) return true;
  return false;
}

/** The temperature of a place, undefined where it is not warm, from a fire step's array or a Map; `cents`: to the hundredth. */
export function temperatureOf(temperatures, { cents = false } = {}) {
  if (!ArrayBuffer.isView(temperatures)) return (v) => temperatures.get(v);
  return (v) => {
    const t = temperatures[v];
    if (!(t > WARM)) return undefined;
    return cents ? Math.round(t * 100) / 100 : t;
  };
}

/** The warm places of a fire step's array as a Map, place to °C. */
export function warmPlaces(temperatures, options) {
  const at = temperatureOf(temperatures, options);
  const out = new Map();
  for (let v = 0; v < temperatures.length; v += 1) {
    const t = at(v);
    if (t !== undefined) out.set(v, t);
  }
  return out;
}
