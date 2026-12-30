/**
 * What the page says when people were still on their way at the end of the
 * fire run (core/crowd.js, `afterFire`): the fire then stands as it was, which
 * a longer run may not bear out. Empty when everyone was out by then, or with
 * no fire. On its own so the page need not load the crowd to say it.
 */
export function afterFireText(result) {
  const n = result?.afterFire;
  if (!(n > 0)) return "";
  return `The fire run ended at ${Math.round(result.fireEnds)} s, with ${n.toLocaleString("en")} ${n === 1 ? "person" : "people"} still on the way out. From then on the fire is held as it stood, so this may look safer than it is; a longer fire run would show.`;
}
