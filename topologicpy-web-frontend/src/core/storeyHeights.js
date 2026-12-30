/**
 * The storeys' heights as the walkable rules and the names use them.
 *
 * A storey says its height twice: by its placement and by its Elevation. Some
 * files place every storey at 0 and state the heights in Elevation only, and
 * then every storey was read at one height and all floor above it dropped.
 * Where the placements do not differ, the stated heights are used; where a
 * file gives neither, no height is known and the answer is empty, so no floor
 * is dropped for being at the wrong one.
 *
 * @param {Array<{elevation: number, declared: number|null}>} storeys  ifcSemantics' storeys
 * @param {number} shift   added to each height (the model's coordination shift)
 * @returns {Array<object>} the storeys, `elevation` in the shifted frame
 */
export function storeysAt(storeys, shift = 0) {
  const list = (storeys || []).filter((s) => Number.isFinite(s?.elevation));
  const spread = (values) => Math.max(...values) - Math.min(...values);
  let height = (s) => s.elevation;
  if (list.length > 1 && !(spread(list.map((s) => s.elevation)) > 0.5)) {
    const stated = list.map((s) => s.declared).filter(Number.isFinite);
    if (stated.length < list.length) return stated.length ? list.filter((s) => Number.isFinite(s.declared)).map((s) => ({ ...s, elevation: s.declared + shift })) : [];
    if (spread(stated) > 0.5) height = (s) => s.declared;
  }
  return list.map((s) => ({ ...s, elevation: height(s) + shift }));
}
