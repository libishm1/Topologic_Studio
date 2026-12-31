/**
 * Group excluded spaces (from `outdoorSpaces`) by their actual reason so UI
 * notices never call attic/low-headroom voids or service shafts "outside the
 * building" (e.g. KIT 402/403 Dachboden, Vienna Schacht).
 *
 * @param {Array<{id?, name?: string|null, why?: string}>} spaces
 * @returns {{ parts: string[], hasOutside: boolean }}
 */
export function describeExcludedSpaces(spaces) {
  if (!spaces?.length) return { parts: [], hasOutside: false };
  const outside = [];
  const attics = [];
  const shafts = [];
  const voids = [];
  const other = [];
  for (const s of spaces) {
    const why = String(s?.why || "");
    if (why.startsWith("named as a void")) voids.push(s);
    else if (why.startsWith("inaccessible attic") || why.startsWith("low-headroom")) attics.push(s);
    else if (why.startsWith("service shaft")) shafts.push(s);
    else if (why.startsWith("outside the building")) outside.push(s);
    else other.push(s);
  }
  const sampleNames = (list) => [...new Set(list.map((s) => s.name).filter(Boolean))].slice(0, 3).join(", ");
  const phrase = (list, singular, plural) => {
    const label = sampleNames(list);
    return `${list.length} ${list.length === 1 ? singular : plural}${label ? ` (${label})` : ""}`;
  };
  const parts = [];
  if (outside.length) parts.push(phrase(outside, "space outside the building that no door opens onto", "spaces outside the building that no door opens onto"));
  if (attics.length) parts.push(phrase(attics, "inaccessible attic or low-headroom void", "inaccessible attic or low-headroom voids"));
  if (shafts.length) parts.push(phrase(shafts, "service shaft or plenum", "service shafts or plenums"));
  if (voids.length) parts.push(phrase(voids, "void", "voids"));
  if (other.length) parts.push(phrase(other, "non-walkable space", "non-walkable spaces"));
  return { parts, hasOutside: outside.length > 0 };
}
