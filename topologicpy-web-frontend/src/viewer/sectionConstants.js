/** A plan is cut this far above the floor, as in an architectural plan. */
export const SECTION_ABOVE_FLOOR = 1.2;

/**
 * The storey cut at one of the levels (ascending): its height, and the lowest
 * floor it cuts away, null over the top storey. Not simply the next level: a
 * floor less than 1.2 m up is still in view, and the smoke and sprinklers over
 * both would be cut at it.
 */
export function storeyCut(levels, index) {
  const height = levels[index] + SECTION_ABOVE_FLOOR;
  return { height, nextFloor: levels.find((floor) => floor > height) ?? null };
}
