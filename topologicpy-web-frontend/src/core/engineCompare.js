/** Two costs this close (m, or weighted metres) are one length: the graph's places are kept in single precision. */
const SAME_LENGTH = 1e-3;

/**
 * What the engine comparison (/api/ifc/path/compare) shows. On a square grid
 * many shortest routes tie, so two exact engines often walk different ways of
 * one length: that is agreement, not a difference.
 *
 * @returns {{agree: boolean, sameLength: boolean, text: string, rows: Array<[string, string]>}}
 */
export function comparisonFacts(result) {
  const delta = Number.isFinite(result.cost_delta) ? result.cost_delta : null;
  const sameLength = result.equal_cost ?? (delta !== null && delta <= SAME_LENGTH);
  const agree = Boolean(result.same_route || sameLength);
  const text = result.same_route
    ? "Both engines returned the same route."
    : sameLength
      ? "Both engines found a shortest route of the same length, by different ways: on a square grid several tie."
      : delta !== null
        ? `The engines disagree: their routes differ in cost by ${delta.toFixed(3)}.`
        : "At least one engine found no route.";
  const ms = (x) => `${x.toFixed(1)} ms`;
  return {
    agree,
    sameLength,
    text,
    rows: [
      ["Same length", sameLength ? "yes" : "no"],
      ["Same route", result.same_route ? "yes" : "no"],
      ["Cost delta", delta !== null ? delta.toFixed(4) : "n/a"],
      ["Fast", ms(result.fast_ms)],
      ["TopologicPy", ms(result.topologicpy_ms)],
      ...(result.topologicpy_build_ms > 0 ? [["TopologicPy graph, built once", ms(result.topologicpy_build_ms)]] : []),
    ],
  };
}
