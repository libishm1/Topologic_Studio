/**
 * How much of a door opens, and what the model leaves open about it.
 *
 * OverallWidth is the frame's, and the clear width worked out from it
 * (ifcSemantics.js clearWidth) holds only for a frame that its leaves fill.
 * Six kinds of door need more care, and each says so in its `kind`:
 * - "revolving": no wheelchair goes through one, and the codes count one as an
 *   exit only with a swinging door beside it;
 * - "drawn": the width in the file and the door drawn in the model disagree
 *   (width and height swapped, millimetres in a file in metres);
 * - "panel": a fixed panel beside the leaf, and the leaf's share not stated;
 * - "leaves": the file does not say how the door opens, and it is wide enough
 *   for a pair of leaves, of which the codes measure one;
 * - "wide": wider than its leaves can be, so part of the frame is fixed;
 * - "rolling": it rolls up, which the codes accept as an exit only in special cases.
 *
 * Two widths come out of it and are kept apart. `clear` is what one leaf surely
 * gives, for the codes and the wheelchair audit (null: cannot be told). `flow`
 * is the best estimate of what people walk through, for the queues at doors:
 * both leaves of a pair, one side of a revolving door.
 */
import { DOOR_LEAF, DOOR_LINING, pairOfLeaves } from "./ifcSemantics.js";

/** The widest frame (m) taken for one leaf where the file does not say how the door opens. */
export const ONE_LEAF = 1.25;
/** No side-hung leaf is wider than this (m; an estimate: 1.2 m is already a wide one). */
export const LEAF_WIDEST = 1.5;
/** The file's width may be this much (m) above the drawn door's: linings and casings are drawn or left out. */
const DRAWN_GAP = 0.2;
/** Drawn narrower than this (m), it is not a whole door; stated narrower than STATED_LEAST, it is a slip in the file. */
const DRAWN_LEAST = 0.5;
const STATED_LEAST = 0.4;
/** A swinging door this near (m) serves beside a revolving one (10 ft). */
export const BESIDE_M = 3.05;

/** The clauses behind the two kinds the codes treat apart. */
export const DOOR_CLAUSES = Object.freeze({
  revolving: "revolving doors: SBC 801-CR-2018 1010.1.4.1, IBC 2021 1010.3.1",
  rolling: "how an exit door opens: SBC 801-CR-2018 1010.1.2, IBC 2021 1010.1.2",
});

const swinging = (op) => !/SLIDING|FOLDING|ROLLING|REVOLVING/.test(op);
const operation = (door) => String(door?.operation || "").toUpperCase();

/**
 * One door, from its IFC record (ifcSemantics.js `doors`) and the width of the
 * door drawn (the graph's doors[].width; 0 where not measured).
 *
 * @returns {{kind: string|null, clear: number|null, frame: number|null, most: number|null,
 *           flow: number|null, stated: number|null, drawn: number, swapped: boolean}}
 *          `most`: no part of the door can be wider, so one under the limit fails whatever is in doubt
 */
export function doorReading(door, drawn = 0) {
  const op = operation(door);
  const over = door?.overallWidthM > 0 ? door.overallWidthM : null;
  const measured = drawn > 0 ? drawn : 0;
  const flow = door?.widthM > 0 ? door.widthM : null;
  const leaves = door?.leaves > 1 || pairOfLeaves(op) ? 2 : 1;
  const share = door?.leafShare > 0 ? door.leafShare : 1 / leaves;
  const say = (kind, more = {}) => ({ kind, clear: null, frame: over, most: over, flow, stated: over, drawn: measured, swapped: false, ...more });

  if (/REVOLVING/.test(op)) {
    const whole = over ?? (measured || null);
    return say("revolving", { frame: whole, most: whole, flow: whole ? Math.max(0, whole / 2 - DOOR_LINING) : null });
  }
  if (over !== null && measured >= DRAWN_LEAST && (over - measured > DRAWN_GAP || (over < STATED_LEAST && measured - over > DRAWN_GAP))) {
    const height = door.heightM > 0 ? door.heightM : 0;
    return say("drawn", {
      most: Math.max(over, measured),
      flow: Math.max(0, measured - 2 * DOOR_LINING - DOOR_LEAF),
      swapped: height > 0 && height < over && Math.abs(height - measured) < 0.3,
    });
  }
  if (over !== null) {
    const half = Math.max(0, over / 2 - DOOR_LINING - DOOR_LEAF);
    if (/SWING_FIXED/.test(op) || door.fixedPanel) {
      if (!door.shareStated) return say("panel", { flow: half });
    } else if (swinging(op)) {
      const unsaid = !op && leaves === 1;
      const widest = over * (unsaid ? (over > ONE_LEAF ? 0.5 : 1) : share);
      if (widest > LEAF_WIDEST && !door.shareStated) return say("wide", { flow: flow === null ? null : Math.min(flow, (unsaid ? 2 : leaves) * LEAF_WIDEST) });
      if (unsaid && over > ONE_LEAF) return say("leaves", { clear: half });
    }
    if (/ROLLING/.test(op)) return say("rolling", { clear: flow });
  }
  const clear = door?.leafM > 0 ? door.leafM : flow;
  return say(null, { clear, frame: over === null ? null : over * share });
}

/** The width people walk through (m) for the queues at doors; null where neither the file nor a revolving door's drawing gives one. */
export const doorFlowWidth = (door, drawn = 0) => (door ? doorReading(door, drawn).flow : null);

/** Whether another of `doors` (records with `at`: [a, b, height]) is a swinging door beside this revolving one. */
export const swingBeside = (door, doors) =>
  Boolean(door.at) &&
  doors.some((d) => d !== door && d.at && swinging(operation(d)) && Math.hypot(d.at[0] - door.at[0], d.at[1] - door.at[1]) <= BESIDE_M && Math.abs(d.at[2] - door.at[2]) < 0.5);

const m = (x) => `${x.toFixed(2)} m`;

/** Exit doors of one kind the check cannot settle, in words: how many, their sizes, and why. */
export function undecidedText(kind, readings) {
  const n = readings.length;
  const one = n === 1;
  const sizes = [...new Set(readings.map((r) => r.frame).filter((x) => x !== null).sort((a, b) => a - b).map(m))];
  const of = sizes.length ? ` of ${sizes.slice(0, 4).join(", ")}` : "";
  const least = [...new Set(readings.map((r) => r.clear).filter((x) => x !== null).map(m))].slice(0, 4).join(", ");
  const words = {
    revolving: () =>
      `${n} ${one ? "is a revolving door" : "are revolving doors"}${sizes.length ? ` (${sizes.join(", ")})` : ""}: the codes count one as an exit only with a swinging exit door beside it, within 3 m, and the model marks none`,
    drawn: () => {
      const pairs = [...new Set(readings.map((r) => `${m(r.stated)} wide in the file and ${m(r.drawn)} as drawn`))].slice(0, 3).join(", ");
      return `${n} ${one ? "is" : "are"} ${pairs}${readings.every((r) => r.swapped) ? `, so ${one ? "its" : "their"} width and height look swapped` : ""}`;
    },
    panel: () => `${n}${of} ${one ? "has" : "have"} a fixed panel beside the leaf, and the file does not say how wide the leaf is`,
    leaves: () => `${n}${of} ${one ? "does" : "do"} not say how ${one ? "it opens" : "they open"}: ${least} clear if ${one ? "it is a pair" : "they are pairs"} of leaves`,
    wide: () => `${n}${of} ${one ? "is" : "are"} too wide for the leaves, so part of the frame is fixed, and the file does not say how much opens`,
    rolling: () => `${n}${of} ${one ? "rolls" : "roll"} up, which the codes accept as an exit only in special cases`,
  };
  return `${words[kind]()} (cannot tell)`;
}

/** One such door for the wheelchair audit: what it is, and what is needed. Null for a door with a plain width, and for a roller door, wide enough when up. */
export function doorDoubt(reading) {
  const size = reading.frame !== null ? `${m(reading.frame)} door` : "door";
  const words = {
    revolving: "no way through for a wheelchair (2010 ADA 404.2.1)",
    drawn: reading.stated !== null ? `${m(reading.stated)} wide in the file, ${m(reading.drawn)} as drawn` : "",
    panel: `${size} with a fixed panel; its leaf's width is not in the file`,
    leaves: `${size}, how it opens is not in the file; ${reading.clear === null ? "" : m(reading.clear)} clear if it is a pair of leaves`,
    wide: `${size}, too wide for its leaves; how much of it opens is not in the file`,
  };
  return words[reading.kind] ? { kind: reading.kind, text: words[reading.kind] } : null;
}
