/**
 * What the view draws of the sprinklers and of the suppression systems' rooms
 * (ViewerManager.setSprinklers, setSystemRooms): their switches decide, for
 * the laid-out plan and for a run's frames alike. `on` is the switch with a
 * Flamescapes model chosen, the only fire they act in.
 *
 * A frame of a run made with sprinklers drew its heads and spray whatever the
 * switch said, so once it was turned off they came back at the next repaint
 * (a change of what the graph shows, a replay) and stayed through every later
 * run, which drew none of its own (the user's report of 2026-11-12, "the
 * sprinklers stayed on when I turned it off"). The rooms a run floods or
 * foams were drawn the same way.
 */

/**
 * A run's sprinklers and suppression systems so far, for its card: the count
 * after one more frame, from the count before it. The same step serves a run
 * being computed and a kept run played again, so the card reads the same both
 * times. Null for what the run was made without.
 */
export function suppressionSoFar(payload, before, frame) {
  const { sprinklers: s, systems: y } = payload;
  return {
    sprinklers: s
      ? {
          heads: s.heads.length,
          source: s.source,
          mode: s.mode,
          openOn: s.openOn,
          open: frame.sprinklers?.open.length ?? 0,
          first: before?.sprinklers?.first ?? frame.sprinklers?.opened[0]?.time ?? null,
          water: frame.sprinklers?.water ?? 0,
        }
      : null,
    systems: y
      ? {
          rooms: y.rooms.length,
          detected: (before?.systems?.detected ?? 0) + (frame.systems?.detected.length ?? 0),
          discharged: frame.systems?.discharged.length ?? 0,
        }
      : null,
  };
}

/** The same over a kept run's frames; nothing for frames that hold no reading (an FDS replay's). */
export function suppressionOf(payload, frames) {
  const has = (key) => frames.some((f) => f[key]);
  const from = { sprinklers: has("sprinklers") ? payload.sprinklers : null, systems: has("systems") ? payload.systems : null };
  return frames.reduce((before, frame) => suppressionSoFar(from, before, frame), { sprinklers: null, systems: null });
}

/** The heads to draw, open by `frame` of `run` when one is on screen, else the plan's, shut; null for none. */
export function sprinklerDrawing({ on, plan = null, run = null, frame = null }) {
  if (!on) return null;
  if (run?.sprinklerPoints?.length && frame) return { points: run.sprinklerPoints, open: new Set(frame.sprinklers?.open || []), drops: run.sprinklerDrops ?? null };
  const heads = plan?.heads;
  return heads?.length ? { points: heads.map((h) => h.position), open: null, drops: null } : null;
}

/** The rooms with a clean-agent or foam system to draw, discharged by `frame` of `run`, else the plan's; null for none. */
export function systemsDrawing({ on, plan = null, run = null, frame = null }) {
  if (!on) return null;
  if (run?.systemRooms?.length && frame) return { rooms: run.systemRooms, discharged: new Set(frame.systems?.discharged || []), units: run.systemUnits ?? null };
  return plan?.special?.length ? { rooms: plan.special, discharged: null, units: plan.units ?? null } : null;
}
