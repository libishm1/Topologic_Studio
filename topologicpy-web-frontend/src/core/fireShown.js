/**
 * The fire on screen as it was run: the heat map figure, the TopologicPy file
 * and the people read these, not the marker and the settings as they stand now,
 * nor the last PlumeGraph run when a fire of another model has been played
 * since. App.jsx keeps `fire` ({model, step, started: {settings, fire}, zone})
 * and each PlumeGraph run ({frames, graph, result, made: {settings, fire}}).
 */

/** Whether a fire model id is one of the PlumeGraph solver's two. */
export const isPlumeGraph = (model) => model === "flamescapes" || model === "flamescapes-embers";

/** The PlumeGraph run whose frames are on screen, on the graph with these nodes; null for a fire of another model. */
export function runShown(fire, run, nodes) {
  return isPlumeGraph(fire?.model) && run?.frames?.length && nodes && run.graph?.nodes === nodes ? run : null;
}

/** The frame of `run` the fire's step shows. */
export const frameShown = (fire, run) => run.frames[Math.min(Math.max(fire.step || 0, 0), run.frames.length - 1)];

/** The time of the fire's step, s after ignition; null for a graph fire, which has no clock of its own. */
export function shownTime(fire, run) {
  if (run) return frameShown(fire, run).time;
  return fire?.model === "zone" && fire.zone?.frameSeconds > 0 ? fire.step * fire.zone.frameSeconds : null;
}

/** What a run or the fire on screen was started with, {settings, fire (its place)}; `now` where nothing was kept. */
export const startedWith = (fire, run, now) => run?.made ?? fire?.started ?? now;
