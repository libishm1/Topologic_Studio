/**
 * Why a plan with the forecast found no way out, and how many places the fire
 * leaves no safe time. Every place closes at the forecast's end, so a walk that
 * is only longer than the forecast, or an exit in another part of the building,
 * otherwise reads as the fire's doing. The words are in planWords.js.
 */
import { earliestArrival } from "./forecast.js";
import { escapeDeadlines } from "./deadline.js";

/**
 * Null when a route was found leaving at `depart`; else "connection" (no walk
 * at all), "forecast" (it ends before the walk does) or "fire".
 * @returns {null | {why: "fire" | "forecast" | "connection", arrival: number | null}}
 *   arrival: when the walk would end, s after ignition (for "forecast")
 */
export function whyNoRoute(graph, start, depart, { exits, forecast, speed = 1.2, blocked = null }) {
  const search = (closes) => earliestArrival(graph, start, depart, { exits, closes, speed, blocked });
  if (search(forecast.closes).exit >= 0) return null;
  if (search(new Float64Array(graph.nodes.length / 3).fill(Infinity)).exit < 0) return { why: "connection", arrival: null };
  const past = search(forecast.untenable);
  return past.exit >= 0 ? { why: "forecast", arrival: past.arrive[past.exit] } : { why: "fire", arrival: null };
}

/**
 * How many places of a deadline map have no safe time to leave because of the
 * fire: with it they must leave sooner than the forecast's end alone asks. Not
 * those whose walk is only longer than the forecast, or that reach no exit.
 */
export function placesTooLate(graph, deadline, { exits, forecast, speed = 1.2, blocked = null }) {
  const by = (untenable) => escapeDeadlines(graph, { exits, untenable, speed, blocked });
  const free = by(new Float64Array(graph.nodes.length / 3).fill(forecast.horizon));
  const fire = by(forecast.closes);
  let count = 0;
  for (let v = 0; v < free.length; v += 1) if (deadline[v] === -Infinity && free[v] >= 0 && fire[v] < free[v]) count += 1;
  return count;
}
