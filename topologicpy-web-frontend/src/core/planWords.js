/**
 * Why a plan found no way out (core/noRoute.js), in the words of
 * the plan card, its status line and the toast: only the fire makes it "too
 * late"; a forecast that is too short and a start with no walk to an exit are
 * said as such.
 */
const s = (x) => `${Math.round(x)} s`;

export function noRouteText(result) {
  const { noRoute, horizon } = result;
  if (noRoute?.why === "forecast")
    return {
      heading: "Cannot tell: the forecast is too short",
      leave: "not known",
      text: `The walk out would end at ${s(Math.ceil(noRoute.arrival))} and the forecast ends at ${s(horizon)}. Run a longer fire and plan again.`,
    };
  if (noRoute?.why === "connection")
    return { heading: "No way to an exit, with or without the fire", leave: "no way out", text: "The start and the exits are in separate parts of the walkable graph: a door, a stair or a lift between them is missing, or the lifts are switched off." };
  return { heading: "No safe route within the forecast", leave: "too late", text: "No route reaches an exit before the fire closes it." };
}
