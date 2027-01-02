/** What Fit frames: the building, where something in the file lies far away from it. */
import { Box3, Vector3 } from "three";

const diagonal = (box) => box.getSize(new Vector3()).length();

/**
 * The box round a building's meshes (its walls, floors, stairs, doors and
 * obstacles), without the few left far from the rest: a mesh farther from
 * their middle than 5 times where nine in ten lie, and than 50 m, is not part
 * of it. Null without meshes.
 */
export function buildingBox(meshes) {
  const boxes = (meshes || []).filter((m) => m?.positions?.length).map((m) => new Box3().setFromArray(m.positions));
  if (!boxes.length) return null;
  const centres = boxes.map((b) => b.getCenter(new Vector3()));
  const middle = (k) => centres.map((c) => c[k]).sort((a, b) => a - b)[centres.length >> 1];
  const at = new Vector3(middle("x"), middle("y"), middle("z"));
  const away = centres.map((c) => c.distanceTo(at));
  const reach = Math.max(50, 5 * away.slice().sort((a, b) => a - b)[Math.floor(0.9 * (away.length - 1))]);
  const out = new Box3();
  boxes.forEach((b, i) => away[i] <= reach && out.union(b));
  return out;
}

/** The building's box where the whole model reaches ten times as far, else the whole model's. */
export function framedBox(whole, building) {
  return whole && building && diagonal(building) < 0.1 * diagonal(whole) ? building.clone() : whole;
}

/** How far, m, the model reaches past what is framed; null when all of it is. */
export function pastFrame(whole, framed) {
  if (!whole || framed.equals(whole)) return null;
  return Math.max(...["x", "y", "z"].flatMap((k) => [framed.min[k] - whole.min[k], whole.max[k] - framed.max[k]]));
}
