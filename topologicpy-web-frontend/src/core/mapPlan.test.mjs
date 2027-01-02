/** Room plans in map coordinates, and a plan written out and read again (lod1.js). */
import { test } from "node:test";
import assert from "node:assert/strict";

import { buildLatticeGraph } from "./lattice.js";
import { lod1ToEgressGeometry, lod1ToGeoJSON, parseGeoJSONPlan } from "./lod1.js";
import { frameChange, viewerToIfc } from "./topologicExport.js";

const mm = (v) => Math.round(v * 1000) / 1000;
/** Two offices and a corridor over two floors, turned and moved, written to the millimetre as a GIS does. */
function plan(east, north, degrees = 0) {
  const c = Math.cos((degrees * Math.PI) / 180), s = Math.sin((degrees * Math.PI) / 180);
  const at = (x, y) => [mm(c * x - s * y + east), mm(s * x + c * y + north)];
  const room = (id, level, x0, y0, x1, y1) => ({ type: "Feature", properties: { id, name: id, level }, geometry: { type: "Polygon", coordinates: [[at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1), at(x0, y0)]] } });
  const point = (x, y, properties) => ({ type: "Feature", properties, geometry: { type: "Point", coordinates: at(x, y) } });
  return {
    type: "FeatureCollection",
    properties: { levels: [{ id: "0", ffl: 0, height: 3 }, { id: "1", ffl: 3, height: 3 }] },
    features: [room("A", "0", 0, 0, 10, 6), room("S", "0", 10, 0, 13, 6), room("C", "0", 0, 6, 13, 8), room("A1", "1", 0, 0, 10, 6), room("S1", "1", 10, 0, 13, 6), point(10, 1, { level: "0", kind: "door", width: 0.9 }), point(11.5, 6, { level: "0", kind: "door", width: 0.9 }), point(13, 7, { level: "0", kind: "exit", width: 1 }), point(11.5, 3, { level: "0", kind: "stair" }), point(10, 1, { level: "1", kind: "door", width: 0.9 })],
  };
}

/** The graph's open links by node, with their lengths. */
function adjacency(g) {
  const adj = Array.from({ length: g.points.length / 3 }, () => []);
  const dist = (a, b) => Math.hypot(...[0, 1, 2].map((k) => g.points[a * 3 + k] - g.points[b * 3 + k]));
  for (let e = 0; e < g.edges.length / 2; e += 1) {
    if (g.blocked?.[e]) continue;
    const [a, b] = [g.edges[e * 2], g.edges[e * 2 + 1]];
    adj[a].push(b);
    adj[b].push(a);
  }
  return { adj, dist };
}
function shortest(adj, dist, from, to) {
  const d = new Array(adj.length).fill(Infinity), left = new Set([from]);
  d[from] = 0;
  while (left.size) {
    const v = [...left].reduce((a, b) => (d[b] < d[a] ? b : a));
    left.delete(v);
    if (v === to) break;
    for (const w of adj[v]) if (d[v] + dist(v, w) < d[w] - 1e-9) {
      d[w] = d[v] + dist(v, w);
      left.add(w);
    }
  }
  return d[to];
}

test("a plan in map coordinates gives the walls of the same plan at zero, and says how far it was moved", () => {
  for (const degrees of [0, 17]) {
    const home = lod1ToEgressGeometry(parseGeoJSONPlan(plan(0, 0, degrees)));
    assert.deepEqual(home.coordination, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    for (const [e, n] of [[121000, 487000], [565000, 5930000], [-8238000, 4970000]]) {
      const g = lod1ToEgressGeometry(parseGeoJSONPlan(plan(e, n, degrees)));
      assert.equal(g.walls.length, home.walls.length, `${degrees} degrees at ${e}, ${n}: a shared wall is one wall`);
      const [dx, dz] = [g.coordination[12], g.coordination[14]];
      assert.ok(Number.isInteger(dx) && Number.isInteger(dz));
      g.walls.forEach((w, i) => {
        const h = home.walls[i];
        w.positions.forEach((v, k) => assert.ok(Math.abs(v - [dx + e, 0, dz - n][k % 3] - h.positions[k]) < 0.003, "to the plan's own millimetres"));
      });
    }
  }
});

test("a plan in map coordinates is walked as at zero, never through a wall, and leaves the app where it was drawn", () => {
  const walks = (east, north) => {
    const drawn = parseGeoJSONPlan(plan(east, north));
    const geo = lod1ToEgressGeometry(drawn);
    const g = buildLatticeGraph({ ...geo, storeys: geo.semantics.storeys, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
    const back = viewerToIfc(g.points, frameChange(geo.coordination, "y", 0.75)), n = g.points.length / 3;
    const near = (x, y, z) => {
      let best = -1, d = Infinity;
      for (let v = 0; v < n; v += 1) {
        const e = Math.hypot(back[v * 3] - east - x, back[v * 3 + 1] - north - y, 3 * (back[v * 3 + 2] - z));
        if (e < d) [best, d] = [v, e];
      }
      assert.ok(d < 0.5, `a place at ${x}, ${y}, ${z}, ${d.toFixed(2)} m off`);
      return best;
    };
    const { adj, dist } = adjacency(g);
    const out = near(12.6, 7, 0);
    return [shortest(adj, dist, near(2, 3, 0), out), shortest(adj, dist, near(2, 3, 3), out)];
  };
  const home = walks(0, 0);
  assert.ok(home.every(Number.isFinite) && home[0] > 14, `the office's way out goes round by both doors: ${home}`);
  for (const [e, n] of [[565000, 5930000], [-8238000, 4970000]]) walks(e, n).forEach((v, k) => assert.ok(Math.abs(v - home[k]) < 0.6, `at ${e}, ${n}: ${v} m, not ${home[k]}`));
});

test("a plan in degrees, or in two systems at once, says so first", () => {
  const degrees = plan(0, 0);
  for (const f of degrees.features) {
    const at = ([x, y]) => [9.1 + x / 70000, 52.4 + y / 111000];
    f.geometry.coordinates = f.geometry.type === "Point" ? at(f.geometry.coordinates) : f.geometry.coordinates.map((r) => r.map(at));
  }
  assert.match(parseGeoJSONPlan(degrees).meta.warnings[0], /in degrees/);
  // Metres near zero, but with no storey given: not degrees.
  const lost = plan(0, 0);
  for (const f of lost.features) delete f.properties.level;
  assert.ok(!parseGeoJSONPlan(lost).meta.warnings.some((w) => /degrees/.test(w)));
  const mixed = plan(565000, 5930000);
  mixed.features[2] = plan(0, 0).features[2];
  assert.match(parseGeoJSONPlan(mixed).meta.warnings[0], /5930 km wide/);
  // A plan in millimetres is as wide, and has no room in other coordinates.
  const scaled = (k) => {
    const p = plan(0, 0);
    for (const f of p.features) f.geometry.coordinates = f.geometry.type === "Point" ? f.geometry.coordinates.map((v) => v * k) : f.geometry.coordinates.map((r) => r.map((q) => q.map((v) => v * k)));
    return p;
  };
  assert.match(parseGeoJSONPlan(scaled(1000)).meta.warnings[0], /13 km wide.*not metres/);
  // A house of 7 m in millimetres, whose smallest room is still over 1 km long.
  assert.match(parseGeoJSONPlan(scaled(500)).meta.warnings[0], /7 km wide.*not metres/);
  assert.deepEqual(parseGeoJSONPlan(scaled(30)).meta.warnings, [], "halls of 90 m and more are metres");
  assert.deepEqual(parseGeoJSONPlan(plan(565000, 5930000)).meta.warnings, []);
});

test("a stair's outline survives writing the plan and reading it again", () => {
  const p = plan(0, 0);
  p.properties.levels.push({ id: "2", ffl: 6, height: 3 });
  p.features.push({ ...p.features[4], properties: { id: "S2", name: "S2", level: "2" } });
  p.features[8] = { type: "Feature", properties: { level: "0", kind: "stair", levels: ["0", "1", "2"] }, geometry: { type: "LineString", coordinates: [[11.5, 1.5], [11.5, 4.5]] } };
  const first = parseGeoJSONPlan(p), again = parseGeoJSONPlan(JSON.parse(JSON.stringify(lod1ToGeoJSON(first))));
  assert.equal(first.links.length, 2);
  assert.deepEqual(again.links.map((l) => l.footprint), first.links.map((l) => l.footprint));
  // And where a table tool has written the list as text.
  const text = lod1ToGeoJSON(first);
  for (const f of text.features) if (f.properties.footprint) f.properties.footprint = JSON.stringify(f.properties.footprint);
  assert.deepEqual(parseGeoJSONPlan(text).links.map((l) => l.footprint), first.links.map((l) => l.footprint));
});

/** The plan with a third storey and one stair line through all three, whose box is 1.2 m wide. */
function threeStoreys(east, north) {
  const p = plan(east, north);
  p.properties.levels.push({ id: "2", ffl: 6, height: 3 });
  p.features.push({ ...p.features[4], properties: { id: "S2", name: "S2", level: "2" } });
  p.features[8] = { type: "Feature", properties: { level: "0", kind: "stair", levels: ["0", "1", "2"] }, geometry: { type: "LineString", coordinates: [[mm(10.8 + east), mm(2 + north)], [mm(12.2 + east), mm(2 + north)]] } };
  return p;
}

test("a stair is laid the same way in map coordinates, value for value", () => {
  const home = lod1ToEgressGeometry(parseGeoJSONPlan(threeStoreys(0, 0)));
  for (const [e, n] of [[565000, 5930000], [-8238000, 4970000]]) {
    const g = lod1ToEgressGeometry(parseGeoJSONPlan(threeStoreys(e, n)));
    assert.deepEqual(g.stairs.map((m) => [...m.positions]), home.stairs.map((m) => [...m.positions]), `at ${e}, ${n}`);
  }
});

test("a stair moved in another tool does not keep the outline of its old place", () => {
  const first = parseGeoJSONPlan(threeStoreys(0, 0));
  // A GIS that puts the plan on the map moves what is drawn, and leaves the properties as they were.
  const onMap = JSON.parse(JSON.stringify(lod1ToGeoJSON(first)));
  const to = (c) => (typeof c[0] === "number" ? [c[0] + 565000, c[1] + 5930000] : c.map(to));
  for (const f of onMap.features) f.geometry.coordinates = to(f.geometry.coordinates);
  const moved = parseGeoJSONPlan(onMap);
  assert.deepEqual(moved.links.map((l) => l.footprint), [null, null]);
  assert.equal(moved.meta.warnings.filter((w) => /outline/.test(w)).length, 2);
  // One stair drawn as a line keeps the box round its line.
  const line = plan(0, 0);
  line.features[8] = { type: "Feature", properties: { level: "0", kind: "stair", footprint: [[1, 1], [3, 1], [3, 5], [1, 5]] }, geometry: { type: "LineString", coordinates: [[11.5, 1.5], [11.5, 4.5]] } };
  assert.deepEqual(parseGeoJSONPlan(line).links[0].footprint, [[10.9, 0.9], [12.1, 0.9], [12.1, 5.1], [10.9, 5.1]]);
});
