/** A second model's height, its move and its map system (federation.js): placed heights, not the files' own. */
import { test } from "node:test";
import assert from "node:assert/strict";

import { IDENTITY, alignment, federationCheck, matchStoreys, sameSystem } from "./federation.js";

const site = { origin: [0, 0, 0], xAxis: [1, 0, 0], zAxis: [0, 0, 1] };
const file = (name, { up = 0, low = 0, top = 6, east = 0, storeys = [["Level 1", 0], ["Level 2", 3]], map = null } = {}) => ({
  name,
  semantics: { lengthScale: 1, storeys: storeys.map(([n, z]) => ({ name: n, elevation: z + up })), frame: { site, trueNorth: null, map } },
  box: { min: [east, low + up, 0], max: [east + 30, top + up, 12] },
});
const arch = file("Arch.ifc");
const map = (crs, height = 0, eastings = 565000) => ({ crs, eastings, northings: 5930000, height, xAxisAbscissa: 1, xAxisOrdinate: 0, scale: 1 });

test("a second model one storey or 100 m too high is not called aligned, and its move is the storeys' height", () => {
  assert.equal(federationCheck(arch, file("MEP.ifc")).status, "aligned");
  const storey = federationCheck(arch, file("MEP.ifc", { up: 3 }));
  assert.deepEqual([storey.status, storey.offset], ["check", [0, -3, 0]]);
  const far = federationCheck(arch, file("MEP.ifc", { up: 100 }));
  assert.deepEqual([far.status, far.offset], ["offset", [0, -100, 0]]);
});

test("sprinklers at the right height keep it when only the plan is off, and a moved model stays at check", () => {
  const heads = file("Sprinklers.ifc", { low: 2.75, east: 200 });
  const off = federationCheck(arch, heads);
  assert.deepEqual([off.status, off.offset], ["offset", [-200, 0, 0]]);
  const there = federationCheck(arch, file("Sprinklers.ifc", { low: 2.75 }), { moved: off.offset });
  assert.deepEqual([there.status, there.offset], ["check", null]);
});

test("a foundation or a roof model, or a pipe under the site, is not told to move", () => {
  const foundation = federationCheck(arch, file("Foundation.ifc", { low: -2, top: 0, storeys: [["FDN", -1.2]] }));
  assert.deepEqual([foundation.status, foundation.offset], ["check", null]);
  const roof = federationCheck(arch, file("Roof.ifc", { low: 3, storeys: [["Level 2", 3], ["Roof", 6]] }));
  assert.deepEqual([roof.status, roof.offset], ["aligned", null]);
  assert.equal(federationCheck(arch, file("Pipes.ifc", { low: -3, top: 0.1, storeys: [] })).offset, null);
  // A slab level just over each floor: laid 0.3 m higher the second model would meet more of them, but no more of its own storeys.
  const slabs = [["GF", 0], ["GF slab", 0.3], ["GF finish", 0.6], ["1F", 3]].map(([name, elevation]) => ({ name, elevation }));
  assert.equal(matchStoreys(slabs, [{ name: "A", elevation: 0 }, { name: "B", elevation: 3 }]).better, null);
  // Numbered another way: Level 1 is the first floor, not the ground floor.
  assert.equal(matchStoreys([{ name: "Level 0", elevation: 0 }, { name: "Level 1", elevation: 3 }], [{ name: "Level 1", elevation: 0 }, { name: "Level 2", elevation: 3 }]).better, null);
});

test("a first model without storeys is said to have none, and the second is not blamed", () => {
  const bare = federationCheck(file("Arch.ifc", { storeys: [] }), file("MEP.ifc"));
  assert.equal(bare.status, "aligned");
  assert.match(bare.checks.find((c) => c.id === "storeys").text, /first model has no storeys/);
});

test("without names that agree, a better height is offered as a maybe", () => {
  const text = (names) => federationCheck(arch, file("MEP.ifc", { up: 3, storeys: names.map((n, k) => [n, 3 * k]) })).checks.find((c) => c.id === "storeys").text;
  assert.match(text(["Level 1", "Level 2"]), /It looks 3\.00 m too high: moved down, 2 would match/);
  assert.match(text(["00", "01"]), /It may be 3\.00 m too high/);
});

test("a model that only counts other storeys is not told to move: a basement the first does not list, other names", () => {
  const four = file("Arch.ifc", { top: 9.3, storeys: [["EG", 0], ["1. OG", 3], ["2. OG", 6], ["Dach", 9]] });
  const names = ["U1", "E0", "E1", "E2"].map((n, k) => [n, 3 * k - 3]);
  const mep = federationCheck(four, file("MEP.ifc", { low: -3, top: 9, storeys: names }));
  assert.deepEqual([mep.status, mep.offset], ["aligned", null]);
  assert.match(mep.checks.find((c) => c.id === "storeys").text, /3 of 4 storeys match by height.*U1 lies outside/);
  // The same model one storey too low: now its box says so as well.
  const low = federationCheck(four, file("MEP.ifc", { low: 0, top: 9, up: -3, storeys: names.map(([n, z]) => [n, z + 3]) }));
  assert.deepEqual([low.status, low.offset], ["check", [0, 3, 0]]);
});

test("storeys are compared where the map conversions put them", () => {
  const a = file("A.ifc", { map: map("EPSG:25832") });
  const place = (b) => federationCheck(a, b, alignment(a.semantics, b.semantics));
  const high = file("B.ifc", { map: map("EPSG:25832", 3) });
  high.box = file("B.ifc", { up: 3 }).box;
  assert.deepEqual([place(high).status, place(high).offset], ["check", [0, -3, 0]]);
  const same = file("B.ifc", { up: -100, map: map("EPSG:25832", 100) });
  same.box = a.box;
  assert.equal(place(same).status, "aligned");
});

test("map conversions in two systems, at 0, 0 or in degrees are not used, and the check says so", () => {
  const how = (p, q) => alignment(file("A", { map: p }).semantics, file("B", { map: q }).semantics);
  assert.equal(how(map("EPSG:25832"), map("urn:ogc:def:crs:EPSG::25832")).how, "map conversions");
  assert.equal(how(map("EPSG:25832"), map("ETRS89 / UTM zone 32N")).how, "map conversions");
  const nought = { ...map("EPSG:3857", 0, 0), northings: 0 };
  for (const [p, q, words] of [[map("EPSG:25832"), map("EPSG:25833"), /different coordinate systems/], [nought, map("EPSG:25832"), /at 0, 0 or in degrees/], [map("EPSG:4326", 0, 10), map("EPSG:4326", 0, 10), /Neither has a usable/]]) {
    const { how: by, relative } = how(p, q);
    assert.deepEqual([by, relative], ["placements", [...IDENTITY]]);
    assert.match(federationCheck(file("A", { map: p }), file("B", { map: q }), { how: by, relative }).checks.find((c) => c.id === "map").text, words);
  }
  assert.ok(sameSystem(map(null), map("EPSG:25832")), "a missing name is not a difference");
  for (const name of ["urn:ogc:def:crs:EPSG:8.9:25832", "EPSG:25832 - ETRS89 / UTM 32N", "EPSG:25832+7837", "25832"]) assert.ok(sameSystem(map(name), map("EPSG:25832")), name);
  assert.ok(!sameSystem(map("ETRS89 / UTM zone 32N (zE-N)"), map("EPSG:25832")), "its eastings start with 32");
});

test("a site's own grid may start at one of the models", () => {
  const at = (eastings, northings) => ({ ...map("Site grid", 0, eastings), northings });
  const { how, relative } = alignment(file("A", { map: at(0, 0) }).semantics, file("B", { map: at(12.5, 40) }).semantics);
  assert.deepEqual([how, relative[12], relative[13]], ["map conversions", 12.5, 40]);
  assert.equal(alignment(file("A", { map: at(0, 0) }).semantics, file("B", { map: at(565000, 5930000) }).semantics).how, "placements");
});

test("a tower's storeys are compared in no time", () => {
  const tower = (up) => Array.from({ length: 120 }, (_, k) => ({ name: `Level ${k + 1}`, elevation: 3.2 * k + up, declared: 3.2 * k + up }));
  const start = performance.now();
  const { better, reached } = matchStoreys(tower(0), tower(3.2));
  assert.equal(reached, 119);
  assert.deepEqual([better.reached, better.names, Math.round(better.up * 100)], [120, 120, -320]);
  assert.ok(performance.now() - start < 1000, `${Math.round(performance.now() - start)} ms`);
});
