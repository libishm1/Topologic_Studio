// Run with: node --test src/core/suppressionFromIfc.test.mjs
// Extinguishers, sprinkler heads, fans and wall materials as an IFC names them,
// and the attempt to put a fire out past the building's walls.
import assert from "node:assert/strict";
import { test } from "node:test";

import { CATEGORY_PATTERNS } from "../viewer/categories.js";
import { attempt, extinguisherRecords, placementCheck, siteOf } from "./extinguishers.js";
import { ifcSemantics } from "./ifcSemantics.js";
import { collectSmokeExhaustDevices, resolveSmokeExhaustPlan, smokeExhaustCardLine } from "./smokeControl.js";
import { sprinklersFromIfc } from "./sprinklers.js";
import { wallMaterialForName } from "./wallMaterials.js";

// ------------------------------------------------------------------ the attempt

/** Two rooms on a 0.5 m lattice with a wall between columns `wall` and `wall + 1`, open at rows `door`. */
function twoRooms({ nx = 41, nz = 21, s = 0.5, wall = 20, door = [9, 11] } = {}) {
  const id = (i, j) => i + nx * j;
  const nodes = [], edges = [], blocked = [];
  for (let j = 0; j < nz; j += 1) for (let i = 0; i < nx; i += 1) nodes.push(i * s, 0.75, j * s);
  const through = (j) => j >= door[0] && j <= door[1];
  for (let j = 0; j < nz; j += 1) {
    for (let i = 0; i < nx; i += 1) {
      for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
        const p = i + di, q = j + dj;
        if (p >= nx || q < 0 || q >= nz) continue;
        edges.push(id(i, j), id(p, q));
        blocked.push(i === wall && p === wall + 1 && !(through(j) && through(q)) ? 1 : 0);
      }
    }
  }
  const x = (wall + 0.5) * s;
  const lines = [[x, -s, x, (door[0] - 0.5) * s], [x, (door[1] + 0.5) * s, x, nz * s]];
  const sections = [{ key: 8, segs: Float64Array.from(lines.flat()), owners: Int32Array.of(0, 1) }];
  return { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), blocked: Uint8Array.from(blocked), kinds: new Uint8Array(nx * nz), upAxis: "y", agentHeight: 0.75, spacing: s, id, sections };
}

test("the attack place sees the fire past the walls, and with no walls known the attempt cannot tell", () => {
  const g = twoRooms();
  // The fire just past the wall, far from the door; the person and the unit 1.5 m from it in the next room.
  const base = { graph: g, fireNode: g.id(22, 1), startNode: g.id(19, 1), sites: [g.id(19, 1)], tGo: 30, unit: "abc-2.3", hrrAt: () => 30 };
  const a = attempt(base);
  assert.equal(a.outcome, "success");
  assert.ok(a.attack.position[0] > 10.25, `in the fire's room, not at x ${a.attack.position[0]}`);
  assert.ok(a.times.toAttack > 5, `round through the door (${a.times.toAttack.toFixed(1)} s)`);
  // The walls switched off, or none on the graph: no pass on a guess.
  for (const more of [{ useWalls: false }, { graph: { ...g, sections: [], _straight: undefined } }]) {
    const b = attempt({ ...base, ...more });
    assert.equal(b.outcome, "cannot tell");
    assert.deepEqual(b.reasons.map((r) => r.id), ["sight"]);
  }
  // A fire no place in reach sees, shut in by walls: not put out, and why.
  const box = [[10.4, 0.1, 11.6, 0.1], [11.6, 0.1, 11.6, 0.9], [11.6, 0.9, 10.4, 0.9], [10.4, 0.9, 10.4, 0.1]];
  const shut = { ...g, _straight: undefined, sections: [{ key: 8, segs: Float64Array.from([...g.sections[0].segs, ...box.flat()]), owners: Int32Array.of(0, 1, 2, 2, 2, 2) }] };
  const c = attempt({ ...base, graph: shut });
  assert.equal(c.outcome, "failure");
  assert.match(c.reasons[0].text, /sees the fire past the walls/);
});

// ------------------------------------------------------------------ extinguishers by name

const read = (...names) => extinguisherRecords(names.map((name, itemId) => ({ itemId, name })));

test("a carbon dioxide or BC powder unit named without a rating counts for no class A rule", () => {
  const g = twoRooms({ nx: 21, wall: 10 });
  const check = (name) => placementCheck(g, read(name).map((r) => siteOf(r, g.id(3, 10))), { levels: [0] });
  for (const name of ["Extinguisher - C02:Red", "BC powder extinguisher 6 kg"]) {
    const c = check(name);
    assert.equal(c.status, "fail", name);
    assert.match(c.storeys[0].checks.find((k) => k.id === "travel").text, /no extinguisher rated for class A/);
  }
  const powder = check("Powder extinguisher 6 kg");
  assert.equal(powder.storeys[0].checks.find((k) => k.id === "travel").status, "pass", "a powder of unknown kind is not ruled out");
  assert.equal(powder.status, "cannot tell");
});

test("American ratings without hyphens are American, European ones European, and a room number is no rating", () => {
  const rating = (name) => read(`Fire Extinguisher ${name}`)[0].rating;
  const cases = [
    ["2A:10B:C", "UL", 2, 10], ["4A:80B:C", "UL", 4, 80], ["3A-40BC", "UL", 3, 40], ["2A10BC", "UL", 2, 10], ["Type 2A:10B:C", "UL", 2, 10], ["10B:C", "UL", 0, 10],
    ["2-A:10-B:C", "UL", 2, 10], ["34A 183B C", "EN", 34, 183], ["55B", "EN", 0, 55], ["13A 113B", "EN", 13, 113], ["Room 12A 21A 113B", "EN", 21, 113],
  ];
  for (const [name, system, A, B] of cases) {
    const r = rating(name);
    assert.deepEqual([r?.system, r?.A, r?.B], [system, A, B], name);
  }
  for (const name of ["Room 12A", "Room 13A", "Room 2A", "Level 1B", "2A"]) assert.equal(rating(name), null, name);
});

test("signs, symbols and brackets are no extinguishers, a unit with a bracket is, and Spanish and Italian names are read", () => {
  const out = ["Fire Extinguisher Sign", "Signage - Fire Extinguisher", "Hinweisschild Feuerlöscher", "Brandschutzzeichen Feuerlöscher", "Panneau extincteur", "Fire Extinguisher Symbol", "Fire Extinguisher Bracket", "Fire Extinguisher Cabinet Sign"];
  assert.deepEqual([...read(...out)].map((r) => r.name), []);
  assert.equal(read(...out).excluded.length, out.length);
  for (const e of read(...out).excluded) assert.match(e.reason, /sign, symbol or bracket/);
  const units = ["Fire Extinguisher with wall bracket", "Designer Fire Extinguisher", "Fire Extinguisher Cabinet", "Extintor CO2 5 kg", "Estintore a polvere 6 kg"];
  assert.deepEqual([...read(...units)].map((r) => r.name), units);
  assert.deepEqual(read(...units).slice(3).map((r) => r.agent), ["co2", "powder"]);
  // File names join words with a line or a capital letter.
  const joined = ["Fire_Extinguisher_Sign", "FireExtinguisherSign", "Fire_Extinguisher_Wall_Bracket", "Fire Extinguisher Sticker", "Bracket for Fire Extinguisher ABC 6 kg", "Wandhalter Feuerlöscher 6 kg", "Fire Extinguisher Sign 2A:10B:C"];
  assert.deepEqual([...read(...joined)].map((r) => r.name), []);
  // A unit that hangs on a bracket says so, or gives its rating, agent or charge.
  const hung = ["Fire Extinguisher - Bracket Mounted", "Fire Extinguisher on Wall Bracket", "M_Fire Extinguisher:2A:10B:C Wall Bracket:12345", "Feuerlöscher 6 kg Pulver, Wandhalter", "Brannslukker med skilt", "Brandsläckare med skylt", "Fire Extinguisher - UL Label"];
  assert.deepEqual([...read(...hung)].map((r) => r.name), hung);
  // The viewer looks for IFC4's own class for them.
  assert.ok(Object.values(CATEGORY_PATTERNS).some((re) => re.test("IFCFIRESUPPRESSIONTERMINAL")));
});

// ------------------------------------------------------------------ values in the IFC

const W = {
  IFCRELDEFINESBYPROPERTIES: 1, IFCRELDEFINESBYTYPE: 2, IFCRELSPACEBOUNDARY: 3, IFCDOOR: 4, IFCSLAB: 5, IFCUNITASSIGNMENT: 6, IFCBUILDINGSTOREY: 7,
  IFCFAN: 20, IFCFANTYPE: 21, IFCFLOWMOVINGDEVICE: 22, IFCDAMPER: 23, IFCDAMPERTYPE: 24, IFCFLOWCONTROLLER: 25, IFCAIRTERMINAL: 26, IFCAIRTERMINALTYPE: 27,
  IFCFLOWTERMINAL: 28, IFCFIRESUPPRESSIONTERMINAL: 29, IFCFIRESUPPRESSIONTERMINALTYPE: 30,
};
const ref = (id) => ({ type: 5, value: id });
const E = (value) => ({ type: 3, value });
const label = (value) => ({ type: 1, name: "IFCLABEL", value });

/**
 * A file of elements of one class, each {name, sets, typeSets}: sets as
 * {set name: {property: value or [value, unit line]}}, on the element or its type.
 */
function file(ifcClass, elements, units = {}) {
  const lines = {}, byType = { [ifcClass]: [], 1: [], 2: [] };
  let next = 1000;
  const add = (line) => ((lines[(next += 1)] = line), next);
  for (const [id, line] of Object.entries(units)) lines[id] = line;
  const sets = (list) =>
    Object.entries(list || {}).map(([name, props]) =>
      add({
        Name: label(name),
        HasProperties: Object.entries(props).map(([key, v]) => {
          const [value, unit] = Array.isArray(v) ? v : [v, null];
          return ref(add({ Name: label(key), NominalValue: value === null ? null : { type: 4, name: "IFCREAL", value }, ...(unit ? { Unit: ref(unit) } : {}) }));
        }),
      }),
    );
  for (const e of elements) {
    const id = add({ type: ifcClass, Name: label(e.name), PredefinedType: E(e.kind || "NOTDEFINED") });
    byType[ifcClass].push(id);
    for (const s of sets(e.sets)) byType[1].push(add({ RelatedObjects: [ref(id)], RelatingPropertyDefinition: ref(s) }));
    if (e.typeSets) byType[2].push(add({ RelatedObjects: [ref(id)], RelatingType: ref(add({ type: W.IFCFANTYPE, Name: label("Type"), HasPropertySets: sets(e.typeSets).map(ref) })) }));
  }
  const api = {
    GetLineIDsWithType: (_m, t) => ({ size: () => (byType[t] || []).length, get: (i) => byType[t][i] }),
    GetLine: (_m, id) => lines[id],
    GetModelSchema: () => "IFC4",
  };
  return ifcSemantics(api, 0, W);
}

// Litres a second and degrees Fahrenheit, as an IFC writes them.
const UNITS = {
  10: { UnitType: E("VOLUMETRICFLOWRATEUNIT"), Elements: [ref(11), ref(12)] },
  11: { Unit: ref(13), Exponent: 1 },
  12: { Unit: ref(14), Exponent: -1 },
  13: { UnitType: E("VOLUMEUNIT"), Name: label("litre"), ConversionFactor: ref(15) },
  14: { UnitType: E("TIMEUNIT"), Name: E("SECOND"), Prefix: null },
  15: { ValueComponent: { type: 4, value: 0.001 }, UnitComponent: ref(16) },
  16: { UnitType: E("VOLUMEUNIT"), Name: E("CUBIC_METRE"), Prefix: null },
  20: { UnitType: E("THERMODYNAMICTEMPERATUREUNIT"), Name: label("FAHRENHEIT"), ConversionFactor: ref(21) },
  21: { ValueComponent: { type: 4, value: 0.5556 }, UnitComponent: ref(22) },
  22: { UnitType: E("THERMODYNAMICTEMPERATUREUNIT"), Name: E("KELVIN"), Prefix: null },
};

test("a fan's flow and a sprinkler's temperature in their own unit are read in it, not in the project's", () => {
  const flow = (v) => ({ Pset_FanTypeCommon: { NominalAirFlowRate: v } });
  const { fans } = file(W.IFCFAN, [{ name: "Fan 1", sets: flow([1500, 10]) }, { name: "Fan 2", sets: flow(2) }], UNITS).smokeControl;
  assert.ok(Math.abs(fans[0].nominalAirFlowM3s - 1.5) < 1e-9, `1500 L/s is 1.5 m³/s, not ${fans[0].nominalAirFlowM3s}`);
  assert.equal(fans[1].nominalAirFlowM3s, 2, "with no unit of its own, the project's");
  const at = (v) => ({ Pset_FireSuppressionTerminalTypeSprinkler: { ActivationTemperature: v } });
  const heads = file(W.IFCFIRESUPPRESSIONTERMINAL, [{ name: "Head 1", kind: "SPRINKLER", sets: at([155, 20]) }, { name: "Head 2", kind: "SPRINKLER", sets: at(341.15) }], UNITS).sprinklers;
  assert.ok(Math.abs(heads[0].activationC - 68.333) < 0.01, `155 °F is 68.3 °C, not ${heads[0].activationC}`);
  assert.ok(Math.abs(heads[1].activationC - 68) < 0.01);
});

test("a fan its file says is no smoke extract is never run as one, and the card says when none is marked", () => {
  const set = (value) => ({ Pset_Fan: { "Smoke Extract": value } });
  const semantics = file(W.IFCFAN, [
    { name: "Supply 1", sets: set(false) },
    { name: "Supply 2", sets: set("Nein") },
    { name: "Supply 3", sets: { "Smoke control": { "Smoke extract": "F" } } },
    { name: "Supply 4", sets: set(false), typeSets: set(true) },
    { name: "Fan 5", sets: set(null) },
    { name: "Fan 6", sets: set(true) },
    { name: "Fan 7", typeSets: set("Yes") },
  ]);
  const fans = semantics.smokeControl.fans;
  assert.deepEqual(fans.map((f) => f.smokeExtract), [false, false, false, false, false, true, true]);
  assert.deepEqual(fans.map((f) => Boolean(f.notSmokeExtract)), [true, true, true, true, false, false, false]);
  assert.deepEqual(collectSmokeExhaustDevices(semantics).map((d) => d.name), ["Fan 6", "Fan 7"]);
  // None marked: the ones the file does not rule out, and the card says so.
  const unmarked = { smokeControl: { fans: [fans[0], { ...fans[4], nominalAirFlowM3s: 1500 }], smokeDampers: [], smokeTerminals: [] } };
  const devices = collectSmokeExhaustDevices(unmarked);
  assert.deepEqual(devices.map((d) => d.name), ["Fan 5"]);
  assert.deepEqual(collectSmokeExhaustDevices({ smokeControl: { fans: [fans[0]] } }), []);
  const card = smokeExhaustCardLine(resolveSmokeExhaustPlan(devices, new Map(devices.map((d) => [d.key, [0, 0, 0]])), { enabled: true }).summary);
  assert.match(card, /marks no fan as smoke extract/);
  assert.match(card, /1500 m3\/s, which is very large: check its unit/);
});

test("a mauve bulb is a 182 °C head, and a black one says it stands for no one temperature", () => {
  const bulb = (v) => ({ Pset_FireSuppressionTerminalTypeSprinkler: { BulbLiquidColour: v } });
  const list = file(W.IFCFIRESUPPRESSIONTERMINAL, ["MAUVE", "RED", "BLACK", "NOTKNOWN"].map((c) => ({ name: `Head ${c}`, kind: "SPRINKLER", sets: bulb(c) }))).sprinklers;
  assert.deepEqual(list.map((h) => h.activationC), [182, 68, null, null]);
  const heads = sprinklersFromIfc(list, new Map(list.map((h, k) => [h.id, [k * 3, 2.5, 0]])));
  assert.deepEqual(heads.map((h) => [h.activationC, h.provenance.activationC]), [[182, "ifc"], [68, "ifc"], [68, "default"], [68, "default"]]);
  assert.match(heads.notes.join("; "), /the bulb colour black \(1 head\) does not say one temperature: 68 °C taken/);
});

test("material names are read as words: fibreglass is wool, insulating glass is glass, an installation layer is neither", () => {
  const cases = {
    mineralWool: ["Fiberglass Batt", "Fibre-glass quilt", "Isolierglaswolle", "Glaswolle", "Dämmung"],
    glass: ["Isolierglas", "Isolierverglasung", "Insulating glass", "Glass"],
    gypsum: ["Gypsum sheathing, fiberglass faced"],
    concrete: ["Concrete, glass fibre reinforced", "Fibercement board", "Stahlbeton"],
    steel: ["Edelstahl", "Konstruksjonsstål", "Stål S355", "Cast iron"],
    softwood: ["Naaldhout", "Houten balk"],
  };
  for (const [key, names] of Object.entries(cases)) for (const name of names) assert.equal(wallMaterialForName(name), key, name);
  for (const name of ["Installationsebene", "Installation layer", "Environmental barrier", "Without finish", "Reinforcement"]) assert.equal(wallMaterialForName(name), null, name);
});
