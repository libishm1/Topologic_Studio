/** The headless reader (tools/ifc-extract.mjs) and the page put the same IFC classes in the same groups. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

import { extract } from "../../../tools/ifc-extract.mjs";
import { buildLatticeGraph } from "./lattice.js";
import { classifyWalkableElement } from "./walkableFilter.js";

/** An IFC4 file of boxes: [class and its fields after the name, plan rectangle, bottom, height]. */
function ifc(boxes) {
  const lines = [
    "IFCCARTESIANPOINT((0.,0.,0.))", "IFCAXIS2PLACEMENT3D(#1,$,$)", "IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#2,$)",
    "IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)", "IFCUNITASSIGNMENT((#4))", "IFCPROJECT('0000000000000000000001',$,'P',$,$,$,$,(#3),#5)",
    "IFCLOCALPLACEMENT($,#2)", "IFCDIRECTION((0.,0.,1.))",
  ];
  const add = (line) => `#${lines.push(line)}`;
  boxes.forEach(([write, [x0, y0, x1, y1], z, height], k) => {
    const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map((p) => add(`IFCCARTESIANPOINT((${p.map((v) => v.toFixed(3)).join()}))`));
    const profile = add(`IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,${add(`IFCPOLYLINE((${[...corners, corners[0]].join()}))`)})`);
    const at = add(`IFCAXIS2PLACEMENT3D(${add(`IFCCARTESIANPOINT((0.,0.,${z.toFixed(3)}))`)},$,$)`);
    const body = add(`IFCSHAPEREPRESENTATION(#3,'Body','SweptSolid',(${add(`IFCEXTRUDEDAREASOLID(${profile},${at},#8,${height.toFixed(3)})`)}))`);
    add(write(`'00000000000000000000${String(k + 10)}'`, `#7,${add(`IFCPRODUCTDEFINITIONSHAPE($,$,(${body}))`)}`));
  });
  return `ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('t.ifc','2026-01-01T00:00:00',(''),(''),'','','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n${lines.map((l, i) => `#${i + 1}=${l};`).join("\n")}\nENDSEC;\nEND-ISO-10303-21;\n`;
}

async function read(text) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-classes-"));
  try {
    writeFileSync(path.join(dir, "t.ifc"), text);
    return await extract(path.join(dir, "t.ifc"));
  } finally {
    rmSync(dir, { recursive: true });
  }
}
const covering = (type) => (id, at) => `IFCCOVERING(${id},$,'C',$,$,${at},$,.${type}.)`;

test("the headless reader finds the floor in StandardCase and ElementedCase classes and in flooring coverings", async () => {
  const geo = await read(ifc([
    [(id, at) => `IFCSLABSTANDARDCASE(${id},$,'S',$,$,${at},$,.FLOOR.)`, [0, 0, 8, 6], -0.2, 0.2],
    [(id, at) => `IFCSLABELEMENTEDCASE(${id},$,'S',$,$,${at},$,.FLOOR.)`, [8, 0, 16, 6], -0.2, 0.2],
    [covering("FLOORING"), [16, 0, 24, 6], -0.05, 0.05],
    [(id, at) => `IFCPLATESTANDARDCASE(${id},$,'Deck',$,$,${at},$,.SHEET.)`, [24, 0, 32, 6], -0.02, 0.02],
    [(id, at) => `IFCWALLELEMENTEDCASE(${id},$,'W',$,$,${at},$,$)`, [0, -0.2, 32, 0], 0, 3],
    [(id, at) => `IFCDOORSTANDARDCASE(${id},$,'D',$,$,${at},$,2.1,0.9,$,$,$)`, [2, -0.2, 2.9, 0], 0, 2.1],
  ]));
  assert.deepEqual([geo.floors.length, geo.walls.length, geo.doors.length], [4, 1, 1]);
  const g = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
  // On all of them: the covering keeps the type that makes it a floor.
  const xs = geo.floors.find((m) => /COVERING/i.test(m.type)).positions.filter((_, k) => k % 3 === 0);
  const on = g.points.filter((x, k) => k % 3 === 0 && x > Math.min(...xs) && x < Math.max(...xs)).length;
  assert.ok(g.stats.nodes > 700 && on > 150, `${g.stats.nodes} nodes, ${on} on the covering`);
});

test("roofing laid on a terrace is a roof for the smoke and leaves the terrace its floor", async () => {
  assert.deepEqual(classifyWalkableElement({ type: "IFCCOVERING", predefinedType: "ROOFING" }), { walkable: false, bucket: "roof", landing: false, trueRoof: false });
  const terrace = [(id, at) => `IFCSLAB(${id},$,'Terrace',$,$,${at},$,.FLOOR.)`, [0, 0, 8, 6], -0.2, 0.2];
  const nodes = async (boxes) => {
    const geo = await read(ifc(boxes));
    return [buildLatticeGraph({ ...geo, roofMeshes: geo.roofs || [], upAxis: "y", spacing: 0.5, agentHeight: 0.75 }).stats.nodes, geo.roofs?.length ?? 0];
  };
  const [bare] = await nodes([terrace]);
  assert.deepEqual(await nodes([terrace, [covering("ROOFING"), [0, 0, 8, 6], 0, 0.12]]), [bare, 1]);
});
