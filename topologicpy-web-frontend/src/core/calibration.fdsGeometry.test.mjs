/**
 * tools/calibration/lib/fds.mjs solidBoxes on NIST FSE 2008's ISO room (ISOHept26, as fse.json keeps its
 * FDS geometry): the room keeps its floor. The FDS input opens mesh 2's y = 0 face below the room
 * (z -0.3 to 0); before 2026-11-30 that vent was cut along +y under the whole room, which opened the room's
 * floor to a channel out to the open boundary. The vent over the roof (y = 1, z 2.5 to 4.9) still opens.
 * Run with npm test, or alone:
 *   node --test src/core/calibration.fdsGeometry.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { solidBoxes } from "../../../tools/calibration/lib/fds.mjs";

const FSE = JSON.parse(readFileSync(new URL("../../../tools/calibration/data/fse.json", import.meta.url), "utf8"));
const geo = FSE.tests.find((t) => t.id === "ISOHept26").geometry;
const within = ([x, y, z], b) => x > b[0] && x < b[1] && y > b[2] && y < b[3] && z > b[4] && z < b[5];
const solidAt = (S, p) => S.boxes.some((b) => within(p, b));
const openedAt = (S, p) => S.openings.some((b) => within(p, b));

for (const h of [0.2, 0.27, 0.34]) {
  test(`the ISO room keeps its floor on ${h} m cells`, () => {
    const S = solidBoxes(geo, h);
    // Under the room (FDS x 0 to 2.4, y 0 to 3.6, floor at z 0): solid, and no opening runs there.
    for (const p of [[0.2, 0.2, -0.15], [1.2, 1.8, -0.15], [2.2, 3.4, -0.15]]) {
      assert.ok(solidAt(S, p), `solid under the room at ${p}`);
      assert.ok(!openedAt(S, p), `no opening under the room at ${p}`);
    }
  });

  test(`the vent over the roof still opens on ${h} m cells`, () => {
    const S = solidBoxes(geo, h);
    assert.ok(openedAt(S, [1.2, 2.0, 3.5]), "the roof vent's opening over the room");
    assert.ok(!solidAt(S, [1.2, 2.0, 3.5]), "open air over the roof");
  });
}
