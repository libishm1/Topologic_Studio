import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  CORRIDOR_BOUNDARY,
  CORRIDOR_FLOW,
  DENSITY_READING_DEFAULT,
  PASSAGE_FLOW_CALIBRATED,
  passageCapacity,
  simulateCrowd,
} from "../../topologicpy-web-frontend/src/core/crowd.js";
import { buildM1Suite } from "./m1-geometries.mjs";
import {
  calibrateOnCaserne2006,
  evaluateBottleneckSeries,
  evaluateCorridor2009,
} from "./m1-calibrate-and-eval.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const bands = JSON.parse(readFileSync(path.join(HERE, "data", "m1-juelich-bands.json"), "utf8"));

test("crowd.js passageCapacity keeps SFPE defaults unchanged when opts are omitted", () => {
  const w = 1.2;
  assert.equal(passageCapacity(w), CORRIDOR_FLOW * (w - 2 * CORRIDOR_BOUNDARY));
  assert.equal(
    passageCapacity(w, false, PASSAGE_FLOW_CALIBRATED),
    PASSAGE_FLOW_CALIBRATED.corridorFlow * (w - 2 * PASSAGE_FLOW_CALIBRATED.corridorBoundary),
  );
});

test("Stage M1 Caserne 2006 calibration selects PASSAGE_FLOW_CALIBRATED and reaches 13/13 in band", () => {
  const suite = buildM1Suite();
  const cal = calibrateOnCaserne2006(suite, bands, { quick: true });
  assert.equal(cal.chosenPassage.corridorFlow, PASSAGE_FLOW_CALIBRATED.corridorFlow);
  assert.equal(cal.chosenPassage.corridorBoundary, PASSAGE_FLOW_CALIBRATED.corridorBoundary);
  assert.deepEqual(
    {
      centre: cal.chosenReading.centre,
      radius: cal.chosenReading.radius,
      area: cal.chosenReading.area,
      floor: cal.chosenReading.floor,
    },
    DENSITY_READING_DEFAULT,
  );

  const caserneCal = evaluateBottleneckSeries(
    suite.caserne2006,
    bands.bottlenecks.caserne2006.runs,
    { passageFlow: "calibrated", densityReading: null },
    { seeds: [1] },
  );
  assert.equal(caserneCal.inBand, 13);
  assert.equal(caserneCal.pass, true);
  assert.ok(caserneCal.rmsRelErrorPct < 10);

  // Defaults remain off and unchanged.
  const caserneDef = evaluateBottleneckSeries(
    suite.caserne2006.slice(0, 2),
    bands.bottlenecks.caserne2006.runs,
    { passageFlow: false, densityReading: null },
    { seeds: [1] },
  );
  assert.equal(caserneDef.inBand, 0);
});

test("Stage M1 held-out HERMES 2009 and Corridor 2009 evaluators report exact pass/fail honestly", () => {
  const suite = buildM1Suite();
  const hermesCal = evaluateBottleneckSeries(
    suite.hermes2009,
    bands.bottlenecks.hermes2009.runs,
    { passageFlow: "calibrated", densityReading: null },
    { seeds: [1] },
  );
  assert.equal(hermesCal.total, 5);
  assert.equal(hermesCal.pass, false);
  for (const r of hermesCal.runs) {
    assert.ok(r.modelJs > 1.5 && r.modelJs < 2.3, `unexpected HERMES Js for ${r.run}: ${r.modelJs}`);
  }

  const corr = evaluateCorridor2009(
    bands,
    { passageFlow: "calibrated", densityReading: null },
    { widths: [1.8, 2.4], lengthM: 40.0, tStart: 4.0, tEnd: 10.0, tStep: 2.0, seeds: [1], densities: [0.5, 1.5, 2.5, 3.0] },
  );
  assert.ok(corr.totalSamples > 20);
  assert.equal(corr.byDataset.open2009.pass, false);
  assert.equal(corr.byDataset.closed2009.pass, false);

  // Confirm passageFlow cache invalidates cleanly when options change on the same graph.
  const g = suite.caserne2006[1];
  const rSfpe = simulateCrowd(g.graph, {
    exits: g.exits,
    groups: [{ nodes: g.startNodes, count: 60, start: [0, 0] }],
    doorWidths: g.doorWidths,
    passageWidths: g.passageWidths,
    passageFlow: true,
    choice: "nearest",
    seed: 1,
    horizon: 300,
  });
  const rCal = simulateCrowd(g.graph, {
    exits: g.exits,
    groups: [{ nodes: g.startNodes, count: 60, start: [0, 0] }],
    doorWidths: g.doorWidths,
    passageWidths: g.passageWidths,
    passageFlow: "calibrated",
    choice: "nearest",
    seed: 1,
    horizon: 300,
  });
  assert.ok(rCal.lastOut < rSfpe.lastOut - 10, `calibrated passageFlow should drain faster than SFPE (${rCal.lastOut} vs ${rSfpe.lastOut})`);
});
