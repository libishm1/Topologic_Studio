/**
 * Targeted unit tests for Stage M1 reduced Julich data
 * (tools/validation/data/m1-juelich-bands.json) and matching crowd.js
 * geometries (tools/validation/m1-geometries.mjs). Fast (~0.2 s), zero sweeps.
 *
 *   node --test tools/validation/m1-geometries.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildM1Suite } from "./m1-geometries.mjs";
import { simulateCrowd } from "../../topologicpy-web-frontend/src/core/crowd.js";
import { csr } from "../../topologicpy-web-frontend/src/core/route.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const bands = JSON.parse(readFileSync(path.join(HERE, "data", "m1-juelich-bands.json"), "utf8"));

function allReachExits(graph, exits, starts) {
  const n = graph.nodes.length / 3;
  const { indptr, neighbours } = csr(graph);
  const vis = new Uint8Array(n);
  const q = [...exits];
  for (const e of exits) vis[e] = 1;
  for (let h = 0; h < q.length; h += 1) {
    const u = q[h];
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const v = neighbours[k];
      if (!vis[v]) (vis[v] = 1), q.push(v);
    }
  }
  return starts.every((s) => vis[s] === 1);
}

test("m1-juelich-bands.json carries CC BY 4.0 notice, DOIs, SHA-256 manifests and valid bands", () => {
  assert.match(bands.license, /CC BY 4\.0/);
  assert.equal(bands.bottlenecks.caserne2006.doi, "10.34735/ped.2006.2");
  assert.equal(bands.bottlenecks.caserne2006.role, "calibration");
  assert.equal(bands.bottlenecks.caserne2006.runs.length, 13);
  assert.equal(bands.bottlenecks.hermes2009.doi, "10.34735/ped.2009.6");
  assert.equal(bands.bottlenecks.hermes2009.role, "held-out");
  assert.equal(bands.bottlenecks.hermes2009.runs.length, 5);
  assert.equal(bands.corridors.open2009.doi, "10.34735/ped.2009.14");
  assert.equal(bands.corridors.closed2009.doi, "10.34735/ped.2009.13");

  // Manifest SHA-256 digests present on all four datasets
  for (const m of [
    bands.bottlenecks.caserne2006.manifest,
    bands.bottlenecks.hermes2009.manifest,
    bands.corridors.open2009.manifest,
    bands.corridors.closed2009.manifest,
  ]) {
    assert.ok(m && m.files.length >= 2);
    for (const f of m.files) assert.match(f.sha256, /^[0-9a-f]{64}$/);
  }

  // Bottleneck bands bracket measured specific flow cleanly
  for (const r of [...bands.bottlenecks.caserne2006.runs, ...bands.bottlenecks.hermes2009.runs]) {
    assert.ok(r.specificFlow > 1.0 && r.specificFlow < 3.5, `${r.run} Js=${r.specificFlow}`);
    assert.ok(r.band10to90[0] < r.specificFlow && r.specificFlow < r.band10to90[1], `${r.run} band ${r.band10to90}`);
  }

  // Corridor open2009 speed falls monotonically from low density (0.25-0.5) to dense (2.75-3.0)
  const openBins = bands.corridors.open2009.bins.filter((b) => b.densityRange[1] <= 3.0);
  assert.equal(openBins.length, 12);
  assert.ok(openBins[1].median > 1.3 && openBins[openBins.length - 1].median < 0.5);
  for (let i = 2; i < openBins.length; i += 1) {
    assert.ok(openBins[i].median <= openBins[i - 1].median + 0.05, `open2009 non-increasing at ${openBins[i].densityMid}`);
  }
});

test("buildM1Suite matches every Julich run width, has connected paths, and runs crowd.js cleanly", () => {
  const suite = buildM1Suite();
  assert.equal(suite.caserne2006.length, 13);
  assert.equal(suite.hermes2009.length, 5);
  assert.equal(suite.corridor2009.length, 5);

  const caserneIds = new Set(bands.bottlenecks.caserne2006.runs.map((r) => r.run));
  for (const g of suite.caserne2006) {
    assert.ok(caserneIds.has(g.id), `caserne id ${g.id}`);
    assert.ok(g.throatNodes.length > 0);
    assert.ok(allReachExits(g.graph, g.exits, g.startNodes), `${g.id} connected`);
    for (const v of g.throatNodes) assert.ok(Math.abs(g.passageWidths[v] - g.widthM) < 1e-5);
  }
  const hermesIds = new Set(bands.bottlenecks.hermes2009.runs.map((r) => r.run));
  for (const g of suite.hermes2009) {
    assert.ok(hermesIds.has(g.id), `hermes id ${g.id}`);
    assert.ok(allReachExits(g.graph, g.exits, g.startNodes), `${g.id} connected`);
    for (const v of g.throatNodes) assert.ok(Math.abs(g.passageWidths[v] - g.widthM) < 1e-5);
  }
  for (const g of suite.corridor2009) {
    assert.ok(g.graph.nodes.length / 3 >= 50);
    assert.ok(allReachExits(g.graph, g.exits, [0]), `${g.id} connected`);
  }

  // Single fast smoke check (20 people on b120) proving crowd.js executes the geometry cleanly without tuning.
  const b120 = suite.caserne2006.find((g) => g.id === "b120");
  const out = simulateCrowd(b120.graph, {
    exits: b120.exits,
    doorWidths: b120.doorWidths,
    passageWidths: b120.passageWidths,
    passageFlow: true,
    maxPeople: 20,
    occupantArea: 1.0,
    seed: 1,
  });
  assert.equal(out.people, 20);
  assert.equal(out.inside, 0);
  assert.ok(out.lastOut > 5 && Number.isFinite(out.lastOut));
});
