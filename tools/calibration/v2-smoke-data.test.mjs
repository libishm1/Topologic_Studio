/**
 * Targeted checks on the Stage V smoke datasets translated in
 * tools/calibration/validation-data.mjs (fm-datacenter, hasenheide, faa-cargo):
 * schema, licences and SHA-256 provenance, positive measurements, voxelisation
 * at 0.27 and 0.34 m, burner placement, and sensor connectivity.
 * Zero solver steps are run here (about 1 s total).
 *
 *   node --test tools/calibration/v2-smoke-data.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { burnerBase, deviceCell, gridFor } from "./lib/fds.mjs";
import { LAB, PLAN, SERIES } from "./validation-suite.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const load = (name) => JSON.parse(readFileSync(path.join(HERE, "data", `${name}.json`), "utf8"));

function connectedFrom(G, startCell) {
  const { nx, ny, nz, cells } = G.grid;
  const vis = new Uint8Array(cells);
  const q = [startCell];
  vis[startCell] = 1;
  for (let h = 0; h < q.length; h += 1) {
    const c = q[h];
    const i = c % nx, rest = (c - i) / nx, j = rest % ny, k = (rest - j) / ny;
    if (i > 0 && !G.solid[c - 1] && !vis[c - 1]) (vis[c - 1] = 1), q.push(c - 1);
    if (i + 1 < nx && !G.solid[c + 1] && !vis[c + 1]) (vis[c + 1] = 1), q.push(c + 1);
    if (j > 0 && !G.solid[c - nx] && !vis[c - nx]) (vis[c - nx] = 1), q.push(c - nx);
    if (j + 1 < ny && !G.solid[c + nx] && !vis[c + nx]) (vis[c + nx] = 1), q.push(c + nx);
    if (k > 0 && !G.solid[c - nx * ny] && !vis[c - nx * ny]) (vis[c - nx * ny] = 1), q.push(c - nx * ny);
    if (k + 1 < nz && !G.solid[c + nx * ny] && !vis[c + nx * ny]) (vis[c + nx * ny] = 1), q.push(c + nx * ny);
  }
  return vis;
}

test("Stage V datasets are wired into validation-suite PLAN, SERIES and LAB", () => {
  for (const ds of ["fm-datacenter", "hasenheide", "faa-cargo"]) {
    assert.ok(PLAN[ds], `${ds} missing from PLAN`);
    assert.ok(SERIES[ds], `${ds} missing from SERIES`);
    assert.ok(LAB[ds], `${ds} missing from LAB`);
  }
  assert.notEqual(LAB["fm-datacenter"], LAB.nistnrc);
  assert.notEqual(LAB.hasenheide, LAB.nistnrc);
  assert.notEqual(LAB["faa-cargo"], LAB.nistnrc);
});

test("fm-datacenter.json: 4 propylene runs, NIST notice, metric=mean, voxelised sensors connected", () => {
  const doc = load("fm-datacenter");
  assert.equal(doc.dataset, "fm-datacenter");
  assert.match(doc.notice, /National Institute of Standards and Technology/i);
  assert.equal(doc.tests.length, 4);
  assert.ok(doc.leftOut.some((s) => /FM_Datacenter_Low_Cable_SF/.test(s)));
  assert.ok(doc.openChoices.some((s) => /CRAC|VOLUME_FLOW/i.test(s)));
  assert.ok(doc.sources.length >= 9);
  for (const s of doc.sources) assert.match(s.sha256, /^[0-9a-f]{64}$/);
  for (const T of doc.tests) {
    assert.ok(T.burner.peakW > 10000 && T.burner.peakW < 15000, `${T.id} peakW=${T.burner.peakW}`);
    assert.deepEqual(T.windows.smoke, [200, 1000]);
    assert.ok(T.points.length >= 2);
    for (const p of T.points) {
      assert.equal(p.quantity, "smoke");
      assert.equal(p.metric, "mean");
      const vals = T.measured.points[p.id].filter((v) => v != null);
      assert.ok(vals.length > 100, `${T.id}/${p.id} series`);
      assert.ok(Math.max(...vals) > 0.5, `${T.id}/${p.id} positive obscuration`);
    }
  }
  // Check voxelisation and burner/sensor connectivity on 0.27 and 0.34 m for SF and HA layouts.
  for (const T of [doc.tests[0], doc.tests[2]]) {
    for (const h of [0.27, 0.34]) {
      const G = gridFor(T.geometry, h);
      const base = burnerBase(G, T.burner);
      assert.ok(base.cells.length > 0, `${T.id}@${h} burner open`);
      const vis = connectedFrom(G, base.cells[0].c);
      for (const p of T.points) {
        const dc = deviceCell(G, p.x, p.y, p.z, (c) => !!vis[c]);
        assert.ok(dc, `${T.id}@${h} sensor ${p.id} connected`);
      }
    }
  }
});

test("hasenheide.json: 14 heptane runs, CC BY 4.0 notice, 40 valid 2.3 m LEM paths, voxelised", () => {
  const doc = load("hasenheide");
  assert.equal(doc.dataset, "hasenheide");
  assert.match(doc.notice, /CC BY 4\.0/);
  assert.match(doc.notice, /10\.5281\/zenodo\.24054120/);
  assert.match(doc.heldOut, /held out/i);
  assert.equal(doc.tests.length, 14);
  for (const s of doc.sources) assert.match(s.sha256, /^[0-9a-f]{64}$/);
  let totalPoints = 0;
  for (const T of doc.tests) {
    assert.equal(T.geometry.holes.length, 3, `${T.id} keeps 3 interior doors only`);
    assert.ok(T.leakage?.zones?.length === 1 && Math.abs(T.leakage.zones[0].area_m2 - 0.035) < 1e-6);
    assert.ok(T.burner.peakW > 20000 && T.burner.peakW < 70000, `${T.id} peakW=${T.burner.peakW}`);
    const expectPts = T.id === "Hep_220_S1_R1" || T.id === "Hep_220_S1_R4" ? 2 : 3;
    assert.equal(T.points.length, expectPts, `${T.id} valid 2.3 m LEM channels`);
    totalPoints += T.points.length;
    for (const p of T.points) {
      assert.equal(p.quantity, "smoke");
      assert.equal(p.path.length, 2);
      const vals = T.measured.points[p.id].filter((v) => v != null);
      const peak = Math.max(...vals);
      assert.ok(peak >= 14 && peak <= 75, `${T.id}/${p.id} peak=${peak}`);
    }
  }
  assert.equal(totalPoints, 40);
  // Check voxelisation and connectivity for both 160 mm and 220 mm pan layouts.
  for (const T of [doc.tests[0], doc.tests[10]]) {
    for (const h of [0.27, 0.34]) {
      const G = gridFor(T.geometry, h);
      const base = burnerBase(G, T.burner);
      assert.ok(base.cells.length > 0, `${T.id}@${h} burner open`);
      const vis = connectedFrom(G, base.cells[0].c);
      for (const p of T.points) {
        const dc = deviceCell(G, p.x, p.y, p.z, (c) => !!vis[c]);
        assert.ok(dc, `${T.id}@${h} sensor ${p.id} connected`);
      }
    }
  }
});

test("faa-cargo.json: 3 B707 runs, 18 transmission paths, natural ventilation, voxelised", () => {
  const doc = load("faa-cargo");
  assert.equal(doc.dataset, "faa-cargo");
  assert.match(doc.notice, /National Institute of Standards and Technology/i);
  assert.equal(doc.tests.length, 3);
  for (const T of doc.tests) {
    assert.equal(T.horizon, 180);
    assert.equal(T.points.length, 6);
    assert.deepEqual(T.windows.smoke, [150, 180]);
    assert.ok(T.burner.peakW > 4000 && T.burner.peakW < 5000, `${T.id} peakW=${T.burner.peakW}`);
    for (const p of T.points) {
      assert.equal(p.quantity, "smoke");
      assert.equal(p.path.length, 2);
      const vals = T.measured.points[p.id].filter((v) => v != null);
      const minExpected = p.id === "LT_Low" ? 2 : 15;
      assert.ok(Math.max(...vals) > minExpected, `${T.id}/${p.id} obscuration rise`);
    }
    for (const h of [0.27, 0.34]) {
      const G = gridFor(T.geometry, h);
      const base = burnerBase(G, T.burner);
      assert.ok(base.cells.length > 0, `${T.id}@${h} burner open`);
      const vis = connectedFrom(G, base.cells[0].c);
      for (const p of T.points) {
        const dc = deviceCell(G, p.x, p.y, p.z, (c) => !!vis[c]);
        assert.ok(dc, `${T.id}@${h} sensor ${p.id} connected`);
      }
    }
  }
});
