/**
 * Pure-function unit tests targeting uncovered branches in drawingToLod1.js
 * (readDxf bulge arcs, POLYLINE, ELLIPSE, SPLINE, MLINE, missing/cyclic INSERT),
 * accessAudit.js (narrowestOnRoute "Passage too narrow" & "No step-free way in"),
 * and federation.js (map conversions, missing site/north/storeys, properties-only).
 */
import test from "node:test";
import assert from "node:assert/strict";

import { readDxf } from "./drawingToLod1.js";
import { storeyRaster } from "./floorRaster.js";
import { auditStorey } from "./accessAudit.js";
import { federationCheck } from "./federation.js";

function dxfPairs(pairs) {
  return pairs.map(([c, v]) => `${c}\n${v}`).join("\n") + "\n";
}

function boxY(x0, y0, z0, x1, y1, z1) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1,
    x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6,
    3, 0, 4, 3, 4, 7,
  ]);
  return { positions, indices };
}

test("drawingToLod1.readDxf parses bulged LWPOLYLINE, POLYLINE, ELLIPSE, SPLINE, MLINE, and missing/cyclic INSERTs", () => {
  const dxf = dxfPairs([
    [0, "SECTION"], [2, "HEADER"],
    [9, "$INSUNITS"], [70, 6], // metres
    [0, "ENDSEC"],
    [0, "SECTION"], [2, "BLOCKS"],
    // Self-referential block A -> INSERT A (exercises cyclic block guard)
    [0, "BLOCK"], [2, "CYCLE_BLK"], [10, 0], [20, 0],
    [0, "INSERT"], [8, "A-WALL"], [2, "CYCLE_BLK"], [10, 0], [20, 0],
    [0, "ENDBLK"],
    [0, "ENDSEC"],
    [0, "SECTION"], [2, "ENTITIES"],
    // Closed LWPOLYLINE with semicircular bulge (b=1) -> bulgePoints
    [0, "LWPOLYLINE"], [8, "A-WALL"], [70, 1],
    [10, 0], [20, 0], [42, 1],
    [10, 4], [20, 0], [42, 0],
    // Classic POLYLINE + VERTEX + SEQEND
    [0, "POLYLINE"], [8, "A-WALL"], [70, 0],
    [0, "VERTEX"], [10, 0], [20, 5], [42, 0.5],
    [0, "VERTEX"], [10, 3], [20, 5], [42, 0],
    [0, "SEQEND"],
    // Full ELLIPSE
    [0, "ELLIPSE"], [8, "A-FURN"], [10, 6], [20, 6], [11, 2], [21, 0], [40, 0.5], [41, 0], [42, 6.2831853],
    // Cubic B-spline with 4 control points and 8 clamped knots -> de Boor splinePoints
    [0, "SPLINE"], [8, "A-CURVE"], [70, 0], [71, 3],
    [40, 0], [40, 0], [40, 0], [40, 0], [40, 1], [40, 1], [40, 1], [40, 1],
    [10, 0], [20, 10],
    [10, 2], [20, 13],
    [10, 5], [20, 13],
    [10, 7], [20, 10],
    // MLINE
    [0, "MLINE"], [8, "A-WALL"], [71, 0],
    [11, 1], [21, 1],
    [11, 5], [21, 1],
    // Missing block INSERT and cyclic block INSERT
    [0, "INSERT"], [8, "A-WALL"], [2, "DOES_NOT_EXIST"], [10, 0], [20, 0],
    [0, "INSERT"], [8, "A-WALL"], [2, "CYCLE_BLK"], [10, 0], [20, 0],
    [0, "ENDSEC"],
    [0, "EOF"],
  ]);

  const parsed = readDxf(dxf);
  const byKind = new Map();
  for (const e of parsed.entities) byKind.set(e.kind, (byKind.get(e.kind) || 0) + 1);
  assert.ok(byKind.get("LWPOLYLINE") >= 1);
  assert.ok(byKind.get("POLYLINE") >= 1);
  assert.ok(byKind.get("ELLIPSE") >= 1);
  assert.ok(byKind.get("SPLINE") >= 1);
  assert.ok(byKind.get("MLINE") >= 1);
  assert.ok(parsed.warnings.some((w) => w.includes("does not define")));
  assert.ok(parsed.warnings.some((w) => w.includes("refer to themselves")));

  // Bulged LWPOLYLINE arc generated multiple interpolated points (> 3 vertices).
  const lw = parsed.entities.find((e) => e.kind === "LWPOLYLINE");
  assert.ok(lw.points.length > 10, `expected interpolated bulge points, got ${lw.points.length}`);
  const sp = parsed.entities.find((e) => e.kind === "SPLINE");
  assert.ok(sp.points.length > 20, `expected de Boor sampled spline points, got ${sp.points.length}`);
});

test("accessAudit.js reports Passage too narrow (narrowestOnRoute) and No step-free way in on upper storey", () => {
  const rect = (name, x0, z0, x1, z1) => ({
    name,
    floor: 0,
    area: (x1 - x0) * (z1 - z0),
    footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]),
  });

  // Two rooms connected by a 0.72 m narrow corridor (passable on foot >0.56 m, too narrow for ICC 0.915 m wheelchair).
  const walls = [
    boxY(-0.2, 0, -0.2, 10.2, 2.8, 0),
    boxY(-0.2, 0, 4, 10.2, 2.8, 4.2),
    boxY(-0.2, 0, 0, 0, 2.8, 4),
    boxY(10, 0, 0, 10.2, 2.8, 4),
    // Pinch walls between x=3.5..6.5 leaving z=1.64..2.36 (0.72 m clear passage, no door).
    boxY(3.5, 0, 0, 6.5, 2.8, 1.64),
    boxY(3.5, 0, 2.36, 6.5, 2.8, 4),
  ];
  const floors = [boxY(-0.2, -0.2, -0.2, 10.2, 0, 4.2)];
  const rooms = [rect("Lobby", 0, 0, 3.5, 4), rect("Back Room", 6.5, 0, 10, 4)];
  const R = storeyRaster({ floors, walls }, { level: 0, seeds: [[1.5, 2], [8.5, 2]], rooms, cell: 0.04 });

  // Case 1: entrance in Lobby -> Back Room blocked solely by narrow corridor ("Passage too narrow").
  const outPinch = auditStorey(R, {
    profile: "icc",
    rooms,
    doors: [],
    entrances: [{ x: 1.5, y: 2, label: "Exit" }],
    ways: [{ x: 1.5, y: 2, kind: "exit", label: "Exit" }],
  });
  const backIssue = outPinch.issues.find((i) => i.name === "Back Room" && i.severity === "high");
  assert.ok(backIssue, "expected high-severity issue for Back Room");
  assert.equal(backIssue.kind, "Passage too narrow");
  assert.ok(Array.isArray(backIssue.at) && backIssue.at.length === 2);

  // Case 2: upper storey with NO step-free entrances (no lift, stair only) -> "No step-free way in on this storey".
  const outNoLift = auditStorey(R, {
    profile: "icc",
    rooms,
    doors: [],
    entrances: [],
    ways: [{ x: 1.5, y: 2, kind: "stair", width: 1.3, label: "Stair" }],
  });
  const noStepFree = outNoLift.issues.filter((i) => i.kind === "No step-free way in on this storey");
  assert.equal(noStepFree.length, 2);
});

test("federation.js covers map-conversion placement, missing site/TrueNorth/storeys, and properties-only exports", () => {
  const boxA = { min: [0, 0, 0], max: [10, 6, 10] };

  // Branch set 1: map conversions placement + missing TrueNorth on both + no storeys on linked + no linked geometry.
  const r1 = federationCheck(
    { name: "Arch.ifc", semantics: { lengthScale: 1, frame: { map: { crs: "EPSG:32638" } }, storeys: [{ name: "L0", elevation: 0 }] }, box: boxA },
    { name: "PropsOnly.ifc", semantics: { lengthScale: 1, frame: { map: { crs: "EPSG:32638" } }, storeys: [] }, box: null },
    { how: "map conversions" },
  );
  assert.equal(r1.status, "no geometry");
  assert.equal(r1.checks.find((c) => c.id === "placement").status, "ok");
  assert.ok(r1.checks.find((c) => c.id === "placement").text.includes("map conversions"));
  assert.ok(r1.checks.find((c) => c.id === "north").text.includes("Neither file gives TrueNorth"));
  assert.equal(r1.checks.find((c) => c.id === "storeys").status, "cannot tell");
  assert.ok(r1.checks.find((c) => c.id === "overlap").text.includes("properties-only export"));

  // Branch set 2: missing site on linked + TrueNorth on main only + missing main box.
  const r2 = federationCheck(
    { name: "Arch.ifc", semantics: { lengthScale: 1, frame: { site: { origin: [0, 0, 0], xAxis: [1, 0] }, trueNorth: [0, 1] }, storeys: [] }, box: null },
    { name: "Struct.ifc", semantics: { lengthScale: 1, frame: {}, storeys: [] }, box: boxA },
    { how: "placements" },
  );
  assert.equal(r2.checks.find((c) => c.id === "placement").status, "cannot tell");
  assert.ok(r2.checks.find((c) => c.id === "placement").text.includes("Struct.ifc places no site"));
  assert.ok(r2.checks.find((c) => c.id === "north").text.includes("Only one file gives TrueNorth"));
  assert.equal(r2.checks.find((c) => c.id === "overlap").status, "cannot tell");
});
