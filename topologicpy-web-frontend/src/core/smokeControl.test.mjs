// Run with: node --test src/core/smokeControl.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

import { ifcSemantics } from "./ifcSemantics.js";
import { smokeControlLine, summarizeSmokeControl } from "./smokeControl.js";

const W = {
  IFCRELDEFINESBYPROPERTIES: 1,
  IFCRELDEFINESBYTYPE: 2,
  IFCRELSPACEBOUNDARY: 3,
  IFCDOOR: 4,
  IFCSLAB: 5,
  IFCUNITASSIGNMENT: 6,
  IFCBUILDINGSTOREY: 7,
  IFCFAN: 20,
  IFCFANTYPE: 21,
  IFCFLOWMOVINGDEVICE: 22,
  IFCDAMPER: 23,
  IFCDAMPERTYPE: 24,
  IFCFLOWCONTROLLER: 25,
  IFCAIRTERMINAL: 26,
  IFCAIRTERMINALTYPE: 27,
  IFCFLOWTERMINAL: 28,
  IFCFIRESUPPRESSIONTERMINAL: 29,
  IFCFIRESUPPRESSIONTERMINALTYPE: 30,
};

const ref = (id) => ({ type: 5, value: id });
const E = (v) => ({ type: 3, value: v });
const label = (v) => ({ type: 1, name: "IFCLABEL", value: v });
const real = (v) => ({ type: 4, name: "IFCREAL", value: v });

function mockApi(lines, byType) {
  return {
    GetLineIDsWithType: (_m, t) => {
      const a = byType[t] || [];
      return { size: () => a.length, get: (i) => a[i] };
    },
    GetLine: (_m, id) => lines[id],
    GetModelSchema: () => "IFC4",
  };
}

test("ifcSemantics reads IFC4 fans, fire/smoke dampers, smoke-extract air terminals, and Pset_FanTypeCommon airflow", () => {
  const lines = {
    // Project flow unit: m3/s (default SI).
    // Two fans: one ordinary exhaust fan (with Pset_FanTypeCommon nominal airflow), one smoke extract fan.
    100: { type: W.IFCFAN, Name: label("SEF-01 Atrium Smoke Exhaust Fan"), ObjectType: label("Smoke Extract"), PredefinedType: E("CENTRIFUGALFORWARDCURVED") },
    101: { type: W.IFCFAN, Name: label("EF-02 Toilet Extract Fan"), PredefinedType: E("AXIAL") },
    200: { type: W.IFCFANTYPE, Name: label("Smoke Extract Fan Type"), PredefinedType: E("CENTRIFUGALFORWARDCURVED"), HasPropertySets: [ref(300)] },
    300: { Name: label("Pset_FanTypeCommon"), HasProperties: [ref(301)] },
    301: { Name: label("NominalAirFlowRate"), NominalValue: real(12.5) },

    // Four dampers: SMOKEDAMPER, FIREDAMPER, FIRESMOKEDAMPER (all counted) and BALANCINGDAMPER (ignored).
    110: { type: W.IFCDAMPER, Name: label("SD-01"), PredefinedType: E("SMOKEDAMPER") },
    111: { type: W.IFCDAMPER, Name: label("FD-01"), PredefinedType: E("FIREDAMPER") },
    112: { type: W.IFCDAMPER, Name: label("FSD-01"), PredefinedType: E("FIRESMOKEDAMPER") },
    113: { type: W.IFCDAMPER, Name: label("BD-01 Volume Damper"), PredefinedType: E("BALANCINGDAMPER") },

    // Three air terminals: one named Smoke Exhaust Grille, one marked via Pset, one ordinary Supply Diffuser (ignored).
    120: { type: W.IFCAIRTERMINAL, Name: label("Atrium Smoke Exhaust Grille"), PredefinedType: E("GRILLE") },
    121: { type: W.IFCAIRTERMINAL, Name: label("AT-02"), PredefinedType: E("GRILLE") },
    122: { type: W.IFCAIRTERMINAL, Name: label("Supply Diffuser SD-10"), PredefinedType: E("DIFFUSER") },
    310: { Name: label("Pset_AirTerminalTypeCommon"), HasProperties: [ref(311)] },
    311: { Name: label("SystemClassification"), NominalValue: label("Smoke Extract") },

    // Relations.
    400: { RelatedObjects: [ref(100)], RelatingType: ref(200) },
    401: { RelatedObjects: [ref(121)], RelatingPropertyDefinition: ref(310) },
  };
  const api = mockApi(lines, {
    [W.IFCRELDEFINESBYPROPERTIES]: [401],
    [W.IFCRELDEFINESBYTYPE]: [400],
    [W.IFCFAN]: [100, 101],
    [W.IFCDAMPER]: [110, 111, 112, 113],
    [W.IFCAIRTERMINAL]: [120, 121, 122],
  });

  const s = ifcSemantics(api, 0, W);
  assert.equal(s.smokeControl.fans.length, 2);
  assert.equal(s.smokeControl.fans[0].smokeExtract, true);
  assert.equal(s.smokeControl.fans[0].nominalAirFlowM3s, 12.5);
  assert.equal(s.smokeControl.fans[1].smokeExtract, false);
  assert.equal(s.smokeControl.fans[1].nominalAirFlowM3s, null);

  assert.deepEqual(
    s.smokeControl.smokeDampers.map((d) => [d.id, d.predefinedType]),
    [
      [110, "SMOKEDAMPER"],
      [111, "FIREDAMPER"],
      [112, "FIRESMOKEDAMPER"],
    ],
  );
  assert.deepEqual(
    s.smokeControl.smokeTerminals.map((t) => t.id),
    [120, 121],
  );

  const summary = summarizeSmokeControl(s);
  assert.deepEqual(summary, {
    fans: 2,
    smokeExtractFans: 1,
    fansWithFlow: 1,
    smokeDampers: 3,
    smokeTerminals: 2,
  });
  assert.equal(
    smokeControlLine(summary),
    "This model has 2 fans and 3 smoke dampers and 2 smoke-extract air terminals; smoke control is not simulated, so the smoke spreads as if they were off.",
  );
});

test("ifcSemantics reads IFC2x3 IfcFlowMovingDevice/IfcFlowController typed by IfcFanType/IfcDamperType and ignores pumps and sprinklers", () => {
  const lines = {
    100: { type: W.IFCFLOWMOVINGDEVICE, Name: label("Fan 1") },
    101: { type: W.IFCFLOWMOVINGDEVICE, Name: label("Booster Pump 1") },
    200: { type: W.IFCFANTYPE, Name: label("Centrifugal Fan"), PredefinedType: E("CENTRIFUGALAIRFOIL") },

    110: { type: W.IFCFLOWCONTROLLER, Name: label("Damper 1") },
    111: { type: W.IFCFLOWCONTROLLER, Name: label("Smoke Damper 2"), PredefinedType: E("USERDEFINED") },
    210: { type: W.IFCDAMPERTYPE, Name: label("Fire/Smoke Damper"), PredefinedType: E("FIRESMOKEDAMPER") },
    211: { type: W.IFCDAMPERTYPE, Name: label("Custom Damper"), PredefinedType: E("USERDEFINED") },

    // Sprinkler terminal named near smoke must never be misread as a smoke-extract air terminal.
    120: { type: W.IFCFLOWTERMINAL, Name: label("Smoke-zone sprinkler head") },
    220: { type: W.IFCFIRESUPPRESSIONTERMINALTYPE, Name: label("Pendent"), PredefinedType: E("SPRINKLER") },

    400: { RelatedObjects: [ref(100)], RelatingType: ref(200) },
    401: { RelatedObjects: [ref(110)], RelatingType: ref(210) },
    402: { RelatedObjects: [ref(111)], RelatingType: ref(211) },
    403: { RelatedObjects: [ref(120)], RelatingType: ref(220) },
  };
  const api = mockApi(lines, {
    [W.IFCRELDEFINESBYTYPE]: [400, 401, 402, 403],
    [W.IFCFLOWMOVINGDEVICE]: [100, 101],
    [W.IFCFLOWCONTROLLER]: [110, 111],
    [W.IFCFLOWTERMINAL]: [120],
  });

  const s = ifcSemantics(api, 0, W);
  assert.equal(s.smokeControl.fans.length, 1, "pump excluded, IFC2x3 fan read via IfcFanType");
  assert.equal(s.smokeControl.fans[0].id, 100);
  assert.equal(s.smokeControl.smokeDampers.length, 2, "both enum FIRESMOKEDAMPER and USERDEFINED Smoke Damper read");
  assert.equal(s.smokeControl.smokeTerminals.length, 0, "fire suppression terminal excluded");

  const summary = summarizeSmokeControl(s);
  assert.equal(
    smokeControlLine(summary),
    "This model has 1 fan and 2 smoke dampers; smoke control is not simulated, so the smoke spreads as if they were off.",
  );
});

test("summarizeSmokeControl merges linked MEP models and returns null when none are present", () => {
  assert.equal(summarizeSmokeControl(null), null);
  assert.equal(summarizeSmokeControl({ smokeControl: { fans: [], smokeDampers: [], smokeTerminals: [] } }), null);
  assert.equal(smokeControlLine(null), null);

  // Primary architectural model has no fans; linked MEP model carries 2 fans and 4 smoke dampers.
  const main = { smokeControl: { fans: [], smokeDampers: [], smokeTerminals: [] } };
  const linked = [
    {
      id: "mep.ifc",
      semantics: {
        smokeControl: {
          fans: [
            { id: 1, name: "SEF-1", smokeExtract: true, nominalAirFlowM3s: 15 },
            { id: 2, name: "SEF-2", smokeExtract: true, nominalAirFlowM3s: 15 },
          ],
          smokeDampers: [{ id: 10 }, { id: 11 }, { id: 12 }, { id: 13 }],
          smokeTerminals: [],
        },
      },
    },
  ];
  const merged = summarizeSmokeControl(main, linked);
  assert.deepEqual(merged, {
    fans: 2,
    smokeExtractFans: 2,
    fansWithFlow: 2,
    smokeDampers: 4,
    smokeTerminals: 0,
  });
  assert.equal(
    smokeControlLine(merged),
    "This model has 2 fans and 4 smoke dampers; smoke control is not simulated, so the smoke spreads as if they were off.",
  );

  // Smoke-extract air terminals alone (0 fans, 0 dampers).
  const termsOnly = summarizeSmokeControl({
    smokeControl: { fans: [], smokeDampers: [], smokeTerminals: [{ id: 50 }, { id: 51 }, { id: 52 }] },
  });
  assert.equal(
    smokeControlLine(termsOnly),
    "This model has 3 smoke-extract air terminals; smoke control is not simulated, so the smoke spreads as if they were off.",
  );
});
