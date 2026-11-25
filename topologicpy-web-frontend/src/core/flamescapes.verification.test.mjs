/**
 * The verification suite of calibration plan 16.61, "Items 2 and 7": the ten
 * analytical cases of tools/verification/lib/cases.mjs (from the FDS
 * Verification Guide's descriptions), each with the plan's pass mark, fixed
 * before any run. tools/verification/verification-suite.mjs prints them as a
 * table and writes the results.
 *
 * A case that fails its mark is a known failure: it is listed in KNOWN below
 * with what it gave, and its test asserts that recorded behaviour, so the
 * suite stays green while the failure stays in the table. Nothing in the
 * solver is changed to pass a case, and no mark is changed after a result.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { CASES, GUIDE_BOX_FACTORS, boxFactor, expIntegral3 } from "../../../tools/verification/lib/cases.mjs";

/**
 * The verdict each case is known to give: "pass", "fail" (a known failure) or
 * "recorded" (a measurement with no mark). Filled from the first run.
 */
const KNOWN = { 1: "pass", 2: "pass", 3: "recorded", 4: "pass", 5: "pass", 6: "pass", 7: "pass", 8: "pass", 9: "pass", 10: "pass" };

test("16.61: the expected answers agree with the guide's text", () => {
  // The box's configuration factors: the element-to-rectangle formula against the guide's table (four decimals).
  for (const [y, f] of GUIDE_BOX_FACTORS) assert.ok(Math.abs(boxFactor(y, y) - f) < 6e-5, `factor at ${y}: ${boxFactor(y, y)} against ${f}`);
  // The bead between walls at 20 and 500 C: 380.3 C.
  assert.ok(Math.abs(((293.15 ** 4 + 773.15 ** 4) / 2) ** 0.25 - 273.15 - 380.3) < 0.05);
  // 16 kW into 8 m^3 for 30 s at gamma 1.4: 24 kPa.
  assert.ok(Math.abs((0.4 * 16e3 * 30) / 8 - 24e3) < 1e-6);
  // 0.2 kg of nitrogen at 500 C into 1 m^3: gamma m R T / (W V) = 64,253 Pa; 1.165 + 0.2 kg/m^3; and the gas law's temperature, 135.7 C.
  const rise = (1.4 * 0.2 * 8314.5 * 773.15) / 28.0134;
  assert.ok(Math.abs(rise - 64253) < 5, `${rise}`);
  assert.ok(Math.abs(((101325 + rise) * 28.0134) / (8314.5 * 1.365) - 273.15 - 135.7) < 0.3);
  // The insulated steel plate: 460 K over 1/10 + 0.02/0.2 + 0.01/50 + 0.02/0.2 + 1/10 m^2 K/W = 1149 W/m^2.
  assert.ok(Math.abs(460 / (0.1 + 0.1 + 0.0002 + 0.1 + 0.1) - 1149) < 0.5);
  // The plane layer's exponential integral: E3(0) = 1/2, and E3(1) = 0.10969 (Abramowitz and Stegun, table 5.4).
  assert.ok(Math.abs(expIntegral3(0) - 0.5) < 1e-9);
  assert.ok(Math.abs(expIntegral3(1) - 0.10969) < 1e-5);
});

for (const run of CASES) {
  const id = CASES.indexOf(run) + 1;
  test(`16.61 case ${id}: ${KNOWN[id] === "fail" ? "a known failure, recorded" : KNOWN[id]}`, () => {
    const r = run();
    console.log(`case ${r.id}, ${r.name}: expected ${r.expected}; got ${r.got}; error ${r.error}; ${r.verdict}`);
    assert.equal(r.verdict, KNOWN[id], `${r.name}: ${r.got} (${r.mark})`);
  });
}
