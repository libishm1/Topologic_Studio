/**
 * The verification suite of calibration plan 16.61, "Items 2 and 7": the ten
 * analytical cases of tools/verification/lib/cases.mjs (from the FDS
 * Verification Guide's descriptions), each with the plan's pass mark, fixed
 * before any run. tools/verification/verification-suite.mjs prints them as a
 * table and writes the results, with what is only recorded beside each case;
 * here each case runs its judged part alone.
 *
 * A case that fails its mark is a KNOWN FAILURE: its test asserts the verdict
 * "fail" and the behaviour the first run recorded (2026-11-25), within a band,
 * so the suite stays green while the failure stays in the table. Nothing in
 * the solver is changed to pass a case, and no mark is changed after a
 * result. When the solver is changed so that a known failure passes, its test
 * here fails and is then rewritten to the pass.
 *
 * The suite is tests only: it has no switch and changes nothing in the
 * solver. This file holds the checks of the expected answers and the cases
 * that take a second or two (4, 5, 6 and 10), so that they run with npm test. The
 * slower cases (1, 2, 3, 7, 8 and 9, several minutes with case 9's 150
 * million rays) are in tools/verification/verification-suite.test.mjs, run by
 * hand: node --test tools/verification/verification-suite.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { GUIDE_BOX_FACTORS, boxFactor, case4, case5, case6, case10, expIntegral3 } from "../../../tools/verification/lib/cases.mjs";

const within = (x, lo, hi, what) => assert.ok(x >= lo && x <= hi, `${what}: ${x} outside ${lo} to ${hi}`);
const say = (r) => console.log(`case ${r.id}, ${r.name}: expected ${r.expected}; got ${r.got}; error ${r.error}; ${r.verdict}`);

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

test("16.61 case 4, 16 kW into a sealed box: KNOWN FAILURE, recorded", () => {
  // Known failure: 20.8 kPa at 30 s against 24 kPa, 13.5 % low (the same heat spread over every cell gives 23.9 kPa).
  const r = case4({ recorded: false });
  say(r);
  assert.equal(r.verdict, "fail");
  within(r.details.errorPercent, -16, -11, "pressure rise's error, %");
});

test("16.61 case 5, gas injected into a sealed box: KNOWN FAILURE, recorded", () => {
  // Known failure: the pressure rise 31 % low when injected in 10 s and 17.5 % low in 50 s; the density is right.
  const r = case5({ recorded: false });
  say(r);
  assert.equal(r.verdict, "fail");
  within(r.details.errorsPercent[0].pressureRisePa, -36, -26, "pressure rise's error in 10 s, %");
  within(r.details.errorsPercent[1].pressureRisePa, -22, -13, "pressure rise's error in 50 s, %");
  for (const e of r.details.errorsPercent) within(e.densityKgM3, -0.2, 0.2, "density's error, %");
});

test("16.61 case 6, a species injected: KNOWN FAILURE, recorded", () => {
  // Known failure: of 1 kg of CO2 injected, 0.59 kg is found as CO2; the chamber's gas gains 1 kg, the rest as oxygen and nitrogen. The mass fractions' part passes.
  const r = case6({ recorded: false });
  say(r);
  assert.equal(r.verdict, "fail");
  within(r.details.foundKg, 0.54, 0.64, "CO2 found, kg");
  within(r.details.chamberGasGainKg, 0.999, 1.001, "the chamber's gain, kg");
  assert.equal(r.details.fractionsOk, true);
  assert.equal(r.details.otherChamberCo2Kg, 0);
});


test("16.61 case 10, a steady insulated steel plate: passes", () => {
  const r = case10();
  say(r);
  assert.equal(r.verdict, "pass");
  // Recorded: the flux 0.56 % and the temperatures 0.49 % from exact after 10 h.
  within(r.details.fluxErrorPercent, 0, 1, "flux error, %");
  within(r.details.temperatureErrorPercent, 0, 1, "temperature error, %");
});
