import test from "node:test";
import assert from "node:assert/strict";
import { fillStars } from "./stepStars.js";
import { storeysAt } from "./storeyHeights.js";

const bytes = (text) => new TextEncoder().encode(text);
const text = (b) => new TextDecoder().decode(b);
const run = (s) => {
  const b = bytes(s);
  const n = fillStars(b);
  return [n, text(b)];
};
const STOREY = "#30= IFCBUILDINGSTOREY('1bZ4JAGS57BRc29tuQeGlP',#5,'Level 1','',*,#29,*,*,.ELEMENT.,-600.0);\n";
const UNIT = "#7=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n";

test("empty fields written as * are read as $, and the units' own * stays", () => {
  const [n, out] = run(`DATA;\n${UNIT}${STOREY}#31=IFCRECTANGLEPROFILEDEF(.AREA.,*,#9,1.0,2.0);\nENDSEC;`);
  assert.equal(n, 4);
  assert.match(out, /'Level 1','',\$,#29,\$,\$,\.ELEMENT\.,-600\.0\)/);
  assert.match(out, /IFCSIUNIT\(\*,/);
  assert.match(out, /PROFILEDEF\(\.AREA\.,\$,/);
});

test("a * inside a name is text", () => {
  const s = "#30=IFCDOOR('1bZ4JAGS57BRc29tuQeGlP',#5,'Door; (,*,) 90*210',*,$,#29,$,$,2.1,0.9);\n";
  const [n, out] = run(`DATA;\n${s}`);
  assert.equal(n, 1);
  assert.match(out, /'Door; \(,\*,\) 90\*210',\$,\$,/);
});

test("a file whose only * are derived attributes is left as it is", () => {
  const s = `DATA;\n${UNIT}#8=IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#6,$,.MODEL_VIEW.,$);\n#9=IFCORIENTEDEDGE(*,*,#10,.T.);\n#12=IFCNEWTHING(*,1.0);\n#11=IFCWALL('1bZ4JAGS57BRc29tuQeGlP',#5,'a * b',$,$,#29,$,$);\n`;
  assert.deepEqual(run(s), [0, s]);
});

test("a record over two lines, and a file with no line ends", () => {
  assert.equal(run("DATA;#3=IFCDOOR('1bZ4JAGS57BRc29tuQeGlP',#5,'x',\n  * ,$,#29,$,$,2.1,0.9);#4=IFCWALL('2bZ4JAGS57BRc29tuQeGlP',#5,*,$,$,#29,$,$);")[0], 2);
});

test("storeys placed at one height take the heights they state", () => {
  const at = (list, shift) => storeysAt(list, shift).map((s) => +s.elevation.toFixed(2));
  assert.deepEqual(at([{ elevation: 0, declared: 0 }, { elevation: 0, declared: 3.2 }], 1), [1, 4.2]);
  assert.deepEqual(at([{ elevation: 0, declared: 100 }, { elevation: 3, declared: 103 }], 0), [0, 3], "placed storeys keep their placement");
  assert.deepEqual(at([{ elevation: 0, declared: null }, { elevation: 0, declared: null }], 0), [], "no height known");
  assert.deepEqual(at([{ elevation: 0, declared: 0 }, { elevation: 0, declared: 0 }], 0), [0, 0], "two buildings of one storey each");
  assert.deepEqual(at([{ elevation: 0, declared: null }], 0.5), [0.5], "one storey");
});
