/** Files refused before the IFC engine sees them, and schema names it does not know (stepFile.js). */
import { test } from "node:test";
import assert from "node:assert/strict";

import { nameSchema, readsSchema, wholeFile } from "./stepFile.js";

const bytes = (text) => new TextEncoder().encode(text);
const ifc = (schema = "IFC4") => `ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('${schema}'));\nENDSEC;\nDATA;\n#1=IFCWALL('0000000000000000000001',$,'A wall',$,$,$,$,$,$);\nENDSEC;\nEND-ISO-10303-21;\n`;

test("a file cut short is refused, wherever it is cut; one that only lacks its last line is not", () => {
  const whole = ifc();
  wholeFile(bytes(whole));
  wholeFile(bytes(whole + "\n\n"));
  wholeFile(bytes(whole.replace("END-ISO-10303-21;\n", "")));
  wholeFile(bytes(whole.slice(0, whole.indexOf("END-ISO") + 9)), "nothing but the last line is cut");
  const header = whole.replace("HEADER;", "HEADER;\nFILE_NAME('C:/DATA;/ENDSEC.ifc','',(''),(''),'','','');");
  assert.throws(() => wholeFile(bytes(header.slice(0, header.indexOf("DATA;\n#1")))), /is cut short/, "a header alone");
  for (const at of ["A wa", ",$,$", "IFCW", "DATA;\n", "$,$);\n"]) assert.throws(() => wholeFile(bytes(whole.slice(0, whole.indexOf(at) + at.length)), "tower.ifc"), /tower\.ifc is cut short/, at);
});

test("what is not IFC text is named", () => {
  assert.throws(() => wholeFile(bytes("#1=IFCLABEL('unfinished")), /is not an IFC file/);
  assert.throws(() => wholeFile(bytes('<?xml version="1.0"?><ifcXML/>')), /looks like IFC-XML/);
  assert.throws(() => wholeFile(Uint8Array.from([0x50, 0x4b, 3, 4])), /zipped IFC/);
  wholeFile(bytes("\uFEFF" + ifc()));
});

test("a zip that stores its IFC unpacked is called a zip, not cut short", () => {
  assert.throws(() => wholeFile(bytes(`PK\u0003\u0004 model.ifc${ifc().slice(0, 150)}`), "a.ifc"), /zipped IFC/);
});

test("the last line counts in small letters too", () => {
  wholeFile(bytes(ifc().replace("END-ISO", "end-iso")), "a.ifc");
});

test("a version of a release is read as the release, at the same length", () => {
  for (const [given, read] of [["IFC4X3_TC1", "IFC4X3"], ["IFC4_ADD2_TC1", "IFC4"], ["IFC2X3_TC1", "IFC2X3"], ["IFC4 ", "IFC4"], ["ifc2x3_final", "IFC2X3"]]) {
    const b = bytes(ifc(given)), n = b.length;
    assert.equal(nameSchema(b), given);
    assert.equal(b.length, n);
    assert.match(new TextDecoder().decode(b), new RegExp(`\\(\\('${read}' +\\)\\);`));
  }
  for (const known of ["IFC4", "IFC2X3", "IFC4X3_ADD2", "IFC4X1", "IFC5", "IFC2X2_FINAL"]) assert.equal(nameSchema(bytes(ifc(known))), null);
  assert.ok(readsSchema("IFC4X3_TC1") && !readsSchema("IFC5") && !readsSchema("IFC4X4_DEV"));
});
