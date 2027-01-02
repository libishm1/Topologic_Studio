/**
 * Whether an IFC file can be read at all, told from its own text before the
 * IFC engine sees it: the engine opens a file cut short as if it were whole,
 * with walls missing, or fills the memory looking for the end of a name.
 */
const latin1 = (bytes) => new TextDecoder("latin1").decode(bytes);
const END = "END-ISO-10303-21";

/** The last place `text` stands in the bytes before `end`, or -1. At the end of a whole file, so found at once. */
function lastOf(bytes, text, end = bytes.length) {
  const codes = [...text].map((c) => c.charCodeAt(0));
  for (let at = end - codes.length; at >= 0; at -= 1) {
    let k = 0;
    while (k < codes.length && bytes[at + k] === codes[k]) k += 1;
    if (k === codes.length) return at;
  }
  return -1;
}

/** What a file that is not STEP text looks like, for the user. */
function notStep(bytes, head, name) {
  if (bytes[0] === 0x50 && bytes[1] === 0x4b) return `${name} looks like a zipped IFC (.ifczip). Unzip it and open the .ifc file inside.`;
  if (/^(\u00ef\u00bb\u00bf)?\s*</.test(head)) return `${name} looks like IFC-XML, which Studio cannot read. Export it from the authoring tool as an .ifc (STEP) file.`;
  return (
    `${name} is not an IFC file: it does not start with the ISO-10303-21 header. ` +
    "Export the model from the authoring tool as IFC2x3 or IFC4 and open that file."
  );
}

/**
 * Throws, with a message for the user, when the file is not IFC text or is cut
 * short. A file whose data section is closed and that lacks only its last line,
 * or part of it, has lost nothing and is let through.
 *
 * @param {Uint8Array} bytes
 * @param {string} name  the file's, for the message
 */
export function wholeFile(bytes, name = "The file") {
  const head = latin1(bytes.subarray(0, 4096));
  // A zip may hold its IFC unpacked, header and all.
  if (!/ISO-10303-21/i.test(head) || head.startsWith("PK")) throw new Error(notStep(bytes, head, name));
  if (lastOf(bytes, END) >= 0) return;
  if (/;\s*ENDSEC\s*;\s*(E[A-Z0-9-]*\s*;?)?\s*$/i.test(latin1(bytes.subarray(-1024)))) {
    // The section it closes is the data, not the header: a file cut after its header ends the same way.
    const before = lastOf(bytes, "ENDSEC", lastOf(bytes, "ENDSEC"));
    if (before >= 0 && /^ENDSEC\s*;\s*(\/\*[\s\S]*?\*\/\s*)*DATA\b/.test(latin1(bytes.subarray(before, before + 2048)))) return;
  }
  throw new Error(`${name} is cut short: the end of the IFC is missing, so walls, doors or whole storeys may be missing too. Download or export it again.`);
}

/**
 * The schema names the engine reads, by the release they are a version of. Its
 * list is fixed: a published name it does not hold (IFC4X3_TC1) or one a tool
 * writes for an addendum (IFC4_ADD2, IFC2X3_TC1) failed as a damaged file.
 */
const RELEASES = [
  [/^IFC2X3(_\w+)?$/, "IFC2X3"],
  [/^IFC4X3(_\w+)?$/, "IFC4X3"],
  [/^IFC4(_(ADD|TC)\d+)*$/, "IFC4"],
];
const READ = /^(IFC2X3|IFC2X_FINAL|IFC4|IFC4X[123]|IFC4X3_(RC[1-4]|ADD[12]))$/;

/**
 * Write the release's own name in FILE_SCHEMA where the file gives a version of
 * it, in place and at the same length (blanks after the quote). Take the cache
 * key before this. Returns the name replaced, or null.
 */
export function nameSchema(bytes) {
  const found = /FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'/i.exec(latin1(bytes.subarray(0, 65536)));
  if (!found) return null;
  // A blank inside the quotes is enough for the engine not to know the name.
  const written = found[1].toUpperCase();
  const release = READ.test(written) ? null : RELEASES.find(([test]) => test.test(written.trim()))?.[1];
  if (!release) return null;
  const text = `${release}'`.padEnd(found[1].length + 1);
  const at = found.index + found[0].length - found[1].length - 1;
  for (let k = 0; k < text.length; k += 1) bytes[at + k] = text.charCodeAt(k);
  return found[1];
}

/** Whether the engine reads a schema of this name, once nameSchema has been over the file. */
export const readsSchema = (name) => READ.test(name) || RELEASES.some(([test]) => test.test(name));
