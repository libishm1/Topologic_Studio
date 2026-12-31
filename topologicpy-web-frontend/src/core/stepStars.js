/**
 * IFC files that write "*" for an empty field (Renga does, where others write
 * "$"). In STEP "*" is for a derived attribute, and web-ifc drops it, so every
 * later field of the line moved one place left: storeys lost their heights,
 * doors their widths, and relations the elements they name. Such a file is
 * read as if it had written "$".
 *
 * Only when a line that can have no derived attribute carries one (an element,
 * a storey or a relation: its first field is a GlobalId), and never in the
 * few classes whose "*" is right. The length does not change, so it is done in
 * place; other files cost one search for "*".
 */
const DERIVED = new Set(["IFCSIUNIT", "IFCGEOMETRICREPRESENTATIONSUBCONTEXT", "IFCORIENTEDEDGE", "IFCMIRROREDPROFILEDEF"]);

const STAR = 42, DOLLAR = 36, QUOTE = 39, SEMI = 59, HASH = 35, EQUALS = 61, OPEN = 40, CLOSE = 41, COMMA = 44;
const blank = (c) => c === 32 || c === 9 || c === 10 || c === 13;

/** The record a byte lies in: [start, end) from its "#" to its ";", or null when it is in none. */
function recordAt(bytes, at) {
  // Back to a line that starts a record; a field's text may itself hold ";" or "#".
  let start = at;
  for (let steps = 0; start >= 0 && steps < 1 << 20; start -= 1, steps += 1) {
    if (bytes[start] !== HASH) continue;
    let before = start - 1;
    while (before >= 0 && blank(bytes[before])) before -= 1;
    if (before >= 0 && bytes[before] !== SEMI) continue;
    let k = start + 1;
    while (bytes[k] >= 48 && bytes[k] <= 57) k += 1;
    if (k === start + 1) continue;
    while (blank(bytes[k])) k += 1;
    if (bytes[k] === EQUALS) break;
  }
  if (start < 0 || bytes[start] !== HASH) return null;
  let quoted = false;
  for (let k = start; k < bytes.length; k += 1) {
    if (bytes[k] === QUOTE) quoted = !quoted;
    else if (bytes[k] === SEMI && !quoted) return [start, k];
  }
  return null;
}

/** The class a record names, and whether its first field is a GlobalId (22 characters in quotes). */
function headOf(bytes, start, end) {
  let k = start;
  while (k < end && bytes[k] !== EQUALS) k += 1;
  k += 1;
  while (blank(bytes[k])) k += 1;
  let name = "";
  while (k < end && bytes[k] !== OPEN && !blank(bytes[k])) name += String.fromCharCode(bytes[k++]);
  while (k < end && bytes[k] !== OPEN) k += 1;
  k += 1;
  while (blank(bytes[k])) k += 1;
  return { name: name.toUpperCase(), rooted: bytes[k] === QUOTE && bytes[k + 23] === QUOTE };
}

/** Positions of the "*" fields in a record, outside quoted text. */
function starsIn(bytes, start, end) {
  const out = [];
  let quoted = false, before = 0;
  for (let k = start; k < end; k += 1) {
    const c = bytes[k];
    if (c === QUOTE) quoted = !quoted;
    else if (!quoted && c === STAR && (before === COMMA || before === OPEN)) {
      let after = k + 1;
      while (blank(bytes[after])) after += 1;
      if (bytes[after] === COMMA || bytes[after] === CLOSE) out.push(k);
    }
    if (!blank(c)) before = c;
  }
  return out;
}

/**
 * @param {Uint8Array} bytes  the file, changed in place when it writes "*" for empty fields
 * @returns {number} how many fields were filled with "$"
 */
export function fillStars(bytes) {
  const found = [];
  let habit = false;
  for (let at = bytes.indexOf(STAR); at >= 0; ) {
    const record = recordAt(bytes, at);
    if (!record) {
      at = bytes.indexOf(STAR, at + 1);
      continue;
    }
    const [start, end] = record;
    const { name, rooted } = headOf(bytes, start, end);
    if (!DERIVED.has(name)) {
      const stars = starsIn(bytes, start, end);
      if (stars.length && rooted) habit = true;
      found.push(...stars);
    }
    at = bytes.indexOf(STAR, Math.max(end, at + 1));
  }
  if (!habit) return 0;
  for (const k of found) bytes[k] = DOLLAR;
  return found.length;
}
