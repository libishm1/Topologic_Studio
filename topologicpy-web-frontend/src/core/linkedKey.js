/**
 * The linked models and where each now stands, as text to key what is read
 * from them (ducts, beams, fans, extinguishers). By their ids alone, what was
 * read before Align moved a model went on being used at its old place.
 */
export const linkedKey = (list) => (list || []).map((m) => `${m.id}@${m.moved ?? 0}`).join(",");
