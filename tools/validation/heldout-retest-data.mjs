/**
 * Loader and schema validator for TASK-049 packaged held-out retest benchmark
 * tables under tools/validation/data/.
 *
 * Scope:
 *   - Permissive openly licensed numeric summary tables ONLY (CC BY 4.0,
 *     Licence Ouverte / Etalab 2.0, US Government Public Domain).
 *   - Zero CC BY-NC-ND or paywalled data; zero raw trajectory/video dumps;
 *     zero solver or crowd simulation runs executed by this module.
 *   - Pre-registered retest rules are documented in REPORT-049.md and frozen
 *     before any retest run is executed.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.join(HERE, "data");

export const PERMISSIVE_LICENCES = new Set([
  "CC BY 4.0",
  "Licence Ouverte / Etalab 2.0",
  "US Government Public Domain (NIST)",
]);

export const FORBIDDEN_LICENCE_RE = /nc-nd|by-nc|noncommercial|noderivatives|all\s+rights\s+reserved|proprietary/i;
export const DOI_RE = /^10\.\d{4,9}\/[^\s]+$/;

export const HELDOUT_DATASET_CATALOG = [
  {
    id: "v2-boerger2022-mirex",
    stage: "V2",
    file: "v2-boerger2022-mirex.json",
    recordsKey: "runs",
    minRecords: 11,
    independentFromTask032: true,
  },
  {
    id: "v2-nist-smoke-alarms",
    stage: "V2",
    file: "v2-nist-smoke-alarms.json",
    recordsKey: "tests",
    minRecords: 8,
    independentFromTask032: true,
  },
  {
    id: "v3-cheung2026-jin-visibility",
    stage: "V3",
    file: "v3-cheung2026-jin-visibility.json",
    recordsKey: "byDistanceAndAmbientLight",
    minRecords: 20,
    independentFromTask032: true,
  },
  {
    id: "m1-ctu2026-representation",
    stage: "M1",
    file: "m1-ctu2026-representation.json",
    recordsKey: "runs",
    minRecords: 11,
    independentFromTask032: true,
  },
  {
    id: "m1-lemta2023-evacuations",
    stage: "M1",
    file: "m1-lemta2023-evacuations.json",
    recordsKey: "scenarios",
    minRecords: 6,
    independentFromTask032: true,
  },
  {
    id: "m1-wuppertal2018-crowdqueue",
    stage: "M1",
    file: "m1-wuppertal2018-crowdqueue.json",
    recordsKey: "runs",
    minRecords: 24,
    independentFromTask032: true,
  },
  {
    id: "m1-basigo2013-corridor",
    stage: "M1",
    file: "m1-basigo2013-corridor.json",
    recordsKey: "bins",
    minRecords: 10,
    independentFromTask032: true,
  },
  {
    id: "m1-ottawa2022-bottleneck",
    stage: "M1",
    file: "m1-ottawa2022-bottleneck.json",
    recordsKey: "byCondition",
    minRecords: 6,
    independentFromTask032: true,
  },
];

export const M2_PACKAGING_STATUS = Object.freeze({
  stage: "M2",
  packagedDatasets: 0,
  reason:
    "No new permissive-open post-2019 per-person M2 pre-movement dataset is packaged in tools/validation/data/. Najmanova and Ronchi (2023) Part I (doi:10.1016/j.firesaf.2023.103798, arXiv:2305.01768) is CC BY-NC-ND 4.0 and strictly excluded by licence policy; Forssberg et al. (2019) (doi:10.1007/s10694-019-00881-1, CC BY 4.0, N=2,486) is blocked by Springer automated anti-bot challenge; Rahouti et al. (2021) CERN office drills (doi:10.1016/j.firesaf.2021.103403) is paywalled.",
  blockedDois: [
    "10.1007/s10694-019-00881-1",
    "10.1007/s10694-020-01046-1",
    "10.1016/j.ssci.2025.107103",
    "10.1002/fam.3250",
    "10.1016/j.firesaf.2021.103403",
    "10.1002/fam.3111",
  ],
  excludedNcNdDois: ["10.1016/j.firesaf.2023.103798"],
});

export function getHeldOutFilePath(id) {
  const entry = HELDOUT_DATASET_CATALOG.find((c) => c.id === id);
  if (!entry) throw new Error(`Unknown held-out dataset id: ${id}`);
  return path.join(DATA_DIR, entry.file);
}

export function loadHeldOutDataset(id) {
  const fp = getHeldOutFilePath(id);
  return JSON.parse(readFileSync(fp, "utf8"));
}

export function loadAllHeldOutDatasets() {
  return HELDOUT_DATASET_CATALOG.map((c) => loadHeldOutDataset(c.id));
}

export function loadStageVHeldOut() {
  return HELDOUT_DATASET_CATALOG.filter((c) => c.stage === "V2" || c.stage === "V3").map((c) => loadHeldOutDataset(c.id));
}

export function loadStageM1HeldOut() {
  return HELDOUT_DATASET_CATALOG.filter((c) => c.stage === "M1").map((c) => loadHeldOutDataset(c.id));
}

/** Recursively check that every numeric value is finite (no NaN or Infinity). */
function collectNonFinitePaths(val, prefix = "", out = []) {
  if (typeof val === "number") {
    if (!Number.isFinite(val)) out.push(prefix);
    return out;
  }
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i += 1) collectNonFinitePaths(val[i], `${prefix}[${i}]`, out);
    return out;
  }
  if (val && typeof val === "object") {
    for (const [k, v] of Object.entries(val)) {
      collectNonFinitePaths(v, prefix ? `${prefix}.${k}` : k, out);
    }
  }
  return out;
}

/**
 * Validate provenance, permissive licence, held-out tag, non-empty records,
 * and finite numeric entries for one packaged held-out dataset.
 */
export function validateHeldOutDataset(ds, catalogEntry = null) {
  const errors = [];
  if (!ds || typeof ds !== "object") return { ok: false, errors: ["Dataset is not an object"] };

  const entry = catalogEntry || HELDOUT_DATASET_CATALOG.find((c) => c.id === ds.id);
  if (!entry) errors.push(`Dataset id "${ds.id}" not in HELDOUT_DATASET_CATALOG`);

  for (const field of ["id", "stage", "role", "laboratory", "citation", "doi", "licence", "sourceFiles", "tableOrSection"]) {
    if (typeof ds[field] !== "string" || ds[field].trim().length === 0) {
      errors.push(`Missing or empty string field: ${field}`);
    }
  }
  if (ds.role !== "held_out") errors.push(`Expected role "held_out", got "${ds.role}"`);
  if (typeof ds.doi === "string" && !DOI_RE.test(ds.doi)) errors.push(`Invalid DOI format: ${ds.doi}`);
  if (typeof ds.licence === "string") {
    if (FORBIDDEN_LICENCE_RE.test(ds.licence)) errors.push(`Forbidden non-permissive licence: ${ds.licence}`);
    if (!PERMISSIVE_LICENCES.has(ds.licence)) errors.push(`Licence not in permissive allow-list: ${ds.licence}`);
  }
  if (typeof ds.licenceUrl === "string" && FORBIDDEN_LICENCE_RE.test(ds.licenceUrl)) {
    errors.push(`Forbidden non-permissive licenceUrl: ${ds.licenceUrl}`);
  }
  if (!ds.units || typeof ds.units !== "object" || Object.keys(ds.units).length === 0) {
    errors.push("Missing units object");
  }
  if (!ds.summary || typeof ds.summary !== "object" || Object.keys(ds.summary).length === 0) {
    errors.push("Missing summary object");
  }

  if (entry) {
    if (ds.stage !== entry.stage) errors.push(`Stage mismatch: expected ${entry.stage}, got ${ds.stage}`);
    const recs = ds[entry.recordsKey];
    if (!Array.isArray(recs) || recs.length < entry.minRecords) {
      errors.push(`Expected ${entry.recordsKey} array with >= ${entry.minRecords} records`);
    }
  }

  const badNums = collectNonFinitePaths(ds);
  if (badNums.length) errors.push(`Non-finite numeric values at: ${badNums.slice(0, 5).join(", ")}`);

  return { ok: errors.length === 0, errors };
}
