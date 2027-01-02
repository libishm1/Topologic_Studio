/**
 * Inspector panels, one per workflow step: Model, Graph, Route, Simulate.
 *
 * Each step opens with its one primary action, puts the result right under
 * it, and folds the settings most people leave alone. Explanations of a
 * result (a graph in several parts, fewer alternatives than asked) sit beside
 * it as notices rather than in toasts. Controls that cannot do anything yet
 * are disabled with a reason, so the order of the steps stays visible.
 */
import React, { useEffect, useId, useRef, useState } from "react";

import { graphIsSplit, reachablePct } from "../core/graph.js";
import { describeExcludedSpaces } from "../core/excludedSpaces.js";
import { gridText, lostFloorText } from "../core/lostFloor.js";
import { everyDoorExternal } from "../core/exitEvidence.js";
import { closingText, criticalText, deadEndText } from "../core/shutDoors.js";
import { RL_MAX_STEPS } from "../core/rl.js";
import { routeHeading } from "../core/lostRoute.js";
import { formatBytes, formatMs } from "../lib/perf.js";
import { STANDARD_CELLS, detectGpu, integratedGpu } from "../lib/hardware.js";
import { CROWD_COLOURS } from "../viewer/crowdColours.js";
import { afterFireText } from "../core/afterFire.js";
import { crossCheckRoute } from "../core/crossCheckWords.js";
import { clockNote, lastOutText, walkShown } from "../core/crowdWords.js";
import { noRouteText } from "../core/planWords.js";
import { comparisonFacts } from "../core/engineCompare.js";
import { smokeDoubt, smokeLine } from "../core/smokeBudget.js";
import { FORECAST_COLORS, routeColor } from "../lib/routeColors.js";
import { DEFAULT_SETTINGS, PLAN_SETTINGS, fireModelIn, hasRooms, isFlamescapes } from "../state/useStudio.js";
import { FIRE_CLASSES, FIRE_CLASS_KEYS, waterResponse } from "../core/fireClasses.js";
import { EXTINGUISHER_UNITS, ZONE_GROWTH, exitSourceText, itemGrowthHint, itemGrowthOptions } from "../core/workflowMode.js";
import { GAS_MEASURES, SHOW_GROUPS, SMOKE_MEASURES } from "../core/measures.js";
import { IGNITION_CONTEXTS } from "../core/ignitionContexts.js";
import { DOOR_MODES, doorsLabel } from "../core/doorStates.js";
import { MEASURED_PRE, NO_RESPONSE_SOURCE, RSET_CRITERIA, RSET_PRESETS, criterionOf, measuredOf, presetOf } from "../core/rsetPresets.js";
import { caseFigures, caseStatus, worstStatus } from "../core/perfReport.js";
import { healthReason } from "../core/runHealth.js";
import { COVERED, validationLine, validationSummary, validationVerdict } from "../core/calibrationStatus.js";
import {
  DEFAULT_SERVICE_RESPONSE,
  SERVICE_HORIZON_MAX,
  SERVICE_PRESETS,
  SERVICE_RESPONSE_MAX,
  SERVICE_RESPONSE_MIN,
  computeSeconds,
  durationText,
  gpuPace,
  serviceArrival,
  serviceResponse,
} from "../core/fireService.js";
import { SOLVERS } from "../core/solverVersions.js";
import { layeredWallsSummaryLine, layeredWallsUnmatchedLine } from "../core/wallMaterials.js";
import { smokeControlLine, smokeExhaustCardLine } from "../core/smokeControl.js";
import { fdsBoxNote } from "../core/fdsReplay.js";
import { TURNSTILE_SITE_KEY, mountHumanCheck, unmountHumanCheck } from "../lib/turnstile.js";
import {
  Button,
  Choices,
  Disclosure,
  Empty,
  FileButton,
  Icon,
  KeyValue,
  Notes,
  Notice,
  NumberField,
  Section,
  Segmented,
  SelectField,
  Slider,
  Stat,
  StepHeading,
  Toggle,
} from "./primitives.jsx";

const fmt = (n) => (n === null || n === undefined ? "-" : n.toLocaleString());
const coord = (p) => (p ? p.map((v) => v.toFixed(2)).join(", ") : "not set");

/**
 * Separate parts are not necessarily a fault: the Duplex is two dwellings,
 * each with its own front door, and splits 51/49.
 */
export function PartsNotice({ stats, brief = false }) {
  if (!stats || stats.components < 2) return null;
  if (brief) {
    return (
      <Notice tone="warning">
        In {stats.components} parts; the largest holds {reachablePct(stats)}%. A route joins points in the same part only (why: Graph step).
      </Notice>
    );
  }
  if (!graphIsSplit(stats)) {
    return (
      <Notice>
        {fmt(stats.nodes - stats.largest_component)} nodes sit in{" "}
        {stats.components - 1 === 1 ? "a small pocket" : `${stats.components - 1} small pockets`} with no
        route out, typically floor poking past an outside wall.
      </Notice>
    );
  }
  return (
    <Notice tone="warning">
      In {stats.components} parts; the largest holds {reachablePct(stats)}%. Routes stay within one part.
      <span className="field__hint--about">
        {" "}
        Separate dwellings, or a room whose door is not in the model, show up this way; a level change
        with no stair in the model can be joined by raising <strong>Max vertical step</strong> in the
        graph settings.
      </span>
    </Notice>
  );
}

/**
 * The spaces left out of the walkable floors (core/outdoorSpaces.js): exterior
 * spaces with no door onto them, attic/low-headroom voids, service shafts, and voids.
 */
export function OutdoorNotice({ spaces }) {
  const { parts, hasOutside } = describeExcludedSpaces(spaces);
  if (!parts.length) return null;
  return (
    <p className="field__hint">
      Not walked on: {parts.join(", and ")}.{hasOutside ? " A roof, terrace or balcony with a door onto it stays walkable." : ""}
    </p>
  );
}

/** Floor the model has and the graph lacks, and a grid coarser than asked (core/lostFloor.js). */
export function GapsNotice({ graph }) {
  const lost = lostFloorText(graph?.lost, graph?.levelShift || 0);
  const grid = gridText(graph?.lattice, graph?.lattice?.asked);
  if (!lost && !grid) return null;
  return (
    <Notice tone="warning">
      {lost ? `${lost}. The code check cannot judge it, and nobody is counted on it. ` : ""}
      {grid}
    </Notice>
  );
}

/** A model with nothing to walk on, and why. */
export function NoGraphNotice({ graph }) {
  if (!graph || graph.stats?.nodes) return null;
  return (
    <Notice tone="warning">
      <strong>No walkable graph.</strong> {graph.emptyCause}
    </Notice>
  );
}

/**
 * Vertical cores found in the model (core/cores.js): stairs joined along an
 * assumed walking line because no modelled treads join their floors, and lifts and
 * escalators, which join floors only when the setting allows them. Warns when
 * a model has several storeys and nothing joins them.
 */
export function CoresNotice({ cores, stats, storeys, useLifts }) {
  const list = cores || [];
  const assumed = list.filter((c) => c.kind === "stair" && c.linked > 0);
  const lifts = list.filter((c) => c.kind !== "stair");
  const name = (c) => c.names?.[0] || c.sources?.[0] || c.kind;
  const joined = (stats?.stair_nodes ?? 0) > 0 || (stats?.lift_nodes ?? 0) > 0;
  const rows = [];
  if (assumed.length) {
    rows.push([
      "Assumed stairs",
      `${assumed.length}, walked along an assumed line (${assumed.slice(0, 3).map(name).join(", ")}${assumed.length > 3 ? ", ..." : ""})`,
    ]);
  }
  if (lifts.length) {
    const used = lifts.filter((c) => c.linked > 0);
    rows.push([
      "Lifts and escalators",
      `${lifts.length} (${lifts.slice(0, 3).map(name).join(", ")}${lifts.length > 3 ? ", ..." : ""}): ${useLifts ? `${used.length} joining floors` : "not used"}`,
    ]);
  }
  return (
    <>
      {rows.length > 0 && <KeyValue entries={rows} />}
      {assumed.length > 0 && (
        <p className="field__hint field__hint--about">
          Where no treads join two floors, the stair follows an assumed dog-leg line (175 mm risers, 280 mm goings); its width and landings are unknown. A storey that depends on one reads &quot;cannot tell&quot; in the code check.
        </p>
      )}
      {lifts.length > 0 && !useLifts && (
        <p className="field__hint field__hint--about">Lifts are excluded in a fire by default; enable in graph settings to route through them.</p>
      )}
      {storeys > 1 && !joined && (
        <Notice tone="warning">
          <strong>Nothing joins the {storeys} storeys.</strong>{" "}
          {lifts.length && !useLifts
            ? "The model has no stair, ramp or stair core the graph could use, and its lifts are off,"
            : "The model has no stair, ramp, lift or stair core the graph could use,"}{" "}
          so a route cannot change floor. Each floor can only be left at its own level.
        </Notice>
      )}
    </>
  );
}

// -------------------------------------------------------------------- model

/**
 * What the file itself says about egress (core/ifcSemantics.js): read beside
 * the geometry, so it appears a moment after the model. Missing exit flags
 * are the most common reason an egress result needs care, so it says so.
 */
export function EgressCheck({ semantics }) {
  if (!semantics) return null;
  const doors = semantics.doors || [];
  const exits = doors.filter((d) => d.exit);
  const sources = [...new Set(exits.map((d) => d.exit))].map((s) =>
    s.startsWith("Pset_DoorCommon") ? s.split(".")[1] : s === "LOD1 exit" ? "marked in the rooms model" : "external space boundary",
  );
  return (
    <>
      <KeyValue
        entries={[
          ["Schema", semantics.schema || "-"],
          ["Exit doors", doors.length ? `${exits.length} of ${doors.length}${sources.length ? ` (${sources.join(", ")})` : ""}` : "no doors"],
          ["Roof slabs", semantics.roofSlabs?.length ? `${semantics.roofSlabs.length}, not walked on` : "none typed"],
        ]}
      />
      {doors.length > 0 && !exits.length && (
        <Notice tone="warning">
          <strong>No exit doors flagged.</strong> No door has FireExit/IsExternal flags or external space boundaries; falling back to single-sided doors. Verify or pick an exit.
        </Notice>
      )}
      {everyDoorExternal(semantics) && (
        <Notice tone="warning">
          <strong>Nearly every door is marked external.</strong> {doors.filter((d) => d.external).length} of {doors.length} doors are, so the file does not say which lead
          outside. Doors with nothing or open air beyond them are taken as the ways out. Check them, or pick an exit.
        </Notice>
      )}
      {!doors.length && (
        <Notice tone="warning">
          <strong>No doors in file.</strong> Rooms connect only through wall gaps; routes may fail.
        </Notice>
      )}
    </>
  );
}

const LABEL_NAMES = {
  wall: "Walls",
  slab: "Slabs and floors",
  roof: "Roofs",
  door: "Doors",
  window: "Windows",
  stair: "Stairs and ramps",
  railing: "Railings",
  column: "Columns",
  beam: "Beams",
  covering: "Coverings and ceilings",
  furniture: "Furniture",
  appliance: "Appliances",
  sanitary: "Sanitary fittings",
  heater: "Heaters",
  lighting: "Lights",
  mep: "Building services",
  space: "Rooms",
  other: "Other",
};

/**
 * What the elements are (core/identify.js): typed elements by their class,
 * generic ones by name, then box, then, when asked, IFCNet's shape classifier
 * (core/identifyGeometry.js) for those only the box could place.
 */
export function ElementIdentification({ identification, onIdentify, onIdentifyByShape }) {
  const answers = identification?.answers;
  const counts = new Map();
  for (const a of answers || []) counts.set(a.label, (counts.get(a.label) || 0) + 1);
  const generic = (answers || []).filter((a) => a.by !== "class");
  const by = (...kinds) => generic.filter((a) => kinds.includes(a.by)).length;
  const open = by("box", "none");
  return (
    <Disclosure summary="What the elements are">
      <p className="field__hint field__hint--about">
        Typed by IFC class; generic proxies use name, then bounding-box size.
      </p>
      <Button block busy={identification?.busy} onClick={onIdentify}>
        Identify elements
      </Button>
      {answers && (
        <>
          <KeyValue entries={[...counts].sort((a, b) => b[1] - a[1]).map(([label, n]) => [LABEL_NAMES[label] || label, fmt(n)])} />
          <p className="field__hint">
            {generic.length
              ? `${fmt(generic.length)} generic: ${fmt(by("name", "predefined"))} by name or type, ${fmt(by("box"))} by size, ${fmt(by("shape"))} by shape, ${fmt(by("none"))} not identified.`
              : "Every element is typed by its class."}
          </p>
          {(open > 0 || identification.shapeRun) && (
            <>
              <Button block busy={identification.shapeBusy} disabled={identification.shapeRun || !open} onClick={onIdentifyByShape}>
                {identification.shapeBusy
                  ? `By shape: ${fmt(identification.shapeDone)} of ${fmt(identification.shapeTotal)}`
                  : identification.shapeRun
                    ? "Checked by shape"
                    : `Identify ${fmt(open)} by shape (IFCNet)`}
              </Button>
              <Notes summary="About the classifier">
                IFCNet (Emunds et al. 2021) classifies unnamed proxies by shape when confidence is at least 90%. First run downloads 4.5 MB (~0.2 s/element).
                {identification.shapeRun && ` Identified ${fmt(identification.byShape)}; others kept rule labels.`}
              </Notes>
            </>
          )}
        </>
      )}
    </Disclosure>
  );
}

/**
 * Describe this model: a plain description written from the facts Studio
 * computed (core/describeFacts.js), on this device or by the site's
 * Cloudflare describer (lib/describe.js). The facts are shown first.
 */
/** The "I'm human" check (Cloudflare Turnstile, lib/turnstile.js): one slim strip while it is shown. */
function HumanCheck({ theme }) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    let alive = true;
    // Its script may load after the panel has gone: then it is removed at once.
    mountHumanCheck(el, { theme: theme === "dark" ? "dark" : "light" })
      .then(() => alive || unmountHumanCheck(el))
      .catch(() => {});
    return () => {
      alive = false;
      unmountHumanCheck(el);
    };
  }, [theme]);
  return <div ref={ref} className="human-check" />;
}

export function DescribeModel({ describe, onDescribe, onStop, onEngine, onOpen, theme }) {
  if (!describe) return null;
  const onDevice = describe.status !== "unsupported" && describe.status !== "unavailable" && describe.status !== "checking";
  const engine = describe.engine || "device";
  const ready = engine === "device" ? onDevice : describe.cloud;
  const deviceNote = {
    checking: "Checking for this browser's built-in model...",
    unsupported: "This browser has no built-in model (Chrome 148 or later on a desktop computer has one).",
    unavailable: "This browser's built-in model cannot run here (it needs more than 4 GB of GPU memory, or 16 GB of RAM).",
    downloadable: "Chrome downloads its model the first time (once, a few GB); nothing leaves this computer.",
    downloading: "Chrome is downloading its model; nothing leaves this computer.",
    available: "Written on this computer by Chrome's built-in model; nothing is sent.",
  }[describe.status];
  return (
    <Disclosure summary="Describe this model" onToggle={onOpen}>
      <p className="field__hint field__hint--about">
        Summarises this building and run from Studio&apos;s computed facts only. Re-run after graph, route, or fire updates.
      </p>
      <div className="field">
        <div className="field__label">
          <span>Written by</span>
        </div>
        <Segmented
          label="Written by"
          value={engine}
          onChange={onEngine}
          disabled={describe.busy}
          options={[
            { value: "device", label: "This device" },
            { value: "cloud", label: "Cloudflare" },
          ]}
        />
        <p className="field__hint">
          {engine === "device"
            ? deviceNote
            : describe.cloud
              ? `Sends only the facts below (not the IFC) to Cloudflare Workers AI; not stored or used for training.${
                  TURNSTILE_SITE_KEY ? " Includes a quick Turnstile check." : ""
                }`
              : "Cloudflare describer not configured (see cloudflare/describe-worker)."}
        </p>
      </div>
      <Disclosure summary="The facts it is given">
        <pre className="describe__facts">{describe.facts}</pre>
      </Disclosure>
      <div className="row">
        <Button block variant="primary" busy={describe.busy} disabled={!ready} onClick={onDescribe}>
          {engine === "cloud" ? "Send the facts and describe" : "Describe"}
        </Button>
        {describe.busy && (
          <Button onClick={onStop}>
            Stop
          </Button>
        )}
      </div>
      {engine === "cloud" && TURNSTILE_SITE_KEY && <HumanCheck theme={theme} />}
      {describe.progress != null && describe.progress < 1 && (
        <p className="field__hint">Downloading the model: {Math.round(describe.progress * 100)}%</p>
      )}
      {describe.error && <Notice tone="warning">{describe.error}</Notice>}
      {describe.text && (
        <div className="describe__text" aria-live="polite">
          {describe.text.split(/\n{2,}/).map((para, i) => (
            <p key={i}>{para}</p>
          ))}
          <p className="field__hint">
            Written by {describe.model || "a language model"} from the facts above. Check it against the panels: a language model can still word things
            wrongly.
          </p>
        </div>
      )}
    </Disclosure>
  );
}

/** What a rooms (LOD1) model holds, what its reading warned of, and its export as a GeoJSON plan. */
export function RoomsModel({ model, file, modelInfo, semantics, onExport }) {
  const walked = model.rooms.filter((r) => r.walkable !== false).length;
  const kinds = (kind) => model.links.filter((l) => l.kind === kind).length;
  const warnings = model.meta?.warnings || [];
  const source = { topologicpy: "TopologicPy LOD1 export", geojson: "GeoJSON plan", "ifc-spaces": "IFC spaces", drawing: "floor-plan drawings" };
  return (
    <>
      <div className="stats">
        <Stat label="Rooms" value={fmt(model.rooms.length)} />
        <Stat label="Storeys" value={fmt(model.levels.length)} />
        <Stat label="Doors" value={fmt(model.doors.length)} />
        <Stat label="Stairs" value={fmt(kinds("stair") + kinds("ramp"))} />
      </div>
      <KeyValue
        entries={[
          ["File", file?.name || "-"],
          ["Source", source[model.meta?.source] || model.meta?.source || "rooms model"],
          ["Walked in", `${fmt(walked)} of ${fmt(model.rooms.length)} rooms`],
          ["Lifts", fmt(kinds("lift"))],
          ["Opened in", formatMs(modelInfo.totalMs)],
        ]}
      />
      <p className="field__hint field__hint--about">
        Drawn from room outlines (0.2 m walls), floor slabs, and stair lines. Shafts, voids, and tanks are excluded.
      </p>
      {warnings.length > 0 && (
        <Notice tone="warning">
          <strong>
            {warnings.length} warning{warnings.length > 1 ? "s" : ""} while reading the model.
          </strong>{" "}
          {warnings.slice(0, 4).join(" ")}
          {warnings.length > 4 ? ` And ${warnings.length - 4} more.` : ""}
        </Notice>
      )}
      <EgressCheck semantics={semantics} />
      <div className="field">
        <Button block onClick={onExport}>
          Export as a GeoJSON plan
        </Button>
        <p className="field__hint field__hint--about">Plan-metre GeoJSON of rooms, doors, stairs, and storeys for Studio or external editors.</p>
      </div>
    </>
  );
}

export function ModelPanel({
  studio,
  examples,
  onExample,
  onClearCache,
  identification,
  onIdentify,
  onIdentifyByShape,
  describe,
  onDescribe,
  onStopDescribe,
  onDescribeEngine,
  onDescribeOpen,
  onOpenRooms,
  onExportRooms,
  linked,
  onAddLinked,
  onAlignLinked,
  onRemoveLinked,
}) {
  const { modelInfo, file, settings, setSettings, cacheInfo } = studio;
  const rooms = modelInfo?.lod1;

  return (
    <>
      <StepHeading
        step={1}
        title="Model"
        lead="An IFC file, opened in your browser. It is only sent to the server for the TopologicPy cross-check."
      />
      <div className="step-body">
        {!modelInfo ? (
          <Empty>No model open. Use Open IFC above, drop a file on the viewport, or pick an example below.</Empty>
        ) : rooms ? (
          <RoomsModel model={rooms} file={file} modelInfo={modelInfo} semantics={studio.semantics} onExport={onExportRooms} />
        ) : (
          <>
            <div className="stats">
              <Stat label="Floors" value={fmt(modelInfo.stats.floors)} />
              <Stat label="Stairs" value={fmt(modelInfo.stats.stairs)} />
              <Stat label="Doors" value={fmt(modelInfo.stats.doors)} />
              <Stat label="Walls" value={fmt(modelInfo.stats.walls)} />
            </div>
            <KeyValue
              entries={[
                ["File", file?.name || "-"],
                ["Storeys", fmt(modelInfo.stats.storeys)],
                ["Spaces", fmt(modelInfo.stats.spaces)],
                ["File size", formatBytes(file?.size || 0)],
                ["Load time", formatMs(modelInfo.totalMs)],
                ["Source", modelInfo.prepared ? "converted with the site" : modelInfo.cached ? "local cache" : "converted now"],
              ]}
            />
            <p className="field__hint">
              {modelInfo.prepared
                ? "Pre-converted at build time (geometry, exit flags, and storeys included)."
                : modelInfo.cached
                  ? "Loaded from local browser cache."
                  : "Converted and cached locally for faster reloads."}
            </p>
            <EgressCheck semantics={studio.semantics} />
            <ElementIdentification identification={identification} onIdentify={onIdentify} onIdentifyByShape={onIdentifyByShape} />
            <DescribeModel describe={describe} onDescribe={onDescribe} onStop={onStopDescribe} onEngine={onDescribeEngine} onOpen={onDescribeOpen} theme={studio.theme} />
          </>
        )}

        <div className="field">
          <div className="field__label">
            <span>Show the building as</span>
          </div>
          <Segmented
            value={settings.modelAppearance}
            onChange={(modelAppearance) => setSettings({ modelAppearance })}
            label="Show the building as"
            options={[
              { value: "solid", label: "Solid" },
              { value: "ghost", label: "Ghost" },
              { value: "hidden", label: "Hidden" },
            ]}
          />
          <p className="field__hint field__hint--about">Ghost keeps the building as context and lets the graph inside show through.</p>
        </div>
      </div>

      {examples?.length > 0 && (
        <Section title="Examples" defaultOpen={false}>
          <ul className="example-list">
            {examples.map((entry) => (
              <li key={entry.id}>
                <button
                  type="button"
                  className="example"
                  onClick={() => onExample(entry)}
                  aria-label={entry.bytes ? `${entry.name}, ${formatBytes(entry.bytes)}` : entry.name}
                  aria-describedby={`model-example-${entry.id}`}
                >
                  <span className="example__head">
                    <span className="example__name">{entry.name}</span>
                    {entry.bytes ? <span className="example__size">{formatBytes(entry.bytes)}</span> : null}
                  </span>
                  <span className="example__desc" id={`model-example-${entry.id}`}>
                    {entry.description}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </Section>
      )}

      {modelInfo && !rooms && linked && (
        <LinkedModels linked={linked} onAdd={onAddLinked} onAlign={onAlignLinked} onRemove={onRemoveLinked} />
      )}

      <Section title="Rooms models (LOD1)" defaultOpen={false}>
        <Notes summary="About rooms models">
          Room-level models without IFC: TopologicPy LOD1 JSON or GeoJSON plan. Supports routing, code checks, and fire models.
        </Notes>
        <FileButton accept=".json,.geojson" multiple onFile={onOpenRooms}>
          Open a rooms model
        </FileButton>
      </Section>

      <Section title="Local cache" defaultOpen={false} badge={formatBytes(cacheInfo.bytes)}>
        <p className="field__hint">
          Converted models are stored in this browser so repeat loads skip the IFC conversion.
          {cacheInfo.count > 0 && ` Currently holding ${cacheInfo.count} model(s).`}
        </p>
        <Button block onClick={onClearCache} disabled={!cacheInfo.count}>
          Clear cached models
        </Button>
      </Section>
    </>
  );
}

// -------------------------------------------------------------------- graph

/** Download the graph (and, after a run, the fire's results per node) for TopologicPy. */
export function ExportTopologic({ onExport, disabled, withRun, onExportTable }) {
  return (
    <div className="field">
      <Button block disabled={disabled} onClick={onExport}>
        Export for TopologicPy (JSON)
      </Button>
      <p className="field__hint">
        Walkable graph and route in IFC coordinates
        {withRun
          ? ", plus per-node fire series (temperature, visibility, CO, optional soot/CO₂/O₂, tenability, and doses)"
          : ""}
        , readable via TopologicPy <code>Graph.ByJSONFile</code>.
      </p>
      {withRun && onExportTable && (
        <>
          <Button block onClick={onExportTable}>
            Export the run as a table (CSV)
          </Button>
          <p className="field__hint field__hint--about">
            Gzipped CSV: one row per node and frame with readings, doses, and tenability.
          </p>
        </>
      )}
    </div>
  );
}

export function GraphPanel({ studio, onBuildGraph, onNavigationCheck, onExportTopologic }) {
  const { modelInfo, graph, graphBusy, settings, setSettings } = studio;

  return (
    <>
      <StepHeading
        step={2}
        title="Walkable graph"
        lead="A grid turned to the building's walls, with stairs and doors. Start, exit and fire can only be picked on it."
      />
      <div className="step-body">
        {!modelInfo && <Empty>Open a model first (step 1).</Empty>}
        <Button variant="primary" size="lg" block busy={graphBusy} disabled={!modelInfo} onClick={onBuildGraph}>
          {graphBusy ? "Building graph" : graph ? "Rebuild graph" : "Build egress graph"}
        </Button>

        <NoGraphNotice graph={graph} />
        {graph && graph.stats.nodes > 0 && (
          <>
            <div className="stats">
              <Stat label="Nodes" value={fmt(graph.stats.nodes)} />
              <Stat label="Links" value={fmt(graph.stats.edges)} />
              <Stat label="Doors" value={fmt(graph.stats.door_nodes)} />
              <Stat label="Reachable" value={`${reachablePct(graph.stats)}%`} warn={reachablePct(graph.stats) < 90} />
            </div>
            <PartsNotice stats={graph.stats} />
            <CoresNotice cores={graph.cores} stats={graph.stats} storeys={modelInfo?.stats?.storeys ?? 0} useLifts={graph.useLifts} />
            <OutdoorNotice spaces={graph.outdoorSpaces} />
            <GapsNotice graph={graph} />
            <Toggle
              label="Show the walking grid"
              checked={settings.showGraph}
              onChange={(showGraph) => setSettings({ showGraph })}
            />
          </>
        )}
      </div>

      <Section title="Graph settings" defaultOpen={false}>
        <p className="field__hint field__hint--about">Changes apply when the graph is rebuilt.</p>
        <Slider
          label="Grid spacing"
          value={settings.floorSpacing}
          min={0.2}
          max={2}
          step={0.05}
          onChange={(floorSpacing) => setSettings({ floorSpacing })}
          format={(v) => `${v.toFixed(2)} m`}
          hint="Smaller follows narrow passages better and makes a bigger graph."
        />
        <Slider
          label="Max vertical step"
          value={settings.maxEdgeRise}
          min={0.05}
          max={1.5}
          step={0.05}
          onChange={(maxEdgeRise) => setSettings({ maxEdgeRise })}
          format={(v) => `${v.toFixed(2)} m`}
          hint="Height one floor link may span. Raise it only for ramps or split levels."
        />
        <Slider
          label="Agent height"
          value={settings.agentHeight}
          min={0}
          max={2}
          step={0.05}
          onChange={(agentHeight) => setSettings({ agentHeight })}
          format={(v) => `${v.toFixed(2)} m`}
          hint="Lifts the graph off the slab so it draws above the floor."
        />
        <Toggle
          label="Walls block routes"
          checked={settings.useWalls}
          onChange={(useWalls) => setSettings({ useWalls })}
          hint="Links that cross a wall 0.75 m above the floor are left out of routing. Links that only touch a wall stay in. Door links always stay open."
        />
        <Toggle
          label="No diagonal links"
          checked={settings.rectilinear}
          onChange={(rectilinear) => setSettings({ rectilinear })}
          hint="Routes then use only grid-aligned links. On an open floor the grid route can be up to 41% (the square root of 2) longer than with diagonals; drawing routes straight recovers much of that."
        />
        <Toggle
          label="Use lifts and escalators"
          checked={settings.useLifts}
          onChange={(useLifts) => setSettings({ useLifts })}
          hint="Off by default: in a fire, lifts are not used unless they are evacuation lifts. When on, a lift joins every floor beside it, and a ride counts as walking its rise, with no waiting for the car."
        />
        <SelectField
          label="Up axis"
          value={settings.upAxis}
          onChange={(upAxis) => setSettings({ upAxis })}
          options={[
            { value: "y", label: "Y up (typical for viewers)" },
            { value: "z", label: "Z up (typical for IFC)" },
            { value: "x", label: "X up (unusual)" },
          ]}
          hint="Get this wrong and floors read as walls."
        />
      </Section>

      <NavigationCheckSection studio={studio} onRun={onNavigationCheck} />
      {graph && (
        <div className="step-body">
          <ExportTopologic onExport={onExportTopologic} disabled={graphBusy} />
        </div>
      )}
    </>
  );
}

/**
 * TopologicPy builds its own walkable graph from the same IFC; this compares
 * the two. Lives under Graph because it checks the graph, not a route.
 */
export function NavigationCheckSection({ studio, onRun }) {
  const { graph, file, navCheck, navBusy, settings, setSettings, capabilities, points } = studio;
  const available = Boolean(capabilities?.navigation_check);
  const pct = (v) => (v === null || v === undefined ? "-" : `${Math.round(v * 100)}%`);
  const route = navCheck?.route;

  return (
    <Section title="Cross-check with TopologicPy" defaultOpen={false} badge={navCheck ? pct(Math.min(navCheck.studio_covered, navCheck.navigation_covered)) : null}>
      <Notes summary="How it works">
        Uploads the IFC to the server to build an independent TopologicPy <code>Navigation</code> graph for comparison.
      </Notes>
      <NumberField
        label="Grid spacing (m)"
        value={settings.navSpacing}
        min={0.25}
        max={5}
        step={0.25}
        onChange={(navSpacing) => setSettings({ navSpacing: navSpacing ?? 0.5 })}
        hint="Match the graph's spacing for a fair comparison. Also the coverage radius."
      />
      <Button
        block
        busy={navBusy}
        disabled={!available || !graph || !file}
        onClick={onRun}
        title={available ? undefined : "The server's topologicpy has no Navigation class"}
      >
        {navBusy ? "Building TopologicPy's graph" : "Run Navigation cross-check"}
      </Button>
      {!available && (
        <p className="field__hint">The server cannot run this: it needs topologicpy 0.9.86+ and IfcOpenShell.</p>
      )}
      {available && graph && !(points.start && points.exit) && !navCheck && (
        <p className="field__hint">Set a start and exit first to compare a route on each graph as well.</p>
      )}

      {navCheck && (
        <>
          <div className="stats">
            <Stat label="Its nodes we cover" value={pct(navCheck.navigation_covered)} warn={navCheck.navigation_covered < 0.9} />
            <Stat label="Our nodes it covers" value={pct(navCheck.studio_covered)} warn={navCheck.studio_covered < 0.9} />
            <Stat label="Its nodes" value={fmt(navCheck.navigation_nodes)} />
            <Stat label="Its parts" value={fmt(navCheck.navigation_components)} warn={navCheck.navigation_components > 1} />
          </div>
          <KeyValue
            entries={[
              ...navCheck.storeys.map((s) => [
                s.name,
                `ours ${fmt(s.studio_nodes)} · its ${fmt(s.navigation_nodes)} · ${pct(s.navigation_covered)} / ${pct(s.studio_covered)}`,
              ]),
              ...Object.entries(navCheck.studio_covered_by_kind).map(([kind, v]) => [`Our ${kind} nodes covered`, pct(v)]),
              ...(route
                ? [
                    [
                      "Route length",
                      crossCheckRoute(route),
                    ],
                  ]
                : []),
              ["Alignment", `${navCheck.alignment}, median gap ${navCheck.residual_median.toFixed(2)} m`],
              [
                "Time",
                navCheck.cached
                  ? `${formatMs(navCheck.timings.align_ms)} (graph cached)`
                  : `${formatMs(navCheck.timings.parse_ms + navCheck.timings.graph_ms)} to build`,
              ],
            ]}
          />
          {route?.note && <p className="field__hint">{route.note}</p>}
          {navCheck.notes.map((note) => (
            <Notice key={note} tone="warning">
              {note}
            </Notice>
          ))}
          <p className="field__hint">
            Per storey: ours / its node counts, then the share of its nodes we cover and of ours it covers,
            within {navCheck.radius} m.
          </p>
          <Toggle
            label="Show TopologicPy's graph"
            checked={settings.showNavGraph}
            onChange={(showNavGraph) => setSettings({ showNavGraph })}
          />
        </>
      )}
    </Section>
  );
}

const FEDERATION_WORDS = { aligned: ["ok", "Aligned"], check: ["warn", "Check"], offset: ["bad", "Offset"], "no geometry": ["bad", "No geometry"] };
const CHECK_TONES = { ok: "ok", warning: "warn", note: "plan", "cannot tell": "plan" };

/**
 * Second models beside the first (core/federation.js): an MEP model's
 * sprinklers and ducts, a structural model's beams. Each with the checks of
 * the MEP report's section 6.4, what it brings, and a way to move it onto
 * the first when their plans or their storeys miss.
 */
export function LinkedModels({ linked, onAdd, onAlign, onRemove }) {
  const { list, busy } = linked;
  return (
    <Section title="Second model (MEP, structure)" defaultOpen={false} badge={list.length ? `${list.length} added` : null}>
      <Notes summary="How it works">
        Loads an MEP or structural IFC in this model&apos;s frame for sprinklers, ducts, and beams. Graph and fire walls stay from this model.
      </Notes>
      <FileButton accept=".ifc" onFile={onAdd} disabled={Boolean(busy)}>
        {busy ? `Adding ${busy}...` : "Add a model"}
      </FileButton>
      {list.map((m) => {
        const [tone, word] = FEDERATION_WORDS[m.check.status] || ["plan", m.check.status];
        const brings = [
          m.sprinklers && `${m.sprinklers} sprinklers`,
          m.beams && `${m.beams} beams`,
          m.ducts && `${m.ducts} ducts`,
          m.cables && `${m.cables} cable trays`,
          m.flowSegments && `${m.flowSegments.toLocaleString()} flow segments and fittings (ducts and trays among them by name)`,
        ].filter(Boolean);
        return (
          <div key={m.id} className="linked-model">
            <div className="summary__row">
              <span className="linked-model__name" title={m.name}>
                <strong>{m.name}</strong>
              </span>
              <span className={`pill pill--${tone}`}>{word}</span>
            </div>
            <p className="field__hint">
              Placed by {m.how}. {brings.length ? `Brings ${brings.join(", ")}.` : "Nothing the sprinklers use."}
            </p>
            <ul className="code-list">
              {m.check.checks.map((c) => (
                <li key={c.id} data-tone={CHECK_TONES[c.status] || "plan"}>
                  {c.text}
                </li>
              ))}
            </ul>
            <div className="button-row">
              {m.check.offset && (
                <Button size="sm" onClick={() => onAlign(m.id)}>
                  Move it onto this model
                </Button>
              )}
              <Button size="sm" variant="ghost" onClick={() => onRemove(m.id)}>
                Remove
              </Button>
            </div>
          </div>
        );
      })}
    </Section>
  );
}

const OUTCOME_WORDS = { success: ["ok", "Put out"], "cannot tell": ["plan", "Cannot tell"], failure: ["bad", "Not put out"] };
const kwText = (x) => (x >= 1000 ? `${(x / 1000).toFixed(2)} MW` : `${Math.round(x)} kW`);

/** The extinguishers placed or read, and the placement check (core/extinguishers.js). */
export function ExtinguisherLayout({ plan, busy, onRedo }) {
  if (busy) return <p className="field__hint">Placing the extinguishers…</p>;
  if (!plan) return null;
  const check = plan.check;
  const where = plan.source === "ifc" ? "read from the IFC" : plan.source === "placed" ? "placed on the walk by the travel rule" : "none found in the IFC";
  const failing = (check?.storeys || []).filter((s) => s.status === "fail");
  return (
    <div className="sprinkler-layout">
      <Notice tone={check?.status === "fail" ? "warning" : "neutral"}>
        <strong>{plan.sites.length} extinguishers</strong>, {where}
        {plan.note ? ` (${plan.note})` : ""}.
        {check && ` The check: ${check.status}. Every place within ${check.limit} m of walking to one (${check.passWithin?.toFixed?.(2) ?? check.passWithin} m on this graph, as its nodes sample the floor).`}
      </Notice>
      {failing.length > 0 && (
        <ul className="code-list">
          {failing.slice(0, 6).map((s, i) => (
            <li key={i} className="code-list__storey" data-tone="warn">
              <span className="pill">Fail</span> <strong>{s.name || `Storey ${i + 1}`}</strong>{" "}
              <span className="field__hint">
                {(s.checks || [])
                  .filter((c) => c.status !== "pass")
                  .map((c) => c.text)
                  .join("; ")}
                .
              </span>
            </li>
          ))}
        </ul>
      )}
      {(check?.notes || []).filter((n) => /class A rating/.test(n)).map((n) => (
        <p key={n} className="field__hint">
          {n[0].toUpperCase() + n.slice(1)}.
        </p>
      ))}
      <Button size="sm" onClick={onRedo}>
        Place again
      </Button>
    </div>
  );
}

/** One person's attempt with an extinguisher on the fire on show (core/extinguishers.js attempt). */
export function ExtinguisherAttempt({ attempt }) {
  if (!attempt) return null;
  // Judged for another fire, unit or time: no answer for the one set now.
  if (attempt.stale) return <Notice tone="warning">{attempt.stale}</Notice>;
  const [tone, word] = OUTCOME_WORDS[attempt.outcome] || ["plan", attempt.outcome];
  const t = attempt.times || {};
  const s = (x) => (Number.isFinite(x) ? `${Math.round(x)} s` : "-");
  // After the alarm: which detection it waited for, as the performance check words it.
  const st = attempt.start;
  const cue = st
    ? `detection at ${s(st.detection)}, ${detectedBy(st.detectionFrom, st.detectors)}; the alarm ${s(st.alarm)} after it; the median pre-movement ${s(st.median)}`
    : "on seeing the fire";
  return (
    <div className="linked-model">
      <div className="summary__row">
        <strong>The attempt</strong>
        <span className={`pill pill--${tone}`}>{word}</span>
      </div>
      {attempt.fireClass && (
        <p className="field__hint">
          {FIRE_CLASSES[attempt.fireClass]?.label ?? `Class ${attempt.fireClass}`}, with {EXTINGUISHER_UNITS.find((u) => u.value === attempt.unit)?.label ?? attempt.unit}.
        </p>
      )}
      {attempt.attempted !== false && Number.isFinite(t.tS) && (
        <p className="field__hint">
          Sets off at {s(attempt.tGo)} ({cue}), reaches the extinguisher at {s(attempt.tGo + (t.toExtinguisher || 0))}, readies it, and starts at {s(t.tS)}
          {attempt.capacity?.units === "m²" && Number.isFinite(attempt.burningArea)
            ? ` against ${attempt.burningArea.toFixed(2)} m² of burning liquid`
            : Number.isFinite(attempt.hrr)
              ? ` against ${kwText(attempt.hrr)}`
              : ""}
          {attempt.capacity?.units === "kW"
            ? `; the unit puts out up to ${kwText(attempt.capacity.low)} for sure and nothing above ${kwText(attempt.capacity.high)}`
            : attempt.capacity?.units === "m²"
              ? `; the unit puts out up to ${attempt.capacity.low.toFixed(2)} m² of burning liquid for sure, nothing above ${attempt.capacity.high.toFixed(2)} m²`
              : ""}
          .
          {Number.isFinite(attempt.timeLost) ? ` Time lost against leaving at once: ${s(attempt.timeLost)}.` : ""}
        </p>
      )}
      {attempt.late && <p className="field__hint">The run ended at {s(attempt.horizon)}, before the attack: its last heat release is used.</p>}
      <ul className="code-list">
        {(attempt.reasons || []).map((r, i) => (
          <li key={i} data-tone={r.status === "failure" ? "warn" : "plan"}>
            {r.text.replace(/ at t_s\b/g, " when the attack starts").replace(/\bt_s\b/g, "the attack's start")}
          </li>
        ))}
      </ul>
      {attempt.notes?.length > 0 && <p className="field__hint">Taken for this: {attempt.notes.join("; ")}.</p>}
      <p className="field__hint">The fire: {attempt.source}. Its size a rating can put out is uncertain (0.2 to 0.45 MW per A unit, and the operator), so the answer is put out, not put out, or cannot tell between.</p>
    </div>
  );
}

/** The graph in one line, at the top of the steps that use it. */
function GraphSummary({ graph, onGoTo }) {
  if (!graph) return null;
  return (
    <div className="summary">
      <div className="summary__row">
        <span>
          <strong>Graph</strong> {fmt(graph.stats.nodes)} nodes · {fmt(graph.stats.edges)} links
        </span>
        <button type="button" className="linklike" onClick={() => onGoTo("graph")}>
          Graph step
        </button>
      </div>
      {graphIsSplit(graph.stats) && <PartsNotice stats={graph.stats} brief />}
    </div>
  );
}

// --------------------------------------------------------------- pathfinding

/**
 * Changes of direction of more than 25 degrees between runs of at least
 * 0.75 m. Counting vertices instead reported every stair node, which the
 * straightened route keeps, as a turn; so did the half-step zigzag of a
 * flight, which merging short runs removes.
 */
function countTurns(raw) {
  const points = raw.length ? [raw[0]] : [];
  for (const p of raw.slice(1, -1)) {
    if (Math.hypot(...p.map((v, k) => v - points[points.length - 1][k])) >= 0.75) points.push(p);
  }
  if (raw.length > 1) points.push(raw[raw.length - 1]);
  let turns = 0;
  for (let i = 1; i + 1 < points.length; i += 1) {
    const a = points[i].map((v, k) => v - points[i - 1][k]);
    const b = points[i + 1].map((v, k) => v - points[i][k]);
    const la = Math.hypot(...a), lb = Math.hypot(...b);
    if (la < 1e-6 || lb < 1e-6) continue;
    const cos = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb);
    if (cos < Math.cos((25 * Math.PI) / 180)) turns += 1;
  }
  return turns;
}

export function RouteResult({ path }) {
  const turns = countTurns(path.straight_points || path.points);
  return (
    <section className="result" aria-live="polite" aria-label="Route result">
      <h3 className="result__title" data-tone={path.found ? "ok" : "warn"}>
        <Icon name={path.found ? "check" : "alert"} size={16} />
        {path.found ? "Route found" : "No route"}
      </h3>
      {path.found && (
        <dl className="result__grid">
          <div className="result__item">
            <dt className="result__label">Length</dt>
            <dd className="result__value result__value--lead">
              {(path.straight_length ?? path.length).toFixed(1)} m
            </dd>
          </div>
          {path.straight_length != null && (
            <div className="result__item">
              <dt className="result__label">On the grid</dt>
              <dd className="result__value result__value--muted">{path.length.toFixed(1)} m</dd>
            </div>
          )}
          <div className="result__item">
            <dt className="result__label">Turns</dt>
            <dd className="result__value">{fmt(turns)}</dd>
          </div>
          <div className="result__item">
            <dt className="result__label">Computed</dt>
            <dd className="result__value">
              {path.engine === "browser" ? "In your browser" : `On the server (${path.engine})`}
            </dd>
          </div>
        </dl>
      )}
      {path.fallback_from && (
        <p className="result__note">
          Fell back from {path.fallback_from} to {path.engine}.
        </p>
      )}
      {path.note && <p className="result__note">{path.note}</p>}
    </section>
  );
}

/**
 * The egress code check (core/codeCheck.js): per storey, the walk to an exit,
 * the exits against the occupant load and their separation; the exit doors'
 * widths; high-rise. For offices, the stricter of SBC 801-CR-2018 (Chapter 10)
 * and IBC 2021 for each limit; SBC 2024 to replace the 2018 values.
 */
export function CodeCheck({ code, settings, setSettings, onRun, onShow, ready }) {
  const result = code?.result;
  const tone = { pass: "ok", fail: "warn" };
  const mark = { pass: "Pass", fail: "Fail", "cannot tell": "Cannot tell", "n/a": "Not applicable" };
  return (
    <Section title="Code check" guide="checks.html#code" defaultOpen={false}>
      <Notes summary="The codes and their values">
        Office (Group B) egress limits: stricter of SBC 801-CR-2018 (Ch. 10) and IBC 2021. Travel is measured on the graph to nearest exit or stair; occupant load uses walkable area (lower bound).
      </Notes>
      <Toggle
        label="Automatic sprinklers (synced with Run)"
        checked={settings.codeSprinklered}
        onChange={(codeSprinklered) => setSettings({ codeSprinklered })}
        hint="Extends travel limit (90 m vs 60 m) and allows closer exits (1/3 vs 1/2 diagonal). Synced with Run."
      />
      <Button block disabled={!ready} onClick={onRun}>
        Check the egress
      </Button>
      {result && (
        <>
          <Notice tone={result.building.highRise || result.building.highRiseOpen ? "warning" : "neutral"}>
            <strong>{result.building.highRise ? "High-rise." : result.building.highRiseOpen ? "Cannot tell whether high-rise." : "Not high-rise."}</strong> {result.building.text}.
            {result.building.provisions.length > 0 && ` Check by hand: ${result.building.provisions.join("; ")}.`}
          </Notice>
          <ul className="code-list">
            {(result.missing || []).map((m) => (
              <li key={`missing ${m.elevation}`} className="code-list__storey">
                <strong>A level that is not on the graph</strong>
                <ul>
                  <li data-tone="neutral">
                    <span className="pill">{mark[m.status]}</span> {m.text}.
                  </li>
                </ul>
              </li>
            ))}
            {result.storeys.map((s) => (
              <li key={s.index} className="code-list__storey">
                <strong>
                  {s.name}
                  {s.discharge ? ", exit doors" : ""}
                </strong>{" "}
                <span className="field__hint">
                  {Math.round(s.area)} m² walkable, at least {s.occupants} occupants
                </span>
                <ul>
                  {s.checks.map((c) => (
                    <li key={c.id} data-tone={tone[c.status] || "neutral"}>
                      <span className="pill">{mark[c.status]}</span> {c.text}. <span className="field__hint">{c.clause}.</span>
                    </li>
                  ))}
                </ul>
              </li>
            ))}
            <li className="code-list__storey">
              <strong>Exit doors</strong>
              <ul>
                <li data-tone={tone[result.doors.status] || "neutral"}>
                  <span className="pill">{mark[result.doors.status]}</span> {result.doors.text}. <span className="field__hint">{result.doors.clause}.</span>
                </li>
              </ul>
            </li>
            {result.building.sprinklers && result.building.sprinklers.status !== "n/a" && (
              <li className="code-list__storey">
                <strong>Sprinklers</strong>
                <ul>
                  <li data-tone={tone[result.building.sprinklers.status] || "neutral"}>
                    <span className="pill">{mark[result.building.sprinklers.status]}</span> {result.building.sprinklers.text}. <span className="field__hint">{result.building.sprinklers.clause}.</span>
                  </li>
                </ul>
              </li>
            )}
          </ul>
          <Toggle
            label="Show the distance to spare on the graph"
            checked={Boolean(code.shown)}
            onChange={onShow}
            hint="Red: at/over limit; yellow: well within; grey: no exit reachable."
          />
          <p className="field__hint">
            Not checked: common path, dead ends, stair widths/capacity, stair enclosure. {result.limits.source}.
          </p>
        </>
      )}
    </Section>
  );
}

/**
 * The performance-based ("simulated fire") check (core/performanceCheck.js):
 * the forecast's escape deadlines against detection, alarm and pre-movement,
 * per storey. Evidence for an alternative method, beside the code check.
 */
const SPRINKLER_MODES = {
  activation: "they only open",
  evans: "they cap the fuel (Evans 1993)",
  spray: "they cap the fuel and spray (Fire-X's evaporation)",
  wetting: "they spray and wet the fuel (fitted to Evans 1993 at 0.07 mm/s)",
};
const SPRINKLER_SOURCES = { ifc: "from the IFC", rooms: "placed per room (NFPA 13)", storeys: "on a lattice over the floor (no rooms)" };

/** A run's sprinklers in a line: heads, when the first opened by both readings, how many opened, and the water. */
function sprinklerLine(live, summary) {
  const s = (x) => `${Math.round(x)} s`;
  const kw = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)} MW` : `${Math.round(x)} kW`);
  const heads = `${live.heads} heads ${SPRINKLER_SOURCES[live.source] || ""}; ${SPRINKLER_MODES[live.mode] || live.mode}`;
  if (!summary) return `${heads}; ${live.open ? `${live.open} open, the first at ${s(live.first)}` : "none open yet"}`;
  const first = (key, hrr) => {
    const opened = summary.heads.filter((h) => h[key] !== null);
    if (!opened.length) return null;
    const head = opened.reduce((a, b) => (b[key] < a[key] ? b : a));
    return `${s(head[key])} (${kw(head[hrr])})`;
  };
  const estimate = first("estimate", "hrrEstimate"), late = first("late", "hrrLate");
  const inWall = summary.heads.filter((h) => h.inWall).length, offGrid = summary.heads.filter((h) => !h.onGrid).length - inWall;
  const water = summary.stats?.emitted > 0
    ? `; ${summary.stats.emitted.toFixed(0)} kg of water${summary.stats.evaporated !== null && summary.stats.evaporated !== undefined ? `, ${summary.stats.evaporated.toFixed(1)} kg evaporated` : ""}`
    : "";
  const opened = `${summary.open.length} opened (on the ${summary.reading === "late" ? "late bound" : "estimate"})`;
  return `${heads}; the first opens at ${estimate || "none"} by the estimate, ${late || "none"} by the late bound; ${opened}${summary.covered ? `, ${summary.covered} fuel cells under them` : ""}${water}${offGrid ? `; ${offGrid} outside the fire grid` : ""}${inWall ? `; ${inWall} inside a wall on the grid, so ${inWall === 1 ? "it reads" : "they read"} no gas` : ""}`;
}

/**
 * A run's suppression systems by room use in a line: per room whose
 * detectors saw smoke, when the system was released and acted; a release
 * due after the run's end says so.
 */
function systemsLine(live, summary, horizon) {
  const s = (x) => (x === null || x === undefined ? "never" : `${Math.round(x)} s`);
  if (!summary) return live ? `${live.rooms} room${live.rooms === 1 ? "" : "s"} with a clean agent or foam; ${live.detected} detected, ${live.discharged} released so far` : "";
  const seen = summary.filter((r) => r.detectedAt !== null || r.manual);
  const parts = seen.map((r) => {
    const name = r.name || `Room ${r.id}`;
    const after = r.dischargeAt !== null && r.dischargeAt > (horizon ?? Infinity);
    const smoke = r.manual ? "released by hand" : `smoke seen at ${s(r.detectedAt)}`;
    if (after) return `${name}: ${r.system === "foam" ? "foam" : "clean agent"}, ${smoke}, release due at ${s(r.dischargeAt)}, after the run's end`;
    if (r.system === "clean-agent") return `${name}: clean agent, ${smoke}, released at ${s(r.dischargeAt)}, flames stop from ${s(r.reachesA)} (${r.extinguishing.A} %), ${r.design} % at ${s(r.floodedAt)}`;
    return `${name}: foam, ${smoke}, on from ${s(r.dischargeAt)}, a pool controlled by ${s(r.controlAt)} and out by ${s(r.outAt)}`;
  });
  const quiet = summary.length - seen.length;
  return [`${summary.length} room${summary.length === 1 ? "" : "s"} with a clean agent or foam`, ...parts, quiet ? `${quiet} saw no smoke` : null].filter(Boolean).join("; ");
}

/** The share of occupants started by t seconds after the alarm, design and measured, with their 99th percentiles. */
function PreMovementChart({ curves, measuredLabel }) {
  const W = 300, H = 128;
  const pad = { l: 30, r: 10, t: 8, b: 26 };
  const x = (t) => pad.l + (t / curves.tMax) * (W - pad.l - pad.r);
  const y = (p) => H - pad.b - p * (H - pad.t - pad.b);
  const path = (pts) => pts.map(([t, p], i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(p).toFixed(1)}`).join("");
  // Ticks every round number of seconds, four or five of them.
  const unit = [30, 60, 120, 300, 600, 1200, 1800, 3600].find((u) => curves.tMax / u <= 5) || 7200;
  const ticks = Array.from({ length: Math.floor(curves.tMax / unit) + 1 }, (_, i) => i * unit);
  const label = `Share of occupants who have started, by seconds after the alarm: design log-normal, 99th percentile ${Math.round(curves.p99)} s${
    curves.measured ? `; measured Weibull, 99th percentile ${Math.round(curves.measuredP99)} s` : ""
  }.`;
  return (
    <figure className="perf-chart" style={{ margin: "var(--space-2) 0" }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} style={{ width: "100%", height: "auto", display: "block" }}>
        {[0, 0.5, 1].map((p) => (
          <g key={p}>
            <line x1={pad.l} x2={W - pad.r} y1={y(p)} y2={y(p)} stroke="currentColor" strokeOpacity={p ? 0.15 : 0.5} />
            <text x={pad.l - 4} y={y(p) + 3} textAnchor="end" fontSize="9" fill="currentColor" fillOpacity="0.7">
              {p * 100} %
            </text>
          </g>
        ))}
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={H - pad.b + 11} textAnchor="middle" fontSize="9" fill="currentColor" fillOpacity="0.7">
            {t}
          </text>
        ))}
        <text x={(pad.l + W - pad.r) / 2} y={H - 3} textAnchor="middle" fontSize="9" fill="currentColor" fillOpacity="0.7">
          seconds after the alarm
        </text>
        <line x1={x(curves.p99)} x2={x(curves.p99)} y1={pad.t} y2={y(0)} stroke="var(--viz-path)" strokeOpacity="0.6" strokeDasharray="2 2" />
        <path d={path(curves.design)} fill="none" stroke="var(--viz-path)" strokeWidth="2" />
        {curves.measured && (
          <>
            <line x1={x(curves.measuredP99)} x2={x(curves.measuredP99)} y1={pad.t} y2={y(0)} stroke="var(--viz-fire)" strokeOpacity="0.6" strokeDasharray="2 2" />
            <path d={path(curves.measured)} fill="none" stroke="var(--viz-fire)" strokeWidth="2" strokeDasharray="6 3" />
          </>
        )}
      </svg>
      <figcaption className="field__hint">
        <span style={{ color: "var(--viz-path)" }}>Solid</span>: the design log-normal (99th percentile {Math.round(curves.p99)} s).
        {curves.measured && (
          <>
            {" "}
            <span style={{ color: "var(--viz-fire)" }}>Dashed</span>: {measuredLabel}, measured (99th percentile {Math.round(curves.measuredP99)} s).
          </>
        )}{" "}
        Dotted lines mark the 99th percentiles; a curve that levels off below 100 % is the share who never respond.
      </figcaption>
    </figure>
  );
}

/** Where the detection time came from, in words (perfReport.js planDetection's `from`). */
function detectedBy(from, detectors) {
  const words = {
    ceiling: `from the run's ${detectors ? `${detectors} ` : ""}ceiling detectors`,
    run: "from the run's smoke at head height (no detector in it: no ceiling over the fire on its grid, or an FDS replay)",
    "not in the run": "as set: the run's smoke never reached a detector's threshold",
    "no run": "as set: only a PlumeGraph run gives smoke to detect",
    "no plan": "as set: the run's smoke is read when you plan with the forecast",
    set: "as set",
  };
  return words[from] || "as set";
}

export function PerformanceCheck({ perf, stale = "", settings, setSettings, onRun, ready, onGoTo, report, batch, canAddFires, onAddFires, onStopFires, onDownloadReport, onClearReport }) {
  const tone = { pass: "ok", fail: "warn" };
  const mark = { pass: "Pass", fail: "Fail", "cannot tell": "Cannot tell" };
  const preset = presetOf(settings.perfOccupancy);
  const criterion = criterionOf(settings.perfCriterion);
  const measured = measuredOf(settings.perfMeasured);
  const choose = (id) => {
    const p = presetOf(id);
    setSettings({ perfOccupancy: id, ...(p.values || {}) });
  };
  // Typing a preset's value makes it custom: the values no longer are the preset's.
  const set = (key) => (v) => setSettings({ [key]: Math.max(0, v ?? DEFAULT_SETTINGS[key]), perfOccupancy: "custom" });
  const badPre = !(settings.perfPre1 > 0 && settings.perfPre99 > settings.perfPre1);
  const badArea = settings.perfQueues && !(settings.perfOccupantArea > 0);
  const seconds = (x) => (x === -Infinity ? "no safe time" : Number.isFinite(x) ? `${Math.round(x)} s` : "");
  const status = report.length ? worstStatus(report.flatMap((e) => e.cases.map(caseStatus))) : null;
  return (
    <Section title="Performance check (with the fire)" guide="checks.html#performance" defaultOpen={false}>
      <Notes summary="How it works">
        Checks whether each node&apos;s forecast deadline (ASET) exceeds detection, alarm, 99th-percentile pre-movement, and door queues (RSET) by the selected margin. Screening check only, not code sign-off.
      </Notes>
      <SelectField label="Occupants" value={settings.perfOccupancy} onChange={choose} options={RSET_PRESETS.map((p) => ({ value: p.id, label: p.label }))} hint={preset.source} />
      <Toggle
        label="Detection from the fire run's smoke"
        checked={settings.perfDetectionFromRun}
        onChange={(perfDetectionFromRun) => setSettings({ perfDetectionFromRun })}
        hint="PlumeGraph: virtual ceiling detectors (7 m from fire) at 0.097/m optical density (NZ C/VM2). Otherwise uses the value below."
      />
      <div className="grid-2">
        <NumberField label="Detection (s)" value={settings.perfDetection} min={0} max={1800} step={5} onChange={(v) => setSettings({ perfDetection: Math.max(0, v ?? DEFAULT_SETTINGS.perfDetection) })} />
        <NumberField label="Alarm after it (s)" value={settings.perfAlarm} min={0} max={1800} step={5} onChange={set("perfAlarm")} />
      </div>
      <div className="grid-2">
        <NumberField label="Pre-movement, 1st percentile (s)" value={settings.perfPre1} min={1} max={3600} step={5} onChange={set("perfPre1")} />
        <NumberField label="Pre-movement, 99th percentile (s)" value={settings.perfPre99} min={2} max={7200} step={5} onChange={set("perfPre99")} />
      </div>
      <NumberField label="Never respond (%)" value={settings.perfNoResponse} min={0} max={50} step={1} onChange={set("perfNoResponse")} hint={NO_RESPONSE_SOURCE} />
      <SelectField
        label="Measured pre-movement, shown beside"
        value={measured ? measured.id : "none"}
        onChange={(perfMeasured) => setSettings({ perfMeasured })}
        options={[...MEASURED_PRE.map((m) => ({ value: m.id, label: m.label })), { value: "none", label: "None" }]}
        hint={measured ? `${measured.source} Judged the same way and reported beside the design values, not in the verdict.` : "Only the design values."}
      />
      <Toggle
        label="Queues at doors"
        checked={settings.perfQueues}
        onChange={(perfQueues) => setSettings({ perfQueues })}
        hint="Queues at 1.32 p/(s m) of effective door width (IFC width or 0.813 m default, minus 0.15 m per side; NZ C/VM2)."
      />
      {settings.perfQueues && (
        <NumberField label="Floor area per occupant (m²)" value={settings.perfOccupantArea} min={0.3} max={100} step={0.5} onChange={set("perfOccupantArea")} hint={preset.load} />
      )}
      <Toggle
        label="Also with the exit nearest the fire blocked"
        checked={settings.perfBlockedExit}
        onChange={(perfBlockedExit) => setSettings({ perfBlockedExit })}
        hint="Adds a second deadline map without that exit (~2x planning time; SFEG 2025 sensitivity case). Re-plan after enabling."
      />
      <SelectField
        label="Criterion"
        value={criterion.id}
        onChange={(perfCriterion) => setSettings({ perfCriterion })}
        options={RSET_CRITERIA.map((c) => ({ value: c.id, label: c.label }))}
        hint={`${criterion.source} Sensitivity cases are judged at 1.2.`}
      />
      {badPre && <Notice tone="warning">The 99th percentile must be longer than the 1st, and both above zero.</Notice>}
      {badArea && <Notice tone="warning">Set the floor area per occupant above zero.</Notice>}
      <Button block disabled={!ready || badPre || badArea} onClick={onRun}>
        Check against the fire
      </Button>
      {!ready && (
        <p className="field__hint">
          Plan with the forecast first, with the escape-deadline map on.{" "}
          <Button size="sm" variant="ghost" onClick={() => onGoTo?.("simulate")}>
            Go to Simulate
          </Button>
        </p>
      )}
      {perf && (
        <>
          {stale && <Notice tone="warning">{stale}</Notice>}
          <Notice tone={perf.status === "pass" ? "neutral" : "warning"}>
            <strong>{mark[perf.status]}.</strong> Occupants must be able to set off up to {Math.round(perf.start)} s after ignition
            {perf.factor > 1 ? " beside an exit, and later farther away" : ""}: detection at {Math.round(perf.detection)} s,{" "}
            {detectedBy(perf.detectionFrom, perf.detectors)}; the alarm at {Math.round(perf.cue)} s; then pre-movement
            {perf.queues ? " and the queues at doors" : ""}. {perf.criterion?.label}.
          </Notice>
          <ul className="code-list">
            {perf.storeys.map((s) => (
              <li key={s.index} className="code-list__storey" data-tone={tone[s.status] || "neutral"}>
                <span className="pill">{mark[s.status]}</span> <strong>{s.name}</strong> <span className="field__hint">{s.text}.</span>
                {s.worstWait !== null && (
                  <span className="field__hint">
                    {" "}
                    Queues: {Math.round(s.occupants)} occupants; the last to start waits up to {Math.round(s.worstWait)} s at the doors.
                  </span>
                )}
                {s.measured && (
                  <span className="field__hint">
                    {" "}
                    With the measured spread: {mark[s.measured.status].toLowerCase()}
                    {s.measured.fail ? `, ${s.measured.fail} of ${s.judged} places short` : ""}; {(100 * s.measured.share).toFixed(1)} % start in time.
                  </span>
                )}
              </li>
            ))}
          </ul>
          {perf.queues?.busiest && perf.queues.busiest.wait > 0 && (
            <p className="field__hint">
              The busiest door passes {Math.round(perf.queues.busiest.persons)} people at {perf.queues.busiest.capacity.toFixed(2)} a second and holds them up to{" "}
              {Math.round(perf.queues.busiest.wait)} s; its queue clears {Math.round(perf.queues.busiest.clears)} s after ignition.
            </p>
          )}
          <PreMovementChart curves={perf.curves} measuredLabel={perf.measured?.label || ""} />
          {perf.cases?.length > 1 && (
            <ul className="code-list">
              {perf.cases.slice(1).map((c) => (
                <li key={c.id} className="code-list__storey" data-tone={tone[caseStatus(c)] || "neutral"}>
                  <span className="pill">{mark[caseStatus(c)]}</span> <strong>{c.label}</strong>{" "}
                  <span className="field__hint">
                    {c.result ? `${c.criterion}; detection at ${Math.round(c.detection)} s; the worst storey: ${c.result.storeys.find((s) => s.status === c.result.status)?.text ?? ""}.` : `${c.note}.`}
                  </span>
                </li>
              ))}
            </ul>
          )}
          {perf.coverage && <Notice tone="warning">{perf.coverage}.</Notice>}
          {perf.unsure && <p className="field__hint">Not counted as exits: {perf.unsure}.</p>}
          {perf.blockedAsked && !perf.cases?.some((c) => c.id === "exit-blocked") && (
            <p className="field__hint">The case with an exit blocked needs a plan made with that switch on: plan again.</p>
          )}
          <Notes summary="How the times are worked out">
            ASET comes from the forecast (ISO 13571 dose limit); RSET sums detection, alarm, 99th-percentile pre-movement (PD 7974-6), walk time, and door queues. Single walk speed; fire room judged like other spaces.
          </Notes>
        </>
      )}
      {(report.length > 0 || canAddFires) && (
        <div className="perf-report">
          <h4 className="choices__legend">Report: {report.length} fire{report.length === 1 ? "" : "s"}{status ? `, ${mark[status].toLowerCase()} overall` : ""}</h4>
          {report.length > 0 && (
            <ul className="code-list">
              {report.map((e, i) => (
                <li key={i} className="code-list__storey" data-tone={tone[worstStatus(e.cases.map(caseStatus))] || "neutral"}>
                  <strong>{e.label}</strong>{" "}
                  <span className="field__hint">
                    {e.cases
                      .map((c) => {
                        const worst = caseFigures(c).worstMargin ?? Infinity;
                        return `${c.id === "base" ? "base case" : c.id === "exit-blocked" ? "exit blocked" : "detector fails"}: ${mark[caseStatus(c)].toLowerCase()}${
                          worst < Infinity ? ` (worst margin ${seconds(worst)})` : ""
                        }`;
                      })
                      .join("; ")}
                    .
                  </span>
                </li>
              ))}
            </ul>
          )}
          {batch ? (
            <div className="grid-2">
              <p className="field__hint">
                Planning fire {Math.min(batch.done + 1, batch.total)} of {batch.total}…
              </p>
              <Button size="sm" variant="ghost" onClick={onStopFires}>
                Stop
              </Button>
            </div>
          ) : (
            <Button size="sm" block disabled={!canAddFires || badPre || badArea} onClick={onAddFires}>
              Add fires on every storey
            </Button>
          )}
          <p className="field__hint">
            {canAddFires
              ? "Tests up to 8 fires (2 per storey: near and far from exits) using current settings."
              : "PlumeGraph runs take minutes: move the fire, re-plan, and check to add each fire to the report."}
          </p>
          {report.length > 0 && (
            <div className="grid-2">
              <Button size="sm" onClick={onDownloadReport}>
                Download the report
              </Button>
              <Button size="sm" variant="ghost" onClick={onClearReport}>
                Clear the report
              </Button>
            </div>
          )}
        </div>
      )}
    </Section>
  );
}

/**
 * People leaving (core/crowd.js): the switch, the look and the playback
 * speed, the clock and what the walk came to.
 */
export function PeopleLeaving({ crowd, settings, setSettings, onPlay, onRestart, ready, exitCount = 0, hasExit = false }) {
  const result = crowd?.result;
  // How many turned to another exit on the way (the quickest choice).
  const turned = result?.switches ? result.switches.reduce((sum, s) => sum + (s > 0 ? 1 : 0), 0) : 0;
  // People who left by an exit well above street level (the lowest exit where that is not known): the model has no way down from it.
  const UPPER_EXIT = 1.5;
  const upperOut = result?.exits ? result.exits.reduce((sum, e) => sum + (e.above > UPPER_EXIT ? e.people : 0), 0) : 0;
  const swatch = (key, label) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 4, marginRight: 10 }}>
      <span className="picker__dot" style={{ background: `#${CROWD_COLOURS[key].toString(16).padStart(6, "0")}` }} />
      {label}
    </span>
  );
  return (
    <Section title="People leaving" guide="people-and-slime.html#people" badge={result ? `${result.people.toLocaleString()} people` : null} defaultOpen={false}>
      <Toggle
        label="Show people leaving"
        checked={settings.crowd}
        disabled={!ready}
        onChange={(on) => setSettings({ crowd: on })}
        hint={`Everyone inside walks out by ${
          settings.crowdChoice === "nearest" ? "the nearest exit" : "the exit that gets them out soonest"
        }${settings.crowdLeaveAtExit !== false ? " and leaves at the exit" : " and gathers outside it"}${settings.crowdRate > 1 ? ", played faster than real time" : ""}.`}
      />
      {settings.crowd && (
        <>
          <div className="grid-2">
            <SelectField
              label="Show them as"
              value={settings.crowdStyle}
              onChange={(crowdStyle) => setSettings({ crowdStyle })}
              options={[
                { value: "figures", label: "Figures" },
                { value: "dots", label: "Dots" },
              ]}
            />
            <SelectField
              label="Playback"
              value={String(settings.crowdRate)}
              onChange={(value) => setSettings({ crowdRate: Number(value) })}
              options={[1, 5, 10, 30].map((r) => ({ value: String(r), label: r === 1 ? "Real time" : `${r} times real time` }))}
            />
          </div>
          <SelectField
            label="Egress"
            value={settings.crowdWithFire ? "fire" : "none"}
            onChange={(value) => setSettings({ crowdWithFire: value === "fire" })}
            options={[
              { value: "none", label: "Without the fire" },
              { value: "fire", label: "With the fire" },
            ]}
            hint={
              !settings.crowdWithFire
                ? "Everyone walks out as if there were no fire."
                : !crowd?.fireActive
                  ? "They wait for the fire: start it in Run and they set off with it."
                  : crowd?.avoiding
                    ? "They keep the fire's time and keep out of places it has made untenable (as the plan reads them): they turn back for another exit, and anyone with no way out but through the fire stays where they are."
                    : "They keep the fire's time; they keep out of it once its run has finished computing, so play it again to see them turn back."
            }
          />
          {settings.crowdWithFire && crowd?.smokeModel && (
            <Toggle
              label="Slower in smoke"
              checked={settings.crowdSmokeSpeed}
              onChange={(crowdSmokeSpeed) => setSettings({ crowdSmokeSpeed })}
              hint="With a PlumeGraph run: each walks at a share of their speed set by the smoke where they stand, falling in a straight line with its extinction coefficient to a tenth (Frantzich and Nilsson's fit as FDS+Evac applies it; measured in irritant artificial smoke at extinction coefficients of about 2 to 8 per metre, so thinner smoke is its extrapolation). Exits are still chosen as if no one were slowed."
            />
          )}
          <SelectField
            label="Exits"
            value={settings.crowdExits}
            onChange={(crowdExits) => setSettings({ crowdExits })}
            options={[
              { value: "all", label: exitCount ? `Every exit out of the building (${exitCount})` : "Every exit out of the building" },
              { value: "picked", label: "Only the exit picked in Run" },
            ]}
            hint={
              settings.crowdExits === "picked"
                ? hasExit
                  ? "Everyone leaves by the one exit picked: what happens if the others are lost."
                  : "Pick an exit in Run; until then everyone uses every exit."
                : exitCount
                  ? null
                  : "The model marks no exit out of the building, so they use the exit picked in Run."
            }
          />
          <p className="field__hint">One person per {settings.perfOccupantArea} m² of floor (the floor area per occupant, set in Performance check).</p>
          <Disclosure summary="How people move">
          <SelectField
            label="Each person takes"
            value={settings.crowdChoice}
            onChange={(crowdChoice) => setSettings({ crowdChoice })}
            options={[
              { value: "quickest", label: "The quickest exit, queues counted" },
              { value: "nearest", label: "The nearest exit" },
            ]}
            hint={
              settings.crowdChoice === "quickest"
                ? "Weighs walk time plus door queue at each exit; switches where routes fork."
                : "Walks to the nearest exit and queues there."
            }
          />
          <Toggle
            label="Corridors and stairs limit the flow"
            checked={settings.crowdPassageFlow}
            onChange={(crowdPassageFlow) => setSettings({ crowdPassageFlow })}
            hint="Caps corridors (0.79 p/(s m)) and stairs (0.71 p/(s m)) by width (SFPE). Off: doors only."
          />
          <Toggle
            label="Walking speed varies over time"
            checked={settings.crowdFluctuate}
            onChange={(crowdFluctuate) => setSettings({ crowdFluctuate })}
            hint="Individual speed drifts (~16% spread, Corbetta et al. 2017)."
          />
          <SelectField
            label="Step randomness"
            value={settings.crowdSteps}
            onChange={(crowdSteps) => setSettings({ crowdSteps })}
            options={[
              { value: "exact", label: "Straight on, as before" },
              { value: "direct", label: "Mostly direct (kS 10)" },
              { value: "wandering", label: "Wandering (kS 2)" },
              { value: "disoriented", label: "Disoriented (kS 0.4)" },
            ]}
            hint={
              settings.crowdSteps === "exact"
                ? null
                : "Floor-field step choice (Kirchner & Schadschneider 2002); smaller kS adds more hesitation."
            }
          />
          {(settings.crowdFluctuate || settings.crowdSteps !== "exact") && (
            <SelectField
              label="Runs"
              value={String(settings.crowdRuns)}
              onChange={(value) => setSettings({ crowdRuns: Number(value) })}
              options={[1, 3, 5, 10].map((r) => ({ value: String(r), label: r === 1 ? "One" : `${r} seeds` }))}
              hint="Plays the first seed and reports the range across the rest (max 3 on phones)."
            />
          )}
          <Toggle
            label="A runner in an orange shirt"
            checked={settings.crowdRunnerOn}
            onChange={(crowdRunnerOn) => setSettings({ crowdRunnerOn })}
          />
          {settings.crowdRunnerOn && (
            <SelectField
              label="The runner"
              value={settings.crowdRunner}
              onChange={(crowdRunner) => setSettings({ crowdRunner })}
              options={[
                { value: "stair", label: "Down a stair, on a loop" },
                { value: "forecast", label: "The forecast's way out, on its timeline" },
              ]}
              hint={
                settings.crowdRunner === "forecast"
                  ? crowd?.planned
                    ? "The forecast's evacuee on its earliest safe route, reaching each place when the plan says: with the fire on, at the fire's time."
                    : "Plan with the forecast in Run first; until then the runner takes a stair."
                  : crowd?.result && !crowd.runner
                    ? "No walk here goes down a stair."
                    : "One of the walks down a stair, looped in real time at that walk's own speeds."
              }
            />
          )}
          <Toggle
            label="Agents leave at exits"
            checked={settings.crowdLeaveAtExit !== false}
            onChange={(crowdLeaveAtExit) => setSettings({ crowdLeaveAtExit })}
            hint="Fade out at exit doors. Turn off to show outside gathering areas."
          />
          {settings.crowdLeaveAtExit === false && (
            <>
              <Toggle
                label="Full gathering places clear"
                checked={settings.crowdShelterOn}
                onChange={(crowdShelterOn) => setSettings({ crowdShelterOn })}
                hint="Capacity is ~0.64 m²/person; oldest arrivals fade out once full."
              />
              {settings.crowdShelterOn && (
                <SelectField
                  label="Each gathering place"
                  value={String(settings.crowdShelterArea)}
                  onChange={(value) => setSettings({ crowdShelterArea: Number(value) })}
                  options={[10, 25, 50, 100].map((a) => ({ value: String(a), label: `${a} m², about ${Math.floor(a / 0.636)} people` }))}
                />
              )}
            </>
          )}
          </Disclosure>
          {crowd?.busy && <p className="field__hint">Working out everyone&apos;s walk…</p>}
          {crowd?.error && <Notice tone="warning">{crowd.error}</Notice>}
          {result && (
            <>
              {!settings.crowdWithFire && (
                <div className="grid-2">
                  <Button size="sm" onClick={onPlay}>
                    {crowd.playing ? "Pause" : "Play"}
                  </Button>
                  <Button size="sm" onClick={onRestart}>
                    From the start
                  </Button>
                </div>
              )}
              <p className="field__hint" aria-live="off">
                {/* The playback runs on a little past the last one out, for their walk to the gathering place: the clock stops at the total, and both are rounded as the notice below is. */}
                {Math.min(Math.round(crowd.time), Math.round(walkShown(result)))} s of {Math.round(walkShown(result))} s
                {clockNote(result, crowd.time, { leaveAtExit: settings.crowdLeaveAtExit !== false })}
                {settings.crowdWithFire ? ", on the fire's clock" : settings.crowdRate > 1 ? `, at ${settings.crowdRate} times real time` : ""}.
              </p>
              <p className="field__hint">
                {swatch("waiting", "not yet off")}
                {swatch("walking", "walking")}
                {swatch("held", "held up")}
                {swatch("out", "out")}
                {result.inside > 0 && swatch("inside", "still inside")}
              </p>
              <Notice tone={result.inside > 0 || result.outThroughFire > 0 || result.afterFire > 0 ? "warning" : "neutral"}>
                {result.capped
                  ? `Only ${result.people.toLocaleString()} of the ${result.wanted.toLocaleString()} people that floor holds at one per ${settings.perfOccupantArea} m² were simulated, the most at once on this device, so everyone would take longer than this`
                  : `${result.people.toLocaleString()} people, one per ${settings.perfOccupantArea} m² of walkable floor`}
                : {lastOutText(result)}
                {result.exits.length > 0 && (
                  <>
                    {" "}({result.exits.map((e) => `${e.people}`).join(", ")} through {result.exits.length} exit{result.exits.length === 1 ? "" : "s"})
                  </>
                )}
                ; the longest hold-up {Math.round(result.longestWait)} s.
                {turned > 0 ? ` ${turned.toLocaleString()} turned to another exit on the way.` : ""}
                {result.tooLarge ? " The graph is too large to weigh every exit for everyone, so each took the nearest." : ""}
                {result.unreached > 0
                  ? ` Not counted above: about ${result.trapped.toLocaleString()} more people, on ${result.unreached.toLocaleString()} walkable places that reach no exit on this graph. They could not leave; often a door or a stair is missing from the model.`
                  : ""}
                {result.outdoorArea >= 1 ? ` Nobody starts on the ${Math.round(result.outdoorArea).toLocaleString()} m² of floor that is outdoors.` : ""}
                {upperOut > 0
                  ? ` ${upperOut.toLocaleString()} left by an exit more than ${UPPER_EXIT} m above ${result.aboveStreet ? "street level" : "the lowest"}: the model shows no way down from it${settings.crowdLeaveAtExit === false ? ", so they stand at its level" : ""}.`
                  : ""}
                {Number.isFinite(result.shelter) ? ` Each gathering place holds ${result.shelter}; ${Array.from(result.goneAt).filter(Number.isFinite).length} leave a full one.` : ""}
                {result.outThroughFire > 0 ? ` ${result.outThroughFire} got out only through places the fire had already made untenable: not safely out.` : ""}
                {result.afterFire > 0 ? ` ${afterFireText(result)}` : ""}
              </Notice>
              {crowd.runs && <RunsRange runs={crowd.runs} />}
              {crowd.gpu && <p className="field__hint">Moved and drawn on the GPU: {crowd.gpu}.</p>}
              <Notes summary="How people move">
                {result.choice === "quickest"
                  ? "Chooses the locally quickest exit (re-checked every 2 s, Pathfinder style). "
                  : "Walks to the nearest exit (Carrera et al. 2019). "}
                One agent per graph node (Burstedde et al. 2001) at SFPE hydraulic speeds (1.19 m/s flat, 0.92 m/s down stairs, 0.69 m/s up) and IFC door widths (0.9 m default), with a 10 s departure stagger. Illustrative crowd model, not a calibrated evacuation tool.
              </Notes>
            </>
          )}
        </>
      )}
    </Section>
  );
}

/**
 * The range over a crowd's seeds when people move with randomness: the last
 * one out (lowest, median, highest), and anyone left inside, cut off or out
 * only through places already untenable.
 */
function RunsRange({ runs }) {
  const samples = runs.samples || [];
  // A run nobody got out of has no last one out.
  const outs = samples.filter((s) => s.lastOut > 0).map((s) => s.lastOut).sort((a, b) => a - b);
  const median = outs.length ? (outs.length % 2 ? outs[(outs.length - 1) / 2] : (outs[outs.length / 2 - 1] + outs[outs.length / 2]) / 2) : 0;
  const inside = Math.max(0, ...samples.map((s) => s.inside));
  const cut = Math.max(0, ...samples.map((s) => s.cutOff));
  const through = Math.max(0, ...samples.map((s) => s.outThroughFire || 0));
  const done = samples.length >= runs.of;
  return (
    <p className="field__hint" aria-live="polite">
      Over {samples.length} of {runs.of} runs: {outs.length ? `the last out between ${Math.round(outs[0])} and ${Math.round(outs[outs.length - 1])} s (median ${Math.round(median)} s)` : "nobody got out"}
      {outs.length > 0 && outs.length < samples.length ? `, nobody in ${samples.length - outs.length}` : ""}
      {inside > 0 ? `; up to ${inside} still inside when a walk stopped` : ""}
      {cut > 0 ? `; up to ${cut} cut off by the fire` : ""}
      {through > 0 ? `; up to ${through} out only through untenable places` : ""}.{done ? "" : " Working out the rest…"}
    </p>
  );
}

/** What the fire does to the slime's way out: a soft fire does not keep it out of closed places. */
function slimeRouteFire({ route, seconds }) {
  const some = (n) => `${n} of its ${route.nodes.length} places ${n === 1 ? "is" : "are"}`;
  if (route.met > 0) return ` Not a safe way out: ${some(route.met)} already untenable when someone leaving at once gets there.`;
  if (route.closed > 0) return ` Leaving at once keeps ahead of the fire; by ${Math.round(seconds)} s ${some(route.closed)} untenable.`;
  return "";
}

/**
 * The slime mould (core/slimeEgress.js): Jones's Physarum agents grown on the
 * walkable graph towards the exits, kept from the fire when asked; their trail
 * is drawn yellow on the graph and the start's route keeps to it.
 */
export function SlimeMould({ slime, compare = null, settings, setSettings, onGrow, onClear, ready, hasStart, fireReady }) {
  const result = slime?.result;
  const m = (x) => `${x.toFixed(1)} m`;
  const flux = result ? result.exits.reduce((s, e) => s + e.flux, 0) : 0;
  return (
    <Section title="Slime mould" guide="people-and-slime.html#slime" badge={result ? "grown" : "research"} defaultOpen={false}>
      <p className="field__hint field__hint--about">
        <em>Physarum</em> agents (Jones 2010) grow yellow escape trails toward exits, highlighting main circulation paths.
      </p>
      <p className="field__hint">Floor area per occupant: {settings.perfOccupantArea} m² (set in Performance check), for the bottlenecks&apos; people.</p>
      <SelectField
        label="The fire"
        value={settings.slimeFire}
        onChange={(slimeFire) => setSettings({ slimeFire })}
        options={[
          { value: "none", label: "Grow as if there were none" },
          { value: "soft", label: "Held back by the fire and its smoke" },
          { value: "hard", label: "Walled off from every untenable place" },
        ]}
        hint={
          settings.slimeFire === "none"
            ? null
            : !fireReady
              ? "Start a fire in Run first; a PlumeGraph run must have finished."
              : settings.slimeFire === "soft"
                ? "Smoke repels agents starting 30 s before untenability, raising cost without fully walling nodes off."
                : "Untenable nodes become solid walls during growth."
        }
      />
      <div className="grid-2">
        <Button size="sm" onClick={onGrow} disabled={!ready || slime?.busy || (settings.slimeFire !== "none" && !fireReady)}>
          {slime?.busy ? "Growing…" : result ? "Grow again" : "Grow the slime mould"}
        </Button>
        <Button size="sm" onClick={onClear} disabled={!result}>
          Clear
        </Button>
      </div>
      <Disclosure summary="Readings">
        <Toggle
          label="Desire lines"
          checked={settings.slimeDesire}
          onChange={(slimeDesire) => setSettings({ slimeDesire })}
          hint="Dark bundled paths along the trail showing main flow toward exits."
        />
        <Toggle
          label="Bottlenecks"
          checked={settings.slimeBottlenecks}
          onChange={(slimeBottlenecks) => setSettings({ slimeBottlenecks })}
          hint="Crimson markers sized by estimated queue time (1.3 p/(s m) across door or passage width)."
        />
        <Toggle
          label="Dead ends"
          checked={settings.slimeDeadEnds}
          onChange={(slimeDeadEnds) => setSettings({ slimeDeadEnds })}
          hint="Dark red: single-exit runs over the IBC 2021 corridor limit (6.1 m, or 15.2 m sprinklered)."
        />
        <Toggle
          label="Corridors it abandoned"
          checked={settings.slimeAbandoned}
          onChange={(slimeAbandoned) => setSettings({ slimeAbandoned })}
          hint="Grey: branches explored early then abandoned."
        />
        <Toggle
          label="Centre lines of rooms and corridors"
          checked={settings.slimeMedial}
          onChange={(slimeMedial) => setSettings({ slimeMedial })}
          hint="Cyan: floor medial axis (furthest from walls) for comparison with desire lines."
        />
      </Disclosure>
      {slime?.error && <Notice tone="warning">{slime.error}</Notice>}
      {result && (
        <Notice>
          {result.agents.toLocaleString()} agents for {result.steps} steps, {(result.ms / 1000).toFixed(1)} s: {flux.toLocaleString()} reached an exit,{" "}
          {result.exits.slice(0, 6).map((e) => e.flux).join(", ")}
          {result.exits.length > 6 ? ", ..." : ""} through {result.exits.length} exit{result.exits.length === 1 ? "" : "s"}.
          {result.fire === "soft"
            ? ` Held back by the fire${result.smokeSource === "visibility" ? " and the run's own smoke (its visibility, and sight shortened in it)" : ""} over ${Math.round(result.seconds)} s of it: ${result.closed.toLocaleString()} places untenable by then, ${Math.round(result.fireShare * 100)} % of the trail laid in smoke or fire.`
            : result.fire === "hard"
              ? ` Walled off from ${result.closed.toLocaleString()} untenable places.`
              : ""}{" "}
          {result.route
            ? `From the start along its tubes: ${m(result.route.length)}, against the shortest walk ${m(result.route.shortest)}.${slimeRouteFire(result)}`
            : hasStart
              ? result.fire === "hard"
                ? "The fire cuts the start off from every exit."
                : "The start reaches no exit."
              : "Pick a start to see its way out along the tubes."}
          {result.medialRoute ? ` Keeping to the medial axis: ${m(result.medialRoute.length)}.` : ""}
          {result.agreement != null ? ` ${Math.round(result.agreement * 100)} % of the desire lines lie within half a metre of the medial axis.` : ""}
        </Notice>
      )}
      {result && (result.bottlenecks?.length > 0 || result.deadEnds || result.abandonedArea > 0) && (
        <p className="field__hint">
          {result.bottlenecks?.length > 0
            ? `Bottlenecks: ${result.bottlenecks
                .slice(0, 3)
                .map((b) => `${Math.round(b.people)} people through ${b.width.toFixed(2)} m ${b.door ? "of door" : "of corridor"}, ${Math.round(b.seconds)} s`)
                .join("; ")}. `
            : "No bottleneck holds the desire lines' people 10 s or more. "}
          {result.deadEnds
            ? result.deadEnds.area > 0
              ? `Dead ends: ${Math.round(result.deadEnds.area)} m² of floor with one way out longer than ${result.deadEnds.limit.toFixed(1)} m, the longest ${result.deadEnds.worst.toFixed(1)} m. `
              : `No place has one way out longer than ${result.deadEnds.limit.toFixed(1)} m (the longest ${result.deadEnds.worst.toFixed(1)} m). `
            : "Dead ends not worked out (more than 32 exits). "}
          {result.abandonedArea > 0 ? `The slime gave up ${Math.round(result.abandonedArea)} m² it had explored.` : ""}
        </p>
      )}
      {/* Against the egress map's shortest walks on this graph (core/egressCompare.js), once both are made:
          one line, and why they differ folded, from wiki/research/egress-vs-slime-2026-11-12.md. */}
      {compare && (
        <>
          <p className="field__hint slime-compare">
            Against the shortest walks (Egress map), within {compare.near} m: {Math.round(compare.onShortest * 100)} % of its trail on them;{" "}
            {Math.round(compare.covered * 100)} % of them under a desire line
            {compare.exitsApart !== null ? `; exits split ${compare.exitsApart.toFixed(2)} apart` : ""}.
          </p>
          <Notes summary="Why they differ">
            <ul className="notes__list">
              <li>Traffic map, not per-room routing: only busy paths stay bright.</li>
              <li>3-link lookahead can steer agents toward an alternate exit near junctions (0 = same split, 1 = disjoint).</li>
              <li>One agent per node pushes dense traffic slightly off wall corners.</li>
              <li>Exit distance dominates over trail weight at default settings.</li>
            </ul>
          </Notes>
        </>
      )}
      <Notes summary="How it works">
        Jones (2010) Physarum agents sense and deposit decaying trails while exits pull by walk distance. Illustrative traffic map, not a calibrated evacuation model.
      </Notes>
    </Section>
  );
}

/**
 * The egress map (core/egressMap.js): each room's walk from its worst place,
 * the blocked-exit sweep and worst-first cascade, dead-end corridors and
 * rooms' common paths, the doors no way out can do without; and, when asked,
 * the fine grid's walk (core/floorRaster.js). Readings of the geometry, as
 * the code check's; not a compliance verdict.
 */
export function EgressMap({ egress, stale = "", settings, setSettings, onMap, onFine, onClear, ready }) {
  const r = egress?.result;
  const fine = egress?.fine;
  const m = (x) => (Number.isFinite(x) ? `${x.toFixed(1)} m` : "none");
  // The room the farthest walk starts in: a room with a corner cut off from the exits still has its longest walk.
  const walkOf = (x) => x.maxReachedDist ?? -1;
  const longest = r?.rooms?.length ? r.rooms.reduce((a, b) => (walkOf(b) > walkOf(a) ? b : a)) : null;
  const worstRoom = longest && walkOf(longest) >= r.summary.farthest - 0.05 ? longest : null;
  const cutOff = r ? r.rooms.filter((x) => x.unreached > 0).length : 0;
  const near = r ? r.rooms.filter((x) => x.near).length : 0;
  return (
    <Section title="Egress map" id="egress-map" guide="people-and-slime.html#egress-map" badge={r ? "mapped" : null} defaultOpen={false}>
      <p className="field__hint field__hint--about">The walk to the nearest exit from every place, room by room, and what closing exits does to it.</p>
      <div className="grid-2">
        <Button size="sm" onClick={onMap} disabled={!ready || Boolean(egress?.busy)}>
          {egress?.busy === "map" ? "Mapping…" : r ? "Map again" : "Map the egress"}
        </Button>
        <Button size="sm" onClick={onFine} disabled={!r || Boolean(egress?.busy)}>
          {egress?.busy === "fine" ? "Measuring…" : "Measure finely"}
        </Button>
      </div>
      {egress?.error && <Notice tone="warning">{egress.error}</Notice>}
      {stale && <Notice tone="warning">{stale}</Notice>}
      {r && (
        <Notice>
          Farthest walk {m(r.summary.farthest)}
          {worstRoom ? `, from ${worstRoom.name || "an unnamed space"} to ${worstRoom.reachedLabel}` : ""}, against {m(r.limit)}; {r.rooms.length} rooms routed
          {near ? `; ${near} within 5 % of the limit: measure them on site` : ""}
          {cutOff ? `; ${cutOff} with a place that reaches no exit` : ""}.
          {closingText(r.sweep)}
        </Notice>
      )}
      {r && (
        <>
          <Toggle label="Routes from every room" checked={settings.egressRoutes} onChange={(egressRoutes) => setSettings({ egressRoutes })} hint="Red, from each room's worst place to its exit." />
          <Toggle label="Contours every 5 m" checked={settings.egressContours} onChange={(egressContours) => setSettings({ egressContours })} hint="Lines of equal walk to the nearest exit." />
          <Toggle
            label="Dead-end corridors"
            checked={settings.egressDeadEnds}
            onChange={(egressDeadEnds) => setSettings({ egressDeadEnds })}
            hint="Corridors with one way out, against IBC 2021 1020.5; rooms are held to the common path instead."
          />
          <Toggle label="Doors no way out can lose" checked={settings.egressCritical} onChange={(egressCritical) => setSettings({ egressCritical })} hint="Violet, larger for more rooms behind the door." />
          {fine && <Toggle label="Walk measured finely" checked={settings.egressFine} onChange={(egressFine) => setSettings({ egressFine })} hint="The fine grid's walk on the floors, in 5 m bands; red past the limit." />}
          <p className="field__hint">
            {deadEndText(r.deadEnds)}{" "}
            {criticalText(r.critical)}
          </p>
          {fine && (
            <p className="field__hint">
              Measured finely ({fine.storeys[0]?.cell ?? 0.05} m cells, 16 directions):{" "}
              {fine.storeys
                .filter((s) => s.walkArea > 20 && s.farthest > 0)
                .map((s) => `${s.label || "a floor"} ${m(s.farthest)} against the graph's ${m(s.graphFarthest)}${s.missed > 0 ? ` (${Math.round(s.missed)} m² that the graph reaches is not on this grid, so the graph's walk stands)` : ""}${s.fastMarching ? `, Fast Marching within ${(Math.abs(s.fastMarching.mean) * 100).toFixed(1)} %` : ""}`)
                .join("; ")}
              .
            </p>
          )}
          <Button size="sm" variant="ghost" onClick={onClear}>
            Clear the map
          </Button>
        </>
      )}
      <p className="field__hint field__hint--about">
        Dijkstra 1959; Gromov's product; Tarjan 1974; Felzenszwalb and Huttenlocher 2012; Sethian 1996. The worst-first exit cascade and the near-limit list are Poux's (2026).
      </p>
    </Section>
  );
}

/** The rooms a storey's one measuring grid could not take in, in words: their floor is too far off its height. */
function notMeasuredText(rooms) {
  if (!rooms?.length) return "";
  const names = rooms.map((r) => r.name).filter(Boolean);
  const which = names.length ? ` (${names.slice(0, 4).join(", ")}${names.length > 4 ? ", and others" : ""})` : "";
  return ` Not measured: ${rooms.length} room${rooms.length === 1 ? "" : "s"}${which} more than 0.35 m above or below this storey's main floor.`;
}

/** The rooms with floor that no exit or stair leads to, in words. */
function noWayInText(rooms) {
  if (!rooms?.length) return "";
  const names = [...new Set(rooms.map((r) => r.name).filter(Boolean))];
  const which = names.length ? ` (${names.slice(0, 4).join(", ")}${names.length > 4 ? ", and others" : ""})` : "";
  return ` No way in found to ${rooms.length} more room${rooms.length === 1 ? "" : "s"}${which}: in the model no exit or stair leads to ${rooms.length === 1 ? "it" : "them"}.`;
}

/** How many of the audit's issues the panel lists; the CSV holds them all. */
const ISSUES_SHOWN = 8;

/** The wheelchair audit and accessible means of egress (core/accessAudit.js), from the fine grid. */
export function Accessibility({ egress, stale = "", liftsOff = false, settings, setSettings, onAudit, ready }) {
  const fine = egress?.fine;
  const storeys = (fine?.storeys || []).filter((s) => s.audit.rooms.onFoot > 0 || s.audit.notMeasured?.length || s.audit.noWayIn?.length);
  // The worst first; within one severity in storey order.
  const RANK = { high: 0, medium: 1, low: 2 };
  const issues = storeys.flatMap((s) => s.audit.issues.map((i) => ({ ...i, storeyLabel: s.label || "" }))).sort((a, b) => (RANK[a.severity] ?? 3) - (RANK[b.severity] ?? 3));
  const listed = issues.filter((i) => i.severity !== "low");
  const more = listed.length - ISSUES_SHOWN;
  const act = storeys.flatMap((s) => s.audit.act);
  const download = () => {
    const rows = [["storey", "severity", "issue", "room", "measured", "required"], ...issues.map((i) => [i.storeyLabel, i.severity, i.kind, i.name || "", i.measured, i.required])];
    const csv = rows.map((row) => row.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "accessibility-issues.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return (
    <Section title="Accessibility" id="accessibility" guide="people-and-slime.html#accessibility" badge={fine && !stale ? "audited" : null} defaultOpen={false}>
      <p className="field__hint field__hint--about">Where a wheelchair can go, what stops it, and whether it has a way out.</p>
      <SelectField
        label="Profile"
        value={settings.accessProfile}
        onChange={(accessProfile) => setSettings({ accessProfile })}
        options={[
          { value: "icc", label: "ICC A117.1 / 2010 ADA (0.915, 0.815, 1.525 m)" },
          { value: "metric", label: "Metric (0.90, 0.80, 1.50 m)" },
        ]}
        hint="Passage, door and turning circle; the Saudi code's values are to be read from SBC 201."
      />
      <Button size="sm" block onClick={onAudit} disabled={!ready || Boolean(egress?.busy)}>
        {egress?.busy === "fine" ? "Auditing…" : fine && !stale ? "Audit again" : "Audit for a wheelchair"}
      </Button>
      {fine && stale && <Notice tone="warning">{stale}</Notice>}
      {fine && !stale && (
        <>
          {storeys.map((s) => {
            const unknownEgressEntries = s.audit.egress.filter((e) => e.status === "cannot tell");
            const unknownEgress = unknownEgressEntries.length;
            const egressReasons = [...new Set(unknownEgressEntries.map((e) => e.reason).filter(Boolean))];
            const egressReasonText = egressReasons.length ? `: ${egressReasons.join("; ")}` : "";
            const uncertainRooms = s.audit.rooms.cannotTell || 0;
            const roomReasons = s.audit.rooms.cannotTellReasons?.length
              ? s.audit.rooms.cannotTellReasons
              : [...new Set(s.audit.issues.filter((i) => i.severity === "medium" && i.kind.includes("(cannot tell)")).map((i) => i.kind.replace(/\s*\(cannot tell\)\s*/i, "").toLowerCase()))];
            const roomReasonText = roomReasons.length ? `: ${roomReasons.join("; ")}` : "";
            // No room reached: by its door, or for want of a lift.
            const shutBy = s.audit.issues.find((i) => i.kind === "Revolving door" || i.kind === "Door too narrow")?.kind;
            const noneText = shutBy === "Revolving door" ? "; the way in is a revolving door" : shutBy ? "; the way in is too narrow" : s.audit.entrance ? "" : s.audit.lifts ? "; no wheelchair gets to a lift that stops here" : liftsOff ? "; the lifts are switched off (Use lifts and escalators, in Run)" : "; no lift on the graph reaches it";
            return (
              <p key={s.storey} className="field__hint">
                {(s.label || "A floor").replace(/^the/, "The")}: a wheelchair reaches {s.audit.rooms.byChair} of {s.audit.rooms.onFoot} rooms
                {uncertainRooms ? ` (${uncertainRooms} cannot tell${roomReasonText})` : ""} ({s.audit.rooms.turnable} with a turning circle)
                {s.audit.rooms.byChair === 0 && !uncertainRooms ? noneText : ""}; {s.audit.egress.filter((e) => e.ok).length} of {s.audit.egress.length} rooms have{" "}
                {s.audit.mixed ? "the accessible ways out they need (two, or one where the code allows one exit)" : s.audit.required === 2 ? "two accessible ways out" : "one accessible way out"}
                {unknownEgress ? ` (${unknownEgress} cannot tell${egressReasonText})` : ""}.
                {s.audit.bothLeaves?.byChair > s.audit.rooms.byChair
                  ? ` With both leaves of its double doors open, it reaches ${s.audit.bothLeaves.byChair} rooms; the codes want one leaf to be wide enough on its own.`
                  : ""}
                {notMeasuredText(s.audit.notMeasured)}
                {noWayInText(s.audit.noWayIn)}
              </p>
            );
          })}
          {listed.length > 0 && (
            <ul className="code-list">
              {listed.slice(0, ISSUES_SHOWN).map((i, k) => (
                <li key={k} className="code-list__storey" data-tone={i.severity === "high" ? "warn" : "neutral"}>
                  <span className="pill">{i.severity}</span> <strong>{i.kind}</strong>{" "}
                  <span className="field__hint">
                    {[i.storeyLabel, i.name].filter(Boolean).join(", ")}: {i.measured}, needs {i.required}.
                  </span>
                </li>
              ))}
              {more > 0 && (
                <li className="code-list__storey">
                  and {more} more ({listed.slice(ISSUES_SHOWN).filter((i) => i.severity === "high").length} of them high), all in the CSV below.
                </li>
              )}
            </ul>
          )}
          {act.length > 0 && <p className="field__hint">First changes: {act.map((a) => `${a.kind.toLowerCase()} ${a.label} (+${a.gain} room${a.gain === 1 ? "" : "s"})`).join("; ")}.</p>}
          <Toggle label="Show it on the floors" checked={settings.accessOverlay} onChange={(accessOverlay) => setSettings({ accessOverlay })} hint="Green a wheelchair, darker where it turns; blue cannot tell (estimated door width); amber on foot only; red neither." />
          {issues.length > 0 && (
            <Button size="sm" variant="ghost" onClick={download}>
              Download the issues (CSV)
            </Button>
          )}
        </>
      )}
      <p className="field__hint field__hint--about">An audit of the model's fixed construction, not a certification; movable furniture is not in the model.</p>
    </Section>
  );
}

export function RoutePanel({
  studio,
  onPick,
  onPlace,
  doors,
  exits,
  onNearestExit,
  nearerExit = null,
  onClearPoints,
  onFindPath,
  onCompare,
  onAlternatives,
  onGoTo,
  code,
  onCodeCheck,
  onShowTravel,
  perf,
  perfReady,
  onPerformanceCheck,
  perfReport = [],
  perfBatch = null,
  perfCanAddFires = false,
  onAddPerfFires,
  onStopPerfFires,
  onDownloadPerfReport,
  onClearPerfReport,
  crowd = null,
  onPlayCrowd,
  onRestartCrowd,
  slime = null,
  slimeCompare = null,
  slimeFireReady = false,
  onGrowSlime,
  onClearSlime,
  egress = null,
  onMapEgress,
  onMeasureFinely,
  onClearEgress,
}) {
  const { graph, points, pickMode, path, pathBusy, comparison, alternatives, settings, setSettings, capabilities } =
    studio;

  const engines = capabilities?.engines || ["fast"];
  const ready = Boolean(graph);
  const canRoute = ready && points.start && points.exit;

  return (
    <>
      <StepHeading step={3} title="Route" lead="The shortest route on the walkable graph to the exit you pick, drawn straight, and any real alternatives." />
      <GraphSummary graph={graph} onGoTo={onGoTo} />
      <div className="step-body" style={graph ? { paddingTop: "var(--space-4)" } : undefined}>
        {!ready && <Empty>Build the walkable graph first (step 2).</Empty>}

        <fieldset className="choices" disabled={!ready}>
          <legend className="choices__legend">Start and exit</legend>
          <PickRow
            name="Start"
            color="var(--viz-start)"
            point={points.start}
            active={pickMode === "start"}
            disabled={!ready}
            onPick={() => onPick("start")}
            shortcut="S"
          />
          <PickRow
            name="Exit"
            color="var(--viz-exit)"
            point={points.exit}
            active={pickMode === "exit"}
            disabled={!ready}
            onPick={() => onPick("exit")}
            shortcut="E"
          />
          <p className="field__hint field__hint--about">Points snap to the graph: only its nodes can be picked.</p>
          {exits?.nodes.length > 0 && (
            <>
              <Button size="sm" disabled={!points.start} onClick={onNearestExit}>
                Use the nearest exit door
              </Button>
              <p className="field__hint">
                {exits.nodes.length} exit door{exits.nodes.length === 1 ? "" : "s"}.
                {!points.start && " Set a start first."}
                <span className="field__hint--about">
                  {` From ${exitSourceText(exits.source)}.`}
                  {exits.finalSource &&
                    ` The nearest is one of the ${exits.final.length} that lead out of the building (${exits.finalSource}).`}
                </span>
              </p>
            </>
          )}
        </fieldset>
        {ready && <PlaceWithoutMouse kinds={["start", "exit"]} doors={doors} onPlace={onPlace} />}

        <Button variant="primary" size="lg" block busy={pathBusy} disabled={!canRoute} onClick={onFindPath}>
          Find egress route
        </Button>

        {path && <RouteResult path={path} />}
        {path?.found && nearerExit && (
          <Notice tone="warning">
            A nearer exit out of the building is {nearerExit.walk.toFixed(1)} m from the start; this route walks{" "}
            {nearerExit.route.toFixed(1)} m to the exit picked.{" "}
            <Button size="sm" onClick={onNearestExit}>
              Use the nearest exit door
            </Button>{" "}
            then find the route again.
          </Notice>
        )}

        {comparison && (
          <KeyValue entries={comparisonFacts(comparison).rows} />
        )}

        <Disclosure summary="Route options">
          <SelectField
            label="Engine"
            value={settings.engine}
            onChange={(engine) => setSettings({ engine })}
            options={[
              { value: "fast", label: "Built-in A* (in your browser)" },
              {
                value: "topologicpy",
                label: engines.includes("topologicpy") ? "TopologicPy TGraph (server)" : "TopologicPy (unavailable)",
                disabled: !engines.includes("topologicpy"),
              },
            ]}
            hint={
              engines.includes("topologicpy")
                ? "Both return a route of the same optimum cost (proved for the built-in A*, checked in tests for TGraph); where routes tie they may draw different ones. TopologicPy's TGraph.ShortestPath runs on the server, about 30 ms against 3 ms."
                : "The server could not load topologicpy, so only the built-in engine is offered."
            }
            hintAbout={engines.includes("topologicpy")}
          />
          <Toggle
            label="Draw routes straight"
            checked={settings.straightenRoutes}
            onChange={(straightenRoutes) => setSettings({ straightenRoutes })}
            hint="Straight runs, as TopologicPy's Wire.Straighten draws them, never longer than the grid route. A run whose ends both stand 0.25 m clear keeps about 0.24 m from walls at the 0.5 m grid (less on a coarser grid). Doors and stairs stay on the route. Applies to the next route."
          />
          <Button block busy={pathBusy} disabled={!canRoute || engines.length < 2} onClick={onCompare}>
            Compare both engines
          </Button>
          <Button block disabled={!points.start && !points.exit && !points.fire} onClick={onClearPoints}>
            Clear all points
          </Button>
        </Disclosure>
      </div>

      <Section title="Alternative routes" badge={alternatives ? `${alternatives.routes.length} found` : null}>
        <p className="field__hint field__hint--about">
          Is there a second way out? <strong>Different space</strong>: routes that share at most half their length
          with an earlier one, up to 1.5 times the shortest. <strong>Yen</strong>: the next cheapest routes exactly, often the
          best route with a step moved.
        </p>
        <div className="grid-2">
          <NumberField
            label="Routes"
            value={settings.altCount}
            min={2}
            max={8}
            step={1}
            onChange={(altCount) => setSettings({ altCount: altCount ?? 3 })}
          />
          <SelectField
            label="Method"
            value={settings.altMethod}
            onChange={(altMethod) => setSettings({ altMethod })}
            options={[
              { value: "distinct", label: "Different space" },
              { value: "yen", label: "Next-shortest routes (Yen)" },
            ]}
          />
        </div>
        <Button block busy={pathBusy} disabled={!canRoute} onClick={onAlternatives}>
          Find alternative routes
        </Button>
        {alternatives?.routes.length > 0 && (
          <div className="kv">
            {alternatives.routes.map((route, i) => (
              <React.Fragment key={route.rank}>
                <div className="kv__k" style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <span className="picker__dot" style={{ background: routeColor(i) }} />
                  Route {route.rank}
                </div>
                <div className="kv__v">
                  {(route.straight_length ?? route.length).toFixed(1)} m
                  {route.rank === 1
                    ? " · shortest on the grid"
                    : ` · +${Math.round((route.stretch - 1) * 100)}% · ${Math.round(route.overlap * 100)}% shared`}
                </div>
              </React.Fragment>
            ))}
          </div>
        )}
        {alternatives && (
          <Notice>
            {alternatives.note ? `${alternatives.note} ` : ""}
            {alternatives.method === "yen" ? "Yen" : "Different space"}, {alternatives.engine} engine,{" "}
            {alternatives.ms.toFixed(0)} ms.
          </Notice>
        )}
      </Section>
      <PeopleLeaving
        crowd={crowd}
        settings={settings}
        setSettings={setSettings}
        onPlay={onPlayCrowd}
        onRestart={onRestartCrowd}
        ready={Boolean(graph)}
        exitCount={exits?.final.length ?? 0}
        hasExit={Boolean(points?.exit)}
      />
      <SlimeMould
        slime={slime}
        compare={slimeCompare}
        settings={settings}
        setSettings={setSettings}
        onGrow={onGrowSlime}
        onClear={onClearSlime}
        ready={Boolean(graph)}
        hasStart={Boolean(studio.points?.start)}
        fireReady={slimeFireReady}
      />
      <CodeCheck code={code} settings={settings} setSettings={setSettings} onRun={onCodeCheck} onShow={onShowTravel} ready={Boolean(graph)} />
      <EgressMap egress={egress} settings={settings} setSettings={setSettings} onMap={onMapEgress} onFine={onMeasureFinely} onClear={onClearEgress} ready={Boolean(graph)} />
      <Accessibility egress={egress} settings={settings} setSettings={setSettings} onAudit={onMeasureFinely} ready={Boolean(graph)} />
      <PerformanceCheck
        perf={perf}
        settings={settings}
        setSettings={setSettings}
        onRun={onPerformanceCheck}
        ready={perfReady}
        onGoTo={onGoTo}
        report={perfReport}
        batch={perfBatch}
        canAddFires={perfCanAddFires}
        onAddFires={onAddPerfFires}
        onStopFires={onStopPerfFires}
        onDownloadReport={onDownloadPerfReport}
        onClearReport={onClearPerfReport}
      />
    </>
  );
}

const KIND_LABEL = { start: "Start", exit: "Exit", fire: "Fire origin" };

/**
 * Picking on the 3D model needs a mouse. This places the same points from
 * the keyboard: an exit at one of the graph's doors, or any point by its
 * coordinates, snapped to the nearest graph node as a click would be.
 */
export function PlaceWithoutMouse({ kinds, doors, onPlace, upAxis = "y" }) {
  const [kind, setKind] = useState(kinds[0]);
  const [xyz, setXyz] = useState(["", "", ""]);
  const id = useId();
  const valid = xyz.every((v) => v !== "" && Number.isFinite(Number(v)));
  return (
    <Disclosure summary="Place without the mouse">
      {doors?.length > 0 && kinds.includes("exit") && (
        <div className="field">
          <label className="field__label" htmlFor={`${id}-door`}>
            <span>Exit at a door</span>
          </label>
          <select
            id={`${id}-door`}
            value=""
            onChange={(event) => {
              const door = doors[Number(event.target.value)];
              if (door) onPlace("exit", door.point);
            }}
          >
            <option value="" disabled>
              Choose a door...
            </option>
            {doors.map((door, i) => (
              <option key={door.id} value={i}>
                {door.label}
              </option>
            ))}
          </select>
        </div>
      )}
      <fieldset className="choices">
        <legend className="choices__legend">By coordinates (model units, as shown under each point)</legend>
        {kinds.length > 1 && (
          <SelectField
            label="Point"
            value={kind}
            onChange={setKind}
            options={kinds.map((k) => ({ value: k, label: KIND_LABEL[k] }))}
          />
        )}
        <div className="grid-3">
          {["x", "y", "z"].map((axis, i) => (
            <NumberField
              key={axis}
              label={axis === upAxis ? `${axis} (height)` : axis}
              value={xyz[i] === "" ? null : Number(xyz[i])}
              optional
              step={0.1}
              onChange={(v) => setXyz((cur) => cur.map((c, j) => (j === i ? (v === null ? "" : String(v)) : c)))}
            />
          ))}
        </div>
        <Button block disabled={!valid} onClick={() => onPlace(kind, xyz.map(Number))}>
          Place {KIND_LABEL[kind].toLowerCase()}
        </Button>
      </fieldset>
    </Disclosure>
  );
}

export function PickRow({ name, color, point, active, disabled, onPick, shortcut }) {
  return (
    <div className="picker" data-active={active}>
      <span className="picker__dot" style={{ background: color }} />
      <div className="picker__body">
        <div className="picker__name">{name}</div>
        <div className="picker__coord">{active ? "click on the graph..." : coord(point)}</div>
      </div>
      <Button size="sm" onClick={onPick} disabled={disabled} title={`Shortcut: ${shortcut}`} aria-keyshortcuts={shortcut}>
        {active ? "Cancel" : point ? "Move" : "Set"} <span className="kbd">{shortcut}</span>
      </Button>
    </div>
  );
}

// ----------------------------------------------------------------- simulate

const FIRE_MODELS = [
  {
    value: "temperature",
    label: "Heat diffusion",
    description: "Each node relaxes toward its neighbours; walls slow it. Needed for hazard-weighted rerouting.",
  },
  { value: "flood", label: "Spread along links", description: "One link per step, so walls and doors shape the front." },
  { value: "radial", label: "Distance bands", description: "Straight-line distance from the origin. Ignores walls." },
];

// Offered only on a model with IfcSpace rooms (src/core/zone.js, rooms.js).
const ZONE_MODEL = {
  value: "zone",
  label: "Two-zone rooms (degrees C)",
  description:
    "A smoke layer and its gas temperature in each room, on a clock in seconds, spreading through open doors. Needs the model's rooms (IfcSpace).",
};

// The optional Flamescapes solver's two models (src/core/flamescapes.js;
// Wrede, Wagner et al. 2026): choosing one switches the solver on.
const FLAMESCAPES_HEAVIER = " Heavier: on your GPU where the browser offers WebGPU, otherwise a minute or more on the CPU.";
const FLAMESCAPES_MODELS = [
  {
    value: "flamescapes",
    label: "PlumeGraph: fire and smoke",
    description:
      "The PlumeGraph combustion solver on a grid built from the IFC: gas flow, burning of the room contents, radiation and smoke, read at head height." +
      FLAMESCAPES_HEAVIER,
  },
  {
    value: "flamescapes-embers",
    label: "PlumeGraph: fire, smoke and embers",
    description: "The PlumeGraph combustion solver, with embers carried by the hot gas that can start spot fires away from the flame." + FLAMESCAPES_HEAVIER,
  },
];

/** What the Flamescapes solver leaves out, shown with its controls (Methods has more). */
export const FLAMESCAPES_LIMITS =
  "Coarse 0.2 to 0.45 m grid (not engineering CFD): statistical room fire load, non-burning walls/slabs, " +
  "open domain sides on clipped models. " +
  validationSummary() +
  " Default walls are lumped stone (validation tests used layered walls).";

/** What grid a run was built on, for its card's note (flamescapes.worker.js describe). */
function gridNote(c) {
  if (c.policy === "speed") return " A finer grid sized to this GPU's speed: its fire differs from the standard grid's, the default.";
  if (c.policy === "finest") return " The finest grid this GPU's memory allows: its fire differs from the standard grid's, the default.";
  if (c.policy === "standard" && c.budget < STANDARD_CELLS)
    return ` This device's CPU builds a lighter grid (at most ${c.budget.toLocaleString()} cells) to keep ahead of real time: its fire can differ from the standard grid's.`;
  return c.policy === "standard" ? " The standard grid, the same on every GPU and desktop CPU." : "";
}

/** The range over a fire's repeat runs (core/forecast.js runRange), for its card. */
function repeatsLine({ of, status, tenability: t, range, stopped = 0 }) {
  const span = (s, f) => (!s ? "none" : s.min === s.max ? f(s.median) : `${f(s.median)} (${f(s.min)} to ${f(s.max)})`);
  const runs =
    status === "running" ? `${range.runs} of ${of} runs so far` : status === "stopped" ? `${range.runs} of ${of} runs (the rest stopped)` : `${range.runs} runs`;
  const first = range.firstUntenable ? span(range.firstUntenable, (s) => `${Math.round(s)} s`) : "never";
  const never = range.firstUntenable && range.noneUntenable ? `, none in ${range.noneUntenable} of them` : "";
  return (
    `${runs}, the median and its range: ${span(range.untenable, Math.round)} nodes untenable, the first at ${first}${never}; ` +
    `peak ${span(range.peakKw, (kw) => `${(kw / 1000).toFixed(2)} MW`)}; ${span(range.releasedMJ, (mj) => `${mj.toFixed(1)} MJ`)} released. ` +
    `Untenable at ${t.threshold} °C${t.smoke ? `, below ${t.visibilityLimit} m visibility` : ""} or by dose, as the plan reads it.` +
    (stopped ? ` ${stopped} of them stopped by the run check, left out.` : "")
  );
}

function itemLine(design, summary, horizon) {
  const base = `${/^[aeiou]/i.test(design.growth) ? "an" : "a"} ${design.growth} t-squared fire (${design.alpha} kW/s²), ${design.mass} kg`;
  if (!summary) return base;
  const stopped = summary.stoppedAt != null && summary.stoppedAt <= (horizon ?? Infinity);
  const what = stopped
    ? `the clean agent put it out at ${Math.round(summary.stoppedAt)} s`
    : summary.suppressed
      ? `${summary.suppressed === "foam" ? "foam-water" : "sprinkler water"} on it from ${Math.round(summary.suppressedAt)} s, decaying as Evans measured`
      : "no water reached it";
  return `${base}; ${what}; it released ${(summary.released / 1e6).toFixed(1)} MJ`;
}

/** What the two-zone model leaves out (specification section 8), shown with every result. */
const ZONE_LIMITS =
  "Pre-flashover MQH room correlations (doors open, one fire, ambient lower layer; no ceiling jet, radiation, or gases). " +
  "Screening tool only, not a substitute for CFAST, FDS, or engineering analysis.";

export function RerouteResult({ dynamicPath }) {
  const unsafe = dynamicPath.found === false;
  const heading = routeHeading(dynamicPath, dynamicPath.step);
  return (
    <section className="result" aria-live="polite" aria-label="Route during the fire">
      <h3 className="result__title" data-tone={heading.ok ? "ok" : "warn"}>
        <Icon name={heading.ok ? "check" : "alert"} size={16} />
        {heading.text}
      </h3>
      <dl className="result__grid">
        <div className="result__item">
          <dt className="result__label">Cost</dt>
          <dd className="result__value result__value--lead">{dynamicPath.cost?.toFixed(1) ?? "-"}</dd>
        </div>
        {!unsafe && (
          <div className="result__item">
            <dt className="result__label">Exit</dt>
            <dd className="result__value">{dynamicPath.otherExit ? "another exit" : "the one picked"}</dd>
          </div>
        )}
        <div className="result__item">
          <dt className="result__label">Last checked</dt>
          <dd className="result__value">step {dynamicPath.step}</dd>
        </div>
      </dl>
      {dynamicPath.note && <p className="result__note">{dynamicPath.note}</p>}
    </section>
  );
}

/**
 * Seconds, as "42.0 s" or "3 min 5 s". `round` is Math.floor for a deadline,
 * so it never reads later than it is, and Math.ceil for the first time that
 * fails, so the two never print the same.
 */
function secs(s, round = Math.round) {
  if (s === null || s === undefined || Number.isNaN(s)) return "-";
  if (s === Infinity) return "never";
  if (s < 90) return `${(round(s * 10) / 10).toFixed(1)} s`;
  const whole = round(s);
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

/** A fractional effective dose: small ones in scientific notation. */
function fed(d) {
  if (d === null || d === undefined) return "-";
  return d > 0 && d < 0.001 ? d.toExponential(1) : d.toFixed(3);
}

function Swatch({ color }) {
  return <span className="legend__swatch legend__swatch--inline" style={{ background: color }} aria-hidden="true" />;
}

/** The two-zone model's account of its fire, and its limits (specification section 8). */
function ZoneNotes({ zone, roomName }) {
  return (
    <>
      <span>
        The fire starts in {roomName || "a room"} ({zone.fireRoomArea.toFixed(0)} m², {zone.fireRoomHeight.toFixed(1)} m
        high) and grows to {Math.round(zone.Qmax).toLocaleString()} kW
        {zone.leakage
          ? ": the room has no door in the graph, so it burns on a nominal 0.1 m² leak"
          : zone.ventLimited
            ? `, as much as its doors (${zone.ventArea.toFixed(1)} m²) let it burn`
            : ""}
        .{" "}
        {zone.flashover !== null
          ? `It flashes over at ${secs(zone.flashover)}.`
          : "It does not flash over within the forecast."}{" "}
        Smoke reaches {zone.roomsReached} of {zone.rooms} rooms, and {zone.roomsUntenable} become untenable.
      </span>
      {zone.nodesInRooms < 0.999 && (
        <span>
          {Math.round(zone.nodesInRooms * 100)}% of the graph lies in a room; the rest (outside, or where the model has no
          IfcSpace) sees no fire.
        </span>
      )}
      <span className="field__hint">
        Times are seconds after ignition, and the dose is of the smoke layer&apos;s gas temperature (convective heat
        only). Limits: {ZONE_LIMITS}
      </span>
    </>
  );
}

/**
 * The plan's heading. "Safe route" only when some route is within the dose
 * limit, timed by the first such route; when every route exceeds it the
 * heading says so (review M11).
 */
function planHeading(result, inputs) {
  const depart = inputs.departAfter || 0;
  const within = result.front.find((point) => point.dose <= inputs.doseLimit);
  if (within) return { ok: true, text: `Safe route: out in ${secs(within.arrival - depart)}` };
  if (result.earliest) return { ok: false, text: `Out in ${secs(result.earliest.arrival - depart)}, ${result.unsure ? "cannot tell if within" : "above"} the dose limit` };
  return { ok: false, text: noRouteText(result).heading };
}

/** The leaving time: rounded down, and "at least" when the forecast's end, not the fire, sets it. */
function leaveWithin(result) {
  const { leaveBy } = result;
  if (!leaveBy) return result.earliest ? "too late" : noRouteText(result).leave;
  if (leaveBy.good === null) return "cannot tell";
  return `${leaveBy.horizon ? "at least " : ""}${secs(leaveBy.good, Math.floor)}`;
}

function ForecastResult({ plan, settings, deadlinesShown, roomName }) {
  const { result, inputs } = plan;
  const { earliest, leastDose, snapshot, front, truncated, coarsened, mapStep, zone, coverage, smoke } = result;
  // None where its search was cut short before it could tell.
  const unknown = result.leaveBy?.good === null, leaveBy = unknown ? null : result.leaveBy;
  // What the plan was made with, not what the fields say now (review M2).
  const depart = inputs.departAfter || 0;
  const limit = inputs.doseLimit;
  const tradeoff = front.length > 1;
  const unsafePlan = snapshot && !snapshot.safe && !snapshot.beyondForecast;
  const heading = planHeading(result, inputs);
  const changed = PLAN_SETTINGS.some((key) => settings[key] !== inputs[key]);
  // Announced by the section's status line, not here: a live region that
  // mounts with its content is not read, and this one was read again at
  // every keystroke in the settings (review m5).
  return (
    <section className="result" aria-label="Plan with the forecast" aria-busy={plan.busy || undefined}>
      <h3 className="result__title" data-tone={heading.ok ? "ok" : "warn"}>
        <Icon name={heading.ok ? "check" : "alert"} size={16} />
        {heading.text}
      </h3>
      {coverage?.clipped && (
        <Notice tone="warning">
          The PlumeGraph grid covered only the area round the fire
          {Number.isFinite(coverage.inGrid) ? ` (${Math.round(coverage.inGrid * 100)}% of the graph's nodes)` : ""}. Outside it this plan reads clear air, so routes and deadlines there are optimistic.
        </Notice>
      )}
      {smokeDoubt(smoke) && (
        <Notice tone="warning">
          The fire run lost {Math.round(100 * smoke.lost)} % of the smoke it made, so this plan reads cleaner air than the fire would leave: its routes and times are optimistic.
        </Notice>
      )}
      {changed && (
        <Notice tone="warning">The settings have changed since this plan was made. Plan again to use them.</Notice>
      )}
      <dl className="result__grid">
        <div className="result__item">
          <dt className="result__label">Leave within</dt>
          <dd className="result__value result__value--lead">{leaveWithin(result)}</dd>
        </div>
        <div className="result__item">
          <dt className="result__label">Closest call</dt>
          <dd className="result__value">
            {!earliest ? "-" : earliest.slack === Infinity ? "fire never near" : `${secs(earliest.slack)} ahead`}
          </dd>
        </div>
        <div className="result__item">
          <dt className="result__label">Least dose (FED)</dt>
          <dd className="result__value">{fed(leastDose?.dose)}</dd>
        </div>
        <div className="result__item">
          <dt className="result__label">Forecast</dt>
          <dd className="result__value">{secs(result.horizon)}</dd>
        </div>
        {zone && (
          <>
            <div className="result__item">
              <dt className="result__label">Flashover</dt>
              <dd className="result__value">{zone.flashover === null ? "not reached" : secs(zone.flashover)}</dd>
            </div>
            <div className="result__item">
              <dt className="result__label">Smoke reaches</dt>
              <dd className="result__value">
                {zone.roomsReached} of {zone.rooms} rooms
              </dd>
            </div>
          </>
        )}
      </dl>
      <div className="result__note forecast__notes">
        {!earliest && <span>{noRouteText(result).text}</span>}
        {earliest && (
          <span>
            <Swatch color={FORECAST_COLORS.earliest} />
            {earliest.slack === Infinity
              ? "The earliest safe route never passes a point the fire reaches within the forecast."
              : `The earliest safe route reaches every point before the fire makes it untenable; at its closest it is ${secs(earliest.slack)} ahead.`}
          </span>
        )}
        {leaveBy && !leaveBy.horizon && (
          <span>
            Leaving by {secs(leaveBy.good, Math.floor)} after ignition still gets out with a dose of at most {limit};
            leaving at {secs(leaveBy.bad, Math.ceil)} does not.
          </span>
        )}
        {leaveBy?.horizon && (
          <span>
            Leaving by {secs(leaveBy.good, Math.floor)} after ignition still gets out with a dose of at most {limit}. The
            forecast ends at {secs(result.horizon)}, so no later departure was checked: the real deadline may be later.
          </span>
        )}
        {leaveBy && depart > leaveBy.good && (
          <span>The departure planned, {secs(depart)} after ignition, is later than that.</span>
        )}
        {earliest && !leaveBy && (
          <span>{unknown ? "A safe route exists. The dose search was cut short before it could tell whether one stays within the dose limit." : "A safe route exists, but every one accrues more than the dose limit."}</span>
        )}
        {tradeoff && leastDose && earliest && (
          <span>
            <Swatch color={FORECAST_COLORS.leastDose} />
            The least-dose route takes {secs(leastDose.arrival - earliest.arrival)} longer and accrues{" "}
            {Math.round((1 - leastDose.dose / front[0].dose) * 100)}% less dose; {front.length} routes trade time against
            dose.
          </span>
        )}
        {unsafePlan && (
          <span>
            <Swatch color={FORECAST_COLORS.snapshot} />
            A route planned on the fire as it is at departure reaches a point {secs(snapshot.lateBy)} after it becomes
            untenable.{earliest ? " The forecast route avoids it." : result.noRoute?.why === "forecast" ? "" : " No other route is safe either."}
          </span>
        )}
        {mapStep && deadlinesShown && (
          <span>
            The graph is coloured by escape deadline: for each point, the latest departure time on a{" "}
            {mapStep.toFixed(2)} s grid that still gets out within the dose limit. It is never later than the exact
            deadline, but it can be several seconds earlier, because every walking time is rounded up to the grid.
          </span>
        )}
        {!result.deadlines && settings.showDeadlineMap && <span>Plan again to colour the graph by escape deadline.</span>}
        {truncated && (
          <span>
            The dose search hit its label budget, so the least dose shown may not be the least. The route shown is safe
            and has the dose shown.
          </span>
        )}
        {leaveBy?.truncated && (
          <span>A search for the leaving time hit its label budget, so that time may be too early.</span>
        )}
        {coarsened && (
          <span>The forecast was stored every {secs(coarsened)} to fit in memory, which only makes it more cautious.</span>
        )}
        {zone ? (
          <ZoneNotes zone={zone} roomName={roomName} />
        ) : isFlamescapes(result.model) ? (
          <span className="field__hint">
            Times are counted from ignition, on the PlumeGraph run&apos;s own clock. The dose is ISO 13571&apos;s, from the run&apos;s
            gas temperature and gases at head height.
          </span>
        ) : (
          <span className="field__hint">
            Times are counted from ignition, on the clock set for this plan ({inputs.forecastSecondsPerStep} s per fire
            step). The heat is the model&apos;s index, so the dose ranks routes under the model; it is not a measured
            dose.
          </span>
        )}
      </div>
    </section>
  );
}

/** One line for screen readers, kept mounted so that a change is read. */
function planStatus(plan) {
  if (plan.busy) return "Planning with the forecast.";
  if (!plan.result || !plan.inputs) return "";
  const { result } = plan;
  const heading = planHeading(result, plan.inputs);
  return `${heading.text}. ${result.earliest || result.leaveBy ? `Leave within ${leaveWithin(result)}.` : noRouteText(result).text}`;
}

export function ForecastSection({ studio, exits, onPlan, deadlinesShown }) {
  const { graph, points, settings, setSettings, forecastPlan, fire, modelInfo, semantics } = studio;
  const modelExits = settings.forecastExits === "model" && exits?.final.length > 0;
  const ready = Boolean(graph && points.start && points.fire && (modelExits || points.exit));
  const zone = fireModelIn(settings, modelInfo) === "zone";
  // A Flamescapes plan keeps the run's own clock and limits (forecast.worker.js).
  const flamescapes = isFlamescapes(fireModelIn(settings, modelInfo));
  // The fire room's IfcSpace name, from the model's own data (ifcSemantics.js).
  const fireRoomId = forecastPlan.result?.zone?.fireRoomId;
  const space = fireRoomId !== null && fireRoomId !== undefined ? semantics?.spaces?.find((s) => s.id === fireRoomId) : null;
  const roomName = space ? [space.longName, space.name].filter(Boolean).join(" ") || null : null;
  return (
    <Section title="Escape deadlines and forecast routes" id="forecast" guide="fire-and-smoke.html#forecast" badge={forecastPlan.result?.earliest ? "planned" : null}>
      <p className="field__hint">
        Pre-computes the fire to route against arrival-time conditions and map escape deadlines.
        {zone && " Uses the two-zone room model (gas °C, clock in s)."}
        {flamescapes && " Uses the PlumeGraph run clock and limits."}
      </p>
      {exits?.final.length > 0 && (
        <Choices
          legend="Exits"
          name="forecast-exits"
          value={settings.forecastExits}
          onChange={(forecastExits) => setSettings({ forecastExits })}
          options={[
            {
              value: "model",
              label: `All ${exits.final.length} exit${exits.final.length === 1 ? "" : "s"} out of the building`,
              description: `From ${exits.finalSource || exitSourceText(exits.source)}.`,
            },
            { value: "picked", label: "The exit you picked", description: "Set in the Route step." },
          ]}
        />
      )}
      {zone && (
        <Disclosure summary="The room fire" defaultOpen>
          <div className="grid-2">
            <SelectField
              label="Growth"
              value={settings.zoneGrowth}
              options={ZONE_GROWTH}
              onChange={(zoneGrowth) => setSettings({ zoneGrowth })}
            />
            <NumberField
              label="Peak heat release (kW)"
              value={settings.zonePeakKw}
              min={50}
              max={50000}
              step={250}
              onChange={(v) => setSettings({ zonePeakKw: v ?? 5000 })}
            />
          </div>
          <p className="field__hint field__hint--about">
            A t-squared fire in the room of the fire origin, capped at this peak or at what the room&apos;s doors let it
            burn, whichever is lower.
          </p>
          <Toggle
            label="Smoke at head height is untenable"
            checked={settings.zoneSmoke}
            onChange={(zoneSmoke) => setSettings({ zoneSmoke })}
            hint="A point closes once its room's smoke layer is down to 1.8 m, however hot; off, only from the gas temperature below."
          />
        </Disclosure>
      )}
      <Disclosure summary="Clock, speed and limits">
        <div className="grid-2">
          {zone ? (
            <NumberField
              label="Forecast length (s)"
              value={settings.zoneHorizon}
              min={60}
              max={1800}
              step={30}
              onChange={(v) => setSettings({ zoneHorizon: v ?? 600 })}
            />
          ) : !flamescapes ? (
            <NumberField
              label="Seconds per fire step"
              value={settings.forecastSecondsPerStep}
              min={0.5}
              max={60}
              step={0.5}
              onChange={(v) => setSettings({ forecastSecondsPerStep: v ?? 5 })}
              hint="The graph fire models count steps; this sets the clock."
            />
          ) : null}
          <NumberField
            label="Walking speed (m/s)"
            value={settings.walkSpeed}
            min={0.2}
            max={3}
            step={0.1}
            onChange={(v) => setSettings({ walkSpeed: v ?? 1.2 })}
          />
          {zone ? (
            <NumberField
              label="Untenable from (gas °C)"
              value={settings.zoneUntenableC}
              min={30}
              max={200}
              step={5}
              onChange={(v) => setSettings({ zoneUntenableC: v ?? 60 })}
            />
          ) : !flamescapes ? (
            <NumberField
              label="Untenable from (model °C)"
              value={settings.untenableAbove}
              min={25}
              max={120}
              step={5}
              onChange={(v) => setSettings({ untenableAbove: v ?? 80 })}
            />
          ) : null}
          <NumberField
            label="Leave after (s)"
            value={settings.departAfter}
            min={0}
            step={5}
            onChange={(v) => setSettings({ departAfter: v ?? 0 })}
            hint="Counted from ignition."
          />
        </div>
        <NumberField
          label="Toxic dose limit (FED)"
          value={settings.doseLimit}
          min={0.01}
          max={1}
          step={0.05}
          onChange={(v) => setSettings({ doseLimit: v ?? 0.3 })}
          hint="ISO 13571 uses an FED of 0.3 to protect most occupants and 1 for the average adult."
        />
        <Toggle
          label="Colour the graph by escape deadline"
          checked={settings.showDeadlineMap}
          onChange={(showDeadlineMap) => setSettings({ showDeadlineMap })}
        />
      </Disclosure>
      <Button block busy={forecastPlan.busy} disabled={!ready || fire.running || fire.starting} onClick={onPlan}>
        Plan with the forecast
      </Button>
      {!ready && graph && (
        <p className="field__hint">
          Needs a start{modelExits ? "" : " and an exit"} (Route step) and a fire origin.
        </p>
      )}
      <p className="visually-hidden" role="status">
        {planStatus(forecastPlan)}
      </p>
      {forecastPlan.result && forecastPlan.inputs && (
        <ForecastResult plan={forecastPlan} settings={settings} deadlinesShown={deadlinesShown} roomName={roomName} />
      )}
    </Section>
  );
}

/**
 * How far the policy's return falls short of the best within the step limit,
 * as a share of the best's size. Flagged above 5%: a gap of a few thousandths
 * is a tie broken another way, not a worse policy.
 */
const RETURN_SHORTFALL_WARN = 0.05;
function returnShortfall(r) {
  return Math.max(0, r.optimal_return - r.policy_return) / Math.max(Math.abs(r.optimal_return), 1e-9);
}
function returnVsBest(r) {
  const gap = returnShortfall(r);
  const pct = gap * 100;
  const short = pct < 0.5 ? "" : `, ${pct < 10 ? pct.toFixed(1) : Math.round(pct)}% short`;
  return `${r.policy_return.toFixed(2)} / ${r.optimal_return.toFixed(2)}${short}`;
}

/**
 * The GPU the browser gives WebGPU, named before any run (one adapter
 * request), and whether it is the integrated one; how to use a laptop's
 * faster card is a link on the run card, printed once (FasterGpuLink).
 */
export function GpuNote() {
  const [gpu, setGpu] = useState(undefined);
  useEffect(() => {
    let live = true;
    detectGpu()
      .then((g) => live && setGpu(g ? g.name : null))
      .catch(() => live && setGpu(null));
    return () => {
      live = false;
    };
  }, []);
  if (gpu === undefined) return null;
  if (gpu === null) return <p className="field__hint">This browser offers no WebGPU here, so the fire runs on the CPU.</p>;
  return (
    <p className="field__hint">
      This browser&apos;s WebGPU device: {gpu}{integratedGpu(gpu) ? ", the integrated graphics" : ""}.
    </p>
  );
}

/**
 * A run until the fire service arrives (core/fireService.js): how long it
 * lasts and from what, whether it lies past the tested times, and roughly how
 * long it takes to compute. The estimate is at the pace of the last run timed
 * here on the same backend and grid; else, on the standard grid, at least the
 * GPU's kept speed allows (measured on a larger grid); else not known.
 */
export function ServiceRunNote({ settings, pace, gpuSpeed }) {
  const { detection, response, arrival, horizon, capped, beyondTested } = serviceArrival(settings.perfDetection, serviceResponse(settings));
  // Where the response comes from: the preset's standard, or nothing for the user's own.
  const preset = SERVICE_PRESETS.find((p) => p.id === settings.flamescapesServicePreset && p.source);
  const frames = Math.max(1, Math.min(120, settings.fireMaxSteps, Math.floor(horizon)));
  const apart = horizon / frames;
  const grid = settings.flamescapesCalibratedGrid ? "calibrated" : settings.flamescapesGridPolicy;
  let compute;
  if (pace && pace.backend === settings.flamescapesBackend && pace.grid === grid) {
    compute =
      `About ${durationText(computeSeconds(horizon, pace))} to compute, at the pace of the last run here ` +
      `(${durationText(pace.simulated)} simulated in ${durationText(pace.wallMs / 1000)} on ${pace.kind === "gpu" ? "the GPU" : "one CPU core"}); ` +
      "longer if the fire grows faster than that one did.";
  } else if (gpuSpeed?.rate > 0 && grid === "standard" && settings.flamescapesBackend === "auto") {
    compute = `At least about ${durationText(computeSeconds(horizon, gpuPace(gpuSpeed.rate, STANDARD_CELLS)))} to compute on ${gpuSpeed.name}, at the speed kept in this browser, which was measured on a larger grid.`;
  } else {
    compute = "How long it takes to compute is known once a run has been timed on this device.";
  }
  if (!(pace?.kind === "cpu" && pace.grid === grid && pace.backend === settings.flamescapesBackend)) compute += " One CPU core takes several times as long as a GPU.";
  return (
    <Notice tone={capped || beyondTested ? "warning" : "neutral"}>
      <strong>
        The fire runs {durationText(horizon)} ({horizon.toLocaleString()} s).
      </strong>{" "}
      Detection at {Math.round(detection)} s, the time set under Performance check in the Route step (a run&apos;s own smoke detectors are
      read only after it), and the fire service {durationText(response)} after it
      {preset ? `: ${preset.source}` : ""}. Counted from
      detection, as if the alarm reached the fire service at once.
      {capped ? ` The run stops at ${SERVICE_HORIZON_MAX.toLocaleString()} s, before they arrive at ${Math.round(arrival).toLocaleString()} s.` : ""}
      {beyondTested
        ? ` Runs beyond ${COVERED.horizon} s lie outside the tested range: the held-out fire tests ran ${COVERED.times}, and the run card says so.`
        : ""}{" "}
      Kept as {frames} frames {apart < 10 ? apart.toFixed(1) : Math.round(apart)} s apart (Steps, under Rerouting and timing). {compute}
    </Notice>
  );
}

/** How to give the browser a laptop's faster card, in the guide: one line, printed once (the run card). */
function FasterGpuLink() {
  return (
    <a href={`${import.meta.env.BASE_URL}docs/fire-and-smoke.html#faster-gpu`} target="_blank" rel="noopener">
      Use the faster GPU
    </a>
  );
}

/**
 * Progress and state of a Flamescapes run. It leads with one line on what the
 * held-out tests support for what it draws (core/calibrationStatus.js
 * validationVerdict), then the time, the heat release and what responded;
 * the openings, embers, measures, first item, grid, the full statement and
 * the backend's notes are under More (the card was 1,600 px long).
 */
export function CombustionStatus({ combustion, running, smokeControl = null }) {
  if (!combustion) return null;
  const done = combustion.time >= (combustion.horizon ?? Infinity) - 1e-6;
  // A run the health guard stopped (core/flamescapes.js HEALTH) says why and when.
  const stopped = combustion.health && combustion.health.ok === false ? combustion.health : null;
  const integrated = combustion.backend?.kind === "gpu" && integratedGpu(combustion.backend.name);
  const smokeNote = smokeControlLine(combustion.smokeControl || smokeControl, combustion.smokeExhaust || null);
  const smokeExhaustNote = smokeExhaustCardLine(combustion.smokeExhaust);
  const fdsBoxLine = combustion.imported && combustion.box ? fdsBoxNote(combustion.box) : null;
  const verdict =
    !combustion.imported && combustion.cell > 0
      ? combustion.solver === "previous"
        ? "Run on the previous solver: not checked against measured fires."
        : validationVerdict(combustion.cell, { peakKW: combustion.peak ?? null, horizon: combustion.horizon ?? null })
      : null;
  return (
    <section className="result" aria-live="polite" aria-label={combustion.imported ? "FDS replay" : "PlumeGraph run"}>
      <h3 className="result__title" data-tone={stopped ? "warn" : "ok"}>
        <Icon name={stopped ? "alert" : done ? "check" : "info"} size={16} />
        {combustion.imported
          ? done
            ? "FDS 6.11.2 replay complete"
            : "FDS 6.11.2 replay"
          : stopped
            ? "PlumeGraph run stopped"
            : done
              ? "PlumeGraph run complete"
              : running
                ? "PlumeGraph is computing"
                : "PlumeGraph run"}
      </h3>
      {fdsBoxLine && (
        <p className="result__note" role="note">
          {fdsBoxLine}
        </p>
      )}
      {stopped && (
        <p className="result__note">
          Stopped at {Math.round(stopped.time)} s: {healthReason(stopped)}. The frames before it play; the run is not kept in this browser.
        </p>
      )}
      {combustion.replayed && (
        <p className="result__note">
          Played from this browser&apos;s kept runs (computed {new Date(combustion.replayed).toLocaleString()}), not computed again.
        </p>
      )}
      {verdict && <p className="result__verdict">{verdict}</p>}
      <dl className="result__grid">
        <div className="result__item">
          <dt className="result__label">Simulated</dt>
          <dd className="result__value result__value--lead">
            {Math.round(combustion.time ?? 0)} / {Math.round(combustion.horizon ?? 0)} s
          </dd>
        </div>
        <div className="result__item">
          <dt className="result__label">Heat release</dt>
          <dd className="result__value">
            {Math.round(combustion.hrr ?? 0)} kW (peak {Math.round(combustion.peak ?? 0)} kW)
          </dd>
        </div>
        {combustion.detectors === 0 && combustion.time > 0 && !combustion.imported && combustion.backend?.kind !== "fds" && (
          <div className="result__item">
            <dt className="result__label">Smoke detectors</dt>
            <dd className="result__value">No ceiling over the fire on this run&apos;s grid, so no smoke detector is placed</dd>
          </div>
        )}
        {combustion.detectors > 0 && (
          <div className="result__item">
            <dt className="result__label">Smoke detectors</dt>
            <dd className="result__value">
              {combustion.detectors} under the ceiling, 7 m from the fire or as far as its room allows:{" "}
              {combustion.detectedAt !== null && combustion.detectedAt !== undefined ? `the first responds at ${Math.round(combustion.detectedAt)} s` : "none has responded"}
            </dd>
          </div>
        )}
        {combustion.sprinklers && (
          <div className="result__item">
            <dt className="result__label">Sprinklers</dt>
            <dd className="result__value">
              {sprinklerLine(combustion.sprinklers, combustion.sprinklerSummary)}
              <span className="field__hint">
                {" "}
                Cross-validated on 29 tests (71 heads, 10 W/(m² K) walls): median first-head time 0.96 to 1.10x measured (~10% late in small rooms). Late bound is indicative only.
              </span>
            </dd>
          </div>
        )}
        {(combustion.systems || combustion.systemsSummary) && (
          <div className="result__item">
            <dt className="result__label">Systems</dt>
            <dd className="result__value">{systemsLine(combustion.systems, combustion.systemsSummary, combustion.horizon)}</dd>
          </div>
        )}
        {combustion.layeredWalls && (
          <div className="result__item">
            <dt className="result__label">Walls</dt>
            <dd className="result__value">
              {layeredWallsSummaryLine(combustion.layeredWalls)}
              <span className="field__hint"> ({layeredWallsUnmatchedLine(combustion.layeredWalls)})</span>
            </dd>
          </div>
        )}
        {smokeExhaustNote && (
          <div className="result__item">
            <dt className="result__label">Smoke exhaust</dt>
            <dd className="result__value">{smokeExhaustNote}</dd>
          </div>
        )}
        {combustion.repeats && (
          <div className="result__item">
            <dt className="result__label">Repeat runs</dt>
            <dd className="result__value">{repeatsLine(combustion.repeats)}</dd>
          </div>
        )}
      </dl>
      {smokeNote && <p className="result__note" role="note">{smokeNote}</p>}
      {combustion.covered === false && (
        <p className="result__note" role="note">No ceiling or roof over the fire on this model: smoke leaves to the open air.</p>
      )}
      {combustion.unsealed > 0 && (
        <p className="result__note" role="note">
          {combustion.unsealed === 1 ? "1 shut window or door" : `${combustion.unsealed} shut windows or doors`} could not be made airtight on the grid; smoke may pass {combustion.unsealed === 1 ? "it" : "them"}.
        </p>
      )}
      {smokeLine(combustion.smokeSummary) && <Notice tone="warning">{smokeLine(combustion.smokeSummary)}</Notice>}
      {combustion.backend && (
        <p className="result__note">
          {combustion.backend.kind === "fds" ? (
            `Replayed from ${combustion.backend.name}.`
          ) : (
            <>
              Running on {combustion.backend.kind === "gpu" ? "the GPU (WebGPU)" : "one CPU core"}: {combustion.backend.name}
              {integrated ? ", the integrated graphics. " : ". "}
              {integrated && <FasterGpuLink />}
            </>
          )}
        </p>
      )}
      <Notes summary="More">
        <dl className="result__grid">
          {combustion.openings && (
            <div className="result__item">
              <dt className="result__label">Openings</dt>
              <dd className="result__value">
                {combustion.openings.doorCount} doors {combustion.openings.doors}, {combustion.openings.windowCount} windows {combustion.openings.windows}
                {combustion.openings.ventilation === "running"
                  ? `; ventilation running through ${combustion.openings.ductCells} of ${combustion.openings.terminals} air terminals`
                  : combustion.openings.terminals
                    ? `; ventilation off (${combustion.openings.terminals} air terminals)`
                    : "; no air terminals in the model"}
              </dd>
            </div>
          )}
          {/* Off says so, so "0 thrown" never reads as embers that failed to fly. */}
          <div className="result__item">
            <dt className="result__label">Embers</dt>
            <dd className="result__value">
              {combustion.embersOn ? `on: ${combustion.embers ?? 0} thrown, ${combustion.spots ?? 0} spot fires` : "off"}
            </dd>
          </div>
          <div className="result__item">
            <dt className="result__label">Measures</dt>
            <dd className="result__value">
              {combustion.extras ? "heat, smoke, CO, CO₂, O₂" : combustion.extrasDropped ? "heat, smoke, CO (the rest would not fit in memory)" : "heat, smoke, CO"}
            </dd>
          </div>
          {combustion.designFire && (
            <div className="result__item">
              <dt className="result__label">First item</dt>
              <dd className="result__value">{itemLine(combustion.designFire, combustion.itemSummary, combustion.horizon)}</dd>
            </div>
          )}
          {Number.isFinite(combustion.contents?.area) && (
            <div className="result__item">
              <dt className="result__label">Room contents</dt>
              <dd className="result__value">
                {combustion.contents.area > 0
                  ? `${Math.round(combustion.contents.area)} m² of floor, ${(combustion.contents.energy / 1e9).toFixed(combustion.contents.energy < 1e10 ? 1 : 0)} GJ`
                  : "none on the grid: only the first item burns"}
              </dd>
            </div>
          )}
          {combustion.openings?.roomFloors > 0 && (
            <div className="result__item">
              <dt className="result__label">Floors</dt>
              <dd className="result__value">
                {combustion.openings.roomFloors === 1 ? "1 room has" : `${combustion.openings.roomFloors} rooms have`} no floor slab in the file: the run takes the bottom of {combustion.openings.roomFloors === 1 ? "the room" : "each"} as its floor, so no smoke passes through it.
              </dd>
            </div>
          )}
          {combustion.layeredWalls && (
            <div className="result__item">
              <dt className="result__label">IFC wall materials</dt>
              <dd className="result__value">
                {combustion.layeredWalls.elementsMatched} of {combustion.layeredWalls.elementsTotal} enclosure elements matched across{" "}
                {combustion.layeredWalls.distinctBuildups} build-ups ({combustion.layeredWalls.slots?.length ?? 1} solver slots).
                {combustion.layeredWalls.unmatchedNames?.length > 0
                  ? ` Unmatched (stone fallback): ${combustion.layeredWalls.unmatchedNames.join(", ")}.`
                  : " All IFC material names matched."}
              </dd>
            </div>
          )}
          {combustion.imported && combustion.box && (
            <div className="result__item">
              <dt className="result__label">FDS box</dt>
              <dd className="result__value">
                Origin ({combustion.box.origin.map((v) => Number(v).toFixed(2)).join(", ")}) m; size {combustion.box.size.map((v) => Number(v).toFixed(1)).join(" x ")} m
              </dd>
            </div>
          )}
          {combustion.grid && (
            <div className="result__item">
              <dt className="result__label">Grid</dt>
              <dd className="result__value">
                {combustion.grid.join(" x ")} of {combustion.cell?.toFixed(2)} m
              </dd>
            </div>
          )}
          {/* What held-out measured fires support on this run's cells, in full (core/calibrationStatus.js). */}
          {combustion.cell > 0 && (
            <div className="result__item">
              <dt className="result__label">Checked against measured fires</dt>
              <dd className="result__value">
                {combustion.solver === "previous"
                  ? "Run on the previous solver (the site's until 2026-11-12), kept to compare with: it was not checked against measured fires, and its transport made heat as gases mixed (up to half again in a minute in a sealed test box)."
                  : validationLine(combustion.cell, { peakKW: combustion.peak ?? null, horizon: combustion.horizon ?? null })}
              </dd>
            </div>
          )}
        </dl>
        {combustion.resized
          ? " The GPU stepped the first grid slower than three times real time, so the fire started again on a coarser grid it keeps up with."
          : combustion.restarted
            ? " The GPU stopped partway, so the fire started again on the CPU."
            : ""}
        {gridNote(combustion)}
        {combustion.clipped
          ? " Model exceeds grid budget: domain is clipped around the fire with open sides; outside nodes read clear air."
          : ""}
      </Notes>
    </section>
  );
}


/** Likely ignition points: the review's scenarios matched in this model, ranked. */
export function IgnitionPoints({ ignition, onFind, onUse, disabled }) {
  const { busy, candidates, left, occupancy, context } = ignition || {};
  const pct = (x) => (x == null ? "unknown" : `${(x * 100).toFixed(x < 0.01 ? 1 : 0)}%`);
  return (
    <Disclosure summary="Likely ignition points">
      <p className="field__hint field__hint--about">
        Matched by IFC class, name, or room and ranked by fire-death share (US homes 2019-2023). Sources in Methods.
      </p>
      <SelectField
        label="Occupancy"
        value={occupancy || "residential"}
        onChange={(value) => onFind(value, context)}
        options={[
          { value: "residential", label: "Residential" },
          { value: "non-residential", label: "Non-residential" },
        ]}
      />
      <SelectField
        label="Cause"
        value={context || "any"}
        onChange={(value) => onFind(occupancy, value)}
        options={IGNITION_CONTEXTS.map((c) => ({ value: c.id, label: c.label }))}
        hint="Narrows the list to one cause; a gas fire starts as class B, whatever the appliance."
      />
      <Button block busy={busy} disabled={disabled} onClick={() => onFind(occupancy, context)}>
        Find in this model
      </Button>
      {candidates && !candidates.length && !left && (
        <p className="field__hint">
          No appliance, furniture, heater or named room was found to suggest an origin. Pick one on the graph.
        </p>
      )}
      {candidates?.length > 0 && (
        <ul className="ignition-list">
          {candidates.map((c) => (
            <li key={`${c.byRoom ? "r" : "e"}${c.itemId}`} className="ignition-list__item">
              <div>
                <strong>{c.scenario.label}</strong>{" "}
                <span className="pill">Class {c.scenario.fireClass}</span>
                <div className="field__hint">
                  {c.byRoom ? "Room" : "Element"}: {c.name || "unnamed"}. {pct(c.weight)} of fire deaths
                  {c.estimated ? " (estimated)" : ""}; match {Math.round(c.confidence * 100)}%.
                </div>
              </div>
              <Button size="sm" onClick={() => onUse(c)}>
                Start here
              </Button>
            </li>
          ))}
        </ul>
      )}
      {candidates && left > 0 && (
        <p className="field__hint">
          {left === 1 ? "1 likely place is" : `${left} likely places are`} not listed: no walkable floor was found there.{candidates.length ? "" : " Pick an origin on the graph."}
        </p>
      )}
    </Disclosure>
  );
}

/** The sprinkler layout in brief: how many heads and from where, and the rooms whose rules fail or cannot be told. */
export function SprinklerLayout({ plan, busy, onRedo }) {
  const mark = { pass: "Pass", fail: "Fail", "cannot tell": "Cannot tell", required: "Required", "not required": "Not required" };
  const tone = { pass: "ok", fail: "warn", required: "warn" };
  if (busy) return <p className="field__hint">Laying out the sprinklers…</p>;
  if (!plan) return null;
  // Rooms laid out, judged by their placement rules; obstructions (beams,
  // ducts) only when a structural or MEP model gave them (step 1), else the
  // check cannot be told for every room alike.
  const all = plan.rooms || [];
  const rooms = all.filter((r) => r.status !== "n/a");
  const skipped = all.length - rooms.length;
  const placement = (r) => r.placement ?? r.status;
  const failing = rooms.filter((r) => placement(r) === "fail");
  const open = rooms.filter((r) => placement(r) === "cannot tell");
  const where =
    plan.source === "ifc"
      ? "read from the IFC"
      : plan.source === "rooms"
        ? `placed by NFPA 13 in ${rooms.length - (plan.bareStoreys?.length || 0)} rooms${plan.bareStoreys?.length ? `, and on a lattice over ${plan.bareStoreys.length} storey${plan.bareStoreys.length === 1 ? "" : "s"} with no rooms` : ""}`
        : plan.source === "storeys"
          ? "placed on a lattice over the walkable floor (the model has no rooms)"
          : "none";
  return (
    <div className="sprinkler-layout">
      <Notice tone={failing.length ? "warning" : "neutral"}>
        <strong>{plan.heads.length} sprinkler heads</strong>, {where}
        {plan.note ? ` (${plan.note})` : ""}.
        {rooms.length > 0 && ` ${rooms.length - failing.length - open.length} meet every placement rule, ${failing.length} fail one, ${open.length} cannot be told.`}
        {skipped > 0 && ` ${skipped} spaces not laid out (shafts, spaces drawn over smaller rooms, or outside the building: roofs, terraces, balconies).`}
        {rooms.length > 0 && !plan.obstructionCount && " Obstructions (beams, ducts) are not checked without a structural or MEP model (step 1)."}
        {plan.obstructionCount > 0 && ` Checked against ${plan.obstructionCount} beams and ducts (NFPA 13's beam, three times and wide rules).`}
        {plan.obstructions &&
          ` Against ${plan.obstructions.notes?.[0] || "the beams and ducts"}: ${plan.obstructions.failing} heads fail the beam or three times rule${plan.obstructions.wide ? `, ${plan.obstructions.wide} obstructions wider than 1.2 m` : ""}.`}
      </Notice>
      {plan.roomless?.length > 0 && (
        <Notice tone="warning">
          {plan.roomless.map((r) => `${Math.round(r.area)} m² of floor on storey ${r.index + 1}`).join(", ")} {plan.roomless.length === 1 && plan.roomless[0].area < 2 ? "is" : "are"} in no room (IfcSpace) and have no heads.
        </Notice>
      )}
      {(plan.requirement || []).length > 0 && (
        <ul className="code-list">
          {plan.requirement.map((r, i) => (
            <li key={i} className="code-list__storey" data-tone={tone[r.status] || "neutral"}>
              <span className="pill">{mark[r.status] || r.status}</span> <span className="field__hint">{r.text}</span>
            </li>
          ))}
        </ul>
      )}
      {(plan.notes || []).filter((n) => /^obstructions:/.test(n)).map((n) => (
        <p key={n} className="field__hint">
          {n[0].toUpperCase() + n.slice(1)}.
        </p>
      ))}
      {failing.length + open.length > 0 && (
        <ul className="code-list">
          {[...failing, ...open].slice(0, 8).map((r) => (
            <li key={r.id} className="code-list__storey" data-tone={tone[r.status] || "neutral"}>
              <span className="pill">{mark[r.status] || r.status}</span> <strong>{r.name || `Room ${r.id}`}</strong>{" "}
              <span className="field__hint">
                {(r.checks || [])
                  .filter((c) => c.status !== "pass" && (c.id !== "obstructions" || plan.obstructionCount > 0))
                  .map((c) => c.text)
                  .join("; ")}
                .
              </span>
            </li>
          ))}
          {failing.length + open.length > 8 && <li className="field__hint">and {failing.length + open.length - 8} more rooms.</li>}
        </ul>
      )}
      <Button size="sm" onClick={onRedo}>
        Lay out again
      </Button>
    </div>
  );
}

const SYSTEM_WORDS = { water: "Water", "clean-agent": "Clean agent", foam: "Foam", none: "None" };
const UNIT_WORDS = { "co2-2": "carbon dioxide", "foam-9.5": "class B foam", "wet-chemical-6": "class K wet chemical" };

/** Suppression systems by room use in brief: the counts, the clean-agent and foam rooms and why, and their own extinguishers. */
export function SystemsPlan({ plan, busy, onRedo }) {
  if (busy) return <p className="field__hint">Assigning the systems…</p>;
  if (!plan) return null;
  if (plan.noRooms) {
    return <Notice tone="warning">The model has no rooms (IfcSpace). Systems are assigned by room name, so none can be given here.</Notice>;
  }
  const special = plan.rooms.filter((r) => r.system === "clean-agent" || r.system === "foam");
  const units = {};
  for (const u of plan.units || []) units[u.unit] = (units[u.unit] || 0) + 1;
  return (
    <div className="sprinkler-layout">
      <Notice tone="neutral">
        {plan.lines.map((line) => `${line[0].toUpperCase()}${line.slice(1)}.`).join(" ")}
      </Notice>
      {special.length > 0 && (
        <ul className="code-list">
          {special.slice(0, 12).map((r, i) => (
            <li key={`${r.id}-${i}`} className="code-list__storey" data-tone="neutral">
              <span className="pill">{SYSTEM_WORDS[r.system]}</span> <strong>{r.name || `Room ${r.id}`}</strong>{" "}
              <span className="field__hint">
                {r.reason}
                {r.agentKg ? `; ${r.agentKg.toFixed(1)} kg of agent` : ""} ({r.clause.split(":")[0]}).
              </span>
            </li>
          ))}
          {special.length > 12 && <li className="field__hint">and {special.length - 12} more rooms.</li>}
        </ul>
      )}
      {Object.keys(units).length > 0 && (
        <p className="field__hint">
          Their own extinguishers, at the door (dark, amber and grey in the view):{" "}
          {Object.entries(units)
            .map(([u, n]) => `${UNIT_WORDS[u] || u} at ${n} room${n === 1 ? "" : "s"}`)
            .join(", ")}
          ; ABC powder on the routes is in Extinguishers.
        </p>
      )}
      <Button size="sm" onClick={onRedo}>
        Assign again
      </Button>
    </div>
  );
}

export function SimulatePanel({
  studio,
  exits,
  onPick,
  onPlace,
  ignition,
  onFindIgnition,
  onUseIgnition,
  onStartFire,
  onStopFire,
  onTrainRl,
  onPlanForecast,
  deadlinesShown,
  onGoTo,
  onExportTopologic,
  onExportTable,
  onForgetRuns,
  sprinklerPlan = null,
  sprinklerBusy = false,
  onLayOutSprinklers,
  overheadCount = null,
  extinguisherPlan = null,
  extinguisherBusy = false,
  onLayOutExtinguishers,
  extinguisherAttempt = null,
  onExtinguisherAttempt,
  systemsPlan = null,
  systemsBusy = false,
  onLayOutSystems,
  pace = null,
  gpuSpeed = null,
  guided = false,
}) {
  const { graph, points, pickMode, settings, setSettings, fire, dynamicPath, modelInfo, semantics } = studio;
  // Running, or starting: the two-zone model computes its frames first.
  const fireBusy = fire.running || Boolean(fire.starting);
  const doorsNow = doorsLabel(settings.flamescapesDoors, { seed: settings.flamescapesDoorSeed, share: settings.flamescapesDoorShare });
  const selfClosingCount = (semantics?.doors || []).filter((d) => d.selfClosing).length;
  const ready = Boolean(graph);
  const rooms = hasRooms(modelInfo);
  const fireModel = fireModelIn(settings, modelInfo);
  // Heat diffusion, the two-zone model and Flamescapes give temperatures to reroute on.
  const flamescapes = isFlamescapes(fireModel);
  const heat = fireModel === "temperature" || fireModel === "zone" || flamescapes;
  const fireClass = FIRE_CLASSES[settings.flamescapesClass] || FIRE_CLASSES.A;
  const models = [...FIRE_MODELS, ...(rooms ? [ZONE_MODEL] : []), ...FLAMESCAPES_MODELS];

  return (
    <>
      <StepHeading step={4} title="Simulate a fire" lead="Watch it spread and the route change, or train an agent against it." />
      <GraphSummary graph={graph} onGoTo={onGoTo} />
      <div className="step-body" style={graph ? { paddingTop: "var(--space-4)" } : undefined}>
        {!ready && <Empty>Build the walkable graph first (step 2).</Empty>}

        <PickRow
          name="Fire origin"
          color="var(--viz-fire)"
          point={points.fire}
          active={pickMode === "fire"}
          disabled={!ready}
          onPick={() => onPick("fire")}
          shortcut="F"
        />
        {ready && <PlaceWithoutMouse kinds={["fire"]} onPlace={onPlace} />}
        {ready && <IgnitionPoints ignition={ignition} onFind={onFindIgnition} onUse={onUseIgnition} disabled={fireBusy} />}

        {/* One choice: the Flamescapes solver's two models are in it, and choosing one switches the solver on
            (six cards and a switch before, two controls for one choice). Its description is the hint. */}
        <SelectField
          label="How the fire spreads"
          value={fireModel}
          onChange={(value) => setSettings({ fireModel: value, flamescapes: isFlamescapes(value) })}
          options={models.map(({ value, label }) => ({ value, label }))}
          hint={models.find((m) => m.value === fireModel)?.description}
          disabled={fireBusy}
        />
        {fireBusy && <p className="field__hint">Stop the fire to change how it spreads.</p>}
        {flamescapes && (
          <>
            <SelectField
              label="What burns first"
              value={settings.flamescapesClass}
              onChange={(flamescapesClass) => setSettings({ flamescapesClass })}
              options={FIRE_CLASS_KEYS.map((key) => ({ value: key, label: FIRE_CLASSES[key].label }))}
              hint={`${fireClass.examples}. ISO 3941 class: ${fireClass.iso}.`}
            />
            <SelectField
              label="How it grows"
              value={settings.flamescapesGrowth}
              onChange={(flamescapesGrowth) => setSettings({ flamescapesGrowth })}
              options={itemGrowthOptions(fireClass)}
              hint={itemGrowthHint(settings.flamescapesClass, settings.flamescapesGrowth)}
            />
            {/* Open or closed doors change the fire more than any other setting: here, not folded away. */}
            <div className="field">
              <div className="field__label">
                <span>Doors</span>
              </div>
              {/* Never locked: a run that is playing keeps its doors, and the
                  switch sets the next run's, with a restart offered at once. */}
              <Segmented label="Doors" value={settings.flamescapesDoors} onChange={(flamescapesDoors) => setSettings({ flamescapesDoors })} options={DOOR_MODES} />
              {settings.flamescapesDoors === "random" && (
                <div className="grid-2">
                  <NumberField
                    label="Closed (%)"
                    value={Math.round(settings.flamescapesDoorShare * 100)}
                    min={0}
                    max={100}
                    step={5}
                    onChange={(v) => setSettings({ flamescapesDoorShare: Math.min(1, Math.max(0, (v ?? 50) / 100)) })}
                  />
                  <NumberField label="Seed" value={settings.flamescapesDoorSeed} min={1} max={9999} step={1} onChange={(v) => setSettings({ flamescapesDoorSeed: Math.max(1, Math.round(v ?? 1)) })} />
                </div>
              )}
              {fire.running && fire.doors && fire.doors !== doorsNow && (
                <Notice tone="neutral">
                  This fire is running with the doors {fire.doors}.{" "}
                  <Button size="sm" onClick={onStartFire}>
                    Restart the fire with the doors {doorsNow}
                  </Button>
                </Notice>
              )}
              <p className="field__hint">
                {settings.flamescapesDoors === "closed"
                  ? "Each door's leaf fills its opening, so the smoke stays in the rooms it starts in until it finds another way. Routes still pass through every door."
                  : settings.flamescapesDoors === "asbuilt"
                    ? `The doors the model says close themselves are closed: SelfClosing, or a fire rating with -C (EN 13501-2); ${selfClosingCount} of ${semantics?.doors?.length ?? 0} doors here. The rest stand open.`
                    : settings.flamescapesDoors === "random"
                      ? "Each door is closed with the share above, drawn with the seed: the same seed closes the same doors, so runs can be repeated and compared."
                      : "Smoke and heat pass through every doorway, the outside doors too, so smoke also leaves the building through them. Close them to see what shut doors hold back; routes use the doors either way."}
              </p>
            </div>
            <Segmented
              label="Show on the graph"
              value={settings.flamescapesShow}
              onChange={(flamescapesShow) => setSettings({ flamescapesShow })}
              options={SHOW_GROUPS}
            />
            {settings.flamescapesShow === "smoke" && (
              <SelectField
                label="Smoke measure"
                value={settings.flamescapesSmokeMeasure}
                onChange={(flamescapesSmokeMeasure) => setSettings({ flamescapesSmokeMeasure })}
                options={Object.entries(SMOKE_MEASURES).map(([value, m]) => ({ value, label: m.label }))}
                hint="All five come from the soot at head height, so they shade the graph alike; the legend reads in the one chosen."
              />
            )}
            {settings.flamescapesShow === "gases" && (
              <SelectField
                label="Gas"
                value={settings.flamescapesGasMeasure}
                onChange={(flamescapesGasMeasure) => setSettings({ flamescapesGasMeasure })}
                options={Object.entries(GAS_MEASURES).map(([value, m]) => ({ value, label: m.label, disabled: m.extras && !settings.flamescapesMeasures }))}
                hint={settings.flamescapesMeasures ? undefined : "CO₂ and O₂ need the extra measures (PlumeGraph settings)."}
              />
            )}
            {settings.flamescapesShow === "tenability" && (
              <p className="field__hint field__hint--about">
                The largest share of a limit each place has reached: gas temperature, visibility, and the asphyxiant (CO, with CO₂&apos;s
                faster breathing and low O₂) and heat doses against the dose limit (FED 0.3 unless changed), after ISO 13571. Red at 1: untenable. The Methods page gives the
                formulas and sources.
              </p>
            )}
          </>
        )}
        {modelInfo && !rooms && (
          <p className="field__hint">
            Two-zone rooms (degrees C) needs rooms: the model must have IfcSpace elements, and this one has none.
          </p>
        )}
        {fireModel === "zone" && (
          <p className="field__hint">
            The rooms&apos; fire is computed first and played one step per {secs(settings.zoneHorizon / Math.max(1, settings.fireMaxSteps))};
            set its growth and peak under Escape deadlines below.
          </p>
        )}

        {/* A guided run starts and stops its own fire: its card's Stop is the one Stop then. */}
        {/* Start and Stop stay at the panel's foot while the settings above them are read (workflow.css .fire-actions). */}
        {guided ? (
          <p className="field__hint">A guided run is playing: the Stop in its card over the model ends it.</p>
        ) : (
          <div className="row fire-actions">
            <Button
              variant="primary"
              size="lg"
              style={{ flex: 1 }}
              disabled={!ready || fireBusy || !points.fire}
              onClick={onStartFire}
            >
              Start fire
            </Button>
            <Button variant="danger" size="lg" disabled={!fireBusy} onClick={onStopFire}>
              Stop
            </Button>
          </div>
        )}
        {ready && !points.fire && <p className="field__hint">Set a fire origin to start the simulation.</p>}
        {ready && points.fire && settings.reroute && !(points.start && points.exit) && (
          <p className="field__hint">Set a start and exit in the Route step to see the route react.</p>
        )}

        {flamescapes && <CombustionStatus combustion={fire.combustion} running={fire.running} />}
        {dynamicPath && <RerouteResult dynamicPath={dynamicPath} />}
        {ready && fire.step > 0 && !fire.running && <ExportTopologic onExport={onExportTopologic} withRun={flamescapes} onExportTable={onExportTable} />}
        {flamescapes && (
          <Disclosure summary="PlumeGraph settings">
            <Toggle
              label="Run until the fire service arrives"
              checked={settings.flamescapesUntilService}
              onChange={(flamescapesUntilService) => setSettings({ flamescapesUntilService })}
              hint="Off by default: the fire runs for the simulated time set. On, it runs until detection, as the performance check sets it, plus the fire service's response, at most an hour."
            />
            {settings.flamescapesUntilService && (
              <>
                {/* The response from a standard, or Custom with the user's own minutes beside it. */}
                <div className={settings.flamescapesServicePreset === "custom" ? "grid-2" : undefined}>
                  <SelectField
                    label="Fire service"
                    value={settings.flamescapesServicePreset}
                    onChange={(flamescapesServicePreset) => setSettings({ flamescapesServicePreset })}
                    options={SERVICE_PRESETS.map(({ id, label }) => ({ value: id, label }))}
                    hint={
                      settings.flamescapesServicePreset === "custom"
                        ? "Your fire service's own time, from the alarm reaching it to the first crew on scene."
                        : settings.flamescapesServicePreset === "nfpa1710"
                          ? "From the alarm: answering, processing, turnout and travel, for a career department (NFPA 1710, 2020)."
                          : "From dispatch, plus 79 s of alarm handling: NFPA 1720 (2020) Table 4.3.2, for a volunteer department."
                    }
                  />
                  {settings.flamescapesServicePreset === "custom" && (
                    <NumberField
                      label="Fire service response (min)"
                      value={Math.round((settings.flamescapesServiceResponse / 60) * 100) / 100}
                      min={SERVICE_RESPONSE_MIN / 60}
                      max={SERVICE_RESPONSE_MAX / 60}
                      step={0.05}
                      onChange={(minutes) => setSettings({ flamescapesServiceResponse: Math.round((minutes ?? DEFAULT_SERVICE_RESPONSE / 60) * 60) })}
                    />
                  )}
                </div>
                <ServiceRunNote settings={settings} pace={pace} gpuSpeed={gpuSpeed} />
              </>
            )}
            <div className="grid-2">
              {!settings.flamescapesUntilService && (
                <NumberField
                  label="Simulated time (s)"
                  value={settings.flamescapesHorizon}
                  min={30}
                  max={900}
                  step={30}
                  onChange={(flamescapesHorizon) => setSettings({ flamescapesHorizon: flamescapesHorizon ?? 180 })}
                />
              )}
              <NumberField
                label="Fire load (MJ/m²)"
                value={settings.flamescapesFireLoad}
                min={50}
                max={3000}
                step={10}
                onChange={(flamescapesFireLoad) => setSettings({ flamescapesFireLoad: flamescapesFireLoad ?? 780 })}
                hint="Room contents per floor area; 780 is the Eurocode mean for dwellings."
              />
              <NumberField
                label="Untenable from (gas °C)"
                value={settings.flamescapesUntenableC}
                min={30}
                max={200}
                step={5}
                onChange={(flamescapesUntenableC) => setSettings({ flamescapesUntenableC: flamescapesUntenableC ?? 60 })}
              />
              <NumberField
                label="Untenable below visibility (m)"
                value={settings.flamescapesVisibility}
                min={1}
                max={30}
                step={1}
                onChange={(flamescapesVisibility) => setSettings({ flamescapesVisibility: flamescapesVisibility ?? 10 })}
              />
            </div>
            <Toggle
              label="Smoke makes a place untenable"
              checked={settings.flamescapesSmoke}
              onChange={(flamescapesSmoke) => setSettings({ flamescapesSmoke })}
              hint="Visibility below the limit closes a node for the plan, as gas above the temperature does."
            />
            {/* Both only here, with a Flamescapes fire: the graph fires give no gases and have no detectors. */}
            <SelectField
              label="Toxic gas dose"
              value={settings.doseForm}
              onChange={(doseForm) => setSettings({ doseForm })}
              options={[
                { value: "iso13571", label: "ISO 13571 (default)" },
                { value: "purser", label: "Purser, as FDS" },
              ]}
              hint="How the dose from CO, CO₂ and low oxygen is added up: ISO 13571's sum, or Purser's as FDS computes it (light work), which counts CO₂'s faster breathing at every level."
            />
            <Toggle
              label="Smoke detectors respond with a delay"
              checked={settings.detectorEntryLag}
              onChange={(detectorEntryLag) => setSettings({ detectorEntryLag })}
              hint="Off by default: a detector reads the smoke around it. On, it reads the smoke inside its chamber, which fills more slowly the slower the gas moves past (Heskestad's 1.8 m length, as FDS). Applies from the next run."
            />
            <SelectField
              label="Run on"
              value={settings.flamescapesBackend}
              onChange={(flamescapesBackend) => setSettings({ flamescapesBackend })}
              options={[
                { value: "auto", label: "The GPU where the browser offers WebGPU, else the CPU" },
                { value: "cpu", label: "The CPU (one core)" },
              ]}
            />
            <GpuNote />
            <SelectField
              label="Windows"
              value={settings.flamescapesWindows}
              onChange={(flamescapesWindows) => setSettings({ flamescapesWindows })}
              options={[
                { value: "closed", label: "Closed" },
                { value: "open", label: "Open: smoke vents through the window openings" },
              ]}
            />
            <SelectField
              label="Ventilation"
              value={settings.flamescapesVentilation}
              onChange={(flamescapesVentilation) => setSettings({ flamescapesVentilation })}
              options={[
                { value: "off", label: "Off: fans stopped and dampers shut, as a fire alarm should do" },
                { value: "running", label: "Running: the ducts carry the air between the model's air terminals" },
              ]}
            />
            <Toggle
              label="Door widths as FDS"
              checked={settings.flamescapesSnapDoors}
              onChange={(flamescapesSnapDoors) => setSettings({ flamescapesSnapDoors })}
              hint="Open doors keep their width to the nearest cell, as in FDS. Off, a door can lose a cell on each side."
            />
            <Toggle
              label="Beams and ducts in the fire grid"
              checked={settings.flamescapesOverhead}
              onChange={(flamescapesOverhead) => setSettings({ flamescapesOverhead })}
              hint={
                overheadCount === null
                  ? "Beams, and a second model's ducts and cable trays (step 1), as solids under the ceilings: they hold back the ceiling jet a sprinkler reads."
                  : `${overheadCount} beams, ducts and cable trays found; they hold back the ceiling jet a sprinkler reads.`
              }
              hintAbout={overheadCount === null}
            />
            {settings.flamescapesVentilation === "running" && (
              <NumberField
                label="Air through each terminal (L/s)"
                value={settings.flamescapesTerminalFlow}
                min={10}
                max={1000}
                step={10}
                onChange={(flamescapesTerminalFlow) => setSettings({ flamescapesTerminalFlow: flamescapesTerminalFlow ?? 100 })}
              />
            )}
            <Notes summary="Openings and the smoke">
              Affects smoke only; routes still use all doors. Closed doors and windows are airtight and never break. Running ventilation mixes all IFC air terminals in one duct volume at an assumed 100 L/s each.
            </Notes>
            <SelectField
              label="Fire solver"
              value={settings.flamescapesSolver}
              onChange={(flamescapesSolver) => setSettings({ flamescapesSolver })}
              options={Object.entries(SOLVERS).map(([value, s]) => ({ value, label: s.label }))}
              hint="Current solver uses the validation baseline (mass conservation off); run cards state per-cell scope. Previous solver (pre-2026-11-12) is for comparison only."
            />
            {/* The 0.27 m grid has its own setting, so a version without it reads "standard" (rollback safety). */}
            <SelectField
              label="Grid"
              value={settings.flamescapesCalibratedGrid ? "calibrated" : settings.flamescapesGridPolicy}
              onChange={(value) =>
                setSettings(value === "calibrated" ? { flamescapesCalibratedGrid: true, flamescapesGridPolicy: "standard" } : { flamescapesCalibratedGrid: false, flamescapesGridPolicy: value })
              }
              options={[
                { value: "standard", label: "Standard: the same grid on every GPU and desktop CPU" },
                { value: "calibrated", label: "0.27 m cells: a cell size of the held-out validation" },
                { value: "speed", label: "Finer on the GPU: sized from its speed over a run's first seconds" },
                { value: "finest", label: "Finest on the GPU: all its memory allows (slower)" },
              ]}
            />
            <Notes summary="Why the grid matters">
              Results depend on cell size. Standard (up to {STANDARD_CELLS.toLocaleString()} cells) matches across GPUs and desktop CPUs; mobile CPUs use a lighter grid. Held-out validation covers 0.20, 0.27, and 0.34 m cells only; finer GPU grids are unvalidated. Compare runs on the same grid.
            </Notes>
            <SelectField
              label="Repeat runs on the GPU"
              value={String(settings.flamescapesRepeats)}
              onChange={(value) => setSettings({ flamescapesRepeats: Number(value) })}
              options={[
                { value: "1", label: "One run" },
                { value: "4", label: "4: the run you watch, then 3 more" },
                { value: "8", label: "8: the run you watch, then 7 more" },
              ]}
            />
            <Notes summary="Why two runs differ">
              Room-contents ignition is sensitive to tiny perturbations. Extra GPU runs perturb ambient temperature by 0.001 °C to show the median and range of untenable nodes, timing, and peak HRR (GPU only).
            </Notes>
            <Toggle
              label="Record soot, CO₂ and O₂ too"
              checked={settings.flamescapesMeasures}
              onChange={(flamescapesMeasures) => setSettings({ flamescapesMeasures })}
              hint="For the smoke and gas measures, the tenability index's CO₂ and O₂ terms, and the exports. The solver works them out anyway; recording them doubles what each stored frame holds, so a run past 64 MB of frames keeps temperature, visibility and CO only, and its card says so."
            />
            <Segmented
              label="Results from"
              value={settings.flamescapesSource}
              onChange={(flamescapesSource) => setSettings({ flamescapesSource })}
              options={[{ value: "solver", label: "PlumeGraph" }, { value: "fds", label: "FDS (imported)" }]}
            />
            <p className="field__hint field__hint--about">FDS (imported): the example&apos;s run in FDS 6.11.2, prepared beforehand on the same grid with doors open, and replayed instead of PlumeGraph. It burns the class A design-fire item alone, not the room contents and not the origin placed here. Only the examples that have one.</p>
            <Toggle
              label="Keep finished runs in this browser"
              checked={settings.flamescapesKeepRuns}
              onChange={(flamescapesKeepRuns) => setSettings({ flamescapesKeepRuns })}
              hint="The same fire on the same model, asked for again (after a reload too), plays from its kept frames instead of being computed. At most 256 MB; the runs used least recently go first."
            />
            <Button size="sm" onClick={onForgetRuns}>
              Forget kept runs
            </Button>
            <p className="field__hint">{FLAMESCAPES_LIMITS}</p>
          </Disclosure>
        )}

        {flamescapes && (
          <Disclosure summary="Sprinklers">
            <Toggle
              label="Sprinklers"
              checked={settings.sprinklers}
              onChange={(sprinklers) => setSettings({ sprinklers })}
              hint="Off by default. Off, nothing is laid out and a run is exactly as before, at the same speed. On, the heads are read from the IFC or placed per room by NFPA 13, and a PlumeGraph run opens them as the fire heats their links."
            />
            {settings.sprinklers && waterResponse(FIRE_CLASSES[settings.flamescapesClass]?.fuel).note && (
              <Notice tone="warning">
                <strong>{FIRE_CLASSES[settings.flamescapesClass].label}:</strong> {waterResponse(FIRE_CLASSES[settings.flamescapesClass].fuel).note} The
                room&apos;s other contents are wetted and capped as usual.
              </Notice>
            )}
            {settings.sprinklers && (
              <>
                <SelectField
                  label="Heads"
                  value={settings.sprinklerSource}
                  onChange={(sprinklerSource) => setSettings({ sprinklerSource })}
                  options={[
                    { value: "auto", label: "The IFC's (this model's, else a second model's); else placed per room" },
                    { value: "ifc", label: "Only the model's (IfcFireSuppressionTerminal)" },
                    { value: "placed", label: "Placed per room by NFPA 13" },
                  ]}
                />
                <SelectField
                  label="Hazard"
                  value={settings.sprinklerHazard}
                  onChange={(sprinklerHazard) => setSettings({ sprinklerHazard })}
                  options={[
                    { value: "auto", label: "By room name: kitchens, plant and parking ordinary 1, the rest light" },
                    { value: "light", label: "Light hazard (offices, homes, classrooms): 20.9 m² a head" },
                    { value: "oh1", label: "Ordinary hazard 1: 12.1 m² a head" },
                    { value: "oh2", label: "Ordinary hazard 2: 12.1 m² a head, more water" },
                  ]}
                />
                <SelectField
                  label="Response"
                  value={settings.sprinklerResponse}
                  onChange={(sprinklerResponse) => setSettings({ sprinklerResponse })}
                  options={[
                    { value: "quick", label: "Quick response (RTI 50), required in light hazard rooms" },
                    { value: "standard", label: "Standard response (RTI 100)" },
                  ]}
                />
                <SelectField
                  label="An open head"
                  value={settings.sprinklerMode}
                  onChange={(sprinklerMode) => setSettings({ sprinklerMode })}
                  options={[
                    { value: "wetting", label: "Sprays and wets the fuel it reaches (the default: it cut most test fires)" },
                    { value: "spray", label: "Caps the fuel under it (Evans 1993) and sprays: steam and cooling in the gas" },
                    { value: "evans", label: "Caps the fuel under it (Evans 1993) only" },
                    { value: "activation", label: "Only opens: the fire is left as it is" },
                  ]}
                />
                <SelectField
                  label="Open the heads on"
                  value={settings.sprinklerOpenOn}
                  onChange={(sprinklerOpenOn) => setSettings({ sprinklerOpenOn })}
                  options={[
                    { value: "estimate", label: "The estimate: Alpert's ceiling jet under the fire's own ceiling" },
                    { value: "late", label: "The late bound: the grid's top cell, which reads the jet low" },
                  ]}
                />
                <SprinklerLayout plan={sprinklerPlan} busy={sprinklerBusy} onRedo={onLayOutSprinklers} />
                <Notes summary="How a head opens">
                  Heads open via the RTI link equation using Alpert&apos;s ceiling jet (estimate) and the grid top cell (late bound); both appear on the run card. Wetting cools fuel surfaces; Evans cap decays HRR; spray evaporates 1 mm drops. Liquids, metals, and cooking oil are not wetted. Default RTI: 50 quick, 100 standard (C = 0.4).
                </Notes>
              </>
            )}
          </Disclosure>
        )}

        {flamescapes && (
          <Disclosure summary="Systems by room use">
            <Toggle
              label="Systems by room use"
              checked={settings.suppressionSystems}
              onChange={(suppressionSystems) => setSettings({ suppressionSystems })}
              hint="Off by default. Off, nothing is assigned and a run is exactly as before. On, each room gets its system from its name and the building's occupancy: clean agent (HFC-227ea, FM-200) in server, telecom, electrical and battery rooms; foam-water sprinklers in generator, fuel and flammable-liquid rooms; water everywhere else. Apartments and hotels (Group R) get water in every room. A PlumeGraph run floods or foams those rooms once their own detectors see smoke."
            />
            {settings.suppressionSystems && (
              <>
                <SelectField
                  label="Occupancy"
                  value={settings.perfOccupancy}
                  onChange={(id) => setSettings({ perfOccupancy: id, ...(presetOf(id).values || {}) })}
                  options={RSET_PRESETS.map((p) => ({ value: p.id, label: p.label }))}
                  hint="The performance check's occupants, shared with it: apartments and hotels (Group R) get water only, the rest by room name."
                />
                <Toggle
                  label="Agent only in the agent rooms"
                  checked={settings.systemsAgentOnly}
                  onChange={(systemsAgentOnly) => setSettings({ systemsAgentOnly })}
                  hint="Off: those rooms keep their sprinklers and the agent is a supplement (NFPA 75 9.1.1, 9.4.1). On: their sprinklers are left out, which needs the fire official's approval (SBC 801-CR-2018 903.3.1.1.1)."
                />
                {!settings.sprinklers && <Notice tone="warning">Sprinklers are off, so the water rooms have no system. Switch them on in Sprinklers above.</Notice>}
                <SystemsPlan plan={systemsPlan} busy={systemsBusy} onRedo={onLayOutSystems} />
                <Notes summary="How the systems act">
                  Clean agent: releases 30 s after dual-zone detection, reaches 7% in 10 s, holds 10 min, stopping flames at 5.2% (6.62% liquids) in a well-mixed closed room (no cooling or door closure). Foam: starts 30 s after detection, suppresses pool evaporation in ~30 s (Back &amp; Farley 2020), and wets ordinary fuel.
                </Notes>
              </>
            )}
          </Disclosure>
        )}

        <Disclosure summary="Extinguishers">
          {/* What puts out the class burning first: here with the extinguishers, not always open under the class. */}
          {flamescapes && (
            <Notice tone={fireClass.agents.unsuitable.length ? "warning" : "neutral"}>
              <strong>Extinguishing a class {fireClass.short} fire.</strong> Suitable: {fireClass.agents.suitable.join(", ")}.
              {fireClass.agents.unsuitable.map((entry) => (
                <span key={entry.agent}>
                  {" "}
                  Never {entry.agent.toLowerCase()}: {entry.reason}
                </span>
              ))}
            </Notice>
          )}
          <Toggle
            label="Extinguishers"
            checked={settings.extinguishers}
            onChange={(extinguishers) => setSettings({ extinguishers })}
            hint="Off by default. On, the model's portable extinguishers are read from the IFC by name, or placed on the walk so that nowhere is more than 22.86 m from one, and checked against SBC 801-CR-2018 906 and NFPA 10. After a fire, one person near it can try to put it out."
          />
          {settings.extinguishers && (
            <>
              <SelectField
                label="Extinguishers"
                value={settings.extinguisherSource}
                onChange={(extinguisherSource) => setSettings({ extinguisherSource })}
                options={[
                  { value: "auto", label: "The IFC's (this model's, else a second model's); else placed on the walk" },
                  { value: "ifc", label: "Only the IFC's" },
                  { value: "placed", label: "Placed on the walk (22.86 m rule)" },
                ]}
              />
              <SelectField
                label="Hazard (NFPA 10)"
                value={settings.extinguisherHazard}
                onChange={(extinguisherHazard) => setSettings({ extinguisherHazard })}
                options={[
                  { value: "light", label: "Light: offices, classrooms, hotels (279 m² per A unit)" },
                  { value: "ordinary", label: "Ordinary: shops, car parks, workshops (139 m²)" },
                  { value: "extra", label: "Extra: kitchens, storage of flammables (92.9 m², 4-A)" },
                ]}
              />
              <ExtinguisherLayout plan={extinguisherPlan} busy={extinguisherBusy} onRedo={onLayOutExtinguishers} />
              <SelectField
                label="The unit used"
                value={settings.extinguisherUnit}
                onChange={(extinguisherUnit) => setSettings({ extinguisherUnit })}
                options={EXTINGUISHER_UNITS}
              />
              <SelectField
                label="The person sets off"
                value={settings.extinguisherStart}
                onChange={(extinguisherStart) => setSettings({ extinguisherStart })}
                options={[
                  { value: "seen", label: "When they see the fire (30 s after ignition)" },
                  { value: "alarm", label: "After detection, the alarm and the median pre-movement (Route step, performance check)" },
                ]}
                hint={
                  settings.extinguisherStart === "alarm"
                    ? "Detection as the performance check takes it: from the PlumeGraph run's smoke when Detection from the fire run's smoke is on and the plan with the forecast found it, else Detection (s). The result says which."
                    : undefined
                }
              />
              <Toggle
                label="Trained to use it (7.2 s to ready it, not 13.4 s)"
                checked={settings.extinguisherTrained}
                onChange={(extinguisherTrained) => setSettings({ extinguisherTrained })}
              />
              <Button size="sm" onClick={onExtinguisherAttempt} disabled={!extinguisherPlan?.sites?.length || !studio.points.fire}>
                Try to put the fire out
              </Button>
              <ExtinguisherAttempt attempt={extinguisherAttempt} />
            </>
          )}
        </Disclosure>

        <Disclosure summary="Rerouting and timing">
          <Toggle
            label="Recompute the route as the fire grows"
            checked={settings.reroute}
            onChange={(reroute) => setSettings({ reroute })}
            hint={
              heat
                ? "Re-solved against the current heat while the fire spreads."
                : "Re-solved with burning nodes treated as impassable."
            }
          />
          {exits?.final.length > 1 && (
            <Choices
              legend="Reroute towards"
              name="reroute-exits"
              value={settings.rerouteExits}
              onChange={(rerouteExits) => setSettings({ rerouteExits })}
              options={[
                {
                  value: "any",
                  label: "Any exit out of the building",
                  description: `The cheapest of the ${exits.final.length} and the one you picked, so the route can move to another stair and door as the fire grows.`,
                },
                { value: "picked", label: "The exit you picked", description: "Only the path to it changes." },
              ]}
            />
          )}
          <Slider
            label="Hazard weight"
            value={settings.hazardAlpha}
            min={0}
            max={5}
            step={0.1}
            onChange={(hazardAlpha) => setSettings({ hazardAlpha })}
            format={(v) => v.toFixed(1)}
            disabled={!settings.reroute || !heat}
            hint={
              heat
                ? "Link cost is length x (1 + weight x degrees above 20 °C / 100), from heat diffusion's index or the gas temperature of two-zone rooms and PlumeGraph; at zero, heat adds no cost."
                : "Only with a model that gives temperatures: heat diffusion, two-zone rooms or PlumeGraph. Spread along links and distance bands close burning nodes instead."
            }
          />
          <Slider
            label="Recompute every"
            value={settings.rerouteInterval}
            min={1}
            max={30}
            step={1}
            onChange={(rerouteInterval) => setSettings({ rerouteInterval })}
            format={(v) => `${v} steps`}
            disabled={!settings.reroute}
          />
          {/* What the threshold is compared with depends on the model: an index for heat diffusion, gas °C for the others. */}
          <NumberField
            label="Impassable above (°C)"
            value={settings.lethalityThreshold}
            min={30}
            max={200}
            step={5}
            optional
            placeholder="the plan's"
            onChange={(lethalityThreshold) => setSettings({ lethalityThreshold })}
            hint={
              !heat
                ? "Only with a model that gives temperatures: heat diffusion, two-zone rooms or PlumeGraph. Spread along links and distance bands close burning nodes instead."
                : `A stricter limit of your own: places hotter than this are closed. Left blank, places close where the plan calls them untenable, and heat below that only adds cost. ${
                    fireModel === "temperature"
                      ? "With heat diffusion it is compared with the model's index, 20 to 120, not a measured temperature (see Methods)."
                      : fireModel === "zone"
                        ? "With two-zone rooms it is compared with each room's gas temperature at head height."
                        : "With PlumeGraph it is compared with the run's gas temperature at head height."
                  }`
            }
          />
          {!flamescapes && (
            <div className="grid-2">
              <NumberField
                label="Steps"
                value={settings.fireMaxSteps}
                min={1}
                max={2000}
                onChange={(fireMaxSteps) => setSettings({ fireMaxSteps: fireMaxSteps ?? 60 })}
                hint={fireModel === "zone" ? "The two-zone fire plays its forecast length in this many frames." : undefined}
              />
              <NumberField
                label="Step delay (ms)"
                value={settings.fireDelayMs}
                min={0}
                max={2000}
                step={10}
                onChange={(fireDelayMs) => setSettings({ fireDelayMs: fireDelayMs ?? DEFAULT_SETTINGS.fireDelayMs })}
              />
            </div>
          )}
        </Disclosure>
      </div>

      <ForecastSection studio={studio} exits={exits} onPlan={onPlanForecast} deadlinesShown={deadlinesShown} />
      <RlAgentSection studio={studio} onTrainRl={onTrainRl} />
    </>
  );
}

export function RlAgentSection({ studio, onTrainRl }) {
  const { graph, points, settings, setSettings, rl } = studio;
  const ready = Boolean(graph);
  const shielded = settings.rlMethod !== "qlearning";
  return (
    <Section title="Train an agent against this fire" guide="fire-and-smoke.html#learned" badge="research" defaultOpen={false}>
        <div className="field">
          <div className="field__label">
            <span>Method</span>
          </div>
          <Segmented
            label="Learning method"
            value={settings.rlMethod}
            onChange={(rlMethod) => setSettings({ rlMethod })}
            options={[
              { value: "shielded", label: "Safe learner (proved)" },
              { value: "qlearning", label: "Q-learning" },
            ]}
          />
          <p className="field__hint">
            {shielded
              ? "Shielded real-time search on (node, time); never enters doomed states and stops once earliest escape is proved (Lean 4)."
              : "Tabular Q-learning with fire penalties (Jabi et al. 2019); missed 15% of feasible escapes in study tests."}{" "}
            Uses its own link-spread fire at the speed below, not the fire model above.
          </p>
        </div>
        {shielded && (
          <div className="field">
            <div className="field__label">
              <span>Escape by</span>
            </div>
            <Segmented
              label="Escape by"
              value={settings.rlExits}
              onChange={(rlExits) => setSettings({ rlExits })}
              options={[
                { value: "any", label: "Any exit" },
                { value: "chosen", label: "The chosen exit" },
              ]}
            />
          </div>
        )}
        <div className="grid-2">
          {!shielded && (
            <NumberField
              label="Episodes"
              value={settings.rlEpisodes}
              min={10}
              step={50}
              onChange={(rlEpisodes) => setSettings({ rlEpisodes: rlEpisodes ?? DEFAULT_SETTINGS.rlEpisodes })}
            />
          )}
          <NumberField
            label="Max steps"
            value={settings.rlMaxSteps}
            min={10}
            max={RL_MAX_STEPS}
            step={25}
            onChange={(rlMaxSteps) => setSettings({ rlMaxSteps: rlMaxSteps ?? 200 })}
          />
        </div>
        {/* Q-learning penalises the fire; the safe learner's shield keeps out of it: the switch only turns that fire on or off. */}
        <Toggle
          label="Train with the fire"
          checked={settings.rlUseFire}
          onChange={(rlUseFire) => setSettings({ rlUseFire })}
          hint={
            settings.rlUseFire && !points.fire
              ? "Set a fire origin (F); without one the policy trains without fire."
              : !settings.rlUseFire
                ? "Off, the agent learns its way out as if there were no fire."
                : shielded
                  ? "The shield never lets the learner step where its fire will seal it in."
                  : "Stepping into a burning node costs 10 and ends the episode."
          }
        />
        <NumberField
          label="Fire speed (links per move)"
          value={settings.rlFireSpeed}
          min={0.05}
          max={10}
          step={0.05}
          disabled={!settings.rlUseFire}
          onChange={(rlFireSpeed) => setSettings({ rlFireSpeed: rlFireSpeed ?? 1 })}
          hint="1 = the fire advances one link per move, as the evacuee does. With the fire on or beside the route at that speed, the study's runs had no escape in 70 of 72; the result says when."
        />
        <Button block busy={rl.busy} disabled={!ready || !points.start || !points.exit} onClick={onTrainRl}>
          Train policy
        </Button>
        {rl.path && (
          <div className="stats">
            <Stat label="Steps" value={fmt(rl.path.length - 1)} />
            <Stat
              label="Reached exit"
              value={rl.reachedExit ? "yes" : rl.result?.burned ? "burned" : "no"}
              warn={!rl.reachedExit}
            />
            {rl.result?.optimal_length != null && (
              <Stat
                label="Length vs shortest"
                value={`${rl.result.length.toFixed(1)} / ${rl.result.optimal_length.toFixed(1)} m`}
              />
            )}
            {rl.result?.method === "shielded" ? (
              <>
                {rl.result.escape_steps != null && rl.result.moves != null && (
                  <Stat label="Moves vs earliest escape" value={`${rl.result.moves} / ${rl.result.escape_steps}`} warn={rl.result.moves > rl.result.escape_steps} />
                )}
                <Stat label="Certified earliest" value={rl.result.certified ? "yes" : "no"} warn={!rl.result.certified && rl.reachedExit} />
                <Stat label="Trials" value={fmt(rl.result.episodes)} />
              </>
            ) : (
              <Stat label="Late-training success" value={`${Math.round((rl.result?.success_rate ?? 0) * 100)}%`} />
            )}
            {rl.result?.optimal_return != null && rl.result.policy_return != null && (
              <Stat
                label="Return vs best within the step limit"
                value={returnVsBest(rl.result)}
                warn={returnShortfall(rl.result) > RETURN_SHORTFALL_WARN}
              />
            )}
            {settings.rlUseFire && rl.result?.fire_start_id != null && (
              <Stat
                label="Escape possible"
                value={rl.result.escape_steps == null ? "no, within the step limit" : `yes, ${rl.result.escape_steps} moves`}
                warn={rl.result.escape_steps == null}
              />
            )}
          </div>
        )}
        {rl.path && rl.result?.method === "shielded" && (
          <p className="field__hint field__hint--about">
            Certified earliest: bounds proved no shorter escape exists; moves match exact search when certified.
          </p>
        )}
        {rl.path && rl.result?.method !== "shielded" && (
          <p className="field__hint field__hint--about">
            Late-training success: exit rate in final 20% of episodes. Return vs best: discounted return against exact backward induction.
          </p>
        )}
      </Section>
  );
}
