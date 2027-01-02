/**
 * Item 7 three-step workflow panels: Load, Run, Results.
 *
 * Bambu Studio tiering:
 * - Basic (default): short actionable list per step (under 15 controls),
 *   validated Flamescapes baseline on Run, Section 22 results-first summary on Results.
 * - Advanced: one toggle per step, remembered per browser.
 * - Research: global toggle in Settings (off by default), tagging all revealed
 *   controls with a `research` badge.
 */
import React, { useMemo } from "react";

import { reachablePct } from "../core/graph.js";
import { formatBytes, formatMs } from "../lib/perf.js";
import { STANDARD_CELLS } from "../lib/hardware.js";
import { routeColor } from "../lib/routeColors.js";
import { DEFAULT_SETTINGS, fireModelIn, hasRooms, isFlamescapes } from "../state/useStudio.js";
import { FIRE_CLASSES, FIRE_CLASS_KEYS, waterResponse } from "../core/fireClasses.js";
import { GAS_MEASURES, SHOW_GROUPS, SMOKE_MEASURES } from "../core/measures.js";
import { DOOR_MODES, doorsLabel } from "../core/doorStates.js";
import { comparisonFacts } from "../core/engineCompare.js";
import { RSET_PRESETS, presetOf } from "../core/rsetPresets.js";
import {
  DEFAULT_SERVICE_RESPONSE,
  SERVICE_PRESETS,
  SERVICE_RESPONSE_MAX,
  SERVICE_RESPONSE_MIN,
} from "../core/fireService.js";
import { SOLVERS } from "../core/solverVersions.js";
import { smokeControlLine, smokeExhaustCardLine } from "../core/smokeControl.js";
import { fdsBoxNote } from "../core/fdsReplay.js";
import {
  EXTINGUISHER_UNITS,
  ZONE_GROWTH,
  classifyRunConfig,
  exitSourceText,
  fireModelPatch,
  isGraphFireModel,
  itemGrowthHint,
  itemGrowthOptions,
  orderExamples,
  summarizeResults,
  visibleFireModels,
} from "../core/workflowMode.js";
import {
  Button,
  Choices,
  Disclosure,
  Empty,
  FileButton,
  Hint,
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
  TierSwitch,
  Toggle,
} from "./primitives.jsx";
import {
  Accessibility,
  CodeCheck,
  CombustionStatus,
  CoresNotice,
  DescribeModel,
  EgressCheck,
  EgressMap,
  ElementIdentification,
  ExportTopologic,
  ExtinguisherAttempt,
  ExtinguisherLayout,
  FLAMESCAPES_LIMITS,
  ForecastSection,
  GpuNote,
  IgnitionPoints,
  LinkedModels,
  NavigationCheckSection,
  GapsNotice,
  NoGraphNotice,
  OutdoorNotice,
  PartsNotice,
  PeopleLeaving,
  PerformanceCheck,
  PickRow,
  PlaceWithoutMouse,
  RerouteResult,
  RlAgentSection,
  RoomsModel,
  RouteResult,
  ServiceRunNote,
  SlimeMould,
  SprinklerLayout,
  SystemsPlan,
} from "./Panels.jsx";

const fmt = (n) => (n === null || n === undefined ? "-" : n.toLocaleString());

function ConfigBadge({ config }) {
  if (!config) return null;
  const tone =
    config.kind === "validated"
      ? "validated"
      : config.kind === "preview"
        ? "preview"
        : config.kind === "modified"
          ? "modified"
          : "unvalidated";
  return (
    <div className={`config-badge config-badge--${tone}`} role="status">
      <div className="config-badge__head">
        <span className="config-badge__dot" aria-hidden="true" />
        <span className="config-badge__label">{config.badge}</span>
      </div>
      <p className="config-badge__detail">{config.detail}</p>
    </div>
  );
}

// ============================================================================
// Step 1: Load
// ============================================================================

export function LoadPanel({
  studio,
  examples,
  onFile,
  onIntent,
  onExample,
  onContinue,
  onClearCache,
  identification,
  onIdentify,
  onIdentifyByShape,
  onOpenRooms,
  onExportRooms,
  linked,
  onAddLinked,
  onAlignLinked,
  onRemoveLinked,
  advanced,
  onAdvanced,
  research,
}) {
  const { modelInfo, file, settings, setSettings, cacheInfo } = studio;
  const rooms = modelInfo?.lod1;
  const ordered = useMemo(() => orderExamples(examples), [examples]);
  const primaryExamples = ordered.slice(0, 4);
  const moreExamples = ordered.slice(4);

  return (
    <>
      <StepHeading
        step={1}
        of={3}
        title="Load"
        lead="Open an IFC building model or start from an example."
      />
      <div className="step-body">
        <FileButton accept=".ifc" onFile={onFile} variant={modelInfo ? "default" : "primary"} onIntent={onIntent}>
          {modelInfo ? "Open another IFC file" : "Open IFC file"}
        </FileButton>

        {modelInfo && (
          <>
            {rooms ? (
              <RoomsModel model={rooms} file={file} modelInfo={modelInfo} semantics={studio.semantics} onExport={onExportRooms} />
            ) : (
              <>
                <div className="stats">
                  <Stat label="Floors" value={fmt(modelInfo.stats.floors)} />
                  <Stat label="Stairs" value={fmt(modelInfo.stats.stairs)} />
                  <Stat label="Doors" value={fmt(modelInfo.stats.doors)} />
                  <Stat label="Walls" value={fmt(modelInfo.stats.walls)} />
                </div>
                <Hint about={false}>
                  <strong>{file?.name || "Loaded model"}</strong>
                  {modelInfo.stats.spaces ? ` (${fmt(modelInfo.stats.spaces)} rooms)` : ""}
                </Hint>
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
              <Hint>Ghost keeps walls translucent so routes and fire show inside.</Hint>
            </div>

            <Button variant="primary" size="lg" block onClick={onContinue}>
              Continue to Run
            </Button>
          </>
        )}

        {primaryExamples.length > 0 && (
          <div className="field">
            <div className="field__label">
              <span>Examples</span>
            </div>
            <ul className="example-list">
              {primaryExamples.map((entry) => (
                <li key={entry.id}>
                  <button
                    type="button"
                    className="example"
                    onClick={() => onExample(entry)}
                    onPointerEnter={() => onIntent?.(entry)}
                    onFocus={() => onIntent?.(entry)}
                    aria-label={entry.bytes ? `${entry.name}, ${formatBytes(entry.bytes)}` : entry.name}
                    aria-describedby={`load-example-${entry.id}`}
                  >
                    <span className="example__head">
                      <span className="example__name">{entry.name}</span>
                      {entry.bytes ? <span className="example__size">{formatBytes(entry.bytes)}</span> : null}
                    </span>
                    <span className="example__desc" id={`load-example-${entry.id}`}>
                      {entry.description}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            {moreExamples.length > 0 && (
              <Disclosure summary={`More examples (${moreExamples.length})`}>
                <ul className="example-list">
                  {moreExamples.map((entry) => (
                    <li key={entry.id}>
                      <button
                        type="button"
                        className="example"
                        onClick={() => onExample(entry)}
                        onPointerEnter={() => onIntent?.(entry)}
                        onFocus={() => onIntent?.(entry)}
                        aria-label={entry.bytes ? `${entry.name}, ${formatBytes(entry.bytes)}` : entry.name}
                        aria-describedby={`load-example-${entry.id}`}
                      >
                        <span className="example__head">
                          <span className="example__name">{entry.name}</span>
                          {entry.bytes ? <span className="example__size">{formatBytes(entry.bytes)}</span> : null}
                        </span>
                        <span className="example__desc" id={`load-example-${entry.id}`}>
                          {entry.description}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </Disclosure>
            )}
          </div>
        )}
      </div>

      <TierSwitch
        label="Advanced load options"
        checked={advanced}
        onChange={onAdvanced}
        research={research}
      />

      {advanced && (
        <>
          {modelInfo && !rooms && (
            <Section title="Model details" defaultOpen={false}>
              <KeyValue
                entries={[
                  ["File", file?.name || "-"],
                  ["Storeys", fmt(modelInfo.stats.storeys)],
                  ["Spaces", fmt(modelInfo.stats.spaces)],
                  ["File size", formatBytes(file?.size || 0)],
                  ["Load time", formatMs(modelInfo.totalMs)],
                  ["Source", modelInfo.prepared ? "prepared with site" : modelInfo.cached ? "local cache" : "converted now"],
                ]}
              />
              <EgressCheck semantics={studio.semantics} />
              <ElementIdentification identification={identification} onIdentify={onIdentify} onIdentifyByShape={onIdentifyByShape} />
            </Section>
          )}

          {modelInfo && !rooms && linked && (
            <LinkedModels linked={linked} onAdd={onAddLinked} onAlign={onAlignLinked} onRemove={onRemoveLinked} />
          )}

          <Section title="Rooms models (LOD1)" defaultOpen={false}>
            <Notes summary="About rooms models">
              Room-level models without IFC: TopologicPy LOD1 JSON (CellComplex with graphs) or a GeoJSON plan.
            </Notes>
            <FileButton accept=".json,.geojson" multiple onFile={onOpenRooms}>
              Open a rooms model
            </FileButton>
          </Section>

          <Section title="Local cache" defaultOpen={false} badge={formatBytes(cacheInfo.bytes)}>
            <Hint about={false}>
              Converted models stay in this browser for faster reloads.
              {cacheInfo.count > 0 ? ` ${cacheInfo.count} cached.` : ""}
            </Hint>
            <Button block onClick={onClearCache} disabled={!cacheInfo.count}>
              Clear cached models
            </Button>
          </Section>
        </>
      )}

    </>
  );
}

// ============================================================================
// Step 2: Run
// ============================================================================

export function RunPanel({
  fdsReady = false,
  fdsBoxes = null,
  studio,
  smokeControl = null,
  smokeExhaustDevices = [],
  smokeExhaustPlan = null,
  smokeExhaustBusy = false,
  exits,
  doors,
  onGoTo,
  onRunAnalysis,
  onQuickPreview,
  onStopFire,
  onBuildGraph,
  onPick,
  onPlace,
  onNearestExit,
  onClearPoints,
  onFindPath,
  onCompare,
  onNavigationCheck,
  onExportTopologic,
  onTrainRl,
  ignition,
  onFindIgnition,
  onUseIgnition,
  sprinklerPlan,
  sprinklerBusy,
  onLayOutSprinklers,
  overheadCount,
  extinguisherPlan,
  extinguisherBusy,
  onLayOutExtinguishers,
  extinguisherAttempt,
  onExtinguisherAttempt,
  systemsPlan,
  systemsBusy,
  onLayOutSystems,
  slime,
  slimeCompare,
  slimeFireReady,
  onGrowSlime,
  onClearSlime,
  pace,
  gpuSpeed,
  onForgetRuns,
  runBusy,
  guided,
  advanced,
  onAdvanced,
  research,
}) {
  const { modelInfo, graph, graphBusy, points, pickMode, settings, setSettings, fire, pathBusy, capabilities, semantics } = studio;
  const fireBusy = fire.running || Boolean(fire.starting);
  const smokeExhaustNeedsFlow = Boolean(settings.flamescapesSmokeExhaust && smokeExhaustPlan?.needsAssumedFlow);
  const busy = Boolean(runBusy || graphBusy || fireBusy || smokeExhaustBusy);
  const runBlocked = busy || smokeExhaustNeedsFlow;
  const hasSmokeExhaustDevices = smokeExhaustDevices.length > 0;
  const smokeIfcFlowCount = smokeExhaustDevices.filter((d) => d.nominalAirFlowM3s > 0).length;
  const smokeMissingFlowCount = smokeExhaustDevices.length - smokeIfcFlowCount;
  const rooms = hasRooms(modelInfo);
  const fireModel = fireModelIn(settings, modelInfo);
  const flamescapes = isFlamescapes(fireModel);
  const graphFire = isGraphFireModel(fireModel);
  const heat = fireModel === "temperature" || fireModel === "zone" || flamescapes;
  const fireClass = FIRE_CLASSES[settings.flamescapesClass] || FIRE_CLASSES.A;
  const engines = capabilities?.engines || ["fast"];
  const doorsNow = doorsLabel(settings.flamescapesDoors, { seed: settings.flamescapesDoorSeed, share: settings.flamescapesDoorShare });
  const selfClosingCount = (semantics?.doors || []).filter((d) => d.selfClosing).length;
  const canRoute = Boolean(graph && points.start && points.exit);

  const runConfig = useMemo(
    () => classifyRunConfig({ fireModel, settings, preview: false }),
    [fireModel, settings],
  );
  const allowedModels = useMemo(
    () => visibleFireModels({ hasRooms: rooms, advanced, research }),
    [rooms, advanced, research],
  );

  return (
    <>
      <StepHeading
        step={2}
        of={3}
        title="Run"
        lead="Set the fire scenario and run egress, code, and fire checks."
      />
      <div className="step-body">
        {!modelInfo ? (
          <>
            <Empty>Open a building model in Load first.</Empty>
            <Button variant="primary" block onClick={() => onGoTo("load")}>
              Go to Load
            </Button>
          </>
        ) : (
          <>
            {guided ? (
              <Hint about={false}>Guided run active. Use Stop on the viewport card to end it.</Hint>
            ) : (
              <div className="run-actions">
                <Button
                  variant="primary"
                  size="lg"
                  block
                  busy={runBusy || graphBusy}
                  disabled={runBlocked}
                  onClick={onRunAnalysis}
                >
                  {graphBusy ? "Building graph..." : runBusy ? "Starting analysis..." : "Run analysis"}
                </Button>
                <div className="row">
                  <Button
                    block
                    disabled={runBlocked}
                    onClick={onQuickPreview}
                    title="Coarse 60 s grid for fast checks; marked as preview in Results"
                  >
                    Quick preview (coarse, 60 s)
                  </Button>
                  {fireBusy && (
                    <Button variant="danger" onClick={onStopFire}>
                      Stop
                    </Button>
                  )}
                </div>
              </div>
            )}

            <NoGraphNotice graph={graph} />
            <p className="field__hint" role="note">
              Research tool only. Not for code compliance or life-safety design; results have a stated calibration scope (see Methods).
            </p>
            <ConfigBadge config={runConfig} />
            {smokeExhaustNeedsFlow && (
              <Notice tone="warning">
                {smokeMissingFlowCount} of {smokeExhaustDevices.length} IFC fan
                {smokeExhaustDevices.length === 1 ? "" : "s"} lack nominal air flow. Enter an assumed flow (m3/s) under
                Advanced PlumeGraph settings, or turn Smoke exhaust off.
              </Notice>
            )}
            {settings.flamescapesSmokeExhaust && smokeExhaustPlan?.summary?.active && (
              <Notice tone="info">Smoke exhaust: {smokeExhaustCardLine(smokeExhaustPlan.summary)}</Notice>
            )}
            {smokeControlLine(smokeControl, settings.flamescapesSmokeExhaust && smokeExhaustPlan?.summary?.active ? smokeExhaustPlan.summary : null) && (
              <Notice tone="info">
                {smokeControlLine(smokeControl, settings.flamescapesSmokeExhaust && smokeExhaustPlan?.summary?.active ? smokeExhaustPlan.summary : null)}
              </Notice>
            )}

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
                <div className="field">
                  <div className="field__label">
                    <span>Doors</span>
                  </div>
                  <Segmented
                    label="Doors"
                    value={settings.flamescapesDoors}
                    onChange={(flamescapesDoors) => setSettings({ flamescapesDoors })}
                    options={DOOR_MODES}
                  />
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
                      <NumberField
                        label="Seed"
                        value={settings.flamescapesDoorSeed}
                        min={1}
                        max={9999}
                        step={1}
                        onChange={(v) => setSettings({ flamescapesDoorSeed: Math.max(1, Math.round(v ?? 1)) })}
                      />
                    </div>
                  )}
                  {fire.running && fire.doors && fire.doors !== doorsNow && (
                    <Notice tone="neutral">
                      Fire running with doors {fire.doors}.{" "}
                      <Button size="sm" onClick={onRunAnalysis}>
                        Restart with doors {doorsNow}
                      </Button>
                    </Notice>
                  )}
                  <Hint>
                    {settings.flamescapesDoors === "closed"
                      ? "Closed doors block smoke; routes still pass through them."
                      : settings.flamescapesDoors === "asbuilt"
                        ? `Self-closing doors shut (${selfClosingCount} of ${semantics?.doors?.length ?? 0}).`
                        : settings.flamescapesDoors === "random"
                          ? "Closes a seeded random share of doors."
                          : "Smoke and heat pass through open doorways."}
                  </Hint>
                </div>
              </>
            )}

            <Toggle
              label="Sprinklers"
              checked={Boolean(settings.sprinklers)}
              onChange={(sprinklers) => setSettings({ sprinklers })}
              hint="Sets fire suppression and SBC 801 / IBC 2021 travel-distance limits."
            />

            <SelectField
              label="Occupants"
              value={settings.perfOccupancy}
              onChange={(id) => setSettings({ perfOccupancy: id, ...(presetOf(id).values || {}) })}
              options={RSET_PRESETS.map((p) => ({ value: p.id, label: p.label }))}
              hint={presetOf(settings.perfOccupancy).source}
            />

            {graph && (
              <Toggle
                label="Show the walking grid"
                checked={settings.showGraph}
                onChange={(showGraph) => setSettings({ showGraph })}
              />
            )}
          </>
        )}
      </div>

      {modelInfo && (
        <TierSwitch
          label="Advanced run settings"
          checked={advanced}
          onChange={onAdvanced}
          research={research}
        />
      )}

      {modelInfo && advanced && (
        <>
          <Section title="Start, exit, and fire points" defaultOpen={false}>
            {!graph && (
              <Hint about={false}>Run analysis once or build the graph below before picking custom points.</Hint>
            )}
            <PickRow
              name="Start"
              color="var(--viz-start)"
              point={points.start}
              active={pickMode === "start"}
              disabled={!graph}
              onPick={() => onPick("start")}
              shortcut="S"
            />
            <PickRow
              name="Exit"
              color="var(--viz-exit)"
              point={points.exit}
              active={pickMode === "exit"}
              disabled={!graph}
              onPick={() => onPick("exit")}
              shortcut="E"
            />
            <PickRow
              name="Fire origin"
              color="var(--viz-fire)"
              point={points.fire}
              active={pickMode === "fire"}
              disabled={!graph}
              onPick={() => onPick("fire")}
              shortcut="F"
            />
            {exits?.nodes.length > 0 && (
              <div className="field">
                <Button size="sm" disabled={!points.start} onClick={onNearestExit}>
                  Use nearest exit door
                </Button>
                <Hint about={false}>
                  {exits.nodes.length} exit door{exits.nodes.length === 1 ? "" : "s"}
                  {!points.start ? ". Set a start first." : ` (${exitSourceText(exits.source)}).`}
                </Hint>
              </div>
            )}
            {graph && <PlaceWithoutMouse kinds={["start", "exit", "fire"]} doors={doors} onPlace={onPlace} upAxis={settings.upAxis} />}
            {graph && <IgnitionPoints ignition={ignition} onFind={onFindIgnition} onUse={onUseIgnition} disabled={fireBusy} />}
            <div className="row">
              <Button size="sm" busy={pathBusy} disabled={!canRoute} onClick={onFindPath}>
                Update route only
              </Button>
              <Button size="sm" disabled={!points.start && !points.exit && !points.fire} onClick={onClearPoints}>
                Clear points
              </Button>
            </div>
          </Section>

          {/* Q3: Two-zone screening in Advanced only when IFC has rooms; Research reveals all models below */}
          {rooms && !research && (
            <Section title="Screening model" defaultOpen={false}>
              <SelectField
                label="Fire model"
                value={fireModel}
                onChange={(value) => setSettings(fireModelPatch(value))}
                options={allowedModels.map(({ value, label }) => ({ value, label }))}
                disabled={fireBusy}
                hint={fireBusy ? "Stop the fire to switch models." : "PlumeGraph is default. Two-zone screening is available for IfcSpace rooms."}
              />
              {fireModel === "zone" && (
                <>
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
                    <NumberField
                      label="Forecast length (s)"
                      value={settings.zoneHorizon}
                      min={60}
                      max={1800}
                      step={30}
                      onChange={(v) => setSettings({ zoneHorizon: v ?? 600 })}
                    />
                    <NumberField
                      label="Untenable from (gas °C)"
                      value={settings.zoneUntenableC}
                      min={30}
                      max={200}
                      step={5}
                      onChange={(v) => setSettings({ zoneUntenableC: v ?? 60 })}
                    />
                  </div>
                  <Toggle
                    label="Smoke at head height is untenable"
                    checked={settings.zoneSmoke}
                    onChange={(zoneSmoke) => setSettings({ zoneSmoke })}
                  />
                </>
              )}
            </Section>
          )}

          <Section title="Walkable graph" defaultOpen={false} badge={graph ? `${fmt(graph.stats.nodes)} nodes` : null}>
            <Button block busy={graphBusy} disabled={!modelInfo} onClick={onBuildGraph}>
              {graphBusy ? "Building graph..." : graph ? "Rebuild graph" : "Build walkable graph"}
            </Button>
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
              </>
            )}
            <Slider
              label="Grid spacing"
              value={settings.floorSpacing}
              min={0.2}
              max={2}
              step={0.05}
              onChange={(floorSpacing) => setSettings({ floorSpacing })}
              format={(v) => `${v.toFixed(2)} m`}
              hint="Smaller follows narrow passages better and makes a larger graph."
            />
            <Slider
              label="Max vertical step"
              value={settings.maxEdgeRise}
              min={0.05}
              max={1.5}
              step={0.05}
              onChange={(maxEdgeRise) => setSettings({ maxEdgeRise })}
              format={(v) => `${v.toFixed(2)} m`}
              hint="Max step height per link. Raise only for ramps or split levels."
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
              hint="Links crossing a wall 0.75 m above the floor are left out of routing."
            />
            <Toggle
              label="Use lifts and escalators"
              checked={settings.useLifts}
              onChange={(useLifts) => setSettings({ useLifts })}
              hint="Off by default: standard fire evacuation does not use lifts."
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

          {flamescapes && (
            <Section title="PlumeGraph fire settings" defaultOpen={false}>
              {fdsReady && (
                <Segmented
                  label="Results from"
                  value={settings.flamescapesSource}
                  onChange={(flamescapesSource) => setSettings({ flamescapesSource })}
                  options={[
                    { value: "solver", label: "PlumeGraph" },
                    { value: "fds", label: "FDS (imported)" },
                  ]}
                />
              )}
              {fdsReady && settings.flamescapesSource === "fds" && fdsBoxes?.length > 1 && (
                <Segmented
                  label="FDS box"
                  value={fdsBoxes.some((b) => b.id === settings.flamescapesFdsBox) ? settings.flamescapesFdsBox : fdsBoxes[0].id}
                  onChange={(flamescapesFdsBox) => setSettings({ flamescapesFdsBox })}
                  options={fdsBoxes.map((b) => ({ value: b.id, label: b.label }))}
                />
              )}
              {fdsReady && settings.flamescapesSource === "fds" && (
                <Hint about={false}>Pre-run FDS 6.11.2 replay (box origin, doors open); ignores custom fire origin.</Hint>
              )}
              <Toggle
                label="Run until the fire service arrives"
                checked={settings.flamescapesUntilService}
                onChange={(flamescapesUntilService) => setSettings({ flamescapesUntilService })}
                hint="Runs to detection plus fire service arrival (max 1 hour)."
              />
              {settings.flamescapesUntilService && (
                <>
                  <div className={settings.flamescapesServicePreset === "custom" ? "grid-2" : undefined}>
                    <SelectField
                      label="Fire service"
                      value={settings.flamescapesServicePreset}
                      onChange={(flamescapesServicePreset) => setSettings({ flamescapesServicePreset })}
                      options={SERVICE_PRESETS.map(({ id, label }) => ({ value: id, label }))}
                    />
                    {settings.flamescapesServicePreset === "custom" && (
                      <NumberField
                        label="Response (min)"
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
                  hint="Eurocode mean for dwellings is 780 MJ/m²."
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
                  label="Untenable visibility (m)"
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
              />
              <SelectField
                label="Toxic gas dose"
                value={settings.doseForm}
                onChange={(doseForm) => setSettings({ doseForm })}
                options={[
                  { value: "iso13571", label: "ISO 13571 (default)" },
                  { value: "purser", label: "Purser, as FDS" },
                ]}
              />
              <Toggle
                label="Smoke detectors respond with a delay"
                checked={settings.detectorEntryLag}
                onChange={(detectorEntryLag) => setSettings({ detectorEntryLag })}
              />
              <SelectField
                label="Windows"
                value={settings.flamescapesWindows}
                onChange={(flamescapesWindows) => setSettings({ flamescapesWindows })}
                options={[
                  { value: "closed", label: "Closed" },
                  { value: "open", label: "Open: smoke vents through window openings" },
                ]}
              />
              <SelectField
                label="Ventilation"
                value={settings.flamescapesVentilation}
                onChange={(flamescapesVentilation) => setSettings({ flamescapesVentilation })}
                options={[
                  { value: "off", label: "Off: fans stopped and dampers shut" },
                  { value: "running", label: "Running: ducts mix air across terminals" },
                ]}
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
              <Toggle
                label="Beams and ducts in the fire grid"
                checked={settings.flamescapesOverhead}
                onChange={(flamescapesOverhead) => setSettings({ flamescapesOverhead })}
                hint={
                  overheadCount === null
                    ? "Beams and MEP ducts as solids under ceilings."
                    : `${overheadCount} beams, ducts and cable trays found.`
                }
                hintAbout={overheadCount === null}
              />
              <Toggle
                label="Layered walls (from the IFC)"
                checked={settings.flamescapesLayeredWalls}
                onChange={(flamescapesLayeredWalls) => setSettings({ flamescapesLayeredWalls })}
                hint="Uses IFC wall layers on CPU (slower). Validated on 218 thermal runs; IFC material name mapping is unvalidated."
                hintAbout={false}
              />
              <Toggle
                label="Smoke exhaust (from the IFC)"
                checked={Boolean(settings.flamescapesSmokeExhaust)}
                disabled={!hasSmokeExhaustDevices}
                onChange={(flamescapesSmokeExhaust) => setSettings({ flamescapesSmokeExhaust })}
                hint={
                  !hasSmokeExhaustDevices
                    ? "No IFC fans or smoke-extract terminals found."
                    : smokeMissingFlowCount === 0
                      ? `${smokeExhaustDevices.length} IFC fan${smokeExhaustDevices.length === 1 ? "" : "s"} with flow (CPU). Failed NFPA 92 (2021) check; calibration is natural ventilation only.`
                      : `${smokeExhaustDevices.length} IFC fan${smokeExhaustDevices.length === 1 ? "" : "s"} (${smokeIfcFlowCount} with flow, ${smokeMissingFlowCount} missing; CPU). Failed NFPA 92 (2021) check; natural ventilation only.`
                }
                hintAbout={false}
              />
              {settings.flamescapesSmokeExhaust && hasSmokeExhaustDevices && (
                <>
                  {smokeMissingFlowCount > 0 && (
                    <NumberField
                      label="Assumed extract flow per fan (m3/s)"
                      value={settings.flamescapesSmokeExhaustFlow}
                      min={0.1}
                      max={200}
                      step={0.5}
                      optional
                      placeholder="Required (m3/s)"
                      onChange={(flamescapesSmokeExhaustFlow) => setSettings({ flamescapesSmokeExhaustFlow })}
                      hint="Needed when IFC NominalAirFlowRate is missing; logged on the run card. No default assumed."
                      hintAbout={false}
                    />
                  )}
                  <div className={settings.flamescapesSmokeExhaustStart === "time" ? "grid-2" : undefined}>
                    <SelectField
                      label="Smoke exhaust start"
                      value={settings.flamescapesSmokeExhaustStart}
                      onChange={(flamescapesSmokeExhaustStart) => setSettings({ flamescapesSmokeExhaustStart })}
                      options={[
                        { value: "detection", label: "First smoke detection" },
                        { value: "time", label: "Fixed time (s)" },
                      ]}
                    />
                    {settings.flamescapesSmokeExhaustStart === "time" && (
                      <NumberField
                        label="Start delay (s)"
                        value={settings.flamescapesSmokeExhaustDelay}
                        min={0}
                        max={900}
                        step={5}
                        onChange={(v) => setSettings({ flamescapesSmokeExhaustDelay: Math.max(0, v ?? 0) })}
                      />
                    )}
                  </div>
                </>
              )}
              <Toggle
                label="Record soot, CO2 and O2 too"
                checked={settings.flamescapesMeasures}
                onChange={(flamescapesMeasures) => setSettings({ flamescapesMeasures })}
              />
              <Toggle
                label="Keep finished runs in this browser"
                checked={settings.flamescapesKeepRuns}
                onChange={(flamescapesKeepRuns) => setSettings({ flamescapesKeepRuns })}
              />
              <Button size="sm" onClick={onForgetRuns}>
                Forget kept runs
              </Button>
              <Hint>{FLAMESCAPES_LIMITS}</Hint>
            </Section>
          )}

          {flamescapes && settings.sprinklers && (
            <Section title="Sprinkler layout and options" defaultOpen={false}>
              {waterResponse(FIRE_CLASSES[settings.flamescapesClass]?.fuel).note && (
                <Notice tone="warning">
                  <strong>{FIRE_CLASSES[settings.flamescapesClass].label}:</strong> {waterResponse(FIRE_CLASSES[settings.flamescapesClass].fuel).note}
                </Notice>
              )}
              <SelectField
                label="Heads"
                value={settings.sprinklerSource}
                onChange={(sprinklerSource) => setSettings({ sprinklerSource })}
                options={[
                  { value: "auto", label: "IFC heads if present, else placed per room" },
                  { value: "ifc", label: "Only IFC heads (IfcFireSuppressionTerminal)" },
                  { value: "placed", label: "Placed per room by NFPA 13" },
                ]}
              />
              <SelectField
                label="Hazard"
                value={settings.sprinklerHazard}
                onChange={(sprinklerHazard) => setSettings({ sprinklerHazard })}
                options={[
                  { value: "auto", label: "By room name" },
                  { value: "light", label: "Light hazard (20.9 m² per head)" },
                  { value: "oh1", label: "Ordinary hazard 1 (12.1 m² per head)" },
                  { value: "oh2", label: "Ordinary hazard 2 (12.1 m² per head)" },
                ]}
              />
              <SelectField
                label="Response"
                value={settings.sprinklerResponse}
                onChange={(sprinklerResponse) => setSettings({ sprinklerResponse })}
                options={[
                  { value: "quick", label: "Quick response (RTI 50)" },
                  { value: "standard", label: "Standard response (RTI 100)" },
                ]}
              />
              <SelectField
                label="An open head"
                value={settings.sprinklerMode}
                onChange={(sprinklerMode) => setSettings({ sprinklerMode })}
                options={[
                  { value: "wetting", label: "Sprays and wets fuel (default)" },
                  { value: "spray", label: "Caps fuel (Evans 1993) and sprays" },
                  { value: "evans", label: "Caps fuel (Evans 1993) only" },
                  { value: "activation", label: "Only opens" },
                ]}
              />
              <SelectField
                label="Open the heads on"
                value={settings.sprinklerOpenOn}
                onChange={(sprinklerOpenOn) => setSettings({ sprinklerOpenOn })}
                options={[
                  { value: "estimate", label: "Estimate: Alpert ceiling jet" },
                  { value: "late", label: "Late bound: grid top cell" },
                ]}
              />
              <SprinklerLayout plan={sprinklerPlan} busy={sprinklerBusy} onRedo={onLayOutSprinklers} />
            </Section>
          )}

          {flamescapes && (
            <Section title="Suppression systems by room use" defaultOpen={false}>
              <Toggle
                label="Systems by room use"
                checked={settings.suppressionSystems}
                onChange={(suppressionSystems) => setSettings({ suppressionSystems })}
                hint="Assigns clean agent in server/electrical rooms and foam in generator/fuel rooms."
              />
              {settings.suppressionSystems && (
                <>
                  <Toggle
                    label="Agent only in agent rooms"
                    checked={settings.systemsAgentOnly}
                    onChange={(systemsAgentOnly) => setSettings({ systemsAgentOnly })}
                  />
                  {!settings.sprinklers && (
                    <Notice tone="warning">Sprinklers are off, so water rooms have no suppression system.</Notice>
                  )}
                  <SystemsPlan plan={systemsPlan} busy={systemsBusy} onRedo={onLayOutSystems} />
                </>
              )}
            </Section>
          )}

          <Section title="Portable extinguishers" defaultOpen={false}>
            {flamescapes && (
              <Notice tone={fireClass.agents.unsuitable.length ? "warning" : "neutral"}>
                <strong>Class {fireClass.short}:</strong> Suitable: {fireClass.agents.suitable.join(", ")}.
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
            />
            {settings.extinguishers && (
              <>
                <SelectField
                  label="Source"
                  value={settings.extinguisherSource}
                  onChange={(extinguisherSource) => setSettings({ extinguisherSource })}
                  options={[
                    { value: "auto", label: "IFC if present, else placed on walk" },
                    { value: "ifc", label: "Only IFC extinguishers" },
                    { value: "placed", label: "Placed on walk (22.86 m rule)" },
                  ]}
                />
                <SelectField
                  label="Hazard (NFPA 10)"
                  value={settings.extinguisherHazard}
                  onChange={(extinguisherHazard) => setSettings({ extinguisherHazard })}
                  options={[
                    { value: "light", label: "Light hazard" },
                    { value: "ordinary", label: "Ordinary hazard" },
                    { value: "extra", label: "Extra hazard" },
                  ]}
                />
                <ExtinguisherLayout plan={extinguisherPlan} busy={extinguisherBusy} onRedo={onLayOutExtinguishers} />
                <SelectField
                  label="Unit used"
                  value={settings.extinguisherUnit}
                  onChange={(extinguisherUnit) => setSettings({ extinguisherUnit })}
                  options={EXTINGUISHER_UNITS}
                />
                <SelectField
                  label="Responder sets off"
                  value={settings.extinguisherStart}
                  onChange={(extinguisherStart) => setSettings({ extinguisherStart })}
                  options={[
                    { value: "seen", label: "When they see the fire (30 s)" },
                    { value: "alarm", label: "After detection, alarm and pre-movement" },
                  ]}
                />
                <Toggle
                  label="Trained user (7.2 s vs 13.4 s)"
                  checked={settings.extinguisherTrained}
                  onChange={(extinguisherTrained) => setSettings({ extinguisherTrained })}
                />
                <Button size="sm" onClick={onExtinguisherAttempt} disabled={!extinguisherPlan?.sites?.length || !points.fire}>
                  Try to put the fire out
                </Button>
                <ExtinguisherAttempt attempt={extinguisherAttempt} />
              </>
            )}
          </Section>

          <Section title="Rerouting and route options" defaultOpen={false}>
            <Toggle
              label="Draw routes straight"
              checked={settings.straightenRoutes}
              onChange={(straightenRoutes) => setSettings({ straightenRoutes })}
            />
            <Toggle
              label="Recompute route as the fire grows"
              checked={settings.reroute}
              onChange={(reroute) => setSettings({ reroute })}
            />
            {exits?.final.length > 1 && (
              <Choices
                legend="Reroute towards"
                name="reroute-exits"
                value={settings.rerouteExits}
                onChange={(rerouteExits) => setSettings({ rerouteExits })}
                options={[
                  { value: "any", label: "Any exit out of the building" },
                  { value: "picked", label: "The exit you picked" },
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
            <NumberField
              label="Impassable above (°C)"
              value={settings.lethalityThreshold}
              min={30}
              max={200}
              step={5}
              optional
              placeholder="the plan's"
              onChange={(lethalityThreshold) => setSettings({ lethalityThreshold })}
            />
            {!flamescapes && (
              <div className="grid-2">
                <NumberField
                  label="Steps"
                  value={settings.fireMaxSteps}
                  min={1}
                  max={2000}
                  onChange={(fireMaxSteps) => setSettings({ fireMaxSteps: fireMaxSteps ?? 60 })}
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
          </Section>
        </>
      )}

      {modelInfo && research && (
        <>
          <Section title="Fire model and solver controls" badge="research" defaultOpen={false}>
            <SelectField
              label="Fire model"
              value={fireModel}
              onChange={(value) => setSettings(fireModelPatch(value))}
              options={allowedModels.map(({ value, label }) => ({ value, label }))}
              disabled={fireBusy}
              hint={fireBusy ? "Stop the fire to switch models." : "Adds PlumeGraph with embers and three simplified graph fire models."}
            />

            {graphFire && (
              <div className="grid-2">
                <NumberField
                  label="Steps"
                  value={settings.fireMaxSteps}
                  min={1}
                  max={2000}
                  onChange={(fireMaxSteps) => setSettings({ fireMaxSteps: fireMaxSteps ?? 60 })}
                />
                <NumberField
                  label="Step delay (ms)"
                  value={settings.fireDelayMs}
                  min={0}
                  max={2000}
                  step={10}
                  onChange={(fireDelayMs) => setSettings({ fireDelayMs: fireDelayMs ?? DEFAULT_SETTINGS.fireDelayMs })}
                />
                <NumberField
                  label="Seconds per fire step"
                  value={settings.forecastSecondsPerStep}
                  min={0.5}
                  max={60}
                  step={0.5}
                  onChange={(v) => setSettings({ forecastSecondsPerStep: v ?? 5 })}
                />
                <NumberField
                  label="Untenable from (model °C)"
                  value={settings.untenableAbove}
                  min={25}
                  max={120}
                  step={5}
                  onChange={(v) => setSettings({ untenableAbove: v ?? 80 })}
                />
              </div>
            )}

            {flamescapes && (
              <>
                <SelectField
                  label="Run on"
                  value={settings.flamescapesBackend}
                  onChange={(flamescapesBackend) => setSettings({ flamescapesBackend })}
                  options={[
                    { value: "auto", label: "GPU where WebGPU is offered, else CPU" },
                    { value: "cpu", label: "CPU (one core)" },
                  ]}
                />
                <GpuNote />
                <SelectField
                  label="Fire solver"
                  value={settings.flamescapesSolver}
                  onChange={(flamescapesSolver) => setSettings({ flamescapesSolver })}
                  options={Object.entries(SOLVERS).map(([value, s]) => ({ value, label: s.label }))}
                />
                <SelectField
                  label="Grid"
                  value={settings.flamescapesCalibratedGrid ? "calibrated" : settings.flamescapesGridPolicy}
                  onChange={(value) =>
                    setSettings(
                      value === "calibrated"
                        ? { flamescapesCalibratedGrid: true, flamescapesGridPolicy: "standard" }
                        : { flamescapesCalibratedGrid: false, flamescapesGridPolicy: value },
                    )
                  }
                  options={[
                    { value: "standard", label: `Standard (up to ${STANDARD_CELLS.toLocaleString()} cells)` },
                    { value: "calibrated", label: "0.27 m cells (held-out validation size)" },
                    { value: "speed", label: "Finer on GPU (sized by speed)" },
                    { value: "finest", label: "Finest on GPU (memory limit)" },
                  ]}
                />
                <Toggle
                  label="Door widths snapped as FDS (snapHoles)"
                  checked={Boolean(settings.flamescapesSnapDoors)}
                  onChange={(flamescapesSnapDoors) => setSettings({ flamescapesSnapDoors })}
                  hint="Validation default. Turning off marks the run as modified."
                />
                <Toggle
                  label="Vapour burner formulation (burnerVapour)"
                  checked={settings.flamescapesVapourBurner !== false}
                  onChange={(flamescapesVapourBurner) => setSettings({ flamescapesVapourBurner })}
                  hint="Validation default. Mass conservation stays off."
                />
                <Toggle
                  label="Deterministic flame-cap thinning (flameCapDeterministic)"
                  checked={Boolean(settings.flamescapesFlameCapDet)}
                  onChange={(flamescapesFlameCapDet) => setSettings({ flamescapesFlameCapDet })}
                  title="Select the exact same hash-ranked burning cells on CPU and WebGPU when flame particles hit the cap."
                  hint="Experimental parity switch (off by default). Selects the exact same hash-ranked burning cells on CPU and WebGPU when flame particles hit the cap."
                />
                <SelectField
                  label="Repeat runs on GPU"
                  value={String(settings.flamescapesRepeats)}
                  onChange={(value) => setSettings({ flamescapesRepeats: Number(value) })}
                  options={[
                    { value: "1", label: "One run" },
                    { value: "4", label: "4 runs" },
                    { value: "8", label: "8 runs" },
                  ]}
                />
              </>
            )}

            <Toggle
              label="No diagonal links (rectilinear graph)"
              checked={settings.rectilinear}
              onChange={(rectilinear) => setSettings({ rectilinear })}
              hint="Rebuild the graph after changing this."
            />
          </Section>

          <Section title="Route engine and server comparison" badge="research" defaultOpen={false}>
            <SelectField
              label="Engine"
              value={settings.engine}
              onChange={(engine) => setSettings({ engine })}
              options={[
                { value: "fast", label: "Built-in A* (in browser)" },
                {
                  value: "topologicpy",
                  label: engines.includes("topologicpy") ? "TopologicPy TGraph (server)" : "TopologicPy (unavailable)",
                  disabled: !engines.includes("topologicpy"),
                },
              ]}
              hint={
                engines.includes("topologicpy")
                  ? "Runs on the backend server."
                  : "Server has no topologicpy; using built-in A*."
              }
              hintAbout={engines.includes("topologicpy")}
            />
            <Button block busy={pathBusy} disabled={!canRoute || engines.length < 2} onClick={onCompare}>
              Compare both engines
            </Button>
          </Section>

          <NavigationCheckSection studio={studio} onRun={onNavigationCheck} />
          <SlimeMould
            slime={slime}
            compare={slimeCompare}
            settings={settings}
            setSettings={setSettings}
            onGrow={onGrowSlime}
            onClear={onClearSlime}
            ready={Boolean(graph)}
            hasStart={Boolean(points?.start)}
            fireReady={slimeFireReady}
          />
          <RlAgentSection studio={studio} onTrainRl={onTrainRl} />
          {graph && (
            <Section title="Graph export" badge="research" defaultOpen={false}>
              <ExportTopologic onExport={onExportTopologic} disabled={graphBusy} />
            </Section>
          )}
        </>
      )}
    </>
  );
}

// ============================================================================
// Step 3: Results
// ============================================================================

export function ResultsPanel({
  describe,
  onDescribe,
  onStopDescribe,
  onDescribeEngine,
  onDescribeOpen,
  studio,
  smokeControl = null,
  exits,
  nearerExit,
  fireFrames,
  fireInfo = null,
  fireStale = "",
  onGoTo,
  onStopFire,
  onNearestExit,
  onAlternatives,
  onPlanForecast,
  deadlinesShown,
  code,
  onCodeCheck,
  onShowTravel,
  perf,
  perfStale = "",
  perfReady,
  onPerformanceCheck,
  perfReport,
  perfBatch,
  perfCanAddFires,
  onAddPerfFires,
  onStopPerfFires,
  onDownloadPerfReport,
  onClearPerfReport,
  crowd,
  onPlayCrowd,
  onRestartCrowd,
  egress,
  egressStale = "",
  auditStale = "",
  onMapEgress,
  onMeasureFinely,
  onClearEgress,
  slime,
  slimeCompare,
  slimeFireReady,
  onGrowSlime,
  onClearSlime,
  onExportHeatSvg,
  onExportHeatPng,
  onExportTopologic,
  onExportTable,
  recording,
  onRecord,
  advanced,
  onAdvanced,
  research,
}) {
  const { graph, points, path, pathBusy, comparison, alternatives, fire, settings, setSettings } = studio;
  const fireBusy = fire.running || Boolean(fire.starting);
  const flamescapes = isFlamescapes(fire.model || fireModelIn(settings, studio.modelInfo));
  const canRoute = Boolean(graph && points.start && points.exit);
  const hasFireData = Boolean(fire.step > 0 || fire.combustion || fire.running);
  const hasAnyResult = Boolean(path || hasFireData || code?.result || crowd?.result);

  const summary = useMemo(
    () =>
      summarizeResults({
        graph,
        path,
        dynamicPath: studio.dynamicPath,
        fire,
        fireFrames,
        combustionInfo: fireInfo,
        crowdResult: crowd?.counted || null,
        crowdWithFire: crowd?.withFire ?? null,
        codeResult: code?.result || null,
        // A check made with other settings gives no time here (App.jsx perfStale).
        perfResult: perfStale ? null : perf || null,
        preview: Boolean(fire.preview),
        settings,
      }),
    [graph, path, studio.dynamicPath, fire, fireFrames, fireInfo, crowd?.counted, crowd?.withFire, code?.result, perf, perfStale, settings],
  );

  return (
    <>
      <StepHeading
        step={3}
        of={3}
        title="Results"
        lead="Exit times, hazard arrival, code checks, and exports."
      />
      <div className="step-body">
        {!hasAnyResult ? (
          <>
            {graph && !graph.stats?.nodes ? <NoGraphNotice graph={graph} /> : <Empty>No analysis has run yet. Open a model and click Run analysis or Quick preview.</Empty>}
            <Button variant="primary" block onClick={() => onGoTo("run")}>
              Go to Run
            </Button>
          </>
        ) : (
          <>
            <section className="results-summary" aria-label="Results summary">
              <ConfigBadge config={summary.config} />
              {fireStale && <Notice tone="warning">{fireStale}</Notice>}
              {fireInfo?.imported && fireInfo?.box && (
                <Notice tone="info">{fdsBoxNote(fireInfo.box)}</Notice>
              )}
              {fireInfo?.smokeExhaust?.active && (
                <Notice tone="info">Smoke exhaust: {smokeExhaustCardLine(fireInfo.smokeExhaust)}</Notice>
              )}
              {smokeControlLine(fireInfo?.smokeControl || smokeControl, fireInfo?.smokeExhaust || null) && (
                <Notice tone="info">{smokeControlLine(fireInfo?.smokeControl || smokeControl, fireInfo?.smokeExhaust || null)}</Notice>
              )}

              <div className="stats">
                <Stat label="Modelled exit time" value={summary.exitTimeLabel} />
                <Stat
                  label="People cut off"
                  value={summary.peopleCutOffLabel}
                  warn={Boolean(summary.cutOffCount > 0 || summary.onTheWayCount > 0 || summary.outThroughFireCount > 0 || studio.dynamicPath?.found === false)}
                />
                <Stat label="Hazard arrival" value={summary.hazardLabel} warn={summary.firstUntenableSec !== null} />
                <Stat
                  label="Code check"
                  value={summary.codeSummary}
                  warn={summary.codePass === false}
                />
              </div>

              {summary.afterFireNote && <Notice tone="warning">{summary.afterFireNote}</Notice>}
              {summary.hazardInterval && (
                <p className="results-summary__interval">{summary.hazardInterval}</p>
              )}
              {summary.smokeNote && <p className="results-summary__interval">{summary.smokeNote}</p>}

              {summary.notSimulated.length > 0 && (
                <div className="not-simulated" role="note">
                  <strong>Spaces not simulated</strong>
                  <ul>
                    {summary.notSimulated.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
            </section>

            {flamescapes && hasFireData && (
              <div className="field">
                <div className="field__label">
                  <span>Show on the graph</span>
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
                  />
                )}
                {settings.flamescapesShow === "gases" && (
                  <SelectField
                    label="Gas"
                    value={settings.flamescapesGasMeasure}
                    onChange={(flamescapesGasMeasure) => setSettings({ flamescapesGasMeasure })}
                    options={Object.entries(GAS_MEASURES).map(([value, m]) => ({
                      value,
                      label: m.label,
                      disabled: m.extras && !settings.flamescapesMeasures,
                    }))}
                    hint={settings.flamescapesMeasures ? undefined : "CO2 and O2 require recording extra measures in Run."}
                    hintAbout={false}
                  />
                )}
              </div>
            )}

            {graph && (
              <div className="field">
                <Toggle
                  label="Show people leaving"
                  checked={Boolean(settings.crowd)}
                  onChange={(on) => setSettings({ crowd: on })}
                />
                {crowd?.busy && <Hint about={false}>Computing people leaving...</Hint>}
                {settings.crowd && crowd?.result && (
                  <div className="row">
                    <Button size="sm" onClick={onPlayCrowd}>
                      {crowd.playing ? "Pause" : "Play"} ({Math.round(crowd.time || 0)} s)
                    </Button>
                    <Button size="sm" onClick={onRestartCrowd}>
                      From the start
                    </Button>
                  </div>
                )}
              </div>
            )}

            <div className="field">
              <div className="field__label">
                <span>Export figure or clip</span>
              </div>
              <div className="row">
                <Button
                  size="sm"
                  disabled={!hasFireData}
                  onClick={onExportHeatSvg}
                  title="Save the storey heat map as a vector SVG figure"
                >
                  Heat map (SVG)
                </Button>
                <Button
                  size="sm"
                  disabled={!hasFireData}
                  onClick={onExportHeatPng}
                  title="Save the storey heat map as a 300 dpi PNG figure"
                >
                  Heat map (PNG 300 dpi)
                </Button>
              </div>
              {onRecord && (
                <Button
                  size="sm"
                  block
                  onClick={onRecord}
                  disabled={recording?.state === "encoding"}
                  aria-pressed={recording?.state === "recording"}
                >
                  {recording?.state === "recording"
                    ? `Stop recording (${Math.round(recording.seconds)} of ${recording.limit} s)`
                    : recording?.state === "encoding"
                      ? "Making GIF..."
                      : "Record GIF"}
                </Button>
              )}
              {!hasFireData && <Hint about={false}>Run a fire to enable heat map SVG and PNG exports.</Hint>}
            </div>

            <div className="row">
              <Button block onClick={() => onGoTo("run")}>
                Back to Run
              </Button>
              {fireBusy && (
                <Button variant="danger" onClick={onStopFire}>
                  Stop fire
                </Button>
              )}
            </div>
          </>
        )}
      </div>

      {hasAnyResult && (
        <TierSwitch
          label="Advanced results & checks"
          checked={advanced}
          onChange={onAdvanced}
          research={research}
        />
      )}

      {hasAnyResult && advanced && (
        <>
          <Toggle
            label="Show a runner"
            checked={Boolean(settings.crowdRunnerOn)}
            onChange={(crowdRunnerOn) => setSettings({ crowdRunnerOn })}
            hint="Loops one evacuee along the exit route."
          />
          {flamescapes && fireInfo && (
            <Section title="Fire run details" defaultOpen={false}>
              <CombustionStatus combustion={fireInfo} running={fire.running} smokeControl={smokeControl} />
            </Section>
          )}

          {path && (
            <Section title="Selected route" defaultOpen={false}>
              <RouteResult path={path} />
              {path?.found && nearerExit && (
                <Notice tone="warning">
                  A nearer exit is {nearerExit.walk.toFixed(1)} m from the start (this route walks {nearerExit.route.toFixed(1)} m).{" "}
                  <Button size="sm" onClick={onNearestExit}>
                    Use nearest exit door
                  </Button>
                </Notice>
              )}
              {studio.dynamicPath && <RerouteResult dynamicPath={studio.dynamicPath} />}
            </Section>
          )}

          <Section title="Alternative routes" defaultOpen={false} badge={alternatives ? `${alternatives.routes.length} found` : null}>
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
                  { value: "yen", label: "Next-shortest (Yen)" },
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
                        ? " (shortest)"
                        : ` (+${Math.round((route.stretch - 1) * 100)}%, ${Math.round(route.overlap * 100)}% shared)`}
                    </div>
                  </React.Fragment>
                ))}
              </div>
            )}
          </Section>

          <CodeCheck code={code} settings={settings} setSettings={setSettings} onRun={onCodeCheck} onShow={onShowTravel} ready={Boolean(graph)} />
          <ForecastSection studio={studio} exits={exits} onPlan={onPlanForecast} deadlinesShown={deadlinesShown} />
          <PerformanceCheck
            perf={perf}
            stale={perfStale}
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
          <EgressMap egress={egress} stale={egressStale} settings={settings} setSettings={setSettings} onMap={onMapEgress} onFine={onMeasureFinely} onClear={onClearEgress} ready={Boolean(graph)} />
          <Accessibility egress={egress} stale={auditStale} liftsOff={Boolean(graph && !graph.useLifts && graph.cores?.some((c) => c.kind !== "stair"))} settings={settings} setSettings={setSettings} onAudit={onMeasureFinely} ready={Boolean(graph)} />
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
          {graph && fire.step > 0 && !fire.running && flamescapes && onExportTable && (
            <Section title="Data export (CSV)" defaultOpen={false}>
              <Button block onClick={onExportTable}>
                Export run as table (CSV)
              </Button>
              <Hint>One row per node per frame, gzipped for pandas or statistical analysis.</Hint>
            </Section>
          )}
          {/* The Cloudflare describer (or the browser's own model): the model and this run in plain words.
              Shown for every model, as the classic Model step did (state audit 2026-12-08). */}
          {describe && (
            <Section title="Describe this run" defaultOpen={false}>
              <DescribeModel
                describe={describe}
                onDescribe={onDescribe}
                onStop={onStopDescribe}
                onEngine={onDescribeEngine}
                onOpen={onDescribeOpen}
                theme={studio.theme}
              />
            </Section>
          )}
        </>
      )}

      {hasAnyResult && research && (
        <>
          {comparison && (
            <Section title="Route engine comparison" badge="research" defaultOpen={false}>
              <KeyValue entries={comparisonFacts(comparison).rows} />
            </Section>
          )}
          {graph && (
            <Section title="TopologicPy export" badge="research" defaultOpen={false}>
              <ExportTopologic onExport={onExportTopologic} withRun={flamescapes && fire.step > 0 && !fire.running} onExportTable={onExportTable} />
            </Section>
          )}
          <SlimeMould
            slime={slime}
            compare={slimeCompare}
            settings={settings}
            setSettings={setSettings}
            onGrow={onGrowSlime}
            onClear={onClearSlime}
            ready={Boolean(graph)}
            hasStart={Boolean(points?.start)}
            fireReady={slimeFireReady}
          />
        </>
      )}
    </>
  );
}
