/**
 * The 3D viewport.
 *
 * Mounts the engine exactly once and exposes it through a ref. Everything that
 * changes afterwards is pushed into ViewerManager imperatively, so React never
 * re-creates the WebGL context.
 */
import React, { useCallback, useEffect, useRef, useState } from "react";

import { formatBytes } from "../lib/perf.js";
import { orderExamples } from "../core/workflowMode.js";
import { Badge, Button, FileButton, Icon, Toggle } from "./primitives.jsx";

/**
 * Back to the welcome screen and its guided runs (App.jsx backToWelcome).
 * On a phone only its arrow shows (workflow.css), as the header's buttons
 * show only their icons; its name says where it goes.
 */
function HomeButton({ onHome }) {
  return (
    <Button size="sm" className="viewport-btn home-btn" onClick={onHome} aria-label="Back to the guided runs" title="Back to the welcome screen and its guided runs">
      <Icon name="back" size={16} />
      <span className="viewport-btn__label">Guided runs</span>
    </Button>
  );
}

/**
 * A guided run's card: where it is (its stage's caption and the stages as
 * dots), with a load's progress or the fire's steps in it while they run (as
 * cards of their own they sat on it), then the result's numbers and the field
 * note it ends on, found (with what was found) or still a question. Its Stop
 * (Close once it ends) is the one Stop while it plays; on a phone, Next moves
 * on from a stage's result; and back to the guided runs.
 */
function GuidedCaption({ guided, onStop, onOpenNotes, onHome, onNext, loadState, fire, fireSteps }) {
  const index = Math.max(0, guided.stages.findIndex((s) => s.id === guided.stage));
  const ended = guided.stage === "done" || Boolean(guided.error);
  return (
    <div className="card guided" role="status" aria-live="polite">
      <div className="guided__head">
        <strong>{guided.title}</strong>
        <span className="guided__count">
          {Math.min(index + 1, guided.stages.length)} of {guided.stages.length}
        </span>
      </div>
      <p className="guided__caption">{guided.error ? `Stopped: ${guided.error}` : (guided.caption ?? guided.stages[index]?.caption)}</p>
      {/* Not read out at every step: the card is a live region for its captions. */}
      {(loadState?.busy || (guided.playing && fire?.running)) && (
        <div aria-live="off">
          {loadState?.busy && <LoadProgress loadState={loadState} />}
          {guided.playing && fire?.running && <FireProgress fire={fire} fireSteps={fireSteps} />}
        </div>
      )}
      {guided.result && <p className="guided__result">{guided.result}</p>}
      {guided.note && (
        <p className="guided__note">
          <strong>{guided.note.text ? "Field note found: " : "Field note: "}{guided.note.teaser}</strong>
          {guided.note.text || "This run did not show it; look for it in the steps."}
        </p>
      )}
      <ol className="guided__dots" aria-hidden="true">
        {guided.stages.map((s, i) => (
          <li key={s.id} data-state={i < index || guided.stage === "done" ? "done" : i === index ? "now" : "next"} />
        ))}
      </ol>
      <div className="hint__actions">
        {guided.waiting && onNext && (
          <Button size="sm" variant="primary" onClick={onNext}>
            Next
          </Button>
        )}
        <Button size="sm" onClick={onStop}>
          {ended ? "Close" : "Stop"}
        </Button>
        {guided.note && (
          <Button size="sm" variant="ghost" onClick={onOpenNotes}>
            Open field notes
          </Button>
        )}
        {onHome && <HomeButton onHome={onHome} />}
      </div>
    </div>
  );
}

const STAGE_LABELS = {
  starting: "Starting the 3D viewer",
  reading: "Reading file",
  converting: "Converting IFC",
  caching: "Caching fragments",
  cached: "Loading from cache",
  rendering: "Drawing model",
  indexing: "Reading categories",
  extracting: "Extracting surfaces",
  sampling: "Sampling walkable area",
  building: "Building graph",
};

/** A load's or graph build's progress: its stage, how far, and what it is on. */
function LoadProgress({ loadState, className = "progress" }) {
  const known = loadState.percent !== undefined && loadState.percent !== null;
  return (
    <div className={className}>
      <div className="progress__row">
        <span className="progress__label">{STAGE_LABELS[loadState.stage] || "Working"}</span>
        {known && <span className="progress__detail">{Math.round(loadState.percent)}%</span>}
      </div>
      <div className="progress__track">
        <div className={`progress__fill${known ? "" : " progress__fill--indeterminate"}`} style={{ width: `${loadState.percent ?? 35}%` }} />
      </div>
      {loadState.detail && <div className="progress__detail">{String(loadState.detail).slice(0, 60)}</div>}
    </div>
  );
}

/** The fire's step as it plays, and a track to the last step. */
function FireProgress({ fire, fireSteps }) {
  return (
    <div className="playback__info">
      <div className="playback__row">
        <strong>
          Fire step <span className="mono">{fire.step}</span>
          {fireSteps ? ` of ${fireSteps}` : ""}
        </strong>
      </div>
      {fireSteps ? (
        <div
          className="playback__track"
          role="progressbar"
          aria-label="Fire simulation progress"
          aria-valuemin={0}
          aria-valuemax={fireSteps}
          aria-valuenow={Math.min(fire.step, fireSteps)}
        >
          <div className="playback__fill" style={{ width: `${Math.min(100, (fire.step / fireSteps) * 100)}%` }} />
        </div>
      ) : null}
    </div>
  );
}

export function Viewport({
  viewerRef,
  onPick,
  onReady,
  onInitError,
  onFile,
  theme,
  pickMode,
  hasModel,
  loadState,
  fire,
  levels,
  section,
  onSection,
  grid = null,
  fireSteps,
  heatLegend,
  deadlineLegend,
  onStopFire,
  legend,
  examples,
  onExample,
  onIntent,
  guidedRuns,
  onGuided,
  guided,
  onStopGuided,
  onNextGuided = null,
  onOpenNotes,
  onHome = null,
  replay = null,
  onReplay = null,
}) {
  const containerRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);
  const [initError, setInitError] = useState(null);
  // The graphics card's reset (ViewerManager.onGraphics): null, "lost" while the view is made again, or "gone".
  const [graphics, setGraphics] = useState(null);
  const [booting, setBooting] = useState(true);
  // Where the keyboard goes after the two view buttons that go away when
  // pressed: back on the welcome screen, to its guided runs; after Run again,
  // to the playback bar's Stop fire.
  const guidedHeadingRef = useRef(null);
  const stopFireRef = useRef(null);
  const focusAfterRef = useRef(null);
  const welcome = !booting && !hasModel && !loadState.busy;
  const goHome = useCallback(() => {
    focusAfterRef.current = "guided";
    onHome?.();
  }, [onHome]);
  const runAgain = useCallback(() => {
    focusAfterRef.current = "stop";
    onReplay?.();
  }, [onReplay]);
  useEffect(() => {
    const want = focusAfterRef.current;
    if (want === "guided" && welcome && guidedHeadingRef.current) {
      focusAfterRef.current = null;
      guidedHeadingRef.current.focus({ preventScroll: true });
      guidedHeadingRef.current.scrollIntoView({ block: "start" });
    } else if (want === "stop" && fire?.running && stopFireRef.current) {
      focusAfterRef.current = null;
      stopFireRef.current.focus();
    }
  }, [welcome, fire?.running]);
  // Open on a wide screen; on a phone the legend would cover most of the
  // model, so it starts folded to one line.
  const [legendOpen, setLegendOpen] = useState(
    () => typeof window === "undefined" || window.matchMedia("(min-width: 761px)").matches,
  );
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return undefined;
    const mq = window.matchMedia("(max-width: 760px)");
    const onChange = (e) => {
      if (e.matches) setLegendOpen(false);
    };
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    let cancelled = false;
    let manager = null;

    // Three plus the That Open engine is ~6 MB. Importing it lazily lets the
    // shell paint immediately and streams the engine in behind the loading
    // state, instead of blocking first paint on the whole bundle.
    (async () => {
      try {
        const { ViewerManager } = await import("../viewer/ViewerManager.js");
        if (cancelled) return;
        manager = new ViewerManager();
        viewerRef.current = manager;
        // Dev-only handle so the browser test harness (and a human with the
        // console open) can inspect the live scene.
        // ?debug exposes it in a production build too, so tools/browser-test.mjs
        // can aim picks at graph nodes on the deployed site.
        if (import.meta.env.DEV || new URLSearchParams(window.location.search).has("debug")) {
          window.__viewer = manager;
        }
        manager.onGraphics = (state) => setGraphics(state === "back" ? null : state);
        await manager.init(container, { theme, onPick });
        if (cancelled) {
          manager.dispose();
          return;
        }
        setBooting(false);
        onReady?.(manager);
      } catch (error) {
        if (cancelled) return;
        console.error("Viewer init failed", error);
        setBooting(false);
        setInitError(error?.message || "The 3D viewer failed to start.");
        onInitError?.(error);
      }
    })();

    return () => {
      cancelled = true;
      manager?.dispose();
      viewerRef.current = null;
    };
    // Mount once. Theme and pick handler are pushed in below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    viewerRef.current?.applyTheme(theme);
  }, [theme, viewerRef]);

  useEffect(() => {
    viewerRef.current?.setPickMode(pickMode);
  }, [pickMode, viewerRef]);

  // Keep the pick callback fresh without re-mounting the engine.
  useEffect(() => {
    if (viewerRef.current) viewerRef.current._onPick = onPick;
  }, [onPick, viewerRef]);

  const handleDrop = useCallback(
    (event) => {
      event.preventDefault();
      setDragOver(false);
      const dropped = Array.from(event.dataTransfer?.files || []);
      const ifc = dropped.find((f) => f.name.toLowerCase().endsWith(".ifc"));
      // JSON files dropped together are one rooms model (a TopologicPy export and its graphs).
      if (ifc) onFile(ifc);
      else if (dropped.length) onFile(dropped);
    },
    [onFile],
  );

  const setView = useCallback(
    (which) => viewerRef.current?.setStandardView(which),
    [viewerRef],
  );
  const fitView = useCallback(() => viewerRef.current?.fitToModel(), [viewerRef]);

  return (
    <main
      className="viewport"
      aria-label="Model view"
      data-picking={pickMode ? "true" : "false"}
      onDragEnter={onIntent}
      onDragOver={(event) => {
        event.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      <div ref={containerRef} className="viewport__canvas" />

      {booting && !initError && (
        <div className="placeholder">
          <div className="placeholder__card">
            <div className="btn__spinner" style={{ color: "var(--accent)", width: 22, height: 22 }} />
            <p>Starting the 3D engine...</p>
          </div>
        </div>
      )}

      {welcome && (() => {
        const orderedExamples = orderExamples(examples);
        const topExamples = orderedExamples.slice(0, 4);
        const extraExamples = orderedExamples.slice(4);
        return (
          <div className="placeholder">
            <section className="welcome" aria-labelledby="welcome-title">
              <div>
                <h1 id="welcome-title" className="welcome__title">
                  Open a building model to find its way out
                </h1>
                <p className="welcome__lead">
                  Load an IFC or example to run fire and egress checks in your browser.
                </p>
              </div>

              {topExamples.length > 0 && (
                <div>
                  <h2 className="welcome__subtitle">Start from an example</h2>
                  <ul className="example-grid">
                    {topExamples.map((entry) => (
                      <li key={entry.id}>
                        <button
                          type="button"
                          className="example"
                          onClick={() => onExample(entry)}
                          onPointerEnter={() => onIntent?.(entry)}
                          onFocus={() => onIntent?.(entry)}
                          aria-label={entry.bytes ? `${entry.name}, ${formatBytes(entry.bytes)}` : entry.name}
                          aria-describedby={`welcome-example-${entry.id}`}
                        >
                          <span className="example__head">
                            <span className="example__name">{entry.name}</span>
                            {entry.bytes ? <span className="example__size">{formatBytes(entry.bytes)}</span> : null}
                          </span>
                          <span className="example__desc" id={`welcome-example-${entry.id}`}>
                            {entry.description}
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                  {extraExamples.length > 0 && (
                    <details className="disclosure" style={{ marginTop: "var(--space-2)" }}>
                      <summary>More examples ({extraExamples.length})</summary>
                      <div className="disclosure__body">
                        <ul className="example-grid">
                          {extraExamples.map((entry) => (
                            <li key={entry.id}>
                              <button
                                type="button"
                                className="example"
                                onClick={() => onExample(entry)}
                                onPointerEnter={() => onIntent?.(entry)}
                                onFocus={() => onIntent?.(entry)}
                                aria-label={entry.bytes ? `${entry.name}, ${formatBytes(entry.bytes)}` : entry.name}
                                aria-describedby={`welcome-example-${entry.id}`}
                              >
                                <span className="example__head">
                                  <span className="example__name">{entry.name}</span>
                                  {entry.bytes ? <span className="example__size">{formatBytes(entry.bytes)}</span> : null}
                                </span>
                                <span className="example__desc" id={`welcome-example-${entry.id}`}>
                                  {entry.description}
                                </span>
                              </button>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </details>
                  )}
                </div>
              )}

              <div className="dropzone dropzone--compact" data-over={dragOver}>
                <Icon name="upload" size={24} />
                <div className="dropzone__copy">
                  <p style={{ fontWeight: 650, color: "var(--text-primary)" }}>Drop an .ifc file here</p>
                  <p style={{ fontSize: 12.5 }}>IFC 2x3/IFC4 or LOD1/GeoJSON. Processed locally.</p>
                </div>
                <FileButton accept=".ifc" onFile={onFile} onIntent={onIntent}>
                  Choose a file
                </FileButton>
              </div>

              {guidedRuns?.length > 0 && (
                <details className="disclosure">
                  <summary ref={guidedHeadingRef} tabIndex={-1}>
                    Watch a guided run ({guidedRuns.length})
                  </summary>
                  <div className="disclosure__body">
                    <p className="welcome__note" style={{ margin: 0 }}>
                      Runs an example step by step and pauses at the result.
                    </p>
                    <ul className="example-grid">
                      {guidedRuns.map((run) => (
                        <li key={run.id}>
                          <button type="button" className="example" onClick={() => onGuided(run)} aria-describedby={`guided-${run.id}`}>
                            <span className="example__head">
                              <span className="example__name">{run.title}</span>
                              {run.time ? <span className="example__size">{run.time}</span> : null}
                            </span>
                            <span className="example__desc" id={`guided-${run.id}`}>
                              {run.description}
                            </span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                </details>
              )}

              {examples?.some((entry) => entry.source) && (
                <p className="examples__credit">
                  Credits:{" "}
                  {examples
                    .filter((entry) => entry.source)
                    .map((entry, i) => (
                      <React.Fragment key={entry.id}>
                        {i > 0 && " · "}
                        <a href={entry.source} target="_blank" rel="noreferrer" title={entry.credit}>
                          {entry.name}
                        </a>
                      </React.Fragment>
                    ))}
                  . Others CC0; full citations in Methods.
                </p>
              )}
            </section>
          </div>
        );
      })()}

      {guided && (
        <GuidedCaption
          guided={guided}
          onStop={onStopGuided}
          onOpenNotes={onOpenNotes}
          onHome={onHome ? goHome : null}
          onNext={onNextGuided}
          loadState={loadState}
          fire={fire}
          fireSteps={fireSteps}
        />
      )}

      {graphics && !initError && (
        <div className="placeholder" role="status">
          <div className="placeholder__card">
            <h2>{graphics === "lost" ? "The graphics card restarted" : "The 3D view did not come back"}</h2>
            <p>
              {graphics === "lost"
                ? "The 3D view is being drawn again. Your results are kept."
                : "Your results are still in the panels: export what you need, then reload the page and open the file again."}
            </p>
            {graphics === "gone" && <Button onClick={() => window.location.reload()}>Reload the page</Button>}
          </div>
        </div>
      )}

      {initError && (
        <div className="placeholder">
          <div className="placeholder__card">
            <h2>The 3D viewer could not start</h2>
            <p>{initError}</p>
            <p style={{ fontSize: 12 }}>
              Check WebGL support and verify <code>public/wasm/</code> via <code>npm run sync-assets</code>.
            </p>
          </div>
        </div>
      )}

      {/* Top left: back to the guided runs whenever the welcome screen is gone
          (a guided run's card, which sits here, carries its own); Run again
          beside it once a Flamescapes run has ended or been stopped (App.jsx
          replay), which moves to the playback bar's place at the bottom on a
          view wide enough to keep it clear of the legend and the view card
          (workflow.css .replay-btn); a load's progress below them (in the
          guided run's card during a run). */}
      {!guided && (loadState.busy || (onHome && hasModel) || (replay && onReplay)) && (
        <div className="overlay overlay--top-left viewport__top">
          <div className="viewport__row">
            {onHome && !booting && (hasModel || loadState.busy) && <HomeButton onHome={goHome} />}
            {replay && onReplay && (
              <Button variant="primary" className="viewport-btn replay-btn" onClick={runAgain} title="Start the PlumeGraph fire again with the settings as they are now">
                <Icon name="replay" size={16} />
                {replay.changed ? "Run again with new settings" : "Run again"}
              </Button>
            )}
          </div>
          {loadState.busy && <LoadProgress loadState={loadState} className="card progress" />}
        </div>
      )}

      {pickMode && (
        <div className="overlay overlay--top-right">
          <div className="card" style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Badge variant="accent" pulse>
              Picking
            </Badge>
            <span style={{ fontSize: 12 }}>
              Click in the model to place the{" "}
              <strong>
                {pickMode === "start" ? "start" : pickMode === "exit" ? "exit" : "fire origin"}
              </strong>
            </span>
            <span className="kbd">Esc</span>
          </div>
        </div>
      )}

      {/* The fire's playback; during a guided run its steps are in the run's card, whose Stop is the one Stop. */}
      {fire?.running && !guided?.playing && (
        <div className="overlay overlay--bottom-center">
          <div className="card playback" role="group" aria-label="Fire simulation">
            <FireProgress fire={fire} fireSteps={fireSteps} />
            <Button variant="danger" onClick={onStopFire} ref={stopFireRef}>
              Stop fire
            </Button>
          </div>
        </div>
      )}


      {hasModel && (
        <>
          <div className="overlay overlay--bottom-left">
            {(legend?.length > 0 || heatLegend || deadlineLegend) && (
              <details
                className="card legend"
                open={legendOpen}
                onToggle={(event) => setLegendOpen(event.currentTarget.open)}
              >
                <summary className="legend__summary">Legend</summary>
                {heatLegend && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, marginBottom: 6 }}>
                    {/* true: heat diffusion's index; an object: a scale of its own (the two-zone and
                        Flamescapes models), or the smoke ramp with its own labels. */}
                    <span className="legend__title">{heatLegend.title ?? "Model temperature"}</span>
                    <span className={heatLegend.ramp === "smoke" ? "legend__ramp legend__ramp--smoke" : "legend__ramp"} aria-hidden="true" />
                    <span className="legend__scale">
                      {(heatLegend.scale ?? [20, Math.round((20 + (heatLegend.max ?? 120)) / 2), heatLegend.max ?? 120]).map((label) => (
                        <span key={label}>{label}</span>
                      ))}
                    </span>
                    <span className="legend__note">
                      {heatLegend.note ?? "Model index scaled in °C, not measured temperature."}
                    </span>
                    {/* Flamescapes heat: the fixed ramp or one fitted to the run, the colours only. */}
                    {heatLegend.fit && (
                      <button type="button" className="linklike legend__fit" aria-pressed={heatLegend.fit.on} onClick={heatLegend.fit.onToggle}>
                        {heatLegend.fit.on ? "Back to 20 to 600 °C" : "Fit the colours to this run"}
                      </button>
                    )}
                  </div>
                )}
                {deadlineLegend && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, marginBottom: 6 }}>
                    <span className="legend__title">{deadlineLegend.title ?? "Escape deadline"}</span>
                    <span className="legend__ramp legend__ramp--reverse" aria-hidden="true" />
                    <span className="legend__scale">
                      <span>0 {deadlineLegend.unit ?? "s"}</span>
                      <span>
                        {Math.round(deadlineLegend.max / 2)} {deadlineLegend.unit ?? "s"}
                      </span>
                      <span>
                        {Math.round(deadlineLegend.max)} {deadlineLegend.unit ?? "s"}
                      </span>
                    </span>
                    <span className="legend__note">{deadlineLegend.note ?? "Latest safe departure within the dose limit."}</span>
                    <span className="legend__note">
                      <span className="legend__swatch legend__swatch--inline legend__none" aria-hidden="true" />
                      {deadlineLegend.noneNote ?? "Grey: no departure meets the dose limit."}
                    </span>
                  </div>
                )}
                {legend.map((item) => (
                  <div className="legend__row" key={item.label}>
                    <span
                      className={`legend__swatch${item.dot ? " legend__swatch--dot" : ""}`}
                      style={{ background: item.color }}
                    />
                    <span>{item.label}</span>
                  </div>
                ))}
              </details>
            )}
          </div>

          {/* The graph's size is in the panel and the status bar; its own card here sat on Stop fire. */}
          <div className="overlay overlay--bottom-right">
            <div className="card">
              {levels?.length > 1 && (
                <div className="section-cut">
                  <label htmlFor="section-cut">Show</label>
                  <select
                    id="section-cut"
                    value={section === null ? "" : String(section)}
                    onChange={(event) => onSection(event.target.value === "" ? null : Number(event.target.value))}
                  >
                    <option value="">Whole building</option>
                    {levels.map((height, i) => (
                      <option key={height} value={i}>
                        Cut at level {i + 1} ({height - levels[0] >= 0 ? "+" : ""}
                        {(height - levels[0]).toFixed(1)} m)
                      </option>
                    ))}
                  </select>
                </div>
              )}
              {/* The grid is built by a run; asked for here first, it is built on its own. */}
              {grid && (
                <Toggle
                  label={grid.busy ? "Walking grid (building...)" : "Walking grid"}
                  checked={grid.on}
                  disabled={grid.busy}
                  onChange={grid.onToggle}
                  title="Show the grid people walk on (key G)"
                />
              )}
              <div className="viewcube">
                <Button size="sm" onClick={() => setView("top")} title="Top view" data-secondary="true">
                  Top
                </Button>
                <Button size="sm" onClick={() => setView("front")} title="Front view" data-secondary="true">
                  Front
                </Button>
                <Button size="sm" onClick={() => setView("right")} title="Right view" data-secondary="true">
                  Right
                </Button>
                <Button size="sm" onClick={() => setView("iso")} title="Isometric view">
                  Iso
                </Button>
                <Button size="sm" onClick={() => setView("left")} title="Left view" data-secondary="true">
                  Left
                </Button>
                <Button
                  size="sm"
                  onClick={fitView}
                  title="Fit model in view"
                >
                  Fit
                </Button>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Dr Jabi, 2026-11-25: a standing disclaimer in the lower right. */}
      <p className="disclaimer" role="note">
        Experimental research tool; not for code compliance or life-safety. Stated scope only.
      </p>
    </main>
  );
}
