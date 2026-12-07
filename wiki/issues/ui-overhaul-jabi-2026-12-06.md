# UI overhaul from Dr Jabi's comments (task, 2026-12-06)

Branch `ui/jabi-overhaul` (from `fds/optional-solver` at 3755a0b). Source: the meeting of 2026-11-25 (see the meeting notes). Each comment below is one item with its fix, its check and its status. Solver behaviour is out of scope unless an item says so.

## Design rules for every item
Taken from two public guides: unslop (heydamir/unslop, CC BY 4.0) and ui-ux-pro-max (nextlevelbuilder, MIT). Neither gives line widths; the pixel values below are ours.
- Spacing on a 4 px grid; one accent colour; hairline (1 px) borders; two font weights; one icon set at one stroke width.
- No looping motion except the simulation itself; honour `prefers-reduced-motion`.
- Text at least 11 px; contrast at least 4.5:1 for text and 3:1 for marks and controls; never colour alone (a label, a shape or a pattern as well).
- Grid and axes recessive; data marks thin.
- Charts follow the dataviz procedure: form first, colour last, palette validated for colour-vision deficiency.

## Items

| # | Comment (2026-11-25) | Fix | Check | Status |
|---|---|---|---|---|
| 1 | "the paths are too thick" | Route lines drawn as screen-space lines (three.js Line2) 3 px wide with a 1 px dark casing (#111827); alternatives 2 px. Colour (the user, 2026-12-06: not clearly visible): main route bright magenta #ff00c8, fire-aware path bright cyan #00d5ff (was fuchsia), pink alternative dropped; drawn in the transparent pass by render order so the model's glass does not wash them out. Before: tubes of 0.6 % of the model's extent (up to 0.35 m), which grew with zoom. `ViewerManager.setPath`, `setRoutes`. | Duplex and an office: the route reads at full view and close up; no z-fighting; overlays freed on redraw. | done, checked |
| 2 | Crowd forms a half circle outside the entrance; half go back inside | Exterior floor slabs (patios, entrance aprons) stay walkable as routes in `lattice.js` (`graph.exterior`) but are excluded from crowd start places in `crowd.js`. Added `leaveAtExit` in `crowd.js` with UI switch `Agents leave at exits` (`crowdLeaveAtExit: true` in `useStudio.js`, awaiting user decision on default); agents fade out at exits instead of forming a gathering ring. Gathering mode (`leaveAtExit: false`) also uses level-aware indoor footprints and an outward cone in `outward()` / `spot()` so exit-to-gather paths stay off indoor rooms. (`REPORT-027b-j2-fix.patch`). | Duplex, KIT, NIBS clinic, Vienna (`jabi-2026-11-25.test.mjs`, J2): 0 exterior starters (was 6 Duplex, 2 KIT, 9 Vienna), 0 lingering agents or exterior half-circles, 0 post-exit re-entries, count out equals count crossing exits. Browser before/after captured on Duplex at 1280 x 720. | done in patch, awaits user look and default decision |
| 3 | Grid graph with X's looks disjointed; a graph on the KIT canopy | Drawing fix (2026-12-06): diagonal links hidden via `diagonalLinks` (kept for routing; zero-length buffer slots keep recolouring by link index), floor nodes snapped to storey height for drawing. Walkable-surface filter (`REPORT-027a-j1-fix.patch`, `walkableFilter.js`, `lattice.js`, `outdoorSpaces.js`): drops IfcRoof, roof slabs, non-flooring coverings, canopies, off-storey ledges and low-headroom attic roof voids offline without needing Navigation.ByIFC; keeps `windingFallback`. Dachboden excluded-spaces notice fixed in `REPORT-027b-j7-fix.patch` (`describeExcludedSpaces`). | KIT: 0 canopy, roof or Dachboden-1/2 nodes; Duplex, NIBS clinic, Vienna: 0 roof/canopy nodes; `jabi-2026-11-25.test.mjs` (J1, J3) passes. Browser before/after captured on KIT at 1280 x 720. | J1 and J3 done in patches (J1 awaits user default decision); Navigation.ByIFC and graph-type comparison still open |
| 4 | "your interface is really heavy... lots of text... It's not like a lecture" | Text diet across `src/ui/*.jsx` (6554 lines): each panel keeps a title, controls and results; explanations move to the Methods dialog or a hover. Target: at most one sentence of lead text per step. | Word count per panel before and after; nothing a user needs to act on is lost. | first pass done: an Explain switch in the header (off by default, remembered per browser) hides static hints (39 marked), string hints and the "How it works" notes; hints with live values and warnings stay, with their explanations folded (graph parts, exit doors). Visible words on the Duplex, Explain on to off: Model 179 to 166, Graph 200 to 163, Route 250 to 169, Simulate 265 to 244 (903 to 742 in all, 18 % fewer). Most sections were already folded; Simulate needs a second pass with item 7. |
| 5 | "isolate those heat maps... as a scientific figure" | "Heat map figure" button beside Record GIF saves the heat map alone (`viewer/heatFigure.js`): each graph node as a filled cell of the graph's spacing, one panel per storey at one scale (storeys found from where nodes crowd, so stairs do not merge them), colour bar in degrees C on the on-screen ramp, scale bar, model +y; SVG and a 300 dpi PNG. Drawing edges was tried first and dropped: the grid's diagonals made the X clutter of item 3. | Unit tests (4) pass; Duplex figure in the browser below; still to do: check against a real fire run's values. | done, values check open |
| 6 | Disclaimer in the lower-right corner | A standing line in the lower right of the model view: "Experimental research tool, not tested for life-safety decisions. Use at your own risk." 11 px, secondary text, not interactive; the view controls move up 18 px. Topology JSON mode gap closed in `REPORT-020-a11y-and-layout-fixes.patch` (`App.jsx`). | Visible on welcome screen, every IFC step, and Topology JSON mode (`jabi-2026-11-25.test.mjs`, J7); verified live at 1280 x 720 and 400 px. | done, checked |
| 7 | The workflow should be "just three buttons" | Three steps: Load (model), Run (graph, fire and people in one action with defaults), Results (routes, tenability, figures). Advanced settings stay behind one switch per step; Research behind Settings (`REPORT-020b.patch`, `WorkflowPanels.jsx`, `workflowMode.js`). | A first-time user reaches results with three clicks on an example; `workflowMode.test.mjs` 8 of 8 and `jabi-2026-11-25.test.mjs` J5 pass. | done in `REPORT-020b.patch`, checked |

## Order
1, 6 (done), then 5 and 4, then 7, then 2 and 3 (these touch the crowd and the graph; each needs its own test run and the user's look before it goes in).

## Browser evidence
2026-12-06, Duplex example, local dev server on the branch, backend off (its connection errors to port 8000 are expected and left out).
- Items 1 and 6: a route and two alternatives drawn through graph nodes; each is a group of two Line2 (casing 5 px, line 3 px; alternatives 4 and 2 px). First try: the casing was semi-transparent, so three.js drew it after the opaque line and covered it (all routes white); both are now opaque. Disclaimer box 405 x 14 px at the bottom right, below the view card (no overlap). Other console errors: 0; page errors: 0.
- Item 5: figure from test temperatures on every third node: 2 storeys found (first try found 1: stair nodes merged the floors), 680 x 1127 px.
- Environment: the worktree needed `node scripts/sync-assets.mjs` (web-ifc wasm and the fragments worker are copied at install and are git-ignored); without them the model load timed out.
- Item 4: the browser checks set the expand-all flag, which turns Explain on at load; the counting script sets the switch explicitly (first run read on as off).
- Unit tests: `npm test` 736 of 737 pass; the one failure is a timing test (sprinkler obstructions, "well under 100 ms", took 295 ms) while the fire studies held the CPU; it does not touch the UI code. `heatFigure.test.mjs` 4 of 4 (run directly; `npm test` covers src/core only).

## Expert review (Antigravity REPORT-020, 2026-12-07)

- **Report:** 15 findings (6 high, 7 medium, 2 low) with screenshots, in `agent-collab/antigravity/outbox/REPORT-020.md`.
- **Three fix patches**, applied to the working tree on 2026-12-07 at 11:38, uncommitted:
  - a11y and layout: warning contrast, focus outlines on number inputs and selects, `role="switch"`, playback-bar and header collisions at 1280 x 720 and 400 px;
  - Explain-off keeps live hints;
  - heat figure: stale state across models, one-storey clipping, blob leak, `niceStep(0)` loop, correct measure label.
- **Checks:** heatFigure tests 6 of 6, ESLint clean, build passes.
- **Independent tier classification:** agrees with the audit on 146 of 171 controls.
- **Recommendations for the open questions:**
  - Basic runs the validated Flamescapes configuration by default;
  - the graph fire models move to Research;
  - two-zone goes in Advanced;
  - one sprinkler switch;
  - hide graph-model clock and limit fields when Flamescapes is on.
- **Status:** item 7 waits for the user's answers.
- **Decided by the user, 2026-12-07 11:39:** Run defaults to the validated Flamescapes configuration (snapped doors, vapour burners, no conservation), with a labelled quick preview. The graph fire models move to Research, Two-zone to Advanced, and the audit's tiers stand with Antigravity's four changes. Item 7 went to Antigravity (TASK-020, REPORT-020b).

## Regression suite (`jabi-2026-11-25`, 2026-12-07)

- Added `topologicpy-web-frontend/src/core/jabi-2026-11-25.test.mjs` under `npm test` (`ci/test-gate`), covering J1 through J7 plus the KIT 402/403 Dachboden and Vienna shaft excluded-spaces notice check (11 tests total across `REPORT-027a` and `REPORT-027b`).
- Before fixes: J1 failed (136, 126, 297, 259 roof/canopy nodes), J2 failed (6 Duplex, 2 KIT, 9 Vienna exterior starters plus gathering rings and indoor crossings), J7 Topology JSON failed before `REPORT-020-a11y-and-layout-fixes.patch`, and the excluded-spaces notice failed (402/403 Dachboden called "exterior/roof" / "outside the building").
- After `REPORT-027a` and `REPORT-027b`: 11 of 11 pass in `jabi-2026-11-25.test.mjs`, 86 of 86 pass in targeted core/viewer suites (`crowd`, `lattice`, `outdoorSpaces`, `workflowMode`, `ifcSemantics`, `heatFigure`), ESLint clean, production build passes.

## Tracked open items from the 2026-11-25 meeting (not in TASK-027)

| Item | Dr Jabi's words (2026-11-25 transcript) | Status and dependency |
|---|---|---|
| Node attributes and TGraph node deactivation | "imbue the node of the graph with features about the building, like the door is closed. Or the door is a fire door, or the door is glass... or if this is an elevator, so you shouldn't take it in a case of fire... TGRAF, by the way, you can activate and deactivate nodes." | Open. Blocked on TopologicPy 0.9.92 and the conda backend image. |
| Congestion avoidance | "there is some research on congestion and how people try to avoid crowds. Like if there are two staircases, if somebody is looking at one staircase and sees that it's... a lot of crowds there, they might choose to go somewhere else... do your agents have smarts about avoiding crowds?" | Open. Current `quickest` choice weighs exit-door queues, not dynamic corridor or stair congestion avoidance. |
| Reusable backend agents API | "all of the stuff that you did in JavaScript should probably move back end and integrate with the graph... I would encourage you to make the agent an API and agent simulation to be an API in the back... in terms of capacity, carriage, being able to carry something, leave something, status, of course, walking speed, sitting, standing" | Open. PR #110 is paused; Dr Jabi's API specification is pending. |
| Solver verification first | "you've written your own based on a paper, you need to validate. First you need... internal correctness... publishing a paper on it, just a very boring paper on validation before you show us the amazing interfaces" | In progress under the FDS calibration and verification studies (not UI scope). |
