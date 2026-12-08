# Interface controls audit and feature tiers (2026-12-06)

Task: audit every interaction in the browser and classify the controls into tiers, as Bambu Studio does, against Dr Jabi's comments of 2026-11-25. Feeds item 4 (text diet) and item 7 (three steps) of ui-overhaul-jabi-2026-12-06.md.

## How it was collected
- Harness: Playwright (Chromium, headless; the engine the Playwright MCP server drives), in a fresh browser profile on the local dev server of branch `ui/jabi-overhaul`.
- Setup: Duplex example, graph built, backend off. Its connection errors to port 8000 are expected and left out.
- For each step (Model, Graph, Route, Simulate):
  1. every fold was opened;
  2. every visible button, switch, dropdown, input and fold in the side panel was listed, with its section, label and default value;
  3. every enabled switch and dropdown was flipped and put back, and page errors and console errors were recorded during each flip.
- A second pass listed the controls that only appear under other settings:
  - the six fire models;
  - "Show people leaving" switched on;
  - "Extinguishers" switched on.
- Not exercised: actions that start long or file-producing work (Start fire, Train policy, Record GIF, downloads, file inputs).
- Header controls and the 3D view's overlay buttons are outside the side panel and are not in the counts.

### Results of the flips
- Default view: 197 rows (16 step tabs, 76 folds over all passes, the rest controls).
- All 32 switches and dropdowns flip and revert. No page errors, no console errors.
- Conditional view: 30 more switches and dropdowns flipped, also clean.
- First try: the switches are hidden checkboxes under styled labels, so Playwright's click timed out on 21 of them. The rerun clicks through the page; this was a harness fault, not an app fault.

## Counts

| Step | Controls in the default view | With the conditional ones | Folds |
|---|---|---|---|
| Model | 21 | 21 | 10 |
| Graph | 14 | 14 | 7 |
| Route | 50 | 63 (people leaving on) | 32 |
| Simulate | 40 (Heat diffusion) | 73 (Flamescapes; 7 more with extinguishers on) | 27 |
| All | 125 | 171 (178 with extinguishers) | 76 |

How the conditional controls appear:
- Choosing Flamescapes takes Simulate from 56 to 105 rows.
- Switching on people leaving takes Route from 81 to 100 rows.

## Tiers

The model is Bambu Studio's. Its settings panel shows a short list by default; an Advanced switch beside it reveals the rest; a separate developer mode in the preferences exposes experimental options. Here that becomes:

- **Basic**: what the three steps need (Load, Run, Results). Always visible.
- **Advanced**: settings a fire engineer or a careful designer changes. Behind one Advanced switch per step, remembered per browser.
- **Research**: features that are not validated, are experimental, or serve the papers and cross-checks. Behind one Research mode in a settings menu, off by default. Each keeps its own existing switch as well.
- **Navigation and help**: the field note's Notes and Close, and the back-to-graph buttons. They move to the header.

| Step | Basic | Advanced | Research | Navigation and help |
|---|---|---|---|---|
| Model | 12 | 3 | 4 | 2 |
| Graph | 1 | 7 | 4 | 2 |
| Route | 9 | 36 | 15 | 3 |
| Simulate | 14 | 28 | 28 | 3 |
| All (171) | **36** | **74** | **51** | **10** |

With Basic only, the panel shows 36 controls in place of 171, about one in five.

### Model
- **Basic (12):** the 9 example buttons; "Show the building as" (3).
- **Advanced (3):** Second model (MEP, structure) file; Rooms models (LOD1) file; Clear cached models.
- **Research (4):** Identify elements; Describe this model (Written by, two options; Describe).

### Graph
In the three-step flow the graph is built inside Run, so this step's controls become settings of Run.
- **Basic (1):** Show the graph.
- **Advanced (7):** Rebuild graph; Grid spacing; Max vertical step; Agent height; Walls block routes; Use lifts and escalators; Up axis.
- **Research (4):** No diagonal links (diagonals are no longer drawn, item 3); Cross-check with TopologicPy (spacing, run); Export for TopologicPy (JSON).

### Route
- **Basic (9):** Set S; Set E; Use the nearest exit door; Find egress route; Show people leaving; Pause; From the start; Occupants; Check against the fire.
- **Advanced (36):**
  - Place without the mouse (6). Keyboard placement is an accessibility path: keep it reachable, perhaps by a shortcut.
  - Draw routes straight; Clear all points.
  - Alternative routes (3).
  - Code check (sprinklers, check).
  - Egress map (2).
  - Accessibility profile and audit (2).
  - The performance check's 11 inputs: detection from smoke, detection, alarm, pre-movement 1st and 99th percentile, never respond, measured pre-movement, queues at doors, floor area per occupant, blocked exit, criterion.
  - Go to Simulate; Add fires on every storey.
  - People leaving: Show them as, Playback, Egress, Exits, Each person takes, Corridors and stairs limit the flow.
- **Research (15):**
  - Engine; Compare both engines.
  - Slime mould (3).
  - Readings (5): desire lines, bottlenecks, dead ends, abandoned corridors, centre lines.
  - People leaving: Walking speed varies over time; Step randomness; A runner in an orange shirt; The runner; Full gathering places clear.

### Simulate (Flamescapes view, union with the default view)
- **Basic (14):** Set F; Start fire; Stop; What burns first; How it grows; Doors (4 states); Heat, Smoke, Gases, Tenability (4 layers); Sprinklers.
- **Advanced (28):**
  - Place without the mouse (4).
  - Likely ignition points (3).
  - How the fire spreads.
  - Extinguishers (with its 7 controls when on).
  - Flamescapes settings (14): run until the fire service arrives, simulated time, fire load, untenable gas temperature, untenable visibility, smoke makes untenable, toxic gas dose, detector delay, run on, windows, ventilation, record soot, keep finished runs, forget kept runs.
  - Systems by room use.
  - Escape deadlines: exits (2), plan with the forecast, colour the graph by deadline.
- **Research (28):**
  - Solver internals (7): fire solver version, grid, repeat runs on the GPU, door widths as FDS, beams and ducts in the fire grid, Flamescapes or FDS (imported).
  - The graph fire models' controls (13): rerouting and timing (8); seconds per fire step, walking speed, untenable from (model °C), leave after, toxic dose limit (FED).
  - Train an agent against this fire (8).

## Findings
1. **Excess against Dr Jabi's "heavy" and "just three buttons".**
   - 171 controls sit in 76 folds.
   - Route alone has 32 folds and 63 controls. Its Basic tier holds 9.
   - The folds already hide most of it, but every fold title is a line of text, so the panel still reads as a list of topics.
   - Bambu's answer, one switch per panel, removes the folds from view.
2. **Research features sit in the main flow.** Nothing marks them as unvalidated except a "research" tag on two of them:
   - slime mould;
   - the five readings;
   - training an agent;
   - the model description;
   - the engine comparison;
   - the TopologicPy cross-check.

   Dr Jabi's priority (verification before features) argues for hiding them by default.
3. **Two sets of tenability limits with different defaults.**
   - The graph fire models use "Untenable from (model °C)" at 80, and "Toxic dose limit (FED)" at 0.3.
   - Flamescapes uses "Untenable from (gas °C)" at 60, and "Toxic gas dose" set to ISO 13571.
   - A walking speed of 1.2 m/s sits in Simulate, apart from the crowd model's settings in Route.

   A user who changes one set may think the other has changed too. In the tiers, the graph models' set goes to Research with the graph models.
4. **The default fire model is not the validated one.**
   - A fresh browser starts on "Heat diffusion", a graph model with no validation (`fireModel: "temperature"` with Flamescapes off by default in `state/useStudio.js`). This follows the rule that heavy features are off by default.
   - The validated configuration is reached only with Flamescapes chosen, plus "Door widths as FDS" switched on (off by default).
   - Vapour-releasing burners, also part of that configuration, are not exposed as any control in the panel.
   - This is the user's decision (see Questions).
5. **Disabled until ready.** 14 buttons are disabled until something else is done, for example Find egress route until S and E are set. None says why when disabled; a one-line reason on hover would serve the three-step flow.
6. **The field note shows on every step.** It is a fold plus Notes and Close, repeating the same note on each step. It moves to the header with the Explain switch.

## Proposed change (for item 7)
- One Advanced switch per step and one Research mode in a settings menu. Both off by default and remembered per browser, like Explain.
- Research mode adds a small "research" tag to every control it reveals.
- Settings stay in the URL state as now, so a run with an advanced value set still reproduces; Basic never resets a value it hides.
- Check afterwards: rerun this audit and report the counts per tier and step. With both switches off, the panel shows at most 15 controls per step. Every flip still passes with no errors.

## Questions for the user
1. The tiers above: anything to move between Basic, Advanced and Research?
2. Should the Basic tier run the validated configuration (Flamescapes, doors snapped, vapour burners) by default, against the rule that heavy features are off by default? Or should Basic keep Heat diffusion and offer Flamescapes as one button?
3. Should the graph fire models (heat diffusion, spread along links, distance bands) go to Research entirely, leaving the two-zone model and Flamescapes as the fire models a user sees?

## Evidence
- `ui-controls-audit-2026-12-06.controls.json`: the inventory of both passes. Each row has the step, the control type, its section, label, default value, the flip result and whether it was disabled.
