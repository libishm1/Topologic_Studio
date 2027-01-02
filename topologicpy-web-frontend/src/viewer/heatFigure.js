/**
 * The heat map as a figure on its own (Dr Jabi, 2026-11-25: "isolate those
 * heat maps... as a scientific figure"): each graph node in plan as a cell of
 * the graph's spacing, coloured by its gas temperature, one panel per storey at one common
 * scale, with a colour bar in degrees C and a scale bar. No building, no
 * people, no interface. Pure: an SVG string from arrays, so it is tested
 * without WebGL.
 *
 * Coordinates are the viewer's (x, up, z), where IFC (x, y, z) maps to
 * (x, z, -y); the plan is drawn in IFC x and y, so up on the page is IFC +y.
 */
import { Color } from "three";
import { HEAT_STOPS, heatColor } from "./heat.js";

const MM = 3.7795; // px per mm at 96 dpi
const PANEL_W = 80 * MM; // each storey's panel, 80 mm wide
const GAP = 8 * MM;
const MARGIN = 6 * MM;
const BAR_H = 4 * MM;
const FONT = "font-family=\"Helvetica, Arial, sans-serif\"";

/**
 * Storeys from node elevations: the elevations (to 0.1 m) holding at least
 * `share` of the busiest one's nodes are floors; floors within 0.5 m merge.
 * Stair nodes are spread thinly over the heights between, so they fall out
 * (a plain gap rule merged the floors through them).
 */
export function storeysOf(nodes, share = 0.05) {
  if (!nodes?.length) return [];
  const count = new Map();
  for (let i = 1; i < nodes.length; i += 3) {
    const y = Math.round(nodes[i] * 10) / 10;
    count.set(y, (count.get(y) || 0) + 1);
  }
  if (!count.size) return [];
  const most = Math.max(...count.values());
  const floors = [...count.keys()].filter((y) => count.get(y) >= share * most).sort((a, b) => a - b);
  const bands = [];
  for (const y of floors) {
    const last = bands[bands.length - 1];
    if (last && y - last.max <= 0.5) last.max = y;
    else bands.push({ min: y, max: y });
  }
  return bands;
}

/** A tick step of 1, 2 or 5 times a power of ten giving about `n` ticks over `span`. */
function niceStep(span, n = 5) {
  if (!(span > 0) || !Number.isFinite(span)) return 1;
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p;
}

const hex = (c) => `#${c.getHexString()}`;
const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);

/**
 * @param nodes Float32Array or array, x, up, z per node (viewer frame)
 * @param edges node index pairs
 * @param temperatures Map node -> degrees C
 * @param ambient, peak the colour range in degrees C (as on screen)
 * @param caption a line under the panels (model, time, solver)
 * @param title the figure's heading (what is shown and when); none if empty
 * @param fireNode the node the fire started at, marked and named in the legend
 * @param storeyOf the storey of each node, -1 on stairs and landings (core/codeCheck.js storeysOf), so the
 *        panels are the app's storeys and hold every floor place; without it storeys are guessed from the heights
 * @param levels the storeys' floor heights, ascending, as storeyOf numbers them; lift: how far the nodes stand over them
 * @param note a closing line (the research-tool disclaimer by default)
 * @returns { svg, width, height, storeys } or null when there is nothing to draw
 */
export function heatMapSVG({
  nodes,
  edges,
  temperatures,
  ambient = 20,
  peak = 120,
  caption = "",
  measureLabel = "Gas temperature at the graph's nodes (°C)",
  title = "",
  fireNode = null,
  storeyOf: given = null,
  levels = null,
  lift = 0,
  note = "Topologic Studio is an experimental research tool, not tested for life-safety decisions.",
}) {
  if (!nodes?.length || !edges?.length || !temperatures?.size) return null;
  const known = given?.length === nodes.length / 3 && levels?.length ? [...new Set(given)].filter((s) => s >= 0).sort((a, b) => a - b) : [];
  const bands = known.length ? known.map((s) => ({ min: levels[s], max: levels[s] })) : storeysOf(nodes);
  if (!bands.length) return null;
  const safePeak = peak > ambient ? peak : ambient + 1;
  const storeyOf = known.length ? (i) => known.indexOf(given[i]) : (i) => bands.findIndex((b) => nodes[i * 3 + 1] >= b.min - 0.15 && nodes[i * 3 + 1] <= b.max + 0.15);

  // The app's storeys keep the app's numbers and heights; `levels` are floors, guessed bands are at the nodes.
  const numberOf = (s) => (known.length ? known[s] : s) + 1;
  const ground = known.length ? levels[0] : bands[0].min;
  const nodeLift = known.length ? lift : 0;

  // One scale for all panels, from the widest storey.
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < nodes.length; i += 3) {
    const x = nodes[i], y = -nodes[i + 2];
    minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  const spanX = Math.max(1, maxX - minX), spanY = Math.max(1, maxY - minY);
  const k = PANEL_W / spanX; // px per metre
  const panelH = spanY * k;
  const px = (x) => (x - minX) * k;
  const py = (y) => (maxY - y) * k;

  // Each node drawn as a filled cell of the graph's spacing: the shortest
  // edge at each node, median over nodes (the grid step on a grid graph).
  const shortest = new Float64Array(nodes.length / 3).fill(Infinity);
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e], b = edges[e + 1];
    const d = Math.hypot(nodes[a * 3] - nodes[b * 3], nodes[a * 3 + 1] - nodes[b * 3 + 1], nodes[a * 3 + 2] - nodes[b * 3 + 2]);
    if (d > 1e-6) { shortest[a] = Math.min(shortest[a], d); shortest[b] = Math.min(shortest[b], d); }
  }
  const finite = [...shortest].filter(Number.isFinite).sort((p, q) => p - q);
  const cell = (finite[Math.floor(finite.length / 2)] || 0.5) * k;

  const panels = bands.map(() => ({ cold: [], hot: [] }));
  let hottest = -1, hottestT = -Infinity, notDrawn = 0;
  const scratch = new Color();
  for (let n = 0; n < nodes.length / 3; n += 1) {
    const s = storeyOf(n);
    const t = temperatures.get(n) ?? ambient;
    // Over every place, drawn or not: a figure that names a cooler one as the hottest is wrong.
    // Of places as hot as each other, one that is drawn.
    if (t > hottestT || (t === hottestT && s >= 0 && storeyOf(hottest) < 0)) { hottestT = t; hottest = n; }
    if (s < 0) { // stairs and landings lie over other floor in plan
      notDrawn += 1;
      continue;
    }
    const r = `M${(px(nodes[n * 3]) - cell / 2).toFixed(1)} ${(py(-nodes[n * 3 + 2]) - cell / 2).toFixed(1)}h${cell.toFixed(1)}v${cell.toFixed(1)}h${(-cell).toFixed(1)}z`;
    if (t <= ambient + 1) panels[s].cold.push(r);
    else {
      heatColor(scratch, t, ambient, safePeak, HEAT_STOPS);
      panels[s].hot.push({ r, c: hex(scratch), t });
    }
  }

  // What the panels leave out, said under the legend.
  const has = (n) => n !== null && n !== undefined && n >= 0 && n < nodes.length / 3;
  const where = (n) => {
    const up = nodes[n * 3 + 1] - nodeLift - ground;
    return `${Math.abs(up).toFixed(1)} m ${up < -0.05 ? "below" : "above"} storey 1`;
  };
  const off = known.length ? "on a stair or landing" : "off the storeys drawn";
  const apart = [];
  if (hottestT > ambient + 1 && storeyOf(hottest) < 0) apart.push(`Not drawn: the hottest place, ${Math.round(hottestT)} °C, ${off}, ${where(hottest)}.`);
  if (has(fireNode) && storeyOf(fireNode) < 0) apart.push(`Not drawn: the fire's start, ${off}, ${where(fireNode)}.`);
  if (notDrawn) apart.push(`${notDrawn.toLocaleString("en-US")} of ${(nodes.length / 3).toLocaleString("en-US")} places are ${known.length ? "on stairs or landings" : "off the storeys drawn"} and are not drawn.`);

  // Wide enough for the longest of those lines, or for the legend.
  const width = Math.max(apart.length ? 510 : 460, MARGIN * 2 + bands.length * PANEL_W + (bands.length - 1) * GAP);
  const titleH = title ? 20 : 0;
  const top = MARGIN + titleH + 14 + cell / 2;
  const barTop = top + panelH + cell / 2 + 18 * MM;
  const legendY = barTop + BAR_H + 32;
  const height = legendY + 10 + 6 * MM + 14 * apart.length + (caption ? 14 : 0) + (note ? 14 : 0);
  const out = [];
  out.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${width.toFixed(0)}" height="${height.toFixed(0)}" viewBox="0 0 ${width.toFixed(1)} ${height.toFixed(1)}">`);
  out.push(`<rect width="100%" height="100%" fill="#ffffff"/>`);
  if (title) out.push(`<text x="${MARGIN}" y="${(MARGIN + 12).toFixed(1)}" ${FONT} font-size="14" font-weight="bold" fill="#18181b">${esc(title)}</text>`);
  // Markers drawn on top of the cells: the fire's start (ring) and the hottest node (cross).
  const marker = (n) => {
    const s = n != null && n >= 0 && n < nodes.length / 3 ? storeyOf(n) : -1;
    return s < 0 ? null : { s, x: px(nodes[n * 3]), y: py(-nodes[n * 3 + 2]) };
  };
  const fireAt = marker(fireNode);
  const hotAt = hottestT > ambient + 1 ? marker(hottest) : null;
  const ringR = Math.max(4, cell * 0.9);
  bands.forEach((band, s) => {
    const x0 = MARGIN + s * (PANEL_W + GAP);
    const level = bands.length > 1 ? `Storey ${numberOf(s)} (+${(band.min - ground).toFixed(1)} m)` : "Plan";
    out.push(`<text x="${x0.toFixed(1)}" y="${(top - cell / 2 - 4).toFixed(1)}" ${FONT} font-size="11" fill="#18181b">${esc(level)}</text>`);
    out.push(`<g transform="translate(${x0.toFixed(1)} ${top.toFixed(1)})" stroke="none">`);
    if (panels[s].cold.length) out.push(`<path d="${panels[s].cold.join("")}" fill="#e4e4e7"/>`);
    // Draw cooler cells first so hotter cells stay on top; one path per colour keeps the file small.
    panels[s].hot.sort((a, b) => a.t - b.t);
    const byColour = new Map();
    for (const h of panels[s].hot) byColour.set(h.c, (byColour.get(h.c) || "") + h.r);
    for (const [c, d] of byColour) out.push(`<path d="${d}" fill="${c}"/>`);
    if (fireAt?.s === s) out.push(`<circle cx="${fireAt.x.toFixed(1)}" cy="${fireAt.y.toFixed(1)}" r="${ringR.toFixed(1)}" fill="none" stroke="#18181b" stroke-width="1.5"/>`);
    if (hotAt?.s === s) out.push(`<path d="M${(hotAt.x - ringR).toFixed(1)} ${hotAt.y.toFixed(1)}h${(2 * ringR).toFixed(1)}M${hotAt.x.toFixed(1)} ${(hotAt.y - ringR).toFixed(1)}v${(2 * ringR).toFixed(1)}" stroke="#18181b" stroke-width="1.5"/>`);
    out.push(`</g>`);
  });

  // Scale bar under the first panel: a round length near a quarter of the width.
  const len = niceStep(spanX / 4, 1);
  const sbY = top + panelH + cell / 2 + 6 * MM;
  out.push(`<g ${FONT} font-size="11" fill="#18181b"><path d="M${MARGIN} ${sbY}h${(len * k).toFixed(1)}" stroke="#18181b" stroke-width="1.5"/>`);
  out.push(`<text x="${MARGIN}" y="${(sbY + 13).toFixed(1)}">${len} m</text>`);
  // North: page up is IFC +y (the model's own north, not true north).
  const nx = width - MARGIN - 4;
  out.push(`<path d="M${nx} ${sbY - 14}l-4 10h8z" fill="#18181b"/><text x="${nx}" y="${(sbY + 13).toFixed(1)}" text-anchor="end">+y (model north)</text></g>`);

  // Colour bar, ambient to peak, with ticks.
  const barW = Math.min(100 * MM, width - 2 * MARGIN);
  out.push(`<defs><linearGradient id="ramp">${HEAT_STOPS.map((c, i) => `<stop offset="${(i / (HEAT_STOPS.length - 1)).toFixed(3)}" stop-color="${hex(c)}"/>`).join("")}</linearGradient></defs>`);
  out.push(`<rect x="${MARGIN}" y="${barTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${BAR_H.toFixed(1)}" fill="url(#ramp)" stroke="#18181b" stroke-width="0.5"/>`);
  const step = niceStep(safePeak - ambient);
  const ticks = [];
  for (let t = Math.ceil(ambient / step) * step; t <= safePeak + 1e-9; t += step) ticks.push(t);
  // The bar starts at ambient: label it unless a round tick sits on it already.
  if (!ticks.length || ticks[0] - ambient > step * 0.4) ticks.unshift(Math.round(ambient));
  out.push(`<g ${FONT} font-size="11" fill="#18181b" text-anchor="middle">`);
  for (const t of ticks) {
    const x = MARGIN + ((t - ambient) / (safePeak - ambient)) * barW;
    out.push(`<path d="M${x.toFixed(1)} ${(barTop + BAR_H).toFixed(1)}v3" stroke="#18181b" stroke-width="0.75"/><text x="${x.toFixed(1)}" y="${(barTop + BAR_H + 14).toFixed(1)}">${t}</text>`);
  }
  out.push(`<text x="${(MARGIN + barW + 6).toFixed(1)}" y="${(barTop + BAR_H - 1).toFixed(1)}" text-anchor="start">°C</text>`);
  out.push(`<text x="${MARGIN}" y="${(barTop - 5).toFixed(1)}" text-anchor="start">${esc(measureLabel)}</text></g>`);
  // Legend: every mark on the panels, named.
  const lg = [`<g ${FONT} font-size="11" fill="#18181b">`];
  let lx = MARGIN;
  lg.push(`<rect x="${lx}" y="${(legendY - 9).toFixed(1)}" width="10" height="10" fill="#e4e4e7"/><text x="${lx + 14}" y="${legendY.toFixed(1)}">walkable, within 1 °C of ambient</text>`);
  lx += 200;
  if (fireAt) {
    lg.push(`<circle cx="${lx + 5}" cy="${(legendY - 4).toFixed(1)}" r="5" fill="none" stroke="#18181b" stroke-width="1.5"/><text x="${lx + 14}" y="${legendY.toFixed(1)}">fire origin</text>`);
    lx += 90;
  }
  if (hotAt) lg.push(`<path d="M${lx} ${(legendY - 4).toFixed(1)}h10M${lx + 5} ${(legendY - 9).toFixed(1)}v10" stroke="#18181b" stroke-width="1.5"/><text x="${lx + 14}" y="${legendY.toFixed(1)}">hottest node, ${Math.round(hottestT)} °C</text>`);
  lg.push(`</g>`);
  out.push(lg.join(""));
  apart.forEach((text, k) => out.push(`<text x="${MARGIN}" y="${(legendY + 18 + 14 * k).toFixed(1)}" ${FONT} font-size="11" fill="#18181b">${esc(text)}</text>`));
  const footY = height - 6 - (note ? 14 : 0);
  if (caption) out.push(`<text x="${MARGIN}" y="${footY.toFixed(1)}" ${FONT} font-size="11" fill="#52525b">${esc(caption)}</text>`);
  if (note) out.push(`<text x="${MARGIN}" y="${(height - 6).toFixed(1)}" ${FONT} font-size="10" fill="#71717a">${esc(note)}</text>`);
  out.push(`</svg>`);
  return { svg: out.join("\n"), width, height, storeys: bands.length };
}
