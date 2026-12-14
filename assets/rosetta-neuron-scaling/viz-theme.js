/**
 * Rosetta viz theme (JS mirror of viz-theme.css).
 *
 *   import * as V from "../viz-theme.js";            // from static/rosetta/components/*.js
 *   const T = V.tokens();                             // current theme's tokens
 *   line.attr("stroke", V.setColor("language", "pythia-opt").mark);
 *   V.onThemeChange(() => redraw());
 *
 * Values here and in viz-theme.css must match; CSS is what the page paints
 * with, JS is for canvas, d3 scales and computed colors (activation).
 * No dependencies. No data: everything below is a design value, not a result.
 */

export const VERSION = "1.0.0";

// ---------------------------------------------------------------------------
// Fonts
// ---------------------------------------------------------------------------
export const FONTS = {
  url: "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap",  // = ssg/config.py WEB_FONT_URL (loaded by the page)
  sans: '"Helvetica Neue", Helvetica, Arial, sans-serif',
  mono: '"IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace',
  weight: { light: 300, regular: 400, medium: 500 },
};

/** CSS font shorthand for canvas: font("tick") -> '300 13px "Helvetica Neue", ...' */
export function font(role = "tick") {
  const r = TYPE[role] || TYPE.tick;
  return `${r.weight} ${r.size}px ${r.family === "mono" ? FONTS.mono : FONTS.sans}`;
}

/** Resolves once the web fonts are usable (so text measurement is right). */
export function fontsReady() {
  if (!document.fonts || !document.fonts.load) return Promise.resolve();
  return Promise.all([
    document.fonts.load(`300 13px "Helvetica Neue"`),
    document.fonts.load(`400 13px "Helvetica Neue"`),
    document.fonts.load(`400 12px "IBM Plex Mono"`),
  ]).catch(() => {});
}

// ---------------------------------------------------------------------------
// Type scale (px at the 704px text column)
// ---------------------------------------------------------------------------
export const TYPE = {
  tick:    { size: 13, weight: 300, family: "sans" },
  label:   { size: 15, weight: 300, family: "sans" },   // axis labels
  name:    { size: 14, weight: 400, family: "sans" },   // line-end names, panel names
  note:    { size: 13, weight: 300, family: "sans" },
  row:     { size: 14, weight: 500, family: "sans" },   // model name heading a row
  chip:    { size: 12, weight: 400, family: "mono" },   // every token chip
  ui:      { size: 13, weight: 300, family: "sans" },
  tooltip: { size: 13, weight: 300, family: "sans" },
};

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------
export const STROKE = {
  line: 2, fit: 2, fitDash: "6 4", nullDash: "2 3", spine: 1, grid: 1,
  err: 1.5, errOpacity: 0.5, markerR: 4.5, markerEdge: 1.5, refEdge: 1.5,
  tickLen: 5, minorTickWidth: 0.6,
};

/** Margins for a single panel at the text column; a two-panel figure uses
 *  two of these side by side and stacks below 560px. Right margin leaves
 *  room for line-end names. */
export const LAYOUT = {
  column: 704, page: 1008, aspect: 0.62, stackBelow: 560,
  margin: { top: 12, right: 112, bottom: 46, left: 58 },
  nameGap: 6,          // px between a line's last point and its name
  nameMinSep: 15,      // px; names closer than this get nudged apart
};

// ---------------------------------------------------------------------------
// Palette: the Tailwind v4 steps this post uses (hex from plotstyle/tailwind.py)
// ---------------------------------------------------------------------------
export const TW = {
  neutral: { 50: "#fafafa", 100: "#f5f5f5", 200: "#e5e5e5", 300: "#d4d4d4", 400: "#a1a1a1", 500: "#737373", 600: "#525252", 700: "#404040", 800: "#262626", 900: "#171717", 950: "#0a0a0a" },
  gray:    { 900: "#101828" },
  blue:    { 300: "#91c5ff", 400: "#56a2ff", 500: "#3280ff", 600: "#155dfc" },
  red:     { 300: "#ffa3a4", 400: "#ff6568", 500: "#fb2c36", 600: "#e40016" },
  orange:  { 400: "#ff8b1f", 500: "#fc7100", 600: "#ec5600" },
  violet:  { 300: "#c4b4ff", 900: "#4d179a" },
  indigo:  { 300: "#a4b4ff", 400: "#7d87ff", 600: "#4f39f6", 700: "#432dd7" },
  teal:    { 400: "#00d3bd", 600: "#009488", 700: "#00776e" },
  green:   { 400: "#05df72", 500: "#00c65a", 700: "#00813a" },
  yellow:  { 300: "#ffe030", 400: "#f7c900", 700: "#a26200" },
};

// ---------------------------------------------------------------------------
// Tokens per theme
// ---------------------------------------------------------------------------
const LIGHT = {
  page: "#ffffff", field: "#fafafa", grid: "#ffffff", spine: "#101828", tick: "#555555",
  ink: "#111111", ink2: "#525252", rule: "#e5e5e5",
  rosetta:    { mark: "#56a2ff", text: "#155dfc", tint: "#d6e6ff" },
  nonrosetta: { mark: "#ff6568", text: "#e40016", tint: "#fed5d7" },
  null:       { mark: "#a1a1a1", text: "#525252" },
  baseline:   "#d4d4d4",
  ref:        { fill: "#ffffff", edge: "#111111" },
  sets: [
    { mark: "#6e11b0", text: "#6e11b0" },   // 1 purple-800
    { mark: "#4f39f6", text: "#432dd7" },   // 2 indigo-600 / 700
    { mark: "#009488", text: "#00776e" },   // 3 teal-600 / 700
    { mark: "#00c65a", text: "#00813a" },   // 4 green-500 / 700
    { mark: "#f7c900", text: "#a26200" },   // 5 yellow-400 / 700
  ],
  act: { rgb: [252, 113, 0], max: 0.85, edge: "#ec5600" },
  chip: { fill: "#f6f6f6", edge: "#111111", text: "#111111", shadow: "rgba(17,17,17,0.30)" },
  card: { fill: "#ffffff", edge: "#111111" },
  focus: "#155dfc",
};

const DARK = {
  page: "#111111", field: "#171717", grid: "#262626", spine: "#a1a1a1", tick: "#737373",
  ink: "#f5f5f5", ink2: "#a1a1a1", rule: "#262626",
  rosetta:    { mark: "#56a2ff", text: "#91c5ff", tint: "#1c2c45" },
  nonrosetta: { mark: "#ff6568", text: "#ffa3a4", tint: "#451b1d" },
  null:       { mark: "#737373", text: "#a1a1a1" },
  baseline:   "#404040",
  ref:        { fill: "#171717", edge: "#f5f5f5" },
  sets: [
    { mark: "#dab2ff", text: "#dab2ff" },   // 1 purple-300
    { mark: "#7d87ff", text: "#a4b4ff" },   // 2 indigo-400 / 300
    { mark: "#00d3bd", text: "#00d3bd" },   // 3 teal-400
    { mark: "#00c65a", text: "#05df72" },   // 4 green-500 / 400
    { mark: "#ffe030", text: "#ffe030" },   // 5 yellow-300
  ],
  act: { rgb: [252, 113, 0], max: 0.70, edge: "#ff8b1f" },   // capped: ink keeps >= 4.5:1
  chip: { fill: "#262626", edge: "#d4d4d4", text: "#f5f5f5", shadow: "rgba(0,0,0,0.55)" },
  card: { fill: "#1c1c1c", edge: "#d4d4d4" },
  focus: "#91c5ff",
};

export const TOKENS = Object.freeze({ light: LIGHT, dark: DARK });

export const isDark = () =>
  typeof document !== "undefined" && document.documentElement.getAttribute("data-theme") === "dark";

/** Tokens for the current theme (or force "light" / "dark"). */
export function tokens(theme) {
  return (theme ? theme === "dark" : isDark()) ? DARK : LIGHT;
}

/** Call fn(isDark) whenever <html data-theme> changes. Returns an unsubscribe. */
export function onThemeChange(fn) {
  if (typeof MutationObserver === "undefined") return () => {};
  const mo = new MutationObserver(() => fn(isDark()));
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return () => mo.disconnect();
}

/** Read a --viz-* custom property as resolved at `el` (theme-aware). */
export function cssVar(name, el = document.documentElement) {
  return getComputedStyle(el).getPropertyValue(name.startsWith("--") ? name : `--viz-${name}`).trim();
}

// ---------------------------------------------------------------------------
// Semantics: what each hue means
// ---------------------------------------------------------------------------

/** Rosetta vs non-Rosetta (polarization, ablation, specialization). */
export const rosetta    = (theme) => tokens(theme).rosetta;
export const nonRosetta = (theme) => tokens(theme).nonrosetta;
/** Null controls (untrained network, input permutation): grey, not the point. */
export const nullHue    = (theme) => tokens(theme).null;

/**
 * Matched-set curves of the scaling-law panels. Slot = rank from the loosest
 * matched set (a pair, most Rosetta neurons) to the strictest (largest set),
 * in the order of the paper's Figure 2 legend (neuron_pop.pdf p.5). The same
 * slot is the same rank in both modalities. Labels use an en dash, as in the
 * paper's legends.
 */
export const SETS = Object.freeze({
  language: [
    { id: "opt-qwen",          slot: 1, label: "OPT – Qwen2.5",           models: ["OPT", "Qwen2.5"] },
    { id: "pythia-opt",        slot: 2, label: "Pythia – OPT",            models: ["Pythia", "OPT"] },
    { id: "pythia-gpt2",       slot: 3, label: "Pythia – GPT2",           models: ["Pythia", "GPT2"] },
    { id: "opt-pythia-gpt2",   slot: 4, label: "OPT – Pythia – GPT2",     models: ["OPT", "Pythia", "GPT2"] },
    { id: "pythia-opt-qwen",   slot: 5, label: "Pythia – OPT – Qwen2.5",  models: ["Pythia", "OPT", "Qwen2.5"] },
  ],
  vision: [
    { id: "diff-dinov2",                 slot: 1, label: "Diffusion – DINOv2",                    models: ["Diffusion", "DINOv2"] },
    { id: "diff-pixio",                  slot: 2, label: "Diffusion – Pixio",                     models: ["Diffusion", "Pixio"] },
    { id: "diff-openclip",               slot: 3, label: "Diffusion – OpenCLIP",                  models: ["Diffusion", "OpenCLIP"] },
    { id: "pixio-diff-openclip",         slot: 4, label: "Pixio – Diffusion – OpenCLIP",          models: ["Pixio", "Diffusion", "OpenCLIP"] },
    { id: "dinov2-pixio-diff-openclip",  slot: 5, label: "DINOv2 – Pixio – Diffusion – OpenCLIP", models: ["DINOv2", "Pixio", "Diffusion", "OpenCLIP"] },
  ],
});

/** {mark, text, slot, label} for a matched-set curve, by modality + id or slot (1..5). */
export function setColor(modality, idOrSlot, theme) {
  const list = SETS[modality] || [];
  const s = typeof idOrSlot === "number" ? list.find((d) => d.slot === idOrSlot) : list.find((d) => d.id === idOrSlot);
  if (!s) throw new Error(`[viz-theme] unknown set ${modality}/${idOrSlot}`);
  return { ...tokens(theme).sets[s.slot - 1], slot: s.slot, label: s.label };
}

/** Modality is never a hue: it is the panel, its name, and the marker shape. */
export const MODALITY = Object.freeze({
  language: { name: "Language", marker: "circle" },
  vision:   { name: "Vision",   marker: "square" },
});

/** SVG path for a marker centred on 0,0 with "radius" r (square has equal area). */
export function markerPath(shape, r = STROKE.markerR) {
  if (shape === "square") {
    const h = r * Math.sqrt(Math.PI) / 2;
    return `M${-h},${-h}H${h}V${h}H${-h}Z`;
  }
  return `M${r},0A${r},${r} 0 1,1 ${-r},0A${r},${r} 0 1,1 ${r},0Z`;
}

// ---------------------------------------------------------------------------
// Activation color (tokens and image patches): orange-500 at alpha a*max,
// flattened onto `over` so overlapping UI never muddies it.
// ---------------------------------------------------------------------------
function hexToRgb(h) {
  const s = h.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
}
const toHex = (rgb) => "#" + rgb.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");

/** Mix hex color c at alpha a over hex `over`, in sRGB (as plotstyle.tint does). */
export function flatten(c, a, over) {
  const f = hexToRgb(c), b = hexToRgb(over);
  return toHex(f.map((x, i) => a * x + (1 - a) * b[i]));
}

/**
 * activation(a) -> { bg, fg, alpha } for a normalized activation a in [0,1]
 * (normalize by the max over the examples shown; negative values clamp to 0).
 * `over` defaults to the page color.
 */
export function activation(a, theme, over) {
  const T = tokens(theme);
  const t = Math.max(0, Math.min(1, +a || 0));
  const alpha = t * T.act.max;
  const bg = flatten(toHex(T.act.rgb), alpha, over || T.page);
  return { bg, fg: T.ink, alpha };   // text stays ink; the ramp is capped so ink keeps >= 4.5:1
}

/** Image-patch overlay: rgba string for a heatmap cell (draw on canvas over the image). */
export function activationRGBA(a, theme) {
  const T = tokens(theme);
  const t = Math.max(0, Math.min(1, +a || 0));
  return `rgba(${T.act.rgb.join(",")},${(t * T.act.max).toFixed(3)})`;
}

// ---------------------------------------------------------------------------
// Motion
// ---------------------------------------------------------------------------
export const DUR = Object.freeze({
  hover: 150, fade: 450, move: 1100, draw: 1600, pause: 500, hold: 1500, stagger: 60,
});

export const clamp01 = (x) => Math.max(0, Math.min(1, x));
/** smoothstep: for things that move (axis domains, morphs). */
export const smoothstep = (t) => { t = clamp01(t); return t * t * (3 - 2 * t); };
/** ease-out cubic: for things that appear (fades, labels). */
export const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);
/** ease-out quad: the pen drawing a line ("quick start, soft landing"). */
export const easeOutQuad = (t) => 1 - Math.pow(1 - clamp01(t), 2);
/** Fraction of the way through [a, b] at time t, clamped. */
export const seg = (t, a, b) => clamp01((t - a) / (b - a));
/** Interpolate in log space (log axes rescale geometrically). */
export const logInterp = (a, b, t) => Math.exp(Math.log(a) + (Math.log(b) - Math.log(a)) * t);

export const EASE_CSS = Object.freeze({
  move: "cubic-bezier(0.42, 0, 0.58, 1)",
  in:   "cubic-bezier(0.33, 1, 0.68, 1)",
  draw: "cubic-bezier(0.5, 1, 0.89, 1)",
});

/**
 * The staged rescale used in the paper's slide build (figure2_to_figure3):
 * given progress p in [0,1] of one transition, returns
 *   { outgoing, ticks, move, incoming }
 *   outgoing: opacity of annotations that leave (fit labels)  1 -> 0 over p 0-0.22
 *   ticks:    opacity of tick labels: out over 0-0.22, hidden while the axis moves, in over 0.80-1
 *   move:     0..1 progress of the domain change (smoothstep over p 0.25-0.75)
 *   incoming: opacity of the new series (the null)            0 -> 1 over p 0.80-1
 * Ported from slideshow_aligned_rosetta_plots.py make_transition_frame().
 */
export function stagedRescale(p) {
  const outgoing = 1 - smoothstep(seg(p, 0, 0.22));
  const ticks = p < 0.22 ? outgoing : p < 0.8 ? 0 : smoothstep(seg(p, 0.8, 1));
  const move = smoothstep(seg(p, 0.25, 0.75));
  const incoming = smoothstep(seg(p, 0.8, 1));
  return { outgoing, ticks, move, incoming };
}

/** Total length of one staged rescale, ms (the GIF ran 45 frames x 50 ms). */
export const STAGED_RESCALE_MS = 2250;

export const prefersReducedMotion = () =>
  typeof window !== "undefined" && !!window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/**
 * Run fn(progress in 0..1) over `ms` on requestAnimationFrame; resolves when
 * done. Under reduced motion it calls fn(1) once and resolves immediately.
 * Returns { done: Promise, cancel() }.
 */
export function tween(ms, fn) {
  let raf = 0, cancelled = false;
  const done = new Promise((resolve) => {
    if (prefersReducedMotion() || ms <= 0) { fn(1); resolve(); return; }
    const t0 = performance.now();
    const step = (now) => {
      if (cancelled) { resolve(); return; }
      const p = clamp01((now - t0) / ms);
      fn(p);
      if (p < 1) raf = requestAnimationFrame(step); else resolve();
    };
    raf = requestAnimationFrame(step);
  });
  return { done, cancel() { cancelled = true; cancelAnimationFrame(raf); } };
}

/** Fire `fn` once when `el` is at least `threshold` visible (builds start on view, never on load). */
export function onceVisible(el, fn, threshold = 0.5) {
  if (typeof IntersectionObserver === "undefined") { fn(); return () => {}; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); fn(); }
  }, { threshold });
  io.observe(el);
  return () => io.disconnect();
}

// ---------------------------------------------------------------------------
// d3 helpers (pass the d3 instance in; this file stays dependency-free)
// ---------------------------------------------------------------------------

/** Style a d3 axis <g> per the house rules (spine, ticks, light labels). */
export function styleAxis(g, { minor = false } = {}) {
  g.classed("viz-axis", true).classed("viz-axis--minor", minor);
  g.selectAll(".tick line").attr("stroke-width", minor ? STROKE.minorTickWidth : 1);
  return g;
}

/** Superscript tick format for log axes: 10000 -> "10⁴", 50000 -> "5×10⁴". */
export function formatPow10(v) {
  if (!(v > 0)) return String(v);
  const e = Math.floor(Math.log10(v) + 1e-9);
  const m = Math.round(v / Math.pow(10, e) * 100) / 100;
  const sup = String(e).split("").map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c] || (c === "-" ? "⁻" : c)).join("");
  return m === 1 ? `10${sup}` : `${m}×10${sup}`;
}

/**
 * Place line-end names without collisions: items [{y, ...}] sorted by y
 * (pixels), nudged so neighbours are >= minSep apart, kept inside [lo, hi].
 * Returns new array with .yLabel.
 */
export function spreadLabels(items, minSep = LAYOUT.nameMinSep, lo = -Infinity, hi = Infinity) {
  const out = items.map((d) => ({ ...d, yLabel: d.y })).sort((a, b) => a.yLabel - b.yLabel);
  for (let iter = 0; iter < 50; iter++) {
    let moved = false;
    for (let i = 1; i < out.length; i++) {
      const gap = out[i].yLabel - out[i - 1].yLabel;
      if (gap < minSep) {
        const push = (minSep - gap) / 2;
        out[i - 1].yLabel -= push; out[i].yLabel += push; moved = true;
      }
    }
    out.forEach((d) => { d.yLabel = Math.max(lo, Math.min(hi, d.yLabel)); });
    if (!moved) break;
  }
  return out;
}
