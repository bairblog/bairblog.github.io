/**
 * scaling-laws — the centerpiece figure: |R| = c·x^α for language and vision models.
 *
 * DATA (every plotted number comes from these files):
 *   static/rosetta/data/scaling_language.json  curves[].points[].{x, R, models}, curves[].paper_fit   (paper Fig 3a)
 *   static/rosetta/data/scaling_vision.json    curves[].points[].{x, R, models}, curves[].paper_fit   (paper Fig 3b)
 *   static/rosetta/data/nulls_language.json    x, random_init / input_permutation {mean, ci95_half_width} (Fig 4, Fig 26)
 *   static/rosetta/data/nulls_vision.json      x, random_init / input_permutation {mean, ci95_half}       (Fig 4, Fig 26)
 *   static/rosetta/data/topk_language.json     k=1: k1_exact (= Fig 3a Pythia–OPT); k=2,5,10: matched_pairs (Fig 25 left)
 *   static/rosetta/data/topk_vision.json       series[].R (Fig 25 right)
 * Fit legend values (c, α) are the paper's (paper_fit).
 * The dashed lines are OLS fits in log-log recomputed here from the plotted points; checkFits() verifies they
 * round to the legend and warns if not.
 * Fraction view: R / x of the same points; its exponent α − 1 is derived from the same fit.
 */

import * as V from "../viz-theme.js";

export const css = true;

const DIM = 0.16;                                    // opacity of curves that step back when top-k > 1
const FOCUS = { language: "pythia_opt", vision: "diffusion_openclip" };   // the curves Fig 25 re-runs with top-k
const KS = [1, 2, 5, 10];
const FIT_EXT = 1.12;                                 // fits extend a little past the data, as in the paper figure
const NULLS = [
  { id: "random_init",       key: "null-random", name: "Untrained",       title: "Untrained networks",  n: "3 seeds" },
  { id: "input_permutation", key: "null-perm",   name: "Shuffled Inputs", title: "Shuffled inputs",     n: "3 permutations" },
];
const MOD_NAME = { language: "Language", vision: "Vision" };
const MARKER = { language: "circle", vision: "square" };
const KEY_BELOW = 600;
const LABEL_FADE = 300;                               // ms: a name fades in as its line lands
const Y_TOP = 1.3;                                    // y domain reaches this factor above the highest mark
const HEAD_PX = 56;                                   // ...and at least this many px, so a name fits above the top line's end

const clamp01 = V.clamp01;
const lerp = (a, b, t) => a + (b - a) * t;
const logI = V.logInterp;
const nf = new Intl.NumberFormat("en-US");

// ---------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------

/** OLS of ln y on ln x (np.polyfit(log x, log y, 1)), as the paper's plot_power_law() does. */
function ols(xs, ys) {
  const lx = xs.map(Math.log), ly = ys.map(Math.log), n = lx.length;
  const mx = lx.reduce((s, v) => s + v, 0) / n, my = ly.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxy += (lx[i] - mx) * (ly[i] - my); sxx += (lx[i] - mx) ** 2; syy += (ly[i] - my) ** 2; }
  const a = sxy / sxx, b = my - a * mx;
  return { c: Math.exp(b), a, r2: (sxy * sxy) / (sxx * syy) };
}
const fitY = (f, x) => f.c * Math.pow(x, f.a);

const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;
function sig3(v) { const p = Math.pow(10, Math.floor(Math.log10(v)) - 2); return Math.round(v / p) * p; }
const fmtInt = (v) => nf.format(Math.round(v));
/** Set names as the caption and prose write them: members joined by an unspaced en dash ("Pythia–OPT"). */
const setName = (label) => label.replace(/\s*[–-]\s*/g, "–");
const minus = (s) => s.replace(/^-/, "−");
const fmtAlpha = (a) => minus(a.toFixed(2));
const fmtC = (c) => c.toFixed(2);

function trimNum(v) { return String(+v.toPrecision(3)); }
function fmtCount(v) {
  if (v >= 1e6) return trimNum(v / 1e6) + "M";
  if (v >= 1e3) return trimNum(v / 1e3) + "K";
  return trimNum(v);
}
function fmtPct(v) { return trimNum(v * 100) + "%"; }

/** Log ticks at 1,2,5 x 10^n (thinned to 1,5 then 1 until labels clear minGap px). */
function logTicks(dom, len, minGap) {
  const [a, b] = dom, span = Math.log(b / a);
  const e0 = Math.floor(Math.log10(a)) - 1, e1 = Math.ceil(Math.log10(b)) + 1;
  const make = (ms) => {
    const out = [];
    for (let e = e0; e <= e1; e++) for (const m of ms) {
      const v = +(m * Math.pow(10, e)).toPrecision(6);
      if (v >= a * 0.999 && v <= b * 1.001) out.push(v);
    }
    return out;
  };
  const ok = (t) => t.every((v, i) => i === 0 || (len * Math.log(v / t[i - 1])) / span >= minGap);
  for (const ms of [[1, 2, 5], [1, 5], [1]]) { const t = make(ms); if (t.length >= 2 && ok(t)) return t; }
  const p = make([1]);
  return p.filter((_, i) => i % 2 === 0);
}

// ---------------------------------------------------------------------------
// Geometry helpers for label placement
// ---------------------------------------------------------------------------

function segHitsRect(x1, y1, x2, y2, r) {   // Liang–Barsky
  let t0 = 0, t1 = 1;
  const dx = x2 - x1, dy = y2 - y1;
  const p = [-dx, dx, -dy, dy], q = [x1 - r.x0, r.x1 - x1, y1 - r.y0, r.y1 - y1];
  for (let i = 0; i < 4; i++) {
    if (p[i] === 0) { if (q[i] < 0) return false; }
    else {
      const t = q[i] / p[i];
      if (p[i] < 0) { if (t > t1) return false; if (t > t0) t0 = t; }
      else { if (t < t0) return false; if (t < t1) t1 = t; }
    }
  }
  return true;
}
function segsCross(ax, ay, bx, by, cx, cy, dx, dy) {
  const o = (px, py, qx, qy, rx, ry) => Math.sign((qx - px) * (ry - py) - (qy - py) * (rx - px));
  return o(ax, ay, bx, by, cx, cy) !== o(ax, ay, bx, by, dx, dy) && o(cx, cy, dx, dy, ax, ay) !== o(cx, cy, dx, dy, bx, by);
}
const rectsOverlap = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
const inflate = (r, d) => ({ x0: r.x0 - d, x1: r.x1 + d, y0: r.y0 - d, y1: r.y1 + d });

// ---------------------------------------------------------------------------
// Mount
// ---------------------------------------------------------------------------

export default async function mount(stage, ctx) {
  const [d3, sl, sv, nl, nv, tl, tv] = await Promise.all([
    ctx.d3(),
    ctx.data("scaling_language.json"), ctx.data("scaling_vision.json"),
    ctx.data("nulls_language.json"), ctx.data("nulls_vision.json"),
    ctx.data("topk_language.json"), ctx.data("topk_vision.json"),
  ]);
  await Promise.race([V.fontsReady(), new Promise((r) => setTimeout(r, 1500))]);

  // ---- normalize the data ----------------------------------------------------
  const DATA = {
    language: { curves: sl.curves, nulls: nl, topk: normTopk(tl, "language") },
    vision:   { curves: sv.curves, nulls: nv, topk: normTopk(tv, "vision") },
  };
  function normTopk(t, mod) {
    const models = t.pair_models_at_x || t.models;
    return t.series.map((s) => ({
      k: s.k,
      paper: s.paper_fit,
      approx: s.k > 1,                                       // k = 2, 5, 10: values read from Fig 25
      pts: t.x.map((x, i) => ({
        x,
        R: s.k === 1 ? (t.k1_exact ? t.k1_exact[i] : s.R[i]) : (s.R ? s.R[i] : s.matched_pairs[i]),
        models: models[i],
      })),
    }));
  }
  for (const mod of ["language", "vision"]) {
    for (const cv of DATA[mod].curves) cv.name = setName(cv.label);
    for (const cv of DATA[mod].curves) cv.fit = ols(cv.points.map((p) => p.x), cv.points.map((p) => p.R));
    for (const s of DATA[mod].topk) s.fit = ols(s.pts.map((p) => p.x), s.pts.map((p) => p.R));
  }
  const fitReport = checkFits();
  ctx.el.dataset.fitCheck = fitReport;

  function checkFits() {
    let ok = 0, n = 0;
    for (const mod of ["language", "vision"]) {
      for (const cv of DATA[mod].curves) {            // Fig 3: must round exactly to the legend
        n++;
        if (fmtC(cv.fit.c) === fmtC(cv.paper_fit.c) && cv.fit.a.toFixed(2) === cv.paper_fit.alpha.toFixed(2)) ok++;
        else console.warn(`[scaling-laws] ${cv.label}: refit ${cv.fit.c.toFixed(3)}x^${cv.fit.a.toFixed(3)} vs legend ${cv.paper_fit.c}x^${cv.paper_fit.alpha}`);
      }
      for (const s of DATA[mod].topk) {               // Fig 25 values: allow a small tolerance
        n++;
        if (Math.abs(s.fit.c - s.paper.c) / s.paper.c < 0.02 && Math.abs(s.fit.a - s.paper.alpha) < 0.006) ok++;
        else console.warn(`[scaling-laws] ${mod} top-${s.k}: refit ${s.fit.c.toFixed(3)}x^${s.fit.a.toFixed(3)} vs legend ${s.paper.c}x^${s.paper.alpha}`);
      }
    }
    return `${ok}/${n}`;
  }

  // ---- x domain per modality (fixed, so x never moves within a modality) -----
  const XDOM = {};
  for (const mod of ["language", "vision"]) {
    const xs = [];
    DATA[mod].curves.forEach((c) => c.points.forEach((p) => xs.push(p.x)));
    DATA[mod].nulls.x.forEach((x) => xs.push(x));
    DATA[mod].topk[0].pts.forEach((p) => xs.push(p.x));
    XDOM[mod] = [d3.min(xs) / 1.22, d3.max(xs) * 1.16];
  }

  // ---- state + scenes ---------------------------------------------------------
  const st = { mod: "language", view: "count", k: 1, nulls: { random_init: false, input_permutation: false } };
  let hl = null;               // emphasized series key (hover on a name)

  function buildScene(s) {
    const mod = s.mod, frac = s.view === "frac", k = frac ? 1 : s.k;
    const D = DATA[mod];
    const series = [];
    const toY = (p) => (frac ? p.R / p.x : p.R);
    const mkSet = (key, slot, pts, fit, paper, name, extra) => {
      const xs = pts.map((p) => p.x);
      return {
        key, kind: "set", slot, shape: MARKER[mod],
        pts: pts.map((p) => ({ ...p, y: toY(p) })),
        fit: { c: fit.c, a: frac ? fit.a - 1 : fit.a, x0: d3.min(xs) / FIT_EXT, x1: d3.max(xs) * FIT_EXT },
        lab: { name, c: paper.c, a: frac ? paper.alpha - 1 : paper.alpha },
        opacity: 1, labelOn: true, ...extra,
      };
    };
    D.curves.forEach((cv, i) => {
      const slot = i + 1, focus = cv.key === FOCUS[mod];
      const base = cv.points.map((p) => ({ x: p.x, R: p.R, models: p.models, approx: false }));
      if (focus && k > 1) {
        const ks = D.topk.find((t) => t.k === k);
        series.push(mkSet(cv.key, slot, ks.pts.map((p) => ({ ...p, approx: true, k })), ks.fit, ks.paper,
          `${cv.name}, Top-${k}`, { focus: true }));
        series.push(mkSet("ghost", slot, base, cv.fit, cv.paper_fit, cv.name, { opacity: DIM, labelOn: false, ghost: true }));
      } else {
        series.push(mkSet(cv.key, slot, base, cv.fit, cv.paper_fit, cv.name,
          k > 1 ? { opacity: DIM, labelOn: false } : {}));
      }
    });
    if (!frac && k === 1) {               // the controls were run with mutual top-1 only (Fig 4, Fig 26)
      for (const nd of NULLS) {
        if (!s.nulls[nd.id]) continue;
        const N = D.nulls, blk = N[nd.id];
        const half = blk.ci95_half_width || blk.ci95_half;
        const pts = N.x.map((x, i) => ({
          x, y: blk.mean[i], R: blk.mean[i], half: half[i],
          lo: blk.mean[i] - half[i], hi: blk.mean[i] + half[i],
        }));
        series.push({
          key: nd.key, kind: "null", nullId: nd.id, nd, shape: MARKER[mod], pts,
          span: [N.x[0] / FIT_EXT, N.x[N.x.length - 1] * FIT_EXT],
          lab: { name: nd.name }, opacity: 1, labelOn: true,
        });
      }
    }
    // with a control switched on, the coloured lines drop their names so the controls' names stand out
    if (series.some((se) => se.kind === "null")) for (const se of series) if (se.kind === "set") se.labelOn = false;
    // y domain from everything drawn
    const ys = [];
    for (const se of series) {
      for (const p of se.pts) {
        ys.push(p.y);
        if (p.hi) ys.push(p.hi);
        ys.push(p.lo > 0 ? p.lo : p.y / 2.2);
      }
      if (se.fit) ys.push(fitY(se.fit, se.fit.x0), fitY(se.fit, se.fit.x1));
    }
    const yDom = [d3.min(ys) / 1.35, d3.max(ys) * Y_TOP];
    return { mod, frac, k, series, yDom, xDom: XDOM[mod], id: `${mod}|${s.view}|${k}|${s.nulls.random_init}|${s.nulls.input_permutation}` };
  }

  // ---- DOM ---------------------------------------------------------------------
  const root = d3.select(stage).append("div").attr("class", "sl-root");
  const controls = root.append("div").attr("class", "viz-controls sl-controls");

  function seg(parent, label, items, cls) {
    const g = parent.append("div").attr("class", `viz-seg ${cls || ""}`).attr("role", "group").attr("aria-label", label);
    g.selectAll("button").data(items).join("button").attr("type", "button").text((d) => d.text);
    return g;
  }
  const segMod = seg(controls, "Modality", [{ v: "language", text: "Language" }, { v: "vision", text: "Vision" }]);
  const segView = seg(controls, "Y axis", [{ v: "count", text: "Count" }, { v: "frac", text: "Fraction" }]);
  // top-k control hidden for the blog (code kept; set SHOW_TOPK = true to bring it back)
  const SHOW_TOPK = false;
  const kWrap = controls.append("div").attr("class", "sl-group").style("display", SHOW_TOPK ? null : "none");
  kWrap.append("span").attr("class", "sl-glabel").attr("aria-hidden", "true").html("Top-<i>k</i>");
  const segK = seg(kWrap, "Top-k matching", KS.map((k) => ({ v: k, text: String(k) })), "sl-k");
  const nWrap = controls.append("div").attr("class", "sl-group sl-nulls");
  const nullBtns = nWrap.selectAll("button").data(NULLS).join("button")
    .attr("type", "button").attr("class", "viz-btn sl-toggle")
    .attr("aria-pressed", "false");
  nullBtns.append("svg").attr("class", "sl-sw").attr("width", 26).attr("height", 12).attr("aria-hidden", "true")
    .each(function (d) {
      const g = d3.select(this);
      g.append("line").attr("x1", 1).attr("x2", 25).attr("y1", 6).attr("y2", 6)
        .attr("class", d.id === "input_permutation" ? "sl-sw-line is-dotted" : "sl-sw-line");
      g.append("circle").attr("cx", 13).attr("cy", 6).attr("r", 3.6)
        .attr("class", d.id === "input_permutation" ? "sl-sw-dot is-hollow" : "sl-sw-dot");
    });
  nullBtns.append("span").text((d) => (d.id === "random_init" ? "Untrained Networks" : "Shuffled Inputs"));

  const plotWrap = root.append("div").attr("class", "sl-plot");
  const svg = plotWrap.append("svg").attr("class", "sl-svg").attr("role", "img").attr("tabindex", 0)
    .attr("aria-labelledby", ctx.uid("title")).attr("aria-describedby", ctx.uid("desc"));
  svg.append("desc").attr("id", ctx.uid("title")).text("Number of Rosetta Neurons versus model size, log-log, with power-law fits");
  const desc = svg.append("desc").attr("id", ctx.uid("desc"));
  const gField = svg.append("rect").attr("class", "viz-field");
  const gGridX = svg.append("g").attr("class", "viz-grid");
  const gGridY = svg.append("g").attr("class", "viz-grid");
  const gAxX = svg.append("g").attr("class", "viz-axis");
  const gAxY = svg.append("g").attr("class", "viz-axis");
  const labX = svg.append("text").attr("class", "viz-axis-label").attr("text-anchor", "middle");
  const labY = svg.append("text").attr("class", "viz-axis-label").attr("text-anchor", "middle");
  const gSeries = svg.append("g").attr("class", "sl-series-layer");
  const gLabels = svg.append("g").attr("class", "sl-label-layer");
  const ring = svg.append("circle").attr("class", "sl-ring").attr("r", 8).style("opacity", 0);
  const tip = plotWrap.append("div").attr("class", "viz-tooltip sl-tip").attr("aria-hidden", "true");
  const keyList = root.append("ul").attr("class", "sl-key");
  const live = root.append("div").attr("class", "sl-sr").attr("aria-live", "polite");

  // ---- text measurement --------------------------------------------------------
  const mctx = document.createElement("canvas").getContext("2d");
  // this figure draws its text larger than the theme default (see scaling-laws.css)
  const FIG_FS = { tick: 16, label: 18, name: 17, note: 16 };
  const measure = (text, role) => { mctx.font = V.font(role).replace(/\d+(\.\d+)?px/, `${FIG_FS[role] || V.TYPE[role].size}px`); return mctx.measureText(text).width; };
  const fitTextWidth = (lab) => measure(`${fmtC(lab.c)} x`, "note") + measure(fmtAlpha(lab.a), "note") * 0.78 + 2;
  function labelBox(se) {
    if (se.kind === "null") return { w: measure(se.lab.name, "name") + 2, h: 21 };
    return { w: Math.max(measure(se.lab.name, "name"), fitTextWidth(se.lab)) + 2, h: 42 };
  }

  // Right margin per modality: room for the names of the curves that end at the right edge.
  const RIGHT = {};
  function computeRight() {
    for (const mod of ["language", "vision"]) {
      let w = 0;
      for (const view of ["count", "frac"]) for (const k of KS) for (const on of [false, true]) {
        if (view === "frac" && k > 1) continue;
        const sc = buildScene({ ...st, mod, view, k, nulls: { random_init: on, input_permutation: on } });
        const maxX1 = d3.max(sc.series.filter((s) => s.fit), (s) => s.fit.x1);
        for (const se of sc.series) {
          if (!se.labelOn) continue;
          const end = se.fit ? se.fit.x1 : se.span[1];
          if (Math.log(maxX1 / end) < 0.05) w = Math.max(w, labelBox(se).w);
        }
      }
      RIGHT[mod] = Math.ceil(w + 14);
    }
    // one shared right margin (the narrower one) so the plot keeps its size when switching modality;
    // names that don't fit beside a line's end fall back to the label placer's other candidate spots
    RIGHT.language = RIGHT.vision = Math.min(RIGHT.language, RIGHT.vision);
  }
  computeRight();

  // ---- layout --------------------------------------------------------------------
  function layout(mod) {
    const W = Math.max(300, Math.round(ctx.width()));
    const keyMode = W < KEY_BELOW;
    const H = Math.round(Math.max(keyMode ? 300 : 360, Math.min(520, W * 0.56)));
    const l = W < 480 ? 62 : 76, t = 14, bm = 60;
    const r = W - (keyMode ? 14 : RIGHT[mod]);
    // The right margin (curve names) is wider than the left (y axis), which leaves the plot area left of the
    // column's centre. Shift the drawing right by up to half the difference, letting the svg extend past the
    // figure's right edge, but only as far as the page has room (no horizontal scroll).
    // getBoundingClientRect() is in on-screen px; divide by the page's CSS zoom (static/css/media.css).
    const html = document.documentElement, z = (html.getBoundingClientRect().width / html.offsetWidth) || 1;
    const room = (html.clientWidth - stage.getBoundingClientRect().right) / z - 16;
    const d = keyMode ? 0 : Math.round(Math.max(0, Math.min((r - l) > 0 ? (W - r - l) / 2 : 0, room)));
    return { W: W + d, H, l: l + d, r: r + d, t, b: H - bm, keyMode };
  }

  /** The drawn y domain: the scene's, with its top raised until the highest mark sits HEAD_PX below the
   *  plot top (room for a two-line name above the end of the top line). Continuous in dom, so morphs stay smooth. */
  function yDomPx(dom, g) {
    if (g.keyMode) return dom;               // names live in the key below: no room needed above the lines
    const H = g.b - g.t, span = Math.log(dom[1] / dom[0]), have = Math.log(Y_TOP);
    const e = Math.max(0, (HEAD_PX * span - H * have) / Math.max(1, H - HEAD_PX));
    return [dom[0], dom[1] * Math.exp(e)];
  }

  // ---- label placement ------------------------------------------------------------
  const placeCache = new Map();
  function placeLabels(scene, g) {
    const ck = `${scene.id}|${g.W}`;
    if (placeCache.has(ck)) return placeCache.get(ck);
    const x = d3.scaleLog().domain(scene.xDom).range([g.l, g.r]);
    const y = d3.scaleLog().domain(yDomPx(scene.yDom, g)).range([g.b, g.t]);
    // obstacles
    const segs = [], dots = [];
    for (const se of scene.series) {
      if (se.opacity <= 0) continue;
      const w = se.opacity < 0.5 ? 0.25 : 1;
      if (se.fit) {
        segs.push({ key: se.key, w, x1: x(se.fit.x0), y1: y(fitY(se.fit, se.fit.x0)), x2: x(se.fit.x1), y2: y(fitY(se.fit, se.fit.x1)) });
      } else {
        for (let i = 1; i < se.pts.length; i++) {
          const a = se.pts[i - 1], b = se.pts[i];
          segs.push({ key: se.key, w, x1: x(a.x), y1: y(a.y), x2: x(b.x), y2: y(b.y) });
        }
        for (const p of se.pts) {
          segs.push({ key: se.key, w: w * 0.5, x1: x(p.x), y1: y(Math.max(p.lo, scene.yDom[0])), x2: x(p.x), y2: y(p.hi) });
        }
      }
      for (const p of se.pts) dots.push({ key: se.key, w, x: x(p.x), y: y(p.y) });
    }
    const bounds = { x0: g.l + 4, x1: g.W - 2, y0: 0, y1: g.b - 4 };
    // dense samples along every visible line (for "which line is this name nearest to")
    const samples = new Map();
    for (const se of scene.series) {
      if (se.opacity <= 0) continue;
      const pts = [];
      if (se.fit) {
        for (let i = 0; i <= 24; i++) { const xv = logI(se.fit.x0, se.fit.x1, i / 24); pts.push([x(xv), y(fitY(se.fit, xv))]); }
      } else {
        for (let i = 1; i < se.pts.length; i++) {
          const a = se.pts[i - 1], b = se.pts[i];
          for (let j = 0; j < 6; j++) { const t = j / 6; pts.push([lerp(x(a.x), x(b.x), t), lerp(y(a.y), y(b.y), t)]); }
        }
        const l = se.pts[se.pts.length - 1]; pts.push([x(l.x), y(l.y)]);
      }
      samples.set(se.key, { w: se.opacity, pts });
    }
    const nearest = (px, py, pts) => { let d = Infinity; for (const q of pts) d = Math.min(d, Math.hypot(q[0] - px, q[1] - py)); return d; };
    const meanDist = (b, pts) => {        // mean over 9 points of the box (corners, edge midpoints, centre)
      let t = 0;
      for (const fx of [0, 0.5, 1]) for (const fy of [0, 0.5, 1]) t += nearest(lerp(b.x0, b.x1, fx), lerp(b.y0, b.y1, fy), pts);
      return t / 9;
    };
    const boxDist = (b, pts) => {
      let d = Infinity;
      for (const q of pts) {
        const dx = Math.max(b.x0 - q[0], 0, q[0] - b.x1), dy = Math.max(b.y0 - q[1], 0, q[1] - b.y1);
        d = Math.min(d, Math.hypot(dx, dy));
      }
      return d;
    };

    const items = scene.series.filter((s) => s.labelOn && s.opacity > 0).map((se) => {
      const { w, h } = labelBox(se);
      let E, S, lineY;
      if (se.fit) {
        E = { x: x(se.fit.x1), y: y(fitY(se.fit, se.fit.x1)) };
        S = { x: x(se.fit.x0), y: y(fitY(se.fit, se.fit.x0)) };
        lineY = (px) => y(fitY(se.fit, x.invert(Math.max(S.x, Math.min(E.x, px)))));
      } else {
        const last = se.pts[se.pts.length - 1], first = se.pts[0];
        E = { x: x(last.x), y: y(last.y) };
        S = { x: x(first.x), y: y(first.y) };
        lineY = null;
      }
      const c = [];
      const gap = 8;
      // 1) at the line's end, to the right, nudged up/down
      for (const dy of [0, -6, 6, -12, 12, -18, 18, -26, 26, -36, 36, -48, 48]) {
        c.push({ x: E.x + gap, y: E.y - h / 2 + dy, pen: Math.abs(dy) * 0.55, end: Math.abs(dy) <= h / 2 });
      }
      // 2) above / below the end, right-aligned to it
      for (const dx of [0, -24, -48]) {
        c.push({ x: E.x - w + dx, y: (lineY ? Math.min(E.y, lineY(E.x - w + dx)) : E.y) - h - 9, pen: 14 + Math.abs(dx) * 0.25 });
        c.push({ x: E.x - w + dx, y: (lineY ? Math.max(E.y, lineY(E.x - w + dx + w)) : E.y) + 9, pen: 16 + Math.abs(dx) * 0.25 });
      }
      c.push({ x: E.x + 4, y: E.y + 8, pen: 12 });
      c.push({ x: E.x + 4, y: E.y - h - 8, pen: 12 });
      // 3) along the line, above or below it
      if (lineY) {
        for (const f of [0.2, 0.4, 0.6, 0.8]) {
          const px = S.x + f * (E.x - S.x);
          c.push({ x: px - w / 2, y: Math.min(lineY(px - w / 2), lineY(px + w / 2)) - h - 9, pen: 26 + (1 - f) * 10 });
          c.push({ x: px - w / 2, y: Math.max(lineY(px - w / 2), lineY(px + w / 2)) + 9, pen: 28 + (1 - f) * 10 });
        }
      }
      // 4) left of the first point
      c.push({ x: S.x - gap - w, y: S.y - h / 2, pen: 34 });
      // 5) last resort: in free space nearby, tied to the line's end by a hairline leader
      for (const dy of [34, 54, 76, 100]) for (const dx of [-0.9, -0.5, -0.1, 0.3]) {
        for (const sgn of [1, -1]) {
          const bx = E.x + dx * w, by = sgn > 0 ? E.y + dy : E.y - dy - h;
          const qx = Math.max(bx, Math.min(bx + w, E.x)), qy = sgn > 0 ? by : by + h;
          c.push({ x: bx, y: by, pen: 70, leader: [E.x, E.y, qx, qy] });
        }
      }
      return { se, w, h, E, own: samples.get(se.key).pts, cands: c };
    });

    const boxOf = (it, cd) => ({ x0: cd.x, x1: cd.x + it.w, y0: cd.y, y1: cd.y + it.h });
    function cost(it, cd, placed) {
      const b = boxOf(it, cd);
      let s = cd.pen;
      if (b.x0 < bounds.x0 || b.x1 > bounds.x1 || b.y0 < bounds.y0 || b.y1 > bounds.y1) s += 1e6;
      const bi = inflate(b, 3);
      for (const o of placed) if (rectsOverlap(bi, o)) s += 5000;
      const bs = inflate(b, 5);
      const bc = inflate(b, 12);
      for (const sg of segs) {
        if (segHitsRect(sg.x1, sg.y1, sg.x2, sg.y2, bs)) s += (sg.key === it.se.key ? 500 : 170) * sg.w;
        else if (sg.key !== it.se.key && segHitsRect(sg.x1, sg.y1, sg.x2, sg.y2, bc)) s += 24 * sg.w;   // crowding another line
      }
      // stay close to the own line: names drift only as far as they must (text has a halo, so a
      // brief crossing of another line reads better than a name stranded far from its own)
      if (cd.leader) {
        const [lx1, ly1, lx2, ly2] = cd.leader, len = Math.hypot(lx2 - lx1, ly2 - ly1);
        s += 0.6 * len;
        // shorten by a few px at the line end so the leader does not count its own line
        const t0 = Math.min(0.5, 7 / Math.max(len, 1));
        const ax = lerp(lx1, lx2, t0), ay = lerp(ly1, ly2, t0);
        for (const sg of segs) {
          if (sg.key === it.se.key) continue;
          if (segHitsRect(ax, ay, lx2, ly2, { x0: Math.min(sg.x1, sg.x2), x1: Math.max(sg.x1, sg.x2), y0: Math.min(sg.y1, sg.y2), y1: Math.max(sg.y1, sg.y2) })
              && segsCross(ax, ay, lx2, ly2, sg.x1, sg.y1, sg.x2, sg.y2)) s += 260 * sg.w;
        }
        for (const o of placed) if (segHitsRect(ax, ay, lx2, ly2, o)) s += 2000;
        return s;
      }
      const dOwn = boxDist(b, it.own);
      s += 3.5 * Math.max(0, dOwn - 12);
      // A name that continues its line's end reads as that line's. Anywhere else, its body must sit
      // closer to its own line than to any other, or it reads as the wrong line's name.
      if (!cd.end) {
        const own = meanDist(b, it.own);
        for (const [k, sm] of samples) {
          if (k === it.se.key || sm.w < 0.5) continue;
          if (meanDist(b, sm.pts) < own) { s += 320; break; }
        }
      }
      const bd = inflate(b, 6);
      for (const d of dots) if (d.x > bd.x0 && d.x < bd.x1 && d.y > bd.y0 && d.y < bd.y1) s += 700 * d.w;
      return s;
    }
    function solve(order) {
      const chosen = new Map();
      for (const it of order) {
        const placed = [...chosen.values()].map((v) => v.box);
        let best = null;
        for (const cd of it.cands) { const s = cost(it, cd, placed); if (!best || s < best.s) best = { s, cd }; }
        chosen.set(it, { cd: best.cd, s: best.s, box: boxOf(it, best.cd) });
      }
      for (let round = 0; round < 3; round++) {          // coordinate descent
        for (const it of order) {
          const placed = [...chosen.entries()].filter(([k]) => k !== it).map(([, v]) => v.box);
          let best = null;
          for (const cd of it.cands) { const s = cost(it, cd, placed); if (!best || s < best.s) best = { s, cd }; }
          chosen.set(it, { cd: best.cd, s: best.s, box: boxOf(it, best.cd) });
        }
      }
      const total = [...chosen.values()].reduce((a, v) => a + v.s, 0);
      return { chosen, total };
    }
    const orders = [
      [...items].sort((a, b) => b.E.x - a.E.x),
      [...items].sort((a, b) => a.E.x - b.E.x),
      [...items].sort((a, b) => a.E.y - b.E.y),
      [...items].sort((a, b) => b.E.y - a.E.y),
    ];
    let best = null;
    for (const o of orders) { const r = solve(o); if (!best || r.total < best.total) best = r; }
    const out = items.map((it) => { const cd = best.chosen.get(it).cd; return { se: it.se, x: cd.x, y: cd.y, w: it.w, h: it.h, leader: cd.leader || null }; });
    placeCache.set(ck, out);
    if (placeCache.size > 60) placeCache.delete(placeCache.keys().next().value);
    return out;
  }

  // ---- frames ------------------------------------------------------------------
  // A frame is everything paint() needs: domains, series (with opacity and pen
  // reveal), which scene's names to show and how strongly, tick opacity.
  function staticFrame(scene, alpha = 1) {
    const labelAlpha = {};
    scene.series.forEach((s) => { labelAlpha[s.key] = alpha; });
    return {
      mod: scene.mod, frac: scene.frac, k: scene.k, xDom: scene.xDom, yDom: scene.yDom,
      series: scene.series.map((s) => ({ ...s, reveal: 1, opacity: s.opacity * alpha })),
      labelScene: scene, labelAlpha, tickAlpha: alpha, xTickAlpha: alpha,
    };
  }

  function drawInFrame(scene, t, total, stag, draw) {
    const fr = staticFrame(scene);
    const now = t * total;
    fr.series = scene.series.map((s, i) => {
      const r = V.easeOutQuad(V.seg(now, i * stag, i * stag + draw));
      fr.labelAlpha[s.key] = V.easeOutCubic(V.seg(now, i * stag + draw * 0.9, i * stag + draw + LABEL_FADE));
      return { ...s, reveal: r };
    });
    fr.tickAlpha = fr.xTickAlpha = V.easeOutCubic(V.seg(now, 0, 350));
    return fr;
  }

  function morphFrame(A, B, p) {
    const s = V.stagedRescale(p), m = s.move;
    const fr = {
      mod: B.mod, frac: p < 0.5 ? A.frac : B.frac, k: p < 0.5 ? A.k : B.k,
      xDom: B.xDom,
      yDom: [logI(A.yDom[0], B.yDom[0], m), logI(A.yDom[1], B.yDom[1], m)],
      tickAlpha: s.ticks, xTickAlpha: 1,
      labelScene: p < 0.5 ? A : B, labelAlpha: {}, series: [],
    };
    const amap = new Map(A.series.map((d) => [d.key, d]));
    const bmap = new Map(B.series.map((d) => [d.key, d]));
    const la = p < 0.5 ? s.outgoing : s.incoming;
    fr.labelScene.series.forEach((d) => { fr.labelAlpha[d.key] = la; });
    for (const b of B.series) {
      const a = amap.get(b.key);
      if (!a) { fr.series.push({ ...b, reveal: 1, opacity: b.opacity * s.incoming }); continue; }
      const pts = b.pts.map((pb, i) => {
        const pa = a.pts[i] || pb;
        return { ...pb, y: logI(pa.y, pb.y, m) };
      });
      const fit = b.fit && a.fit ? {
        c: Math.exp(lerp(Math.log(a.fit.c), Math.log(b.fit.c), m)), a: lerp(a.fit.a, b.fit.a, m),
        x0: logI(a.fit.x0, b.fit.x0, m), x1: logI(a.fit.x1, b.fit.x1, m),
      } : b.fit;
      fr.series.push({ ...b, pts, fit, reveal: 1, opacity: lerp(a.opacity, b.opacity, m) });
    }
    for (const a of A.series) if (!bmap.has(a.key)) fr.series.push({ ...a, reveal: 1, opacity: a.opacity * s.outgoing });
    return fr;
  }

  // ---- paint -------------------------------------------------------------------------
  let lastFrame = null, hits = [];
  function paint(fr) {
    lastFrame = fr;
    const g = layout(fr.mod);
    svg.attr("width", g.W).attr("height", g.H).attr("viewBox", `0 0 ${g.W} ${g.H}`);
    const x = d3.scaleLog().domain(fr.xDom).range([g.l, g.r]);
    const yDom = yDomPx(fr.yDom, g);
    const y = d3.scaleLog().domain(yDom).range([g.b, g.t]);
    gField.attr("x", g.l).attr("y", g.t).attr("width", g.r - g.l).attr("height", g.b - g.t);

    const xt = logTicks(fr.xDom, g.r - g.l, g.W < 480 ? 52 : 62);
    const yt = logTicks(yDom, g.b - g.t, 36);
    gGridX.style("opacity", fr.xTickAlpha).selectAll("line").data(xt).join("line")
      .attr("x1", (d) => x(d)).attr("x2", (d) => x(d)).attr("y1", g.t).attr("y2", g.b);
    gGridY.style("opacity", fr.tickAlpha).selectAll("line").data(yt).join("line")
      .attr("y1", (d) => y(d)).attr("y2", (d) => y(d)).attr("x1", g.l).attr("x2", g.r);

    gAxX.attr("transform", `translate(0,${g.b})`)
      .call(d3.axisBottom(x).tickValues(xt).tickFormat(fmtCount).tickSize(5).tickSizeOuter(0).tickPadding(6));
    gAxY.attr("transform", `translate(${g.l},0)`)
      .call(d3.axisLeft(y).tickValues(yt).tickFormat(fr.frac ? fmtPct : fmtCount).tickSize(5).tickSizeOuter(0).tickPadding(6));
    gAxX.selectAll(".tick").style("opacity", fr.xTickAlpha);
    gAxY.selectAll(".tick").style("opacity", fr.tickAlpha);

    labX.attr("x", (g.l + g.r) / 2).attr("y", g.H - 8).text("Model Size (MLP Neurons)");
    const yName = fr.frac ? "Fraction of Rosetta Neurons" : fr.k > 1 ? "# Matched Neuron Pairs" : "# Rosetta Neurons";
    labY.attr("transform", `translate(${g.W < 480 ? 18 : g.l - 56},${(g.t + g.b) / 2}) rotate(-90)`)
      .text(g.W < 480 && fr.frac ? "Fraction Rosetta" : yName);

    // series
    hits = [];
    const yMin = fr.yDom[0];
    const gs = gSeries.selectAll("g.sl-s").data(fr.series.filter((d) => d.opacity > 0.001), (d) => d.key)
      .join((en) => {
        const o = en.append("g").attr("class", "sl-s");
        const inner = o.append("g").attr("class", "sl-in");
        inner.append("path").attr("class", "sl-line");
        inner.append("g").attr("class", "sl-errs");
        inner.append("g").attr("class", "sl-pts");
        return o;
      });
    gs.classed("is-dimmed", (d) => hl && d.key !== hl && !(hl === FOCUS[fr.mod] && d.key === "ghost"));
    gs.select(".sl-in").attr("opacity", (d) => d.opacity);
    gs.each(function (se) {
      const g0 = d3.select(this);
      const setCls = se.kind === "set" ? `is-set-${se.slot}` : "is-null";
      let penPx;
      const line = g0.select(".sl-line");
      if (se.kind === "set") {
        const xe = logI(se.fit.x0, se.fit.x1, Math.max(1e-4, se.reveal));
        penPx = x(xe);
        line.attr("class", `sl-line viz-fit ${setCls}`)
          .attr("d", se.reveal <= 0 ? null : `M${x(se.fit.x0)},${y(fitY(se.fit, se.fit.x0))}L${penPx},${y(fitY(se.fit, xe))}`);
      } else {
        const xe = logI(se.span[0], se.span[1], se.reveal);
        penPx = x(xe);
        const P = se.pts.map((p) => [x(p.x), y(p.y)]);
        const vis = [];
        for (let i = 0; i < P.length; i++) {
          if (P[i][0] <= penPx) vis.push(P[i]);
          else {
            if (i > 0) { const a = P[i - 1], b = P[i], t = (penPx - a[0]) / (b[0] - a[0]); vis.push([penPx, a[1] + (b[1] - a[1]) * t]); }
            break;
          }
        }
        line.attr("class", `sl-line sl-null-line ${se.nullId === "input_permutation" ? "is-dotted" : ""}`)
          .attr("d", vis.length > 1 ? "M" + vis.map((v) => v.join(",")).join("L") : null);
      }
      const scaleOf = (p) => (se.reveal >= 1 ? 1 : V.easeOutCubic(clamp01((penPx - x(p.x) + 2) / 16)));
      g0.select(".sl-errs").selectAll("line").data(se.kind === "null" ? se.pts : [])
        .join("line").attr("class", "viz-err sl-err")
        .attr("x1", (p) => x(p.x)).attr("x2", (p) => x(p.x))
        .attr("y1", (p) => y(Math.max(p.lo, yMin))).attr("y2", (p) => y(Math.max(p.hi, yMin)))
        .style("opacity", (p) => 0.5 * scaleOf(p));
      const r = V.STROKE.markerR;
      g0.select(".sl-pts").selectAll("path").data(se.pts)
        .join("path")
        .attr("class", se.kind === "set" ? `viz-point ${setCls}` : `sl-null-pt ${se.nullId === "input_permutation" ? "is-hollow" : ""}`)
        .attr("d", V.markerPath(se.shape, se.kind === "set" ? r : r - 0.5))
        .attr("transform", (p) => { const s = scaleOf(p); return `translate(${x(p.x)},${y(p.y)}) scale(${Math.max(0.0001, s)})`; });
      if (se.opacity > 0.5 && !se.ghost) {
        for (const p of se.pts) if (scaleOf(p) > 0.5) hits.push({ se, p, px: x(p.x), py: y(p.y) });
      }
    });

    // names
    const keyMode = g.keyMode;
    const placed = keyMode ? [] : placeLabels(fr.labelScene, g);
    const lg = gLabels.selectAll("g.sl-lab").data(placed, (d) => d.se.key + "|" + d.se.lab.name)
      .join((en) => {
        const o = en.append("g").attr("class", "sl-lab");
        o.append("line").attr("class", "sl-leader");
        o.append("rect").attr("class", "sl-lab-hit");
        o.append("text").attr("class", "viz-name sl-lab-name");
        const t = o.append("text").attr("class", "sl-lab-fit");
        t.append("tspan").attr("class", "sl-c");
        t.append("tspan").attr("class", "sl-x").text("x");
        t.append("tspan").attr("class", "sl-exp");
        o.on("mouseenter", (ev, d) => setHl(d.se.key)).on("mouseleave", () => setHl(null));
        return o;
      });
    lg.style("opacity", (d) => fr.labelAlpha[d.se.key] ?? 0)
      .classed("is-dimmed", (d) => hl && d.se.key !== hl)
      .style("pointer-events", (d) => ((fr.labelAlpha[d.se.key] ?? 0) > 0.5 ? null : "none"));
    lg.select(".sl-leader")
      .attr("class", (d) => `sl-leader ${d.se.kind === "set" ? "is-set-" + d.se.slot : "is-null"}`)
      .style("display", (d) => (d.leader ? null : "none"))
      .attr("x1", (d) => (d.leader ? d.leader[0] : 0)).attr("y1", (d) => (d.leader ? d.leader[1] : 0))
      .attr("x2", (d) => (d.leader ? d.leader[2] : 0)).attr("y2", (d) => (d.leader ? d.leader[3] : 0));
    lg.select(".sl-lab-hit").attr("x", (d) => d.x - 3).attr("y", (d) => d.y - 2).attr("width", (d) => d.w + 6).attr("height", (d) => d.h + 4);
    lg.select(".sl-lab-name")
      .attr("class", (d) => `viz-name sl-lab-name ${d.se.kind === "set" ? "is-set-" + d.se.slot : "is-null"}`)
      .attr("x", (d) => d.x).attr("y", (d) => d.y + 16).text((d) => d.se.lab.name);
    const ft = lg.select(".sl-lab-fit")
      .attr("class", (d) => `sl-lab-fit ${d.se.kind === "set" ? "is-set-" + d.se.slot : ""}`)
      .attr("x", (d) => d.x).attr("y", (d) => d.y + 37)
      .style("display", (d) => (d.se.kind === "set" ? null : "none"));
    ft.select(".sl-c").text((d) => (d.se.kind === "set" ? fmtC(d.se.lab.c) + " " : ""));
    ft.select(".sl-exp").attr("dy", -7).text((d) => (d.se.kind === "set" ? fmtAlpha(d.se.lab.a) : ""));

    renderKey(fr, keyMode);
    if (focusIdx >= 0) showHit(hits[Math.min(focusIdx, hits.length - 1)], true);
  }

  // ---- key below the plot (narrow screens) ----------------------------------------
  function renderKey(fr, keyMode) {
    keyList.style("display", keyMode ? null : "none");
    if (!keyMode) return;
    // Every drawn set keeps its row (the ones that step back at top-k > 1 dim with their lines), so the
    // key is sized by its content and only grows when the reader turns a control on.
    const items = fr.labelScene.series.filter((s) => !s.ghost && s.opacity > 0);
    const li = keyList.selectAll("li").data(items, (d) => d.key + "|" + d.lab.name).join((en) => {
      const o = en.append("li");
      const sw = o.append("svg").attr("class", "sl-key-sw").attr("width", 28).attr("height", 14).attr("aria-hidden", "true");
      sw.append("line").attr("x1", 1).attr("x2", 27).attr("y1", 7).attr("y2", 7);
      sw.append("path").attr("transform", "translate(14,7)");
      o.append("span").attr("class", "sl-key-name");
      o.append("span").attr("class", "sl-key-fit");
      o.on("mouseenter", (ev, d) => setHl(d.key)).on("mouseleave", () => setHl(null));
      return o;
    });
    li.style("opacity", (d) => (fr.labelAlpha[d.key] ?? 0) * (d.opacity >= 1 ? 1 : 0.35))
      .classed("is-dimmed", (d) => hl && d.key !== hl);
    li.select("line").attr("class", (d) => (d.kind === "set" ? `viz-fit is-set-${d.slot}` : `sl-null-line ${d.nullId === "input_permutation" ? "is-dotted" : ""}`));
    li.select("path").attr("d", (d) => V.markerPath(d.shape, 4))
      .attr("class", (d) => (d.kind === "set" ? `viz-point is-set-${d.slot}` : `sl-null-pt ${d.nullId === "input_permutation" ? "is-hollow" : ""}`));
    li.select(".sl-key-name").attr("class", (d) => `sl-key-name ${d.kind === "set" ? "sl-t-set-" + d.slot : "viz-t-null"}`).text((d) => d.lab.name);
    li.select(".sl-key-fit").attr("class", (d) => `sl-key-fit ${d.kind === "set" ? "sl-t-set-" + d.slot : ""}`)
      .html((d) => (d.kind === "set" ? `${fmtC(d.lab.c)}&thinsp;<i>x</i><sup>${fmtAlpha(d.lab.a)}</sup>` : ""));
  }

  function setHl(key) {
    if (hl === key) return;
    hl = key;
    if (lastFrame) paint(lastFrame);
  }

  // ---- tooltip + keyboard ---------------------------------------------------------------
  let focusIdx = -1;
  function tipHTML(h) {
    const { se, p } = h;
    const el = document.createElement("div");
    const add = (txt, cls) => { const d = document.createElement("div"); if (cls) d.className = cls; d.textContent = txt; el.appendChild(d); return d; };
    if (se.kind === "set") {
      const b = add(p.models.join("  ·  "));
      b.style.fontWeight = 400;
      b.className = `sl-t-set-${se.slot}`;
    } else {
      const b = add(`${se.nd.title}, ${se.nd.n}`);
      b.style.fontWeight = 400;
      add(`${p.y.toFixed(1)} ± ${p.half.toFixed(1)} matches (95% CI)`);
      add(`at ${fmtInt(p.x)} MLP neurons`);
    }
    return el;
  }
  /** The focused point as one spoken sentence (what the tooltip shows). */
  function hitText(h) {
    const { se, p } = h;
    if (se.kind === "set") {
      const what = p.approx ? `about ${fmtInt(sig3(p.R))} matched pairs under mutual top-${p.k}` : `${fmtInt(p.R)} Rosetta Neurons`;
      return `${se.lab.name}, ${p.models.join(" and ")}: ${what}, at ${fmtInt(p.x)} MLP neurons${p.models.length > 1 ? " (mean)" : ""}.`;
    }
    return `${se.nd.title}, ${se.nd.n}: ${p.y.toFixed(1)} plus or minus ${p.half.toFixed(1)} matches (95% CI), at ${fmtInt(p.x)} MLP neurons.`;
  }
  function showHit(h, fromKey) {
    if (!h) { hideTip(); return; }
    tip.selectAll("*").remove();
    tip.node().appendChild(tipHTML(h));
    tip.classed("is-on", true);
    const W = plotWrap.node().clientWidth;
    const tw = tip.node().offsetWidth, th = tip.node().offsetHeight;
    let left = h.px + 14, top = h.py - th - 10;
    if (left + tw > W - 2) left = h.px - tw - 14;
    if (top < 0) top = h.py + 14;
    tip.style("left", `${Math.max(0, left)}px`).style("top", `${top}px`);
    ring.attr("cx", h.px).attr("cy", h.py).style("opacity", 1)
      .attr("class", `sl-ring ${fromKey ? "is-key" : ""}`);
  }
  function hideTip() { tip.classed("is-on", false); ring.style("opacity", 0); }

  svg.on("pointermove", (ev) => {
    const [mx, my] = d3.pointer(ev);
    let best = null, bd = 30 * 30;
    for (const h of hits) { const d = (h.px - mx) ** 2 + (h.py - my) ** 2; if (d < bd) { bd = d; best = h; } }
    focusIdx = -1;
    if (best) showHit(best, false); else hideTip();
  }).on("pointerleave", () => { if (focusIdx < 0) hideTip(); });
  svg.on("keydown", (ev) => {
    if (!hits.length) return;
    const ordered = hits;   // series order, then x
    if (ev.key === "ArrowRight" || ev.key === "ArrowDown") focusIdx = (focusIdx + 1) % ordered.length;
    else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") focusIdx = (focusIdx - 1 + ordered.length) % ordered.length;
    else if (ev.key === "Escape") { focusIdx = -1; hideTip(); return; }
    else return;
    ev.preventDefault();
    showHit(ordered[focusIdx], true);
    live.text(hitText(ordered[focusIdx]));
  });
  svg.on("blur", () => { focusIdx = -1; hideTip(); });

  // ---- transitions ---------------------------------------------------------------------
  let cur = buildScene(st);       // the scene shown (or being animated towards)
  let cancel = () => {};
  let drawn = false;

  function play(ms, frameAt, onDone) {
    cancel();
    cancel = ctx.animate(ms, (t) => paint(frameAt(t)), { ease: (t) => t, onDone });
  }

  function drawIn() {
    const sc = cur, n = sc.series.length;
    const stag = 200, draw = 1250, total = draw + (n - 1) * stag + LABEL_FADE;
    play(total, (t) => drawInFrame(sc, t, total, stag, draw), () => { drawn = true; paint(staticFrame(sc)); });
  }

  function go(next, speed = 0.85) {        // speed: share of STAGED_RESCALE_MS a same-modality morph takes
    const A = cur, B = buildScene(next);
    Object.assign(st, next);
    syncControls();
    announce(B);
    cur = B;
    focusIdx = -1; hideTip();
    if (!drawn) { paint(drawInFrame(B, 0, 1, 0, 1)); return; }   // before first view: stay blank, draw-in will run
    if (A.mod !== B.mod) {
      play(260, (t) => staticFrame(A, 1 - V.easeOutCubic(t)), () => drawIn());
    } else {
      play(V.STAGED_RESCALE_MS * speed, (t) => morphFrame(A, B, t), () => paint(staticFrame(B)));
    }
  }

  // ---- controls wiring --------------------------------------------------------------------
  segMod.selectAll("button").on("click", (ev, d) => { if (d.v !== st.mod) go({ ...st, mod: d.v }); });
  segView.selectAll("button").on("click", (ev, d) => { if (d.v !== st.view) go({ ...st, view: d.v }); });
  segK.selectAll("button").on("click", (ev, d) => { if (d.v !== st.k && st.view === "count") go({ ...st, k: d.v }); });
  nullBtns.on("click", (ev, d) => {
    if (st.view !== "count" || st.k !== 1) return;
    go({ ...st, nulls: { ...st.nulls, [d.id]: !st.nulls[d.id] } }, 0.55);   // null toggles morph a bit faster
  });

  function syncControls() {
    segMod.selectAll("button").attr("aria-pressed", (d) => String(d.v === st.mod));
    segView.selectAll("button").attr("aria-pressed", (d) => String(d.v === st.view));
    const frac = st.view === "frac";
    const focusName = DATA[st.mod].curves.find((c) => c.key === FOCUS[st.mod]).name;
    segK.attr("aria-label", `Mutual top-k matching for ${focusName}`);
    segK.selectAll("button").attr("aria-pressed", (d) => String(d.v === st.k)).property("disabled", frac);
    kWrap.classed("is-disabled", frac);
    const nullsOff = frac || st.k !== 1;
    nWrap.classed("is-disabled", nullsOff);
    nullBtns.attr("aria-pressed", (d) => String(!!st.nulls[d.id])).property("disabled", nullsOff)
      .attr("aria-description", frac ? "Count view only" : st.k !== 1 ? "Controls were run with top-1 matching only" : null);
  }

  function announce(sc, speak = true) {
    const sets = sc.series.filter((s) => s.kind === "set" && s.opacity >= 1);
    const al = sets.map((s) => s.lab.a);
    const what = sc.frac ? "fraction of neurons that are Rosetta Neurons" : sc.k > 1 ? `matched pairs under mutual top-${sc.k}` : "number of Rosetta Neurons";
    let msg = `${MOD_NAME[sc.mod]} models, ${what} versus model size. `;
    msg += sets.length === 1
      ? `${sets[0].lab.name}: ${fmtC(sets[0].lab.c)} times x to the power ${fmtAlpha(sets[0].lab.a)}.`
      : `${sets.length} power-law fits, exponents ${fmtAlpha(d3.min(al))} to ${fmtAlpha(d3.max(al))}.`;
    const nn = sc.series.filter((s) => s.kind === "null").map((s) => s.nd.title.toLowerCase());
    if (nn.length) msg += ` Showing ${nn.join(" and ")}: flat, near the bottom.`;
    if (speak) live.text(msg);
    desc.text(`${msg} Use the left and right arrow keys to hear each data point.`);
  }

  // ---- go ----------------------------------------------------------------------------------
  syncControls();
  announce(cur, false);             // fills the plot's description; nothing is spoken on load
  paint(drawInFrame(cur, 0, 1, 0, 1));
  stage.style.minHeight = "";      // the placeholder's reserved height is no longer needed once drawn
  ctx.onVisible(() => drawIn(), { threshold: 0.35 });

  function render() {
    placeCache.clear();
    computeRight();
    if (lastFrame) paint(lastFrame);
  }
  return { render, fitCheck: fitReport };
}
