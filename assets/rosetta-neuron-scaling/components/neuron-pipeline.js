/**
 * neuron-pipeline: what a "neuron" is and how two models' neurons are compared,
 * as a four-step animation (after the paper's method schematic).
 *
 *   1. Embed:    an input (2x2 image patches, or four text tokens) becomes T = 4
 *                patch / token embeddings h^(0) in R^{T x d}.
 *   2. Layer:    one transformer layer on the residual stream: attention, then
 *                the MLP (W_in -> hidden activations in R^{T x C} -> W_out).
 *   3. Neuron:   one hidden channel c of layer l is a neuron: one scalar activation per
 *                token (bar chart).
 *   4. Compare:  a second model reads the same input; every neuron of A is
 *                correlated with every neuron of B. B's highlight sweeps its
 *                neurons with the running Pearson r and settles on the best.
 *
 * ILLUSTRATIVE: every activation value, colour and r shown here is made up to
 * show the procedure (the caption says so). The r values ARE the Pearson
 * correlations of the drawn 4-token profiles, computed below, so the picture
 * is self-consistent. Figure 4 (matching-explainer) then shows alignment and
 * the mutual-best-match rule on real data.
 */

export const css = true;

const NS = "http://www.w3.org/2000/svg";
const T = 4, D = 2, C = 5;
const TOKENS = ["the", "tree", "and", "sun"];
// viridis-like ramp for activation cells (dark -> bright)
const RAMP = ["#46327e", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"];
const HL_A = 1;                                   // highlighted neuron c in model A
const PROFILE_A = [0.12, 0.95, 0.08, 0.66];       // its activation per token (illustrative)
// model B: one profile per hidden channel; channel 2 tracks A's neuron
const PROFILES_B = [
  [0.40, 0.52, 0.45, 0.18],   // r = -0.02
  [0.30, 0.42, 0.10, 0.18],   // r =  0.61
  [0.08, 0.88, 0.18, 0.72],   // r =  0.98  <- best match
  [0.70, 0.66, 0.60, 0.74],   // r =  0.34
  [0.22, 0.30, 0.18, 0.70],   // r =  0.51
];
const HOLD_MS = [0, 1700, 1700, 2200];
const SPEED = 0.65;   // scales the staggered reveal delays (lower = faster)

function pearson(a, b) {
  const n = a.length, ma = a.reduce((s, x) => s + x, 0) / n, mb = b.reduce((s, x) => s + x, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb);
}
function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// continuous viridis-like colour: linear interpolation through RAMP
const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const RAMP_RGB = RAMP.map(hex2rgb);
const rampColor = (v) => {
  const x = Math.max(0, Math.min(1, v)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x)), f = x - i;
  const a = RAMP_RGB[i], b = RAMP_RGB[i + 1];
  return `rgb(${a.map((u, k) => Math.round(u + (b[k] - u) * f)).join(",")})`;
};

export default async function mount(stage, ctx) {
  // labels are measured when placed, so wait for the web fonts
  if (document.fonts && document.fonts.ready) { try { await document.fonts.ready; } catch (e) { /* ignore */ } }
  // ---- values (illustrative, seeded) ----------------------------------------
  const r = rng(11);
  const embA = Array.from({ length: T }, () => Array.from({ length: D }, () => r()));
  const embB = Array.from({ length: T }, () => Array.from({ length: D }, () => r()));
  const actA = Array.from({ length: T }, (_, t) => Array.from({ length: C }, (_, c) => (c === HL_A ? PROFILE_A[t] : r())));
  const actB = Array.from({ length: T }, (_, t) => Array.from({ length: C }, (_, c) => PROFILES_B[c][t]));
  const rB = PROFILES_B.map((p) => pearson(PROFILE_A, p));
  const BEST = rB.indexOf(Math.max(...rB));

  // ---- DOM shell (controls, svg) ---------------------------------------------
  stage.classList.add("np-root");
  const controls = document.createElement("div");
  controls.className = "viz-controls np-controls";
  const seg = document.createElement("div");
  seg.className = "viz-seg np-seg";
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Step");
  const NAMES = ["Tokenize Input", "Forward Pass", "Collect Activations", "Compare"];
  const stepBtns = NAMES.map((n, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<span class="np-num">${i + 1}</span><span class="np-name"> ${n}</span>`;
    b.setAttribute("aria-label", `Step ${i + 1}: ${n}`);
    b.addEventListener("click", () => go(i + 1));
    seg.appendChild(b);
    return b;
  });
  const nav = document.createElement("div");
  nav.className = "np-nav";
  const ICON_PREV = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M10 3 5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  const ICON_NEXT = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 3l5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  const prevBtn = document.createElement("button");
  prevBtn.type = "button"; prevBtn.className = "viz-btn np-icon"; prevBtn.setAttribute("aria-label", "Previous step"); prevBtn.innerHTML = ICON_PREV;
  const nextBtn = document.createElement("button");
  nextBtn.type = "button"; nextBtn.className = "viz-btn np-icon";
  const replayBtn = document.createElement("button");
  replayBtn.type = "button"; replayBtn.className = "viz-btn np-replay"; replayBtn.setAttribute("aria-label", "Replay the animation");
  replayBtn.innerHTML = `<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M12.6 1.6v3.1H9.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg><span>Replay</span>`;
  nav.append(prevBtn, nextBtn, replayBtn);
  controls.append(seg, nav);

  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("class", "np-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-live", "polite");
  stage.append(controls, svg);

  // ---- state --------------------------------------------------------------
  let step = ctx.static ? Math.max(1, Math.min(4, +ctx.opts.step || 4)) : 1;
  let sweepTimers = [], holdTimer = 0, autoplaying = false, vbTween = 0;
  let S = null;            // scene handles from render()
  let sweepC = BEST;       // B's currently highlighted channel

  const el = (parent, tag, attrs = {}, cls) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
    if (cls) e.setAttribute("class", cls);
    parent.appendChild(e);
    return e;
  };
  const pts = (arr) => arr.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  const add = (p, q, k = 1) => [p[0] + k * q[0], p[1] + k * q[1]];
  const sub = (p, q) => [p[0] - q[0], p[1] - q[1]];
  // visibility helpers: data-s = first step shown, data-only = only that step
  const from = (e, s, delay = 0) => { e.dataset.s = s; if (delay) e.dataset.d = delay; e.classList.add("np-el"); return e; };
  const only = (e, s) => { e.dataset.only = s; e.classList.add("np-el"); return e; };

  // ==========================================================================
  function render() {
    const W = Math.max(300, ctx.width());
    const narrow = W < 640;
    const VW = narrow ? 720 : 980;
    const fs = narrow ? 1.55 : 1;                 // text scale (keeps labels legible when scaled down)
    svg.replaceChildren();
    const uid = ctx.uid("arr");
    const defs = el(svg, "defs");
    const mk = (id, cls) => {
      const m = el(defs, "marker", { id, viewBox: "0 0 10 10", refX: 8.5, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
      el(m, "path", { d: "M0,0 L10,5 L0,10 z" }, cls);
    };
    mk(`${uid}-k`, "np-head");
    mk(`${uid}-r`, "np-head-red");
    {
      const m = el(defs, "marker", { id: `${uid}-g`, viewBox: "0 0 10 10", refX: 2, refY: 5, markerWidth: 22, markerHeight: 26, markerUnits: "userSpaceOnUse", orient: "auto" });
      el(m, "path", { d: "M0,0 L10,5 L0,10 z" }, "np-head-grey");
    }
    {
      const m = el(defs, "marker", { id: `${uid}-a`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, markerUnits: "userSpaceOnUse", orient: "auto" });
      el(m, "path", { d: "M0,1 L10,5 L0,9 z" }, "np-head-axis");
    }
    const arrowK = `url(#${uid}-k)`, arrowR = `url(#${uid}-r)`, arrowG = `url(#${uid}-g)`, arrowA = `url(#${uid}-a)`;

    // layout: wide = input at left, models to the right; narrow = input on top
    const MX = narrow ? -250 : 0;                  // model block x offset
    const IN_H = narrow ? 150 : 0;                 // input band height (narrow)
    const LA = 170 + IN_H, LB = 420 + IN_H;        // residual line y of model A / B
    const H3 = narrow ? 350 + IN_H - 20 : 340, H4 = narrow ? 560 + IN_H : 540;

    const T_ = (parent, x, y, s, attrs = {}, cls = "np-t") => {
      const e = el(parent, "text", { x, y, ...attrs }, cls);
      e.textContent = s;
      e.style.fontSize = `${(attrs.size || 14) * fs}px`;
      e.removeAttribute("size");
      return e;
    };
    const mathW = (parent, x, y, sub, size = narrow ? 12 : 19) => {   // phone text is scaled 1.55x; keep it inside the trapezoid   // W_in / W_out label
      const e = el(parent, "text", { x, y, "text-anchor": "middle" }, "np-math");
      e.style.fontSize = `${size * fs}px`;
      e.textContent = "W";
      const s = el(e, "tspan", { "baseline-shift": "sub", dx: 0.5 }, "np-sub");
      s.style.fontSize = `${size * fs * 0.62}px`;
      s.textContent = sub;
      return e;
    };

    // ---------------- input ----------------
    const gIn = from(el(svg, "g", {}, "np-input"), 1);
    // One picture (a tall tree, the sun, a mountain) cut into a 2x2 grid of
    // patches: the scene is continuous, each patch shows its quarter, and the
    // quarters are spread apart by a gap (as patch embeddings see an image).
    const clipBase = ctx.uid("patch");
    const scene = (parent) => {
      el(parent, "rect", { width: 132, height: 132 }, "np-sky");
      // sun, top-right quarter
      for (let k = 0; k < 12; k++) {
        const a = (k / 12) * 2 * Math.PI;
        el(parent, "line", { x1: 99 + 15 * Math.cos(a), y1: 33 + 15 * Math.sin(a), x2: 99 + 22 * Math.cos(a), y2: 33 + 22 * Math.sin(a) }, "np-ray");
      }
      el(parent, "circle", { cx: 99, cy: 33, r: 11 }, "np-sun");
      // mountain, bottom-right quarter; its left slope runs into the bottom-left quarter
      el(parent, "polygon", { points: "52,132 100,74 140,132" }, "np-rock");
      el(parent, "polygon", { points: "100,74 89,88 96,85 100,90 105,84 110,88" }, "np-snow");
      // one tall tree down the left column: crown in the top quarter, lower tiers and trunk below
      el(parent, "rect", { x: 29, y: 108, width: 9, height: 26 }, "np-trunk");
      el(parent, "polygon", { points: "33,58 62,110 4,110" }, "np-leaf");
      el(parent, "polygon", { points: "33,32 56,76 10,76" }, "np-leaf");
      el(parent, "polygon", { points: "33,8 50,42 16,42" }, "np-leaf");
    };
    const patchGrid = (x, y, S, gap) => {
      const k = S / 66;
      [[0, 0], [1, 0], [0, 1], [1, 1]].forEach(([c, r]) => {
        const id = `${clipBase}-${c}${r}`;
        const cp = el(defs, "clipPath", { id });
        el(cp, "rect", { x: c * 66, y: r * 66, width: 66, height: 66 });
        const g = el(gIn, "g", { transform: `translate(${x + c * gap},${y + r * gap}) scale(${k})` });
        const inner = el(g, "g", { "clip-path": `url(#${id})` });
        scene(inner);
      });
    };
    let arrowIn;
    if (!narrow) {
      T_(gIn, 115, 84, "Input", { "text-anchor": "middle", size: 16 }, "np-t np-strong np-muted");
      patchGrid(44, 100, 66, 8);
      T_(gIn, 117, 284, "or", { "text-anchor": "middle", size: 24 });
      const ws = TOKENS.map((tk) => 12 + tk.length * 10.2), gapC = 5;
      let x = 117 - (ws.reduce((a, b) => a + b, 0) + gapC * (TOKENS.length - 1)) / 2;   // centred under the patches
      TOKENS.forEach((tk, i) => {
        const w = ws[i];
        el(gIn, "rect", { x, y: 300, width: w, height: 28, rx: 8 }, "np-chip");
        T_(gIn, x + w / 2, 320, tk, { "text-anchor": "middle", size: 16 }, "np-t np-mono");
        x += w + gapC;
      });
      el(gIn, "line", { x1: 236, y1: 70, x2: 236, y2: 500 }, "np-divider");
      arrowIn = [[244, LA - 47], [264, LA - 47]];   // lower half of the first cell, clear of the channel label
    } else {
      T_(gIn, 20, 30, "Input", { size: 16 }, "np-t np-strong np-muted");
      patchGrid(20, 44, 46, 4);
      T_(gIn, 160, 104, "or", { "text-anchor": "middle", size: 18 });
      let x = 200;
      TOKENS.forEach((tk) => {
        const w = (14 + tk.length * 9.2) * fs * 0.8;
        el(gIn, "rect", { x, y: 82, width: w, height: 30, rx: 8 }, "np-chip");
        T_(gIn, x + w / 2, 103, tk, { "text-anchor": "middle", size: 14 }, "np-t np-mono");
        x += w + 7;
      });
      arrowIn = [[22, 150], [22, LA - 70]];
    }
    from(el(svg, "line", { x1: arrowIn[0][0], y1: arrowIn[0][1], x2: arrowIn[1][0], y2: arrowIn[1][1], "marker-end": arrowG }, "np-in-arrow"), 1);

    // ---------------- one model row ----------------
    function modelRow(L, emb, act, hl, which) {
      const g = el(svg, "g", {}, `np-model np-model-${which}`);
      const X = (x) => x + MX;
      const sB = which === "B" ? 4 : 1;   // model B appears whole at step 4

      // embeddings: the same cell shape as the hidden activations below
      // (top edge (18,8), height 20, channel step (12,-12)), scaled 1.2x;
      // tokens are spaced along the cells' own top-edge direction
      const KE = 1.2, CW = [18 * KE, 8 * KE], CHt = 20 * KE;
      const E0 = [X(306), L - 70];
      const ut = [34, 34 * 8 / 18], ue = [12 * KE, -12 * KE];
      const cellE = (p) => [p, add(p, CW), add(add(p, CW), [0, CHt]), add(p, [0, CHt])];
      for (let t = 0; t < T; t++) {
        for (let ch = D - 1; ch >= 0; ch--) {
          const p = add(add(E0, ut, t), ue, ch);
          const c = el(g, "polygon", { points: pts(cellE(p)) }, "np-cell np-emb");
          c.style.fill = rampColor(emb[t][ch]);
          from(c, sB, which === "A" ? 120 + t * 140 + ch * 50 : 0);
        }
      }
      if (!narrow) {
        // Axis guides, computed from the stack itself. Each dashed guide runs
        // parallel to the edge it labels at a fixed gap G, spans that edge,
        // and its label is centred on the edge's midpoint, outside the guide.
        const deg = (v) => (Math.atan2(v[1], v[0]) * 180) / Math.PI;
        const unit = (v) => { const n = Math.hypot(v[0], v[1]); return [v[0] / n, v[1] / n]; };
        const G = 8, GLYPH = 9;                       // gap; cap height of 12px text
        const dly = which === "A" ? 650 : 0;
        const guide = (p0, p1, nrm, labelAway, text, nudge = [0, 0]) => {   // nudge = [along, outward] px
          const q0 = add(p0, nrm, G), q1 = add(p1, nrm, G);
          from(el(g, "line", { x1: q0[0], y1: q0[1], x2: q1[0], y2: q1[1], "marker-end": arrowA }, "np-axis-line"), sB, dly);
          const mid = [(q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2];
          // text "up" points to nrm when labelAway; otherwise the baseline must
          // clear the glyph height on the far side of the guide
          const ang = deg(sub(p1, p0)), dir = unit(sub(p1, p0));
          const lp = add(add(mid, nrm, (labelAway ? 5 : 5 + GLYPH) + nudge[1]), dir, nudge[0]);
          // measure the rendered label and start it half its length before the
          // midpoint, so its visual centre sits exactly on the guide's centre
          const t = T_(g, 0, 0, text, { size: 12 }, "np-t np-axis");
          const half = (t.getComputedTextLength() || 0) / 2;
          const st = add(lp, dir, -half);
          t.setAttribute("x", st[0]); t.setAttribute("y", st[1]);
          t.setAttribute("transform", `rotate(${ang} ${st[0]} ${st[1]})`);
          from(t, sB, dly);
        };
        // sequence: the front row's bottom edge, first token to last
        const sA = add(E0, [0, CHt]), sZ = add(add(add(E0, ut, T - 1), CW), [0, CHt]);
        const dS = unit(sub(sZ, sA));
        guide(sA, sZ, [-dS[1], dS[0]], false, "Sequence dim", [-12, -1.5]);   // a touch up and to the left; normal points down-left
        // channel: the stack's top-left edge, front channel to back channel
        const cA = add(E0, ue, -0.45), cZ = add(E0, ue, D - 1 + 0.45);   // symmetric about the channel span's middle
        const dC = unit(ue);
        guide(cA, cZ, [dC[1], -dC[0]], true, "Channel dim");             // normal pointing up-left
        if (which === "A") {
          const bx = (Math.min(E0[0], cA[0]) + sZ[0] + (D - 1) * ue[0]) / 2;   // stack's horizontal centre
          const top = E0[1] + (D - 1) * ue[1] - 44;
          from(T_(g, bx, top - 20, "Patch / Token", { "text-anchor": "middle", size: 16 }, "np-t np-strong np-muted"), 1);
          from(T_(g, bx, top, "Embeddings", { "text-anchor": "middle", size: 16 }, "np-t np-strong np-muted"), 1);
        }
      }
      const lab = T_(g, X(306), L + 58, `Model ${which}`, { size: 22 }, "np-t np-strong");
      from(lab, 4);

      // residual stream
      const sL = which === "A" ? 2 : 4;
      const line = el(g, "line", { x1: X(476), y1: L, x2: X(968), y2: L, "marker-end": arrowK }, "np-res");
      from(line, sL);   // step 2 reveals plainly, left to right: line + attention, W_in, activations, W_out
      // attention with its skip connection
      const att = el(g, "g");
      el(att, "path", { d: `M${X(498)},${L} V${L - 46} H${X(518)}`, fill: "none" }, "np-wire");
      el(att, "path", { d: `M${X(612)},${L - 46} H${X(632)} V${L - 3}`, fill: "none", "marker-end": arrowK }, "np-wire");
      el(att, "rect", { x: X(518), y: L - 64, width: 94, height: 36, rx: 9 }, "np-att");
      T_(att, X(565), L - 40, "Attention", { "text-anchor": "middle", size: narrow ? 12.5 : 18 });   // phone text is scaled 1.55x; keep it inside the box
      from(att, sL);
      // MLP: W_in, hidden activations, W_out
      const mlpIn = el(g, "g");
      el(mlpIn, "path", { d: `M${X(646)},${L} V${L - 46} H${X(658)}`, fill: "none" }, "np-wire");
      el(mlpIn, "polygon", { points: pts([[X(658), L - 62], [X(698), L - 84], [X(698), L - 8], [X(658), L - 30]]) }, "np-w");
      mathW(mlpIn, X(679), L - 40, "in");
      from(mlpIn, sL, which === "A" ? 350 : 0);
      const mlpOut = el(g, "g");
      el(mlpOut, "polygon", { points: pts([[X(858), L - 84], [X(898), L - 62], [X(898), L - 30], [X(858), L - 8]]) }, "np-w");
      mathW(mlpOut, X(877), L - 40, "out");
      el(mlpOut, "path", { d: `M${X(898)},${L - 46} H${X(914)} V${L - 3}`, fill: "none", "marker-end": arrowK }, "np-wire");
      T_(mlpOut, X(944), L - 40, "• • •", { "text-anchor": "middle", size: 18 });
      from(mlpOut, sL, which === "A" ? 1050 : 0);

      // hidden activations: tokens along (24,11), channels along (12,-12)
      const H0 = [X(712), L - 96];
      const uh = [24, 11], vh = [12, -12];
      const cellH = (p) => [p, add(p, [18, 8]), add(p, [18, 28]), add(p, [0, 20])];
      const cells = [];
      for (let c = C - 1; c >= 0; c--) {
        for (let t = 0; t < T; t++) {
          const p = add(add(H0, uh, t), vh, c);
          const e = el(g, "polygon", { points: pts(cellH(p)) }, "np-cell np-hid");
          e.style.fill = rampColor(act[t][c]);
          e.dataset.c = c;
          from(e, sL, which === "A" ? 700 : 0);
          cells.push(e);
        }
      }
      const strip = (c) => {
        const P0 = add(H0, vh, c);
        return pts([add(P0, [-4, -5]), add(P0, [3 * uh[0] + 22, 3 * uh[1] + 6]), add(P0, [3 * uh[0] + 22, 3 * uh[1] + 32]), add(P0, [-4, 24])]);
      };
      const hlBox = el(g, "polygon", { points: strip(hl) }, "np-hl");
      from(hlBox, which === "A" ? 3 : 4);
      const ang = (Math.atan2(uh[1], uh[0]) * 180) / Math.PI;
      // the label lives in its own group: it is placed once (under channel hl)
      // and moved as a whole with a translate, so its glyphs never re-layout
      const labG = el(g, "g", {}, "np-hl-lab-g");
      const hlLab = T_(labG, 0, 0, which === "A" ? "Layer ℓ, Neuron c" : "Layer ℓ′, Neuron c′", { size: 15 }, "np-t np-red np-hl-lab");
      from(labG, which === "A" ? 3 : 4);
      // centre the label under the red box: on the midpoint of the box's bottom
      // edge, parallel to it, one gap + cap height below (measured text width)
      const hlLen = hlLab.getComputedTextLength() || 0;
      const du = [Math.cos((ang * Math.PI) / 180), Math.sin((ang * Math.PI) / 180)], nd = [-du[1], du[0]];
      {
        const P0 = add(H0, vh, hl);
        const bl = add(P0, [-4, 24]), br = add(P0, [3 * uh[0] + 22, 3 * uh[1] + 32]);
        const m = [(bl[0] + br[0]) / 2, (bl[1] + br[1]) / 2];
        const st = add(add(m, nd, 15), du, -hlLen / 2);
        hlLab.setAttribute("x", st[0]); hlLab.setAttribute("y", st[1]);
        hlLab.setAttribute("transform", `rotate(${ang} ${st[0]} ${st[1]})`);
      }
      // the box for channel c is the box for hl shifted by (c - hl) * vh; move the label the same way
      const placeLab = (c) => labG.setAttribute("transform", `translate(${(c - hl) * vh[0]},${(c - hl) * vh[1]})`);
      const mid = (c) => add(add(H0, vh, c), [1.5 * uh[0] + 9, 1.5 * uh[1] + 14]);
      return { g, cells, hlBox, hlLab, strip, mid, H0, vh, uh, ang, placeLab };
    }

    const A = modelRow(LA, embA, actA, HL_A, "A");

    // ---------------- step 3: the neuron's numbers ----------------
    const gBars = only(el(svg, "g", {}, "np-bars"), 3);
    {
      const x0 = narrow ? 300 : 706 + MX, y0 = LA + 40, bw = narrow ? 44 : 30, gap = narrow ? 30 : 14, bh = 78;
      const yT = y0 + 14, yB = yT + bh, ax = x0 - 10, xEnd = x0 + T * (bw + gap) - gap + 4;
      // title starts over the y-axis label so the longer text stays inside the frame
      T_(gBars, ax - (narrow ? 66 : 48), y0, "Neuron c: one scalar activation per token", { size: 15 }, "np-t np-red");
      // y axis with ticks 0, 0.5, 1 and its label; x axis = baseline under the bars
      el(gBars, "line", { x1: ax, x2: ax, y1: yT - 4, y2: yB }, "np-base");
      el(gBars, "line", { x1: ax, x2: xEnd, y1: yB, y2: yB }, "np-base");
      [0, 0.5, 1].forEach((v) => {
        const y = yB - bh * v;
        el(gBars, "line", { x1: ax - 4, x2: ax, y1: y, y2: y }, "np-base");
        T_(gBars, ax - 7, y + 4.5, v === 0.5 ? "0.5" : String(v), { "text-anchor": "end", size: 13 }, "np-t np-muted np-tick");
      });
      const lx = ax - (narrow ? 56 : 40), ly = (yT + yB) / 2;
      T_(gBars, lx, ly, "Activation", { "text-anchor": "middle", size: 14, transform: `rotate(-90 ${lx} ${ly})` }, "np-t np-muted");
      // colour bar: the activation scale (same viridis ramp as the cells and bars)
      {
        const gid = `${uid}-viridis`;
        const lg = el(defs, "linearGradient", { id: gid, x1: 0, y1: 1, x2: 0, y2: 0 });
        RAMP.forEach((c, i) => el(lg, "stop", { offset: `${(100 * i) / (RAMP.length - 1)}%`, "stop-color": c }));
        const cx = xEnd + (narrow ? 22 : 16);
        el(gBars, "rect", { x: cx, y: yT, width: 10, height: bh, fill: `url(#${gid})` }, "np-cbar");
        T_(gBars, cx + 17, yT + 5, "high", { size: 12 }, "np-t np-muted");
        T_(gBars, cx + 17, yB, "low", { size: 12 }, "np-t np-muted");
      }
      PROFILE_A.forEach((v, t) => {
        const x = x0 + t * (bw + gap);
        const bar = el(gBars, "rect", { x, y: yB - bh * v, width: bw, height: bh * v, rx: 2 }, "np-bar");
        bar.style.fill = rampColor(v);   // same colour as this token's cell in the outlined neuron
        T_(gBars, x + bw / 2, yB + 19, TOKENS[t], { "text-anchor": "middle", size: 15 }, "np-t np-mono");
      });
    }

    // ---------------- step 4: second model + correlation ----------------
    from(el(svg, "line", narrow
      ? { x1: 22, y1: LA + 30, x2: 22, y2: LB - 70, "marker-end": arrowG }
      : { x1: 244, y1: LB - 47, x2: 264, y2: LB - 47, "marker-end": arrowG }, "np-in-arrow"), 4);
    const B = modelRow(LB, embB, actB, BEST, "B");
    let title1 = null, title2 = null;
    if (!narrow) {
      // centred in the free band between model A's residual line and model B's attention box
      const yMid = (LA + (LB - 64)) / 2;
      title1 = from(T_(svg, 476, yMid - 4, "Correlate between all", { size: 23 }, "np-t np-title np-red"), 4);
      title2 = from(T_(svg, 476, yMid + 24, "layer–neuron pairs", { size: 23 }, "np-t np-title np-red"), 4);
    }
    const link = from(el(svg, "path", { fill: "none", "marker-end": arrowR }, "np-link"), 4);
    const rLab = from(T_(svg, 0, 0, "", { size: 15 }, "np-t np-strong np-red"), 4);

    S = { VW, H3, H4, A, B, link, rLab, narrow, title1, title2, rY: (LA + LB) / 2 - 38 };
    setLink(sweepC, false);
    applyVis(true);
    sizeSvg(true);
  }

  // curved red arrow from A's neuron to B's channel c
  // Place B's red box, its label and the arrow at channel position cf (may be
  // fractional while gliding); the readout and highlighted cells follow the
  // integer channel c once the box has arrived.
  function placeAt(cf) {
    const a = S.A.mid(HL_A), b = S.B.mid(cf);
    const bx = Math.max(a[0], b[0]) + 110;
    S.link.setAttribute("d", `M${a[0] + 46},${a[1] + 18} C${bx},${a[1] + 60} ${bx},${b[1] - 70} ${b[0] + 50},${b[1] - 14}`);
    S.B.hlBox.setAttribute("points", S.B.strip(cf));
    S.B.placeLab(cf);
    S.rLab.setAttribute("x", bx - 48);
    S.rLab.setAttribute("text-anchor", "end");
    S.rLab.setAttribute("y", S.rY);
  }
  const lightUp = (c) => S.B.cells.forEach((e) => e.classList.toggle("np-on", +e.dataset.c === c));
  function arrive(c, partial) {
    lightUp(c);
    S.rLab.textContent = `${partial ? "" : "best: "}r = ${rB[c].toFixed(2)}`;
  }
  let curC = BEST, glide = 0;
  function setLink(c, partial = true, animate = false) {
    if (!S) return;
    cancelAnimationFrame(glide);
    const from = curC;
    if (!animate || ctx.reducedMotion || Math.abs(from - c) < 1e-3) {
      curC = c; placeAt(c); arrive(c, partial); return;
    }
    // the target neuron switches on halfway through the glide; with its 0.15s
    // fade it is fully lit just as the box lands on it
    let lit = false;
    const t0 = performance.now(), ms = 260;
    const tick = (now) => {
      const p = Math.min(1, (now - t0) / ms), e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;   // ease in-out
      curC = from + (c - from) * e;
      placeAt(curC);
      if (!lit && p >= 0.5) { lit = true; lightUp(c); }
      if (p < 1) glide = requestAnimationFrame(tick);
      else { curC = c; arrive(c, partial); }
    };
    glide = requestAnimationFrame(tick);
  }
  const add2 = (p, q, k = 1) => [p[0] + k * q[0], p[1] + k * q[1]];

  // apply visibility for the current step
  function applyVis(instant = false) {
    svg.querySelectorAll(".np-el").forEach((e) => {
      const on = e.dataset.only ? +e.dataset.only === step : step >= +e.dataset.s;
      e.style.transitionDelay = !instant && on && e.dataset.d ? `${Math.round(e.dataset.d * SPEED)}ms` : "0ms";
      if (instant) e.style.transition = "none";
      e.classList.toggle("is-on", on);
      if (instant) { void e.getBoundingClientRect(); e.style.transition = ""; }
    });
    stage.classList.toggle("np-focus", step >= 3);
    stage.classList.toggle("np-compare", step >= 4);
    S && S.A.cells.forEach((e) => e.classList.toggle("np-on", +e.dataset.c === HL_A));
  }

  // svg height follows the step (taller once model B is shown)
  function sizeSvg(instant = false) {
    if (!S) return;
    const W = Math.max(300, ctx.width());
    const target = step >= 4 ? S.H4 : S.H3;
    const cur = +(svg.dataset.vh || target);
    cancelAnimationFrame(vbTween);
    const setH = (h) => {
      svg.dataset.vh = h;
      svg.setAttribute("viewBox", `0 0 ${S.VW} ${h}`);
      svg.setAttribute("width", W);
      svg.setAttribute("height", Math.round((W * h) / S.VW));
    };
    if (instant || ctx.reducedMotion || Math.abs(cur - target) < 1) { setH(target); return; }
    const t0 = performance.now(), ms = 420;
    const tick = (now) => {
      const p = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - p, 3);
      setH(cur + (target - cur) * e);
      if (p < 1) vbTween = requestAnimationFrame(tick);
    };
    vbTween = requestAnimationFrame(tick);
  }

  function clearSweep() { sweepTimers.forEach(clearTimeout); sweepTimers = []; }
  function runSweep() {
    clearSweep();
    if (ctx.reducedMotion || ctx.static) { sweepC = BEST; setLink(BEST, false); return; }
    // start on B's first neuron the moment B appears, then step through the
    // rest in order, then settle on the best match
    sweepC = 0; setLink(0, true);
    for (let c = 1; c < C; c++) sweepTimers.push(setTimeout(() => { sweepC = c; setLink(c, true, true); }, 600 + (c - 1) * 420));
    sweepTimers.push(setTimeout(() => { sweepC = BEST; setLink(BEST, false, true); }, 600 + (C - 1) * 420 + 250));
  }

  function syncUI() {
    stepBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(i + 1 === step)));
    prevBtn.disabled = step <= 1;
    nextBtn.disabled = step >= 4;
    nextBtn.setAttribute("aria-label", "Next step");
    nextBtn.innerHTML = ICON_NEXT;
    replayBtn.hidden = !!(ctx.reducedMotion || ctx.static);
    svg.setAttribute("aria-label", [
      "Step 1 of 4. An input, four image patches or the four tokens the, tree, and, sun, becomes four patch or token embeddings, a T by d matrix.",
      "Step 2 of 4. One transformer layer on the residual stream: attention with a skip connection, then an MLP: W in expands each token to C hidden channels, W out projects back.",
      "Step 3 of 4. One hidden channel c of layer l, outlined, is a neuron. Its activations on the four tokens: low on the, high on tree, low on and, fairly high on sun (illustrative).",
      `Step 4 of 4. A second model B reads the same input. Model A's neuron is correlated with every neuron of model B; the best match has r = ${rB[BEST].toFixed(2)} (illustrative values).`,
    ][Math.max(1, step) - 1]);
  }

  function go(k, { auto = false } = {}) {
    k = Math.max(1, Math.min(4, k));
    if (!auto) { autoplaying = false; clearTimeout(holdTimer); }
    const prev = step;
    step = k;
    applyVis(ctx.reducedMotion);
    sizeSvg();
    syncUI();
    if (step === 4 && prev !== 4) runSweep();
    if (step !== 4) { clearSweep(); sweepC = BEST; setLink(BEST, false); }
  }
  function autoplay() {
    autoplaying = true;
    const chain = (k) => {
      go(k, { auto: true });
      if (k >= 4) { autoplaying = false; return; }
      holdTimer = setTimeout(() => { if (autoplaying) chain(k + 1); }, HOLD_MS[k] + (k === 1 ? 600 : 900));
    };
    chain(1);
  }

  prevBtn.addEventListener("click", () => go(step - 1));
  nextBtn.addEventListener("click", () => go(step + 1));
  replayBtn.addEventListener("click", () => {
    autoplaying = false; clearTimeout(holdTimer); clearSweep();
    step = 0; applyVis(true); sizeSvg(true); autoplay();
  });
  stage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { go(step + 1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { go(step - 1); e.preventDefault(); }
  });

  render();
  syncUI();
  stage.style.minHeight = "";
  if (!ctx.static && !ctx.reducedMotion) {
    step = 0; applyVis(true);
    ctx.onVisible(() => autoplay(), { threshold: 0.45 });
  }
  ctx.onMotionPref((reduced) => { if (reduced) { autoplaying = false; clearTimeout(holdTimer); go(Math.max(1, step)); } else syncUI(); });

  return { render: () => { render(); syncUI(); } };
}
