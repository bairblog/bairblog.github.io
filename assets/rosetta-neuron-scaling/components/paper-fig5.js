/**
 * paper-fig5 — the paper's Figure 5 ("Feature-isolation frontiers"), animated.
 *
 * The drawing is the paper figure itself: img/paper-fig5/fig5.svg is rebuilt
 * from the PDF's vector paths (PDF-point coordinates, exact fills, lettering as
 * glyph outlines). The only change is
 * the header "Vanishing isolation". At rest the page shows that
 * SVG untouched; the animation only moves its own elements and always returns
 * to the paper state.
 *
 * 1. Build-up on first view: axes, importance bars, isolation bars, threshold,
 *    regions + frontiers, legend, arrows.
 * 2. Model-scale beat: r_tau(N) and r_0(N) slide one bar along their short
 *    Theta(N^{1/beta}) arrows, A(N) slides far along its long Omega(N) arrow.
 *    Isolation follows s*(r; N) = s*(r / lambda; N0): the profile stretches in
 *    rank with the frontiers, so bar 6 crosses the threshold and bar 11 gets a
 *    small isolation bar. Then it eases back to the paper state.
 * Controls: Replay, and a Smaller / Larger model-scale toggle.
 */

export const css = true;

const NS = "http://www.w3.org/2000/svg";

// Illustrative concepts for each importance rank (hover/tap a bar): common and
// simple at the head, rarer and more intricate down the tail. Schematic only.
const CONCEPTS = [
  "Sentence endings", "Plural nouns", "Numbers", "Days of the week", "Past-tense verbs",
  "Quoted dialogue", "Cooking instructions", "Sports scores", "Chemical formulas",
  "Python list comprehensions", "Sarcasm", "Chess notation", "Rhyming couplets",
  "Variables named temp2_final_v3", "Off-by-one errors in code",
  "\u201cClearly\u201d right before the hardest step of a proof",
  "Code comments apologizing to future maintainers",
  "Proofs left as an exercise to the reader", "Regexes that parse HTML",
];
const REGIONS = [
  { name: "Rosetta detectable", color: "#1da23f" },
  { name: "Partially isolated", color: "#e07a14" },
  { name: "Vanishing isolation", color: "#b5708a" },
  { name: "Not represented", color: "#737373" },
];

// Frontier shifts in PDF points (scaled-up state). Bars sit 15.245 pt apart.
// r_tau: gap after bar 5 -> gap after bar 6; r_0: gap after bar 10 -> after 11;
// A(N): to the tip of its long arrow, landing at ~431.4 pt in the word gap
// between "Threshold" and "s_r>=tau" of the threshold label (as the paper's
// A(N) sits in the gap between "Detectability" and "Threshold").
const SHIFT = [15.25, 15.05, 37.3];
const RANK_TAU = 5.5, RANK_ZERO = 10.5;          // frontier ranks in the paper state
const RANK_TAU_L = 6.5, RANK_ZERO_L = 11.5;      // ... and in the larger model
const ISO_GAIN = 1.08;                           // Rosetta features grow more isolated with N

// Build-up timeline (ms).
const T = {
  axes: [0, 700], axisLabels: [300, 600],
  imp: [450, 65, 650], iso: [1250, 85, 650],
  thr: [2350, 700], thrLabel: [2750, 500],
  region: [2950, 0, 650], frontier: [2950, 0, 650],      // all regions + frontiers appear together
  legend: [3900, 500], arrow: [4200, 120, 600],
};
const BUILD_END = 4200 + 2 * 120 + 600;
const BEAT = { delay: 800, out: 1800, hold: 2000, back: 1600 };

const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const clamp01 = (t) => Math.max(0, Math.min(1, t));
const prog = (t, start, dur, ease = easeOut) => ease(clamp01((t - start) / dur));
const lerp = (a, b, p) => a + (b - a) * p;
const num = (el, a) => parseFloat(el.getAttribute(a));

export default async function mount(stage, ctx) {
  const url = ctx.asset("img/paper-fig5/fig5.svg");
  const card = document.createElement("div");
  card.className = "pf5-card";
  stage.appendChild(card);
  // The BAIR server permits embedding the SVG across origins, but only
  // the production site can read its paths to animate the chart.
  if (new URL(url).origin !== location.origin) {
    const image = new Image();
    image.alt = "Feature-isolation frontiers by feature importance rank";
    image.src = url;
    card.appendChild(image);
    stage.style.minHeight = "";
    return;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for fig5.svg`);
  card.innerHTML = await res.text();
  const svg = card.querySelector("svg");
  svg.setAttribute("role", "img");
  // screen-reader label only (an SVG <title> would also pop up as a hover tooltip)
  svg.setAttribute("aria-label", "Feature-isolation frontiers. Features ordered by importance; "
    + "isolation bars clear the Rosetta detectability threshold only up to r_tau(N). As the model grows, "
    + "r_tau(N) and r_0(N) move out slowly, as N to the 1 over beta, while A(N) moves out linearly in N.");

  const $ = (s) => svg.querySelector(s);
  const $$ = (s) => Array.from(svg.querySelectorAll(s));

  // ---- geometry read from the paper SVG ----------------------------------
  const tints = $$(".pf5-tint");
  const tintRest = tints.map((r) => ({ x: num(r, "x"), w: num(r, "width") }));
  const frontiers = $$(".pf5-frontier");
  const flabels = $$(".pf5-flabel");
  const thetas = $$(".pf5-theta");
  const arrows = $$(".pf5-arrow");
  const heads = $$(".pf5-head");
  const seps = $$(".pf5-seps > path");
  // The dashed separators continue each frontier into the header band. They
  // stay with the (static) headers, so they fade out while the frontiers move
  // and come back exactly when the figure returns to the paper state.
  const sepBuild = seps.map(() => 1);
  const smoothstep = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
  // The separators now travel with their frontiers (and the header labels re-centre
  // over their regions), so they no longer need to fade during the move.
  function updateSeps() {
    seps.forEach((el, k) => { setOpacity(el, sepBuild[k]); setTransform(el, frontierTransform(k)); });
  }

  const impBars = $$(".pf5-imp > rect");
  const impRest = impBars.map((r) => ({ y: num(r, "y"), h: num(r, "height") }));
  const isoG = $(".pf5-iso");
  const isoBars = $$(".pf5-iso > rect");

  // Isolation bars for ranks 11 and 12 (zero height in the paper state).
  const isoInset = num(isoBars[0], "x") - num(impBars[0], "x");
  const isoW = num(isoBars[0], "width");
  const isoBase = num(isoBars[0], "y") + num(isoBars[0], "height");
  for (let r = isoBars.length + 1; r <= 12; r++) {
    const rect = document.createElementNS(NS, "rect");
    rect.setAttribute("x", (num(impBars[r - 1], "x") + isoInset).toFixed(3));
    rect.setAttribute("y", isoBase); rect.setAttribute("width", isoW); rect.setAttribute("height", 0);
    rect.setAttribute("fill", isoBars[0].getAttribute("fill"));
    rect.setAttribute("data-rank", r); rect.setAttribute("data-added", "");
    isoG.appendChild(rect); isoBars.push(rect);
  }
  const isoRest = isoBars.map((r) => ({ y: num(r, "y"), h: num(r, "height") }));
  const isoBottom = isoRest.map((d) => d.y + d.h);

  // Continuous version of the drawn isolation profile h0(r): bars 1..10 as
  // drawn, zero at r_0 = 10.5, power-law extrapolation below rank 1.
  const h0 = isoRest.slice(0, 10).map((d) => d.h);
  const slope = Math.log(h0[0] / h0[1]) / Math.log(2);
  function H0(r) {
    if (r >= RANK_ZERO) return 0;
    if (r <= 1) return h0[0] * Math.pow(r, -slope);
    if (r >= 10) return h0[9] * (RANK_ZERO - r) / (RANK_ZERO - 10);
    const i = Math.floor(r), f = r - i;
    return lerp(h0[i - 1], h0[i], f);
  }
  // Larger model: frontiers move from (5.5, 10.5) to (6.5, 11.5); the profile
  // stretches with them, s*(r; N) = s*(m(r); N0).
  function rankMap(r) {
    if (r <= RANK_TAU_L) return r * RANK_TAU / RANK_TAU_L;
    return RANK_TAU + (r - RANK_TAU_L) * (RANK_ZERO - RANK_TAU) / (RANK_ZERO_L - RANK_TAU_L);
  }
  const isoLarge = isoBars.map((_, i) => ISO_GAIN * H0(rankMap(i + 1)));

  // ---- defs: clip paths for drawn-on elements -----------------------------
  const defs = document.createElementNS(NS, "defs");
  svg.insertBefore(defs, svg.firstChild.nextSibling);
  function makeClip(el, key) {
    const bb = el.getBBox();
    const cp = document.createElementNS(NS, "clipPath");
    cp.id = ctx.uid(key);
    const r = document.createElementNS(NS, "rect");
    r.setAttribute("x", bb.x - 2); r.setAttribute("y", bb.y - 2);
    r.setAttribute("height", bb.height + 4); r.setAttribute("width", 0);
    cp.appendChild(r); defs.appendChild(cp);
    return { el, rect: r, full: bb.width + 4, url: `url(#${cp.id})` };
  }
  // A(N) moves under the legend in the larger model: keep its dotted line out
  // of the legend box (no effect in the paper state, where A(N) is left of it).
  {
    const bb = $(".pf5-legend-box").getBBox();
    const m = document.createElementNS(NS, "mask");
    m.id = ctx.uid("legendhole");
    m.setAttribute("maskUnits", "userSpaceOnUse");
    m.setAttribute("x", 100); m.setAttribute("y", 60); m.setAttribute("width", 420); m.setAttribute("height", 180);
    m.innerHTML = `<rect x="100" y="60" width="420" height="180" fill="#fff"/>`
      + `<rect x="${bb.x - 1.2}" y="${bb.y - 1.2}" width="${bb.width + 2.4}" height="${bb.height + 2.4}" rx="8" fill="#000"/>`;
    defs.appendChild(m);
    const wrap = document.createElementNS(NS, "g");
    wrap.setAttribute("mask", `url(#${m.id})`);
    frontiers[2].parentNode.insertBefore(wrap, frontiers[2]);
    wrap.appendChild(frontiers[2]);
  }
  const thr = $(".pf5-thr");
  const thrClip = makeClip(thr, "thr");
  const arrowClips = arrows.map((a, k) => makeClip(a, "arrow" + k));

  // ---- state -----------------------------------------------------------
  let scaleP = 0;           // 0 = paper (smaller model), 1 = larger model
  let raf = 0;
  let built = true;         // false while the build-up has not finished drawing
  function finishBuild() { if (!built) { applyBuild(BUILD_END); built = true; } }

  const setOpacity = (el, v) => (v >= 1 ? el.removeAttribute("opacity") : el.setAttribute("opacity", v.toFixed(3)));
  const setTransform = (el, s) => (s ? el.setAttribute("transform", s) : el.removeAttribute("transform"));
  const setClip = (c, p) => {
    if (p >= 1) { c.el.removeAttribute("clip-path"); return; }
    c.el.setAttribute("clip-path", c.url);
    c.rect.setAttribute("width", (c.full * p).toFixed(3));
  };

  function frontierTransform(k, dy = 0) {
    const dx = SHIFT[k] * scaleP;
    return dx || dy ? `translate(${dx.toFixed(3)} ${dy.toFixed(3)})` : null;
  }

  // Model-scale state: frontiers, tints and isolation bars.
  function boundaries(p) {
    const b = [tintRest[0].x, ...tintRest.map((t) => t.x + t.w)];   // 5 boundaries
    return { b, nb: b.map((x, i) => (i >= 1 && i <= 3 ? x + SHIFT[i - 1] * p : x)) };
  }
  function applyScale() {
    const p = scaleP;
    const { b, nb } = boundaries(p);
    tints.forEach((r, k) => {
      if (p === 0) { r.setAttribute("x", tintRest[k].x); r.setAttribute("width", tintRest[k].w); return; }
      r.setAttribute("x", nb[k].toFixed(3)); r.setAttribute("width", (nb[k + 1] - nb[k]).toFixed(3));
    });
    frontiers.forEach((g, k) => setTransform(g, frontierTransform(k)));
    flabels.forEach((g, k) => setTransform(g, frontierTransform(k)));
    // header labels follow the centre of their region; "Not Represented" fades out as A(N)
    // squeezes its region (it is back in place when the figure returns to the paper state)
    heads.forEach((g, k) => {
      if (k === 3) { setTransform(g, null); setOpacity(g, 1 - smoothstep(0, 0.35, p)); return; }
      const dx = ((nb[k] + nb[k + 1]) - (b[k] + b[k + 1])) / 2;
      setTransform(g, Math.abs(dx) > 1e-3 ? `translate(${dx.toFixed(3)} 0)` : null);
    });
    // each frontier's growth arrow and its Theta/Omega label travel with it
    arrows.forEach((g, k) => setTransform(g, frontierTransform(k)));
    // Omega(N) nudged left (and a touch down) as it nears the legend box in the larger model
    thetas.forEach((g, k) => {
      if (k !== 2 || !p) { setTransform(g, frontierTransform(k)); return; }
      setTransform(g, `translate(${(SHIFT[2] * p - 4 * p).toFixed(3)} ${(2 * p).toFixed(3)})`);
    });
    isoBars.forEach((r, i) => {
      if (p === 0) { r.setAttribute("y", isoRest[i].y); r.setAttribute("height", isoRest[i].h); return; }
      const h = lerp(isoRest[i].h, isoLarge[i], p);
      r.setAttribute("y", (isoBottom[i] - h).toFixed(3)); r.setAttribute("height", h.toFixed(3));
    });
    updateSeps();
    svg.setAttribute("data-scale", p.toFixed(3));
    showConcept();
  }

  // Build-up frame at time t (ms). t >= BUILD_END restores the paper exactly.
  function applyBuild(t) {
    const done = t >= BUILD_END;
    const ax = done ? 1 : prog(t, ...T.axes);
    const yAxis = $(".pf5-yaxis"), xAxis = $(".pf5-xaxis");
    setTransform(yAxis, ax < 1 ? `translate(0 193.96) scale(1 ${Math.max(ax, 1e-4)}) translate(0 -193.96)` : null);
    setTransform(xAxis, ax < 1 ? `translate(131.71 0) scale(${Math.max(ax, 1e-4)} 1) translate(-131.71 0)` : null);
    setOpacity($(".pf5-xtail"), done ? 1 : prog(t, T.axes[0] + 400, 500));
    const lab = done ? 1 : prog(t, ...T.axisLabels);
    setOpacity($(".pf5-xlabel"), lab); setOpacity($(".pf5-ylabel"), lab);

    impBars.forEach((r, i) => {
      const p = done ? 1 : prog(t, T.imp[0] + i * T.imp[1], T.imp[2]);
      const d = impRest[i], h = d.h * p;
      r.setAttribute("y", p >= 1 ? d.y : (d.y + d.h - h).toFixed(3));
      r.setAttribute("height", p >= 1 ? d.h : h.toFixed(3));
    });
    isoBars.forEach((r, i) => {
      const p = done ? 1 : prog(t, T.iso[0] + i * T.iso[1], T.iso[2]);
      const d = isoRest[i], h = d.h * p;
      r.setAttribute("y", p >= 1 ? d.y : (isoBottom[i] - h).toFixed(3));
      r.setAttribute("height", p >= 1 ? d.h : h.toFixed(3));
    });
    setClip(thrClip, done ? 1 : prog(t, ...T.thr, easeInOut));
    setOpacity($(".pf5-thr-label"), done ? 1 : prog(t, ...T.thrLabel));

    tints.forEach((r, k) => setOpacity(r, done ? 1 : prog(t, T.region[0] + k * T.region[1], T.region[2])));
    heads.forEach((g, k) => setOpacity(g, done ? 1 : prog(t, T.region[0] + k * T.region[1], T.region[2])));
    frontiers.forEach((g, k) => {
      const p = done ? 1 : prog(t, T.frontier[0] + k * T.frontier[1], T.frontier[2]);
      setOpacity(g, p); setTransform(g, frontierTransform(k, p < 1 ? -10 * (1 - p) : 0));
      setOpacity(flabels[k], p); setTransform(flabels[k], frontierTransform(k, p < 1 ? 4 * (1 - p) : 0));
      sepBuild[k] = p;
    });
    updateSeps();
    setOpacity($(".pf5-legend"), done ? 1 : prog(t, ...T.legend));
    arrows.forEach((a, k) => {
      const p = done ? 1 : prog(t, T.arrow[0] + k * T.arrow[1], T.arrow[2], easeInOut);
      setClip(arrowClips[k], p);
      setOpacity(thetas[k], done ? 1 : prog(t, T.arrow[0] + k * T.arrow[1], T.arrow[2] - 100));
    });
  }

  // ---- concept readout: hover / tap a bar -------------------------------
  const readout = document.createElement("p");
  readout.className = "pf5-concept";
  readout.setAttribute("aria-live", "polite");
  stage.appendChild(readout);
  const pitch = num(impBars[1], "x") - num(impBars[0], "x");
  const barW = num(impBars[0], "width");
  const hitTop = tintRest.length ? num(tints[0], "y") : 97.7;
  const hits = document.createElementNS(NS, "g");
  hits.setAttribute("class", "pf5-hits");
  impBars.forEach((bar, i) => {
    const r = document.createElementNS(NS, "rect");
    r.setAttribute("x", (num(bar, "x") - (pitch - barW) / 2).toFixed(3));
    r.setAttribute("y", hitTop); r.setAttribute("width", pitch.toFixed(3));
    r.setAttribute("height", (isoBase + 4 - hitTop).toFixed(3));
    r.setAttribute("fill", "transparent"); r.dataset.i = i;
    hits.appendChild(r);
  });
  svg.appendChild(hits);
  let active = -1;
  function regionOf(i) {
    const { nb } = boundaries(scaleP);
    const cx = num(impBars[i], "x") + barW / 2;
    for (let k = 0; k < 4; k++) if (cx < nb[k + 1]) return k;
    return 3;
  }
  function showConcept() {
    impBars.forEach((r, i) => setOpacity(r, active < 0 || i === active ? 1 : 0.3));
    isoBars.forEach((r, i) => setOpacity(r, active < 0 || i === active ? 1 : 0.3));
    if (active < 0) {
      readout.classList.remove("is-on");
      readout.textContent = "Hover or tap a bar to see the kind of concept a feature at that rank might be.";
      return;
    }
    const reg = REGIONS[regionOf(active)];
    readout.classList.add("is-on");
    readout.innerHTML = `<span class="pf5-c-rank">Rank ${active + 1}</span>`
      + `<span class="pf5-c-name">e.g. ${CONCEPTS[active]}</span>`
      + `<span class="pf5-c-reg" style="--reg:${reg.color}">${reg.name}</span>`;
  }
  const setActive = (i) => { if (i !== active) { active = i; showConcept(); } };
  hits.addEventListener("pointerover", (e) => { if (e.pointerType === "mouse" && e.target.dataset.i) setActive(+e.target.dataset.i); });
  svg.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") setActive(-1); });
  hits.addEventListener("click", (e) => {
    const i = e.target.dataset.i;
    if (i === undefined) return;
    setActive(+i === active && e.pointerType !== "mouse" ? -1 : +i);
  });
  showConcept();

  // ---- controls ---------------------------------------------------------
  const controls = document.createElement("div");
  controls.className = "viz-controls pf5-controls";
  controls.innerHTML = `
    <button type="button" class="viz-btn pf5-replay">Replay</button>
    <span class="pf5-seg-label" id="${ctx.uid("seg")}">Model Scale</span>
    <span class="viz-seg" role="group" aria-labelledby="${ctx.uid("seg")}">
      <button type="button" data-scale="0" aria-pressed="true">Smaller</button>
      <button type="button" data-scale="1" aria-pressed="false">Larger</button>
    </span>
    <span class="pf5-sr" aria-live="polite"></span>`;
  stage.appendChild(controls);
  stage.style.minHeight = "";   // the figure sizes itself; drop the loader reserved height
  const replayBtn = controls.querySelector(".pf5-replay");
  const segBtns = Array.from(controls.querySelectorAll(".viz-seg button"));
  const live = controls.querySelector(".pf5-sr");

  function showPressed(target, announce = false) {
    segBtns.forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.scale === target)));
    if (announce) {
      live.textContent = target
        ? "Larger model: r_tau(N) and r_0(N) move one bar right, A(N) moves far right."
        : "Smaller model: the paper's figure.";
    }
  }

  function stop() { cancelAnimationFrame(raf); raf = 0; }

  // Run a list of phases [{dur, frame(t_ms)}] in sequence.
  function run(phases, onDone) {
    stop();
    let i = 0, t0 = null;
    const tick = (now) => {
      if (t0 === null) t0 = now;
      const ph = phases[i];
      const t = now - t0;
      ph.frame(Math.min(t, ph.dur));
      if (t >= ph.dur) { i++; t0 = now; if (i >= phases.length) { raf = 0; onDone && onDone(); return; } }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }

  // press: flip the toggle's pressed state at the midpoint of the move, so the
  // highlight swaps once, cleanly, while the figure is visibly changing.
  const toScale = (from, to, dur, press = false) => ({
    dur, frame: (t) => {
      const e = easeInOut(clamp01(t / dur));
      scaleP = t >= dur ? to : lerp(from, to, e);
      if (press && (e >= 0.5 || t >= dur)) showPressed(to);
      applyScale();
    },
  });

  function goScale(target) {
    showPressed(target, true);
    stop(); finishBuild();
    if (ctx.reducedMotion) { scaleP = target; applyScale(); return; }
    const from = scaleP;
    run([toScale(from, target, 1400 * Math.max(0.35, Math.abs(target - from)))]);
  }

  function playAll() {
    if (ctx.reducedMotion) return;
    scaleP = 0; applyScale(); showPressed(0);
    built = false;
    run([
      { dur: BUILD_END, frame: (t) => applyBuild(t) },
      { dur: BEAT.delay, frame: () => finishBuild() },
      toScale(0, 1, BEAT.out, true),
      { dur: BEAT.hold, frame: () => {} },
      toScale(1, 0, BEAT.back, true),
    ], () => { scaleP = 0; applyScale(); });
  }

  segBtns.forEach((b) => b.addEventListener("click", () => goScale(+b.dataset.scale)));
  replayBtn.addEventListener("click", playAll);

  function syncMotion() {
    replayBtn.hidden = ctx.reducedMotion;
    if (ctx.reducedMotion) { stop(); finishBuild(); applyScale(); }
  }
  ctx.onMotionPref(syncMotion);
  syncMotion();

  // Paper state is the default; with motion, start hidden and build on view.
  if (!ctx.reducedMotion) {
    applyBuild(0); built = false;
    ctx.onVisible(() => {
      if (built) return;                       // reader already used the controls
      if (!ctx.reducedMotion) playAll(); else finishBuild();
    }, { threshold: 0.35 });
  }

  return {};
}
