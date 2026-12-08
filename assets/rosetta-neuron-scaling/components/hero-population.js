/**
 * hero-population: the opening "neuron field".
 *
 * DATA:
 *   static/rosetta/data/scaling_language.json, curve key "pythia_opt"
 *   (Figure 3a, published values): points[].models, points[].x (mean MLP
 *   neuron count of the pair, as plotted) and points[].R (# Rosetta Neurons),
 *   points[].member_neurons_as_plotted ([Pythia, OPT] neuron counts whose mean
 *   is x). Fit 2.20 x^0.68 = curve.paper_fit.
 *   Each cloud is one model: round(member / ratio) dots (so Pythia-12B and
 *   OPT-13B differ), and round(R / ratio) glowing dots in both; the counters
 *   show the published x and R exactly.
 *
 *   static/rosetta/data/hero_pairs.json (hover cards, loaded on first pointer
 *   contact): real matched Pythia/OPT unit pairs per scale with their top Pile
 *   context, hand-picked and labeled per scale. Glowing pair j at a scale opens pairs[j % n];
 *   that assignment is arbitrary, like the dots' positions.
 *
 * ILLUSTRATIVE (labeled so in the caption): the connectome arrangement and the
 * faint fibres between neighbours, where each dot sits, which dots are the
 * Rosetta ones, which partner each is threaded to, and the
 * co-firing flashes (matched pairs flash together, other neurons flicker on
 * their own) are a picture of the idea, not measurements.
 *
 * Canvas (DPR-aware) for the dots and threads; an SVG overlay for text.
 */

export const css = true;

const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const RATIOS = [100, 200, 250, 500, 1000];
const FIRST_HOLD_MS = 1250;   // autoplay: time 160M stays up before the growth starts

// DESIGN VARIANTS (temporary, while choosing a look). data-variant on the
// placeholder picks one, ?hero=<key> in the URL overrides it, and
// data-preview adds a switcher above the figure.
const VARIANTS = {
  connectome: { key: "connectome", label: "Connectome", bottom: 1.0 },
  brains:     { key: "brains", label: "Two brains", bottom: 0.76, square: true },
  matrix:     { key: "matrix", label: "Activation maps", bottom: 1.0 },
  spiral:     { key: "spiral", label: "Original", bottom: 1.0 },
};

const TAU = 2 * Math.PI;
const wrapA = (a) => { a %= TAU; if (a > Math.PI) a -= TAU; if (a < -Math.PI) a += TAU; return a; };
const bump = (th, at, w, h) => h * Math.exp(-(wrapA(th - at) ** 2) / (2 * w * w));

// Brain, side view, front facing -x (toward the other model when drawn on the
// right; the left one is mirrored), y down. One star-shaped outline around the
// origin, so a smaller model is the same brain, scaled.
function brainR(th) {
  const c = Math.cos(th), s = Math.sin(th);
  const a = 0.95, b = s < 0 ? 0.7 : 0.48;
  let R = 1 / Math.sqrt((c / a) ** 2 + (s / b) ** 2);
  R += bump(th, 2.3, 0.3, 0.12);     // temporal lobe, front-bottom
  R += bump(th, -2.55, 0.4, 0.05);   // frontal pole
  R += bump(th, -0.2, 0.3, 0.05);    // occipital pole
  R += bump(th, 0.78, 0.36, 0.3);    // cerebellum, back-bottom
  R -= bump(th, 0.32, 0.1, 0.05);    // notch above the cerebellum
  R += bump(th, 1.5, 0.13, 0.2);     // brain stem
  return R;
}
// fold lines in the same unit space (polylines, drawn smoothed)
const BRAIN_FOLDS = [
  [[-0.7, 0.16], [-0.35, 0.08], [0.0, -0.01], [0.32, -0.15]],      // lateral fissure
  [[0.0, -0.7], [-0.07, -0.46], [-0.15, -0.24], [-0.2, -0.05]],    // central sulcus
  [[0.16, -0.66], [0.1, -0.42], [0.05, -0.18]],                     // postcentral
  [[-0.62, 0.3], [-0.3, 0.27], [0.05, 0.18], [0.38, 0.05]],        // superior temporal
  [[-0.82, -0.25], [-0.6, -0.33], [-0.38, -0.5]],                   // frontal
  [[-0.62, -0.1], [-0.45, -0.2], [-0.3, -0.12]],                    // inferior frontal
  [[0.55, -0.5], [0.62, -0.32], [0.78, -0.22]],                     // parieto-occipital
  [[0.3, -0.38], [0.45, -0.2], [0.42, 0.02]],                       // intraparietal
  [[0.22, 0.4], [0.5, 0.34], [0.86, 0.28]],                         // cerebellum / cerebrum
  [[0.32, 0.52], [0.55, 0.47], [0.82, 0.42]],                       // cerebellar folia
  [[0.38, 0.64], [0.58, 0.6], [0.76, 0.55]],
];

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const seg = (t, a, b) => clamp01((t - a) / (b - a));
const smooth = (t) => { t = clamp01(t); return t * t * (3 - 2 * t); };
const easeOut = (t) => 1 - Math.pow(1 - clamp01(t), 3);
const fmtInt = (v) => Math.round(v).toLocaleString("en-US");

function hexRgb(h) {
  const s = String(h).trim().replace("#", "");
  const f = s.length === 3 ? s.split("").map((c) => c + c).join("") : s;
  return [0, 2, 4].map((i) => parseInt(f.slice(i, i + 2), 16));
}
function mix(a, b, t) {                       // a over b at alpha t -> "rgb()"
  const A = hexRgb(a), B = hexRgb(b);
  return `rgb(${A.map((v, i) => Math.round(t * v + (1 - t) * B[i])).join(",")})`;
}
const rgba = (hex, a) => `rgba(${hexRgb(hex).join(",")},${a})`;

// Small seeded PRNG (mulberry32) so the illustrative layout is stable.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// On-screen px per CSS px: the page may be scaled with CSS `zoom` (static/css/media.css),
// and getBoundingClientRect()/clientX are in on-screen px. 1 when the page is not zoomed.
const pageZoom = () => {
  const h = document.documentElement;
  return (h.getBoundingClientRect().width / h.offsetWidth) || 1;
};

export default async function mount(stage, ctx) {
  const data = await ctx.data("scaling_language.json");
  const curve = data.curves.find((c) => c.key === "pythia_opt");
  if (!curve) throw new Error("pythia_opt curve missing from scaling_language.json");
  const S = curve.points.map((p) => ({
    a: p.models[0], b: p.models[1], x: p.x, R: p.R,
    m: p.member_neurons_as_plotted || [p.x, p.x],          // [left model, right model] neuron counts
    tag: p.models[0].replace(/^Pythia-/, ""),
  }));
  const LAST = S.length - 1;
  let urlVariant = null;
  try { urlVariant = new URLSearchParams(location.search).get("hero"); } catch (e) { /* ignore */ }
  let V = VARIANTS[urlVariant] || VARIANTS[ctx.opts.variant] || VARIANTS.connectome;
  const xMax = Math.max(...S.map((s) => Math.max(s.m[0], s.m[1])));   // largest single cloud

  // ---------------------------------------------------------------- DOM ----
  stage.classList.add("hp");
  const art = document.createElement("div");
  art.className = "hp-art";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  const svgNS = "http://www.w3.org/2000/svg";
  const ov = document.createElementNS(svgNS, "svg");
  ov.setAttribute("class", "hp-ov");
  ov.setAttribute("aria-hidden", "true");
  // Hover card: a real matched Pythia/OPT pair for the pointed-at glowing dot
  // (pointer enhancement; the same kind of data is in the Section 2 explorer).
  const card = document.createElement("div");
  card.className = "hp-card";
  card.setAttribute("aria-hidden", "true");
  art.append(canvas, ov, card);

  const mk = (cls, parent = ov) => {
    const t = document.createElementNS(svgNS, "text");
    t.setAttribute("class", cls);
    parent.appendChild(t);
    return t;
  };
  const tCount = mk("hp-big hp-ros");
  const tCountLab = mk("hp-lab hp-ros-lab");
  const tFrac = mk("hp-big hp-ink");
  const tFracLab = mk("hp-lab");
  const tNameA = mk("hp-name");
  const tNameB = mk("hp-name");
  tCountLab.textContent = "Rosetta Neurons";
  // faint trend arrows: the count grows with scale, the share shrinks
  const withArrow = (el, glyph) => {
    const num = document.createTextNode("");
    const a = document.createElementNS(svgNS, "tspan");
    a.setAttribute("class", "hp-arrow");
    a.setAttribute("dx", "0.12em");
    a.setAttribute("dy", "-0.16em");                       // lift to the number's optical centre
    a.textContent = glyph;
    el.append(num, a);
    return num;
  };
  const tCountNum = withArrow(tCount, "↑");
  const tFracNum = withArrow(tFrac, "↓");

  const controls = document.createElement("div");
  controls.className = "viz-controls hp-controls";
  const playBtn = document.createElement("button");
  playBtn.type = "button";
  playBtn.className = "viz-btn hp-play";
  const segWrap = document.createElement("div");
  segWrap.className = "viz-seg hp-steps";
  segWrap.setAttribute("role", "radiogroup");
  segWrap.setAttribute("aria-label", "Model scale (Pythia size)");
  const btns = S.map((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.i = i;
    b.textContent = s.tag;
    b.setAttribute("aria-label", `${s.a} and ${s.b}`);
    segWrap.appendChild(b);
    return b;
  });
  const live = document.createElement("span");
  live.className = "hp-sr";
  live.setAttribute("aria-live", "polite");
  controls.append(playBtn, segWrap, live);
  stage.append(art, controls);

  // Design switcher (data-preview on the placeholder)
  if (ctx.opts.preview !== undefined) {
    const bar = document.createElement("div");
    bar.className = "viz-controls hp-variants";
    const lab = document.createElement("span");
    lab.className = "hp-variants-label";
    lab.textContent = "Design preview";
    const seg = document.createElement("div");
    seg.className = "viz-seg";
    const vb = Object.values(VARIANTS).map((v) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = v.label;
      b.addEventListener("click", () => {
        V = v;
        vb.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        try {
          const u = new URL(location.href); u.searchParams.set("hero", v.key);
          history.replaceState(null, "", u);
        } catch (e) { /* ignore */ }
        trans = null; flashes.length = 0; flicks.length = 0; bgKey = "";
        render();
      });
      b.setAttribute("aria-pressed", String(v === V));
      seg.appendChild(b);
      return b;
    });
    bar.append(lab, seg);
    stage.prepend(bar);
  }

  // -------------------------------------------------------------- state ----
  const motionOK = () => !ctx.reducedMotion;
  let level = motionOK() ? 0 : LAST;     // settled scale index
  let trans = null;                      // {from, to, t0, dur}
  let queue = [];                        // pending steps while playing
  let playing = false, played = false;
  let visible = true, raf = 0;
  let L = null;                          // layout + geometry
  let C = null;                          // colors
  let bgLayer = null, bgKey = "";
  const flashes = [];                    // matched-pair co-firing
  const flicks = [];                     // independent non-Rosetta flickers
  let lastFlash = 0, lastFlick = 0;
  let hover = null;                      // {j, side}: the inspected Rosetta pair
  let pinned = false;                    // set by a tap (touch), cleared by tapping elsewhere
  let pairsData = null, pairsLoad = null;  // hero_pairs.json, fetched right after the first render

  // ------------------------------------------------------------- geometry ---
  // Unit-box layout per cloud, index order = growth order, so the first
  // n[scale] dots are the model at that scale. Built once per variant + ratio.
  function shapeFor(key, side) {
    if (key === "brains") {
      return { R: brainR, hex: true, jitter: 0.3, ragged: 0.025 };
    }
    if (key === "matrix") {
      return { square: true, hex: false, jitter: 0, ragged: 0.0015 };
    }
    // connectome: an irregular organic blob, different for each model
    const r = rng(side ? 1931 : 7);
    const p1 = r() * TAU, p2 = r() * TAU, p3 = r() * TAU;
    const R = (th) => (1 + 0.07 * Math.sin(2 * th + p1) + 0.05 * Math.sin(3 * th + p2) + 0.03 * Math.sin(5 * th + p3)) / 1.13;
    return { R, hex: true, jitter: 0.36, ragged: 0.06 };
  }
  const rhoOf = (sh, u, v) => (sh.square ? Math.max(Math.abs(u), Math.abs(v)) : Math.hypot(u, v) / sh.R(Math.atan2(v, u)));
  const fracCache = new Map();
  function shapeFrac(key) {                      // area of the shape / area of the unit box
    if (key === "spiral") return Math.PI / 4;
    if (fracCache.has(key)) return fracCache.get(key);
    const sh = shapeFor(key, 0), M = 120;
    let cnt = 0;
    for (let a = 0; a < M; a++) for (let b = 0; b < M; b++) if (rhoOf(sh, -1 + (2 * a + 1) / M, -1 + (2 * b + 1) / M) <= 1) cnt++;
    const f = cnt / (M * M);
    fracCache.set(key, f);
    return f;
  }

  function placeSpiral(N, r) {
    const ux = new Float32Array(N), uy = new Float32Array(N), env = new Float32Array(N);
    const ph1 = r() * 6.283, ph2 = r() * 6.283, ph3 = r() * 6.283;
    const c = 1 / Math.sqrt(N);
    for (let i = 0; i < N; i++) {
      const th = i * GOLDEN;
      const rad = Math.sqrt((i + 0.5) / N);
      const wob = 1 + 0.045 * Math.sin(3 * th + ph1) + 0.03 * Math.sin(5 * th + ph2) + 0.02 * Math.sin(2 * th + ph3);
      const jx = (r() - 0.5) * 0.55 * c, jy = (r() - 0.5) * 0.55 * c;
      ux[i] = (rad * wob * Math.cos(th) + jx) / 1.08;
      uy[i] = (rad * wob * Math.sin(th) + jy) / 1.08;
      env[i] = Math.sqrt((i + 1) / N);
    }
    return { ux, uy, env };
  }

  function placeLattice(key, side, N, r) {
    const sh = shapeFor(key, side);
    const hk = sh.hex ? Math.sqrt(3) / 2 : 1;
    let h = Math.sqrt((4 * shapeFrac(key)) / (N * hk));
    let pts = [];
    for (let tries = 0; tries < 16; tries++) {
      pts = [];
      const J = Math.ceil(1 / (h * hk)) + 1, I = Math.ceil(1 / h) + 1;
      for (let j = -J; j <= J; j++) {
        for (let i = -I; i <= I; i++) {
          const x = (i + (sh.hex && (j & 1) ? 0.5 : 0)) * h, y = j * h * hk;
          const rho = rhoOf(sh, x, y);
          if (rho <= 1) pts.push({ i, j, x, y, rho, k: rho + sh.ragged * (r() * 2 - 1) });
        }
      }
      if (pts.length >= N) break;
      h *= 0.97;
    }
    pts.sort((A, B) => A.k - B.k);
    pts.length = Math.min(N, pts.length);
    const sign = key === "brains" && side === 0 ? -1 : 1;      // left brain faces right
    const ux = new Float32Array(N), uy = new Float32Array(N), env = new Float32Array(N);
    const shade = new Uint8Array(N);
    const at = new Map();
    let e = 0;
    for (let i = 0; i < N; i++) {
      const t = pts[Math.min(i, pts.length - 1)];
      ux[i] = sign * (t.x + (r() - 0.5) * 2 * sh.jitter * h);
      uy[i] = t.y + (r() - 0.5) * 2 * sh.jitter * h;
      e = Math.max(e, t.rho);
      env[i] = e;
      shade[i] = Math.min(5, Math.floor(Math.pow(r(), 2.3) * 6));
      at.set(`${t.i},${t.j}`, i);
    }
    let edges = null, edgeMax = null, bend = null;
    if (key === "connectome") {
      // sparse curved fibres to neurons a few steps away; a few hubs reach further
      const E = [];
      for (let i = 0; i < pts.length; i++) {
        const hub = r() < 0.025;
        const tries = hub ? 5 : (r() < 0.3 ? 1 : 0);
        const reach = hub ? 6 : 3;
        for (let k = 0; k < tries; k++) {
          const di = Math.round((r() * 2 - 1) * reach), dj = Math.round((r() * 2 - 1) * reach);
          if (Math.abs(di) + Math.abs(dj) < 2) continue;
          const j = at.get(`${pts[i].i + di},${pts[i].j + dj}`);
          if (j !== undefined && j !== i) E.push([i, j, (r() - 0.5) * 0.7]);
        }
      }
      E.sort((A, B) => Math.max(A[0], A[1]) - Math.max(B[0], B[1]));   // prefix = edges of a smaller model
      edges = new Int32Array(E.length * 2); edgeMax = new Int32Array(E.length); bend = new Float32Array(E.length);
      E.forEach(([a, b, c], k) => { edges[2 * k] = a; edges[2 * k + 1] = b; edgeMax[k] = Math.max(a, b); bend[k] = c; });
    }
    return { ux, uy, env, shade, edges, edgeMax, bend, h };
  }

  const geoCache = new Map();
  function geometry(key, ratio) {
    const ck = `${key}|${ratio}`;
    if (geoCache.has(ck)) return geoCache.get(ck);
    const n = [0, 1].map((side) => S.map((s) => Math.round(s.m[side] / ratio)));   // n[side][scale]
    const K = S.map((s) => Math.max(1, Math.round(s.R / ratio)));
    const N = Math.max(...n[0], ...n[1]);
    const side = (sd, seed, ns) => {
      const r = rng(seed);
      const P = key === "spiral" ? placeSpiral(N, r) : placeLattice(key, sd, N, r);
      const { uy } = P;
      // Rosetta order: nested sets, each scale adds K[s]-K[s-1] new members
      // drawn uniformly from the dots that exist at that scale.
      const rank = new Int32Array(N).fill(1 << 30);
      const order = [];
      let prevK = 0;
      for (let s = 0; s < S.length; s++) {
        const pool = [];
        for (let i = 0; i < ns[s]; i++) if (rank[i] === 1 << 30) pool.push(i);
        const add = K[s] - prevK;
        const batch = [];
        for (let k = 0; k < add && pool.length; k++) {
          const j = Math.floor(r() * pool.length);
          const i = pool[j];
          pool[j] = pool[pool.length - 1]; pool.pop();
          rank[i] = order.length + batch.length;
          batch.push(i);
        }
        // sort the batch by height, so partners pair top-to-top (fewer crossings)
        batch.sort((p, q) => uy[p] - uy[q]);
        batch.forEach((i, k) => { rank[i] = order.length + k; });
        order.push(...batch);
        prevK = K[s];
      }
      return { ...P, rank, order };
    };
    const g = { key, ratio, n, K, N, L: side(0, 7 + ratio, n[0]), R: side(1, 1931 + ratio, n[1]) };
    // per-pair random phase used to stagger ignition of pre-existing dots
    const r = rng(99 + ratio);
    g.jit = Float32Array.from({ length: K[LAST] }, () => r());
    geoCache.set(ck, g);
    return g;
  }
  // number of edges whose both ends exist when the cloud has n dots
  function edgeCount(G, n) {
    if (!G.edgeMax) return 0;
    let lo = 0, hi = G.edgeMax.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (G.edgeMax[m] < n) lo = m + 1; else hi = m; }
    return lo;
  }
  const envAt = (side, n) => {
    const G = side ? L.g.R : L.g.L;
    return n <= 0 ? 0 : G.env[Math.min(n, G.env.length) - 1];
  };

  function layout() {
    const cs = getComputedStyle(stage);
    const W = Math.max(260, Math.round(ctx.width() - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0)));
    const mobile = W < 620;
    let H, cy, Rx, Ry, gap, cxL, cxR, top;
    const pad = 6;
    if (!mobile) {
      const head = 86;                                        // count + share, side by side above the clouds
      H = Math.round(Math.max(340, Math.min(430, W * 0.42))) + head;
      top = 14 + head;
      const bottom = H - 36;
      const gapMin = 210;
      const Rmax = Math.min((bottom - top) / 2, (W - gapMin - 2 * pad) / 4);
      Rx = Ry = Rmax;
      gap = Math.min(340, W - 4 * Rx - 2 * pad);
      cy = (top + bottom) / 2;
    } else {
      top = 80;
      gap = Math.max(26, Math.round(W * 0.08));
      Rx = (W - gap - 2 * pad) / 4;
      Ry = Math.min(Rx * 1.45, 140);
      H = Math.round(top + 2 * Ry + 34);
      cy = top + Ry;
    }
    if (V.square && Math.abs(Rx - Ry) > 0.5) {               // brains keep their proportions
      Rx = Ry = Math.min(Rx, Ry);
      if (mobile) { H = Math.round(top + 2 * Ry + 34); cy = top + Ry; }
    }
    cxL = W / 2 - gap / 2 - Rx;
    cxR = W / 2 + gap / 2 + Rx;
    // dot ratio: smallest round ratio that keeps dots >= sMin px apart
    const sMin = mobile ? 2.7 : 3.3;
    const area = 4 * shapeFrac(V.key) * Rx * Ry;
    let ratio = RATIOS[RATIOS.length - 1];
    for (const r of RATIOS) { if (Math.sqrt(area / (xMax / r)) >= sMin) { ratio = r; break; } }
    const spacing = Math.sqrt(area / (xMax / ratio));
    const dotR = V.key === "matrix"
      ? Math.max(0.9, spacing * 0.4)
      : Math.max(0.85, Math.min(1.45, spacing * (V.key === "spiral" ? 0.33 : 0.3)));
    const rosR = V.key === "matrix" ? dotR * 0.8 : dotR;
    return { W, H, mobile, cy, Rx, Ry, gap, cxL, cxR, top, ratio, spacing, dotR, rosR, g: geometry(V.key, ratio) };
  }

  function colors() {
    const t = ctx.tokens({
      page: ["--viz-page", "#ffffff"], ink: ["--viz-ink", "#111111"], ink2: ["--viz-ink-2", "#525252"],
      ros: ["--viz-rosetta", "#56a2ff"], rosText: ["--viz-rosetta-text", "#155dfc"],
      non: ["--viz-nonrosetta", "#ff6568"], nul: ["--viz-null", "#a1a1a1"],
      base: ["--viz-baseline", "#d4d4d4"],
    });
    const dark = ctx.dark;
    return {
      dark, ...t,
      dot: t.base,                                  // background population: --viz-baseline, one token
      edge: rgba(t.base, dark ? 0.75 : 0.85),       // connectome fibres
      fold: dark ? mix(t.ink, t.page, 0.3) : mix(t.ink, t.page, 0.22),   // brain outline + folds
      shades: (dark ? [0.1, 0.15, 0.21, 0.28, 0.37, 0.48] : [0.06, 0.1, 0.15, 0.22, 0.31, 0.43]).map((k) => mix(t.ink, t.page, k)),
      flick: dark ? mix(t.non, "#3a3a3a", 0.8) : mix(t.non, "#ffffff", 0.85),
      core: t.ros,
      hot: dark ? "#d6e6ff" : t.rosText,
    };
  }

  // glow sprite (radial gradient), drawn per Rosetta dot
  let sprite = null;
  function makeSprite() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rad = Math.ceil(L.rosR * (C.dark ? 7 : 5.2));
    const c = document.createElement("canvas");
    c.width = c.height = Math.ceil(2 * rad * dpr);
    const g = c.getContext("2d");
    g.scale(dpr, dpr);
    const gr = g.createRadialGradient(rad, rad, 0, rad, rad, rad);
    const a0 = C.dark ? 0.55 : 0.32;
    gr.addColorStop(0, rgba(C.ros, a0));
    gr.addColorStop(0.35, rgba(C.ros, a0 * 0.35));
    gr.addColorStop(1, rgba(C.ros, 0));
    g.fillStyle = gr;
    g.fillRect(0, 0, 2 * rad, 2 * rad);
    sprite = { c, rad };
  }

  // ----------------------------------------------------------- coordinates --
  const px = (side, i) => (side === 0 ? L.cxL + L.g.L.ux[i] * L.Rx : L.cxR + L.g.R.ux[i] * L.Rx);
  const py = (side, i) => L.cy + (side === 0 ? L.g.L.uy[i] : L.g.R.uy[i]) * L.Ry;

  function threadPts(j) {
    const iL = L.g.L.order[j], iR = L.g.R.order[j];
    const x0 = px(0, iL), y0 = py(0, iL), x3 = px(1, iR), y3 = py(1, iR);
    const xm = L.W / 2, w = L.mobile ? 0.22 : 0.16;
    const k = L.gap * (L.mobile ? 0.5 : 0.36);
    return [x0, y0, xm - k, L.cy + (y0 - L.cy) * w, xm + k, L.cy + (y3 - L.cy) * w, x3, y3];
  }
  function strokeThread(g, P, t) {                 // partial cubic [0, t]
    if (t >= 1) {
      g.moveTo(P[0], P[1]); g.bezierCurveTo(P[2], P[3], P[4], P[5], P[6], P[7]); return;
    }
    const l = (a, b) => a + (b - a) * t;
    const ax = l(P[0], P[2]), ay = l(P[1], P[3]), bx = l(P[2], P[4]), by = l(P[3], P[5]);
    const cx = l(P[4], P[6]), cy = l(P[5], P[7]);
    const dx = l(ax, bx), dy = l(ay, by), ex = l(bx, cx), ey = l(by, cy);
    g.moveTo(P[0], P[1]); g.bezierCurveTo(ax, ay, dx, dy, l(dx, ex), l(dy, ey));
  }

  // ---------------------------------------------------------- transition ----
  // For the transition from scale a to b at progress p, per-dot visibility
  // ripples outward (inward when shrinking) and new pairs ignite after their
  // dots exist, then their thread draws left to right.
  function dotVis(side, i, a, b, p) {
    const na = L.g.n[side][a], nb = L.g.n[side][b];
    if (nb >= na) {
      if (i < na) return 1;
      if (i >= nb) return 0;
      const d = 0.55 * (i - na) / Math.max(1, nb - na);
      return easeOut(seg(p, d, d + 0.3));
    }
    if (i < nb) return 1;
    if (i >= na) return 0;
    const d = 0.5 * (na - 1 - i) / Math.max(1, na - nb);
    return 1 - smooth(seg(p, d, d + 0.3));
  }
  function appearT(side, i, a, b) {
    const na = L.g.n[side][a], nb = L.g.n[side][b];
    if (i < na || nb <= na) return 0;
    return 0.55 * (i - na) / Math.max(1, nb - na) + 0.12;
  }
  function ignite(j, a, b, p) {                  // 0..1 Rosetta-ness of pair j
    const Ka = L.g.K[a], Kb = L.g.K[b];
    if (Kb >= Ka) {
      if (j < Ka) return 1;
      if (j >= Kb) return 0;
      const s0 = Math.min(0.72, Math.max(appearT(0, L.g.L.order[j], a, b), appearT(1, L.g.R.order[j], a, b), 0.2 + 0.4 * L.g.jit[j]));
      return easeOut(seg(p, s0, s0 + 0.16));
    }
    if (j < Kb) return 1;
    if (j >= Ka) return 0;
    const s0 = 0.4 * L.g.jit[j];
    return 1 - smooth(seg(p, s0, s0 + 0.2));
  }
  const threadT = (j, a, b, p) => {
    const Ka = L.g.K[a], Kb = L.g.K[b];
    if (Kb >= Ka) {
      if (j < Ka) return 1;
      if (j >= Kb) return 0;
      const s0 = Math.min(0.72, Math.max(appearT(0, L.g.L.order[j], a, b), appearT(1, L.g.R.order[j], a, b), 0.2 + 0.4 * L.g.jit[j]));
      return easeOut(seg(p, s0 + 0.06, s0 + 0.3));
    }
    return ignite(j, a, b, p);
  };

  // ---------------------------------------------------------------- draw ----
  const ctx2d = canvas.getContext("2d");
  let dpr = 1;

  function sizeCanvas() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(L.W * dpr);
    canvas.height = Math.round(L.H * dpr);
    canvas.style.width = `${L.W}px`;
    canvas.style.height = `${L.H}px`;
    ov.setAttribute("width", L.W);
    ov.setAttribute("height", L.H);
    ov.setAttribute("viewBox", `0 0 ${L.W} ${L.H}`);
    art.style.height = `${L.H}px`;
  }

  function threadGradient(g) {
    const x0 = L.cxL - L.Rx, x1 = L.cxR + L.Rx;
    const gr = g.createLinearGradient(x0, 0, x1, 0);
    const rim = (L.cxL + L.Rx * 0.92 - x0) / (x1 - x0);
    const lo = C.dark ? 0.10 : 0.10, mid = C.dark ? 0.26 : 0.26, hi = C.dark ? 0.42 : 0.5;
    gr.addColorStop(0, rgba(C.ros, lo * 0.6));
    gr.addColorStop(rim * 0.55, rgba(C.ros, lo));
    gr.addColorStop(rim, rgba(C.ros, mid));
    gr.addColorStop(0.5, rgba(C.ros, hi));
    gr.addColorStop(1 - rim, rgba(C.ros, mid));
    gr.addColorStop(1 - rim * 0.55, rgba(C.ros, lo));
    gr.addColorStop(1, rgba(C.ros, lo * 0.6));
    return gr;
  }

  // A dot: a circle, or a square cell in the activation-map variant.
  function dotShape(g, x, y, r) {
    if (V.key === "matrix") g.rect(x - r, y - r, 2 * r, 2 * r);
    else { g.moveTo(x + r, y); g.arc(x, y, r, 0, 6.2832); }
  }
  const shadeOf = (side, i) => (side ? L.g.R : L.g.L).shade[i];
  const SHADED = () => V.key === "matrix";

  // Connectome fibres. `sure` = dots per side that are fully present; during
  // a transition, fibres to dots still fading in or out are drawn in a few
  // alpha buckets via `vis(side, i)`.
  function fibre(g, side, a, b, bend) {
    const x0 = px(side, a), y0 = py(side, a), x1 = px(side, b), y1 = py(side, b);
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    g.moveTo(x0, y0);
    g.quadraticCurveTo(mx - (y1 - y0) * bend, my + (x1 - x0) * bend, x1, y1);
  }
  function drawEdges(g, sure, top = null, vis = null) {
    if (V.key !== "connectome") return;
    g.save();
    g.strokeStyle = C.edge;
    g.lineWidth = L.mobile ? 0.5 : 0.6;
    g.beginPath();
    for (let side = 0; side < 2; side++) {
      const G = side ? L.g.R : L.g.L;
      const m = edgeCount(G, sure[side]);
      for (let k = 0; k < m; k++) fibre(g, side, G.edges[2 * k], G.edges[2 * k + 1], G.bend[k]);
    }
    g.stroke();
    if (top && vis) {
      const buckets = [[], [], [], []];
      for (let side = 0; side < 2; side++) {
        const G = side ? L.g.R : L.g.L;
        const m0 = edgeCount(G, sure[side]), m1 = edgeCount(G, top[side]);
        for (let k = m0; k < m1; k++) {
          const a = G.edges[2 * k], b = G.edges[2 * k + 1];
          const v = Math.min(vis(side, a), vis(side, b));
          if (v > 0.05) buckets[Math.min(3, Math.floor(v * 4))].push(side, k);
        }
      }
      buckets.forEach((B, bi) => {
        if (!B.length) return;
        g.globalAlpha = (bi + 1) / 4;
        g.beginPath();
        for (let k = 0; k < B.length; k += 2) {
          const side = B[k], e = B[k + 1], G = side ? L.g.R : L.g.L;
          fibre(g, side, G.edges[2 * e], G.edges[2 * e + 1], G.bend[e]);
        }
        g.stroke();
      });
    }
    g.restore();
  }

  // Brain outline and folds, scaled to each cloud's current extent `scl`.
  function drawBrains(g, scl) {
    if (V.key !== "brains") return;
    g.save();
    g.strokeStyle = C.fold;
    g.lineCap = "round"; g.lineJoin = "round";
    for (let side = 0; side < 2; side++) {
      const s = scl[side];
      if (s <= 0.02) continue;
      const sign = side === 0 ? -1 : 1, cx = side === 0 ? L.cxL : L.cxR;
      const X = (u) => cx + sign * u * s * L.Rx, Y = (v) => L.cy + v * s * L.Ry;
      g.lineWidth = L.mobile ? 0.8 : 1.1;
      g.beginPath();
      for (let k = 0; k <= 180; k++) {
        const th = (k / 180) * TAU, R = brainR(th) * 1.015;
        const x = X(R * Math.cos(th)), y = Y(R * Math.sin(th));
        if (k === 0) g.moveTo(x, y); else g.lineTo(x, y);
      }
      g.stroke();
      g.lineWidth = L.mobile ? 0.7 : 0.9;
      g.beginPath();
      for (const f of BRAIN_FOLDS) {
        g.moveTo(X(f[0][0]), Y(f[0][1]));
        for (let k = 1; k < f.length - 1; k++) {
          const xm = (f[k][0] + f[k + 1][0]) / 2, ym = (f[k][1] + f[k + 1][1]) / 2;
          g.quadraticCurveTo(X(f[k][0]), Y(f[k][1]), X(xm), Y(ym));
        }
        const e = f[f.length - 1];
        g.lineTo(X(e[0]), Y(e[1]));
      }
      g.stroke();
    }
    g.restore();
  }

  // Fill a list of [side, i] dots in their base color(s).
  function fillDots(g, list, r) {
    if (!SHADED()) {
      g.fillStyle = C.dot;
      g.beginPath();
      for (let k = 0; k < list.length; k += 2) dotShape(g, px(list[k], list[k + 1]), py(list[k], list[k + 1]), r);
      g.fill();
      return;
    }
    const groups = C.shades.map(() => []);
    for (let k = 0; k < list.length; k += 2) groups[shadeOf(list[k], list[k + 1])].push(list[k], list[k + 1]);
    groups.forEach((G, si) => {
      if (!G.length) return;
      g.fillStyle = C.shades[si];
      g.beginPath();
      for (let k = 0; k < G.length; k += 2) dotShape(g, px(G[k], G[k + 1]), py(G[k], G[k + 1]), r);
      g.fill();
    });
  }

  // Cached layer: the settled scale's decorations and non-Rosetta dots.
  function backgroundLayer(s) {
    const key = `${V.key}|${s}|${L.W}|${L.H}|${dpr}|${C.dark}|${L.ratio}`;
    if (bgLayer && bgKey === key) return bgLayer;
    const c = bgLayer || document.createElement("canvas");
    c.width = canvas.width; c.height = canvas.height;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, L.W, L.H);
    const ns = [L.g.n[0][s], L.g.n[1][s]];
    drawEdges(g, ns);
    drawBrains(g, [envAt(0, ns[0]), envAt(1, ns[1])]);
    const K = L.g.K[s];
    const list = [];
    for (let side = 0; side < 2; side++) {
      const G = side ? L.g.R : L.g.L;
      for (let i = 0; i < ns[side]; i++) if (G.rank[i] >= K) list.push(side, i);
    }
    fillDots(g, list, L.dotR);
    bgLayer = c; bgKey = key;
    return c;
  }

  function draw(now) {
    if (!L) return;
    const g = ctx2d;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, L.W, L.H);
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = 1;

    let a = level, b = level, p = 1;
    if (trans) {
      a = trans.from; b = trans.to;
      p = clamp01((now - trans.t0) / trans.dur);
    }
    const KTop = Math.max(L.g.K[a], L.g.K[b]);
    const q = trans ? smooth(p) : 1;
    // each cloud's current extent (unit radius), eased between scales
    const scl = [0, 1].map((side) => {
      const ea = envAt(side, L.g.n[side][a]), eb = envAt(side, L.g.n[side][b]);
      return ea + (eb - ea) * q;
    });

    // 1. decorations + non-Rosetta dots
    if (!trans) {
      g.drawImage(backgroundLayer(level), 0, 0, L.W, L.H);
    } else {
      const nSure = [0, 1].map((side) => Math.min(L.g.n[side][a], L.g.n[side][b]));
      const nTop = [0, 1].map((side) => Math.max(L.g.n[side][a], L.g.n[side][b]));
      drawEdges(g, nSure, nTop, (side, i) => dotVis(side, i, a, b, p));
      drawBrains(g, scl);
      const kSure = Math.max(L.g.K[a], L.g.K[b]);    // anything ranked below may be Rosetta (drawn later)
      const list = [];
      for (let side = 0; side < 2; side++) {
        const G = side ? L.g.R : L.g.L;
        for (let i = 0; i < nSure[side]; i++) if (G.rank[i] >= kSure) list.push(side, i);
      }
      fillDots(g, list, L.dotR);
      for (let side = 0; side < 2; side++) {
        const G = side ? L.g.R : L.g.L;
        for (let i = 0; i < nTop[side]; i++) {
          const rk = G.rank[i];
          let v = i < nSure[side] ? 1 : dotVis(side, i, a, b, p);
          if (i < nSure[side] && rk >= kSure) continue;          // already drawn
          if (rk < KTop) v *= 1 - ignite(rk, a, b, p);       // fading into / out of Rosetta
          if (v <= 0.01) continue;
          g.globalAlpha = v;
          g.fillStyle = SHADED() ? C.shades[shadeOf(side, i)] : C.dot;
          g.beginPath(); dotShape(g, px(side, i), py(side, i), L.dotR * (0.4 + 0.6 * v)); g.fill();
        }
      }
      g.globalAlpha = 1;
    }

    // 2. independent flickers of non-Rosetta neurons (ambient only)
    if (!trans && flicks.length) {
      g.fillStyle = C.flick;
      for (const f of flicks) {
        const e = Math.exp(-(now - f.t0) / 260);
        if (e < 0.02) continue;
        g.globalAlpha = e * 0.9;
        g.beginPath(); dotShape(g, px(f.side, f.i), py(f.side, f.i), L.dotR * (1 + 0.5 * e)); g.fill();
      }
      g.globalAlpha = 1;
    }

    // 3. threads
    if (C.dark) g.globalCompositeOperation = "lighter";
    g.lineWidth = L.mobile ? 0.6 : 0.75;
    g.strokeStyle = C.grad;
    g.beginPath();
    for (let j = 0; j < KTop; j++) {
      const t = trans ? threadT(j, a, b, p) : 1;
      if (t <= 0.005) continue;
      strokeThread(g, threadPts(j), t);
    }
    g.stroke();
    // co-firing: a matched pair flashes together, thread and both ends
    const fl = [];
    if (!trans) {
      for (const f of flashes) {
        if (f.j >= L.g.K[level]) continue;
        const dt = now - f.t0;
        const e = dt < 90 ? dt / 90 : Math.exp(-(dt - 90) / 420);
        if (e < 0.02) continue;
        fl.push([f.j, e]);
        g.strokeStyle = rgba(C.ros, (C.dark ? 0.75 : 0.7) * e);
        g.lineWidth = 1.3;
        g.beginPath(); strokeThread(g, threadPts(f.j), 1); g.stroke();
      }
    }

    // 4. Rosetta dots: glow + core
    const glow = (x, y, s) => {
      const r = sprite.rad * s;
      g.drawImage(sprite.c, x - r, y - r, 2 * r, 2 * r);
    };
    const igArr = new Float32Array(KTop);
    for (let j = 0; j < KTop; j++) igArr[j] = trans ? ignite(j, a, b, p) : 1;
    if (!C.dark) g.globalCompositeOperation = "source-over";
    for (let j = 0; j < KTop; j++) {
      const v = igArr[j];
      if (v <= 0.01) continue;
      g.globalAlpha = v;
      glow(px(0, L.g.L.order[j]), py(0, L.g.L.order[j]), 0.6 + 0.4 * v);
      glow(px(1, L.g.R.order[j]), py(1, L.g.R.order[j]), 0.6 + 0.4 * v);
    }
    for (const [j, e] of fl) {
      g.globalAlpha = e;
      glow(px(0, L.g.L.order[j]), py(0, L.g.L.order[j]), 1.9);
      glow(px(1, L.g.R.order[j]), py(1, L.g.R.order[j]), 1.9);
    }
    g.globalCompositeOperation = "source-over";
    g.fillStyle = C.core;
    const cr = L.rosR * 1.55;
    for (let j = 0; j < KTop; j++) {
      const v = igArr[j];
      if (v <= 0.01) continue;
      g.globalAlpha = v;
      g.beginPath();
      dotShape(g, px(0, L.g.L.order[j]), py(0, L.g.L.order[j]), cr * (0.5 + 0.5 * v));
      dotShape(g, px(1, L.g.R.order[j]), py(1, L.g.R.order[j]), cr * (0.5 + 0.5 * v));
      g.fill();
    }
    if (fl.length) {
      g.fillStyle = C.hot;
      for (const [j, e] of fl) {
        g.globalAlpha = e;
        g.beginPath();
        dotShape(g, px(0, L.g.L.order[j]), py(0, L.g.L.order[j]), cr * 1.15);
        dotShape(g, px(1, L.g.R.order[j]), py(1, L.g.R.order[j]), cr * 1.15);
        g.fill();
      }
    }
    g.globalAlpha = 1;

    // 4b. inspected pair: veil the rest, then its thread and both ends on top
    if (hover && !trans && hover.j < L.g.K[level]) {
      const j = hover.j;
      g.fillStyle = rgba(C.page, C.dark ? 0.6 : 0.55);
      g.fillRect(0, 0, L.W, L.H);
      const xL = px(0, L.g.L.order[j]), yL = py(0, L.g.L.order[j]);
      const xR = px(1, L.g.R.order[j]), yR = py(1, L.g.R.order[j]);
      g.strokeStyle = C.rosText;
      g.lineWidth = 1.6;
      g.beginPath(); strokeThread(g, threadPts(j), 1); g.stroke();
      if (C.dark) g.globalCompositeOperation = "lighter";
      glow(xL, yL, 2.2); glow(xR, yR, 2.2);
      g.globalCompositeOperation = "source-over";
      g.fillStyle = C.hot;
      g.beginPath(); dotShape(g, xL, yL, cr * 1.3); dotShape(g, xR, yR, cr * 1.3); g.fill();
      g.strokeStyle = C.rosText;
      g.lineWidth = 1.4;
      const ring = cr * 3.2;
      g.beginPath();
      g.moveTo(xL + ring, yL); g.arc(xL, yL, ring, 0, TAU);
      g.moveTo(xR + ring, yR); g.arc(xR, yR, ring, 0, TAU);
      g.stroke();
    }

    // 5. text
    const R = S[a].R + (S[b].R - S[a].R) * q;
    const fa = S[a].R / S[a].x, fb = S[b].R / S[b].x;
    const frac = fa + (fb - fa) * q;
    const xv = S[a].x + (S[b].x - S[a].x) * q;
    const s = q < 0.5 ? a : b;
    tCountNum.nodeValue = fmtInt(R);
    tFracNum.nodeValue = `${(frac * 100).toFixed(1)}%`;
    tFracLab.textContent = `of ${fmtInt(xv)} neurons`;
    tNameA.textContent = S[s].a;
    tNameB.textContent = S[s].b;
    // names hug their own cloud as it grows (the two models can differ in size)
    [tNameA, tNameB].forEach((el, side) => {
      const ny = Math.min(L.H - 10, L.cy + scl[side] * V.bottom * L.Ry * 1.02 + (L.mobile ? 24 : 30));
      el.setAttribute("y", ny.toFixed(1));
    });
  }

  function placeText() {
    const { W, H, cy, mobile, cxL, cxR } = L;
    const set = (el, x, y, anchor) => {
      el.setAttribute("x", x); el.setAttribute("y", y); el.setAttribute("text-anchor", anchor);
    };
    if (!mobile) {
      const dx = 130;
      set(tCount, W / 2 - dx, 46, "middle");
      set(tCountLab, W / 2 - dx, 72, "middle");
      set(tFrac, W / 2 + dx, 46, "middle");
      set(tFracLab, W / 2 + dx, 72, "middle");
    } else {
      set(tCount, 2, 34, "start");
      set(tCountLab, 2, 56, "start");
      set(tFrac, W - 2, 34, "end");
      set(tFracLab, W - 2, 56, "end");
    }
    tFracLab.setAttribute("class", "hp-lab");
    set(tNameA, cxL, H - 10, "middle");
    set(tNameB, cxR, H - 10, "middle");
    ov.classList.toggle("is-mobile", mobile);
  }

  function describe(s) {
    const f = ((S[s].R / S[s].x) * 100).toFixed(1);
    return `${S[s].a} and ${S[s].b}: ${fmtInt(S[s].R)} Rosetta Neurons, ${f}% of ${fmtInt(S[s].x)} neurons. ` +
      `Each cloud shows one dot per ${L ? L.ratio : 100} neurons; the arrangement is illustrative.`;
  }

  // Scale the buttons mark. A click marks its target at once; during autoplay the mark follows
  // the drawing (the current scale until the morph is halfway, as the model names do).
  function markedScale(now = performance.now()) {
    if (!trans) return level;
    if (!trans.auto) return trans.to;
    return (now - trans.t0) / trans.dur < 0.5 ? trans.from : trans.to;
  }
  let marked = -1;
  function syncControls() {
    const target = markedScale();
    marked = target;
    btns.forEach((b, i) => {
      b.setAttribute("aria-checked", String(i === target));
      b.setAttribute("aria-pressed", String(i === target));
      b.tabIndex = i === target ? 0 : -1;
    });
    if (!motionOK()) { playBtn.hidden = true; return; }
    playBtn.hidden = false;
    playBtn.textContent = playing ? "Pause" : (level === LAST && !trans ? "Replay" : "Play");
    playBtn.setAttribute("aria-label", playing ? "Pause the growth animation" : "Play the growth from 160M to 12B");
  }

  // ------------------------------------------------------------- loop ------
  function wantLoop() {
    return visible && !document.hidden && !ctx.static && (trans || motionOK());
  }
  function kick() { if (L && !raf && wantLoop()) raf = requestAnimationFrame(frame); }

  function frame(now) {
    raf = 0;
    if (trans && now - trans.t0 >= trans.dur) {
      level = trans.to; trans = null;
      live.textContent = describe(level);
      canvas.setAttribute("aria-label", describe(level));
      if (queue.length) startTrans(queue.shift(), now + (ctx.reducedMotion ? 0 : 380), true);
      else { playing = false; }
      syncControls();
    }
    if (trans && markedScale(now) !== marked) syncControls();
    if (!trans && motionOK()) ambient(now);
    draw(now);
    if (wantLoop()) raf = requestAnimationFrame(frame);
  }

  function ambient(now) {
    const K = L.g.K[level];
    const rate = 380 / Math.sqrt(Math.max(1, K)) + 70;   // more pairs -> a little busier
    if (now - lastFlash > rate) {
      lastFlash = now;
      flashes.push({ j: Math.floor(Math.random() * K), t0: now });
      if (flashes.length > 14) flashes.shift();
    }
    if (now - lastFlick > 55) {
      lastFlick = now;
      for (let k = 0; k < 2; k++) {
        const side = Math.random() < 0.5 ? 0 : 1;
        const i = Math.floor(Math.random() * L.g.n[side][level]);
        const G = side ? L.g.R : L.g.L;
        if (G.rank[i] >= K) flicks.push({ side, i, t0: now });
      }
      while (flicks.length > 60) flicks.shift();
    }
  }

  function startTrans(to, t0, auto = false) {
    if (hover) setHover(null);
    const from = level;
    if (to === from) { syncControls(); return; }
    const steps = Math.abs(to - from);
    trans = { from, to, t0, dur: 1250 + 250 * (steps - 1), auto };
    syncControls();
    kick();
  }

  function goTo(i, { fromUser = true } = {}) {
    i = Math.max(0, Math.min(LAST, i));
    if (fromUser) { playing = false; queue = []; }
    if (i === (trans ? trans.to : level)) { syncControls(); return; }
    if (trans) { level = trans.to; trans = null; }
    if (!motionOK() || ctx.static) {
      if (hover) setHover(null);
      level = i; trans = null;
      live.textContent = describe(level);
      canvas.setAttribute("aria-label", describe(level));
      syncControls(); draw(performance.now());
      return;
    }
    startTrans(i, performance.now());
  }

  function play({ firstView = false } = {}) {
    played = true;
    if (!motionOK()) { goTo(LAST); return; }
    playing = true;
    if (trans) { level = trans.to; trans = null; }
    queue = [];
    let start = level === LAST ? 0 : level;
    if (level === LAST) { level = 0; bgKey = ""; }
    for (let s = start + 1; s <= LAST; s++) queue.push(s);
    syncControls();
    // hold 160M before growing: longer on the first, automatic play so it registers
    const t = performance.now() + (start === 0 ? (firstView ? FIRST_HOLD_MS : 650) : 0);
    if (queue.length) startTrans(queue.shift(), t, true);
    draw(performance.now());
    kick();
  }

  // ------------------------------------------------------------ inspect ----
  // Glowing pair j at the settled scale opens hero_pairs.json
  // scales[tag].pairs[j % n]: a hand-picked, labeled matched Pythia/OPT unit
  // pair from that scale (which dot gets which pair is arbitrary, as the
  // dots' places are).
  function loadPairs() {
    if (!pairsLoad) {
      pairsLoad = ctx.data("hero_pairs.json")
        .then((d) => { pairsData = d; if (hover) showCard(); })
        .catch(() => { pairsData = { scales: {} }; });
    }
    return pairsLoad;
  }
  const pairAt = (j, s = level) => {
    if (!pairsData) return undefined;                       // still loading
    const e = pairsData.scales[S[s].tag];
    return e && e.pairs.length ? e.pairs[j % e.pairs.length] : null;
  };

  function hitTest(x, y, touch, s = level) {
    if (!L) return null;
    const K = L.g.K[s];
    let best = null, bd = (touch ? 16 : Math.max(8, L.rosR * 5)) ** 2;
    for (let j = 0; j < K; j++) {
      if (pairAt(j, s) === null) continue;                  // no pairs for this scale
      for (let side = 0; side < 2; side++) {
        const i = (side ? L.g.R : L.g.L).order[j];
        const d = (px(side, i) - x) ** 2 + (py(side, i) - y) ** 2;
        if (d < bd) { bd = d; best = { j, side }; }
      }
    }
    return best;
  }

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const shortName = (m) => m.replace(/-\d.*$/, "");            // "Pythia-12B" -> "Pythia"
  const tokText = (t) => {
    t = t.replace(/\r?\n/g, "↵").replace(/\t/g, "⇥");
    return t.length > 16 ? `${t.slice(0, 8)}…${t.slice(-5)}` : t;
  };

  function strip(toks, focus, mx) {
    const s = el("div", "hp-strip");
    const line = el("div", "hp-line");
    toks.forEach(([t, a], i) => {
      const sp = el("span", "hp-tok", tokText(t));
      sp.style.setProperty("--a", Math.max(0, Math.min(1, a / (mx || 1))).toFixed(3));
      if (i >= focus[0] && i < focus[1]) sp.classList.add("is-focus");
      line.append(sp);
    });
    s.append(line);
    s.__f = focus;
    return s;
  }
  function centerStrips() {
    card.querySelectorAll(".hp-strip").forEach((s) => {
      const line = s.firstChild, [f0, f1] = s.__f;
      const a = line.children[f0], b = line.children[Math.max(f0, f1 - 1)];
      if (!a || !b) return;
      const mid = (a.offsetLeft + b.offsetLeft + b.offsetWidth) / 2;
      line.style.transform = `translateX(${Math.round(s.clientWidth / 2 - mid)}px)`;
    });
  }

  function showCard() {
    if (!hover) { card.classList.remove("is-on"); return; }
    const sc = S[level], P = pairAt(hover.j);
    card.replaceChildren();
    card.append(el("div", "hp-card-kicker", `Rosetta Neuron pair · ${sc.tag}`));
    if (P === undefined) {
      card.append(el("div", "hp-card-note", "Loading the matched units…"));
    } else if (P) {
      card.append(el("div", "hp-card-title", P.lab));
      if (P.ex && P.ex.length) card.append(el("div", "hp-card-ex", `e.g. ${P.ex.join(" · ")}`));
      const units = el("div", "hp-card-units");
      const row = (name, u) => {
        units.append(el("span", "hp-card-model", name), el("span", "viz-chip viz-chip--quiet", `L${u[0]}/U${u[1]}`));
      };
      row(sc.a, P.p);
      row(sc.b, P.o);
      card.append(units);
      if (P.c && P.c.length) {
        const cs = el("div", "hp-card-ctxs");
        P.c.forEach((c) => {
          const g = el("div", "hp-card-ctx");
          g.append(el("span", "hp-card-rname", shortName(sc.a)), strip(c.p, c.pf, P.p[2]),
            el("span", "hp-card-rname", shortName(sc.b)), strip(c.o, c.of, P.o[2]));
          cs.append(g);
        });
        card.append(cs);
        card.append(el("div", "hp-card-note", "Top activating context"));
      } else {
        card.append(el("div", "hp-card-note", `Ids and label from the paper (Fig. ${P.fig}); activations for this pair of models are not included here.`));
      }
    }
    card.classList.add("is-on");
    // place: desktop, centred between the clouds (the ringed pair stays visible
    // on both sides); phone, in the flow under the picture, which it would cover
    card.classList.toggle("is-flow", L.mobile);
    if (L.mobile) {
      if (card.parentNode !== stage) art.after(card);
      card.style.width = card.style.left = card.style.top = "";
    } else {
      if (card.parentNode !== art) art.append(card);
      const cw = Math.min(390, L.W - 8);
      card.style.width = `${cw}px`;
      card.style.left = `${Math.round((L.W - cw) / 2)}px`;
      card.style.top = `${Math.round(Math.max(0, Math.min(L.H - card.offsetHeight, L.cy - card.offsetHeight / 2)))}px`;
    }
    centerStrips();
  }

  function setHover(h, pin = false) {
    pinned = !!h && pin;
    if ((h && h.j) === (hover && hover.j) && !!h === !!hover) return;
    hover = h;
    canvas.style.cursor = h ? "pointer" : "";
    showCard();
    draw(performance.now());
  }
  const local = (e) => {
    const r = canvas.getBoundingClientRect(), z = pageZoom();
    return [(e.clientX - r.left) / z, (e.clientY - r.top) / z];
  };
  canvas.addEventListener("pointerenter", loadPairs);
  // While the growth animation runs, test against the scale on screen (the
  // nearer end of the transition); a hit stops the animation there.
  function hitAnywhen(x, y, touch) {
    if (!trans) return hitTest(x, y, touch);
    const q = smooth(clamp01((performance.now() - trans.t0) / trans.dur));
    const s = q < 0.5 ? trans.from : trans.to;
    const h = hitTest(x, y, touch, s);
    if (h) {
      playing = false; played = true; queue = []; trans = null; level = s;
      live.textContent = describe(level);
      canvas.setAttribute("aria-label", describe(level));
      syncControls();
    }
    return h;
  }
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch" || pinned) return;
    loadPairs();
    const [x, y] = local(e);
    setHover(hitAnywhen(x, y, false));
  });
  canvas.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch" && !pinned) setHover(null); });
  canvas.addEventListener("click", (e) => {
    loadPairs().then(() => {
      const [x, y] = local(e);
      const h = hitAnywhen(x, y, e.pointerType === "touch" || (e.sourceCapabilities && e.sourceCapabilities.firesTouchEvents));
      if (h && pinned && hover && h.j === hover.j) setHover(null);   // tap the same pair again to close
      else setHover(h, !!h);
    });
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && hover) setHover(null); });

  // ------------------------------------------------------------- events ----
  playBtn.addEventListener("click", () => {
    if (playing) { playing = false; queue = []; syncControls(); return; }
    play();
  });
  segWrap.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) goTo(+b.dataset.i);
  });
  segWrap.addEventListener("keydown", (e) => {
    const cur = trans ? trans.to : level;
    let n = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") n = cur + 1;
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") n = cur - 1;
    else if (e.key === "Home") n = 0;
    else if (e.key === "End") n = LAST;
    if (n === null) return;
    e.preventDefault();
    n = Math.max(0, Math.min(LAST, n));
    goTo(n);
    btns[n].focus();
  });
  // drag to scrub across the steps
  let dragging = false;
  const pick = (e) => {
    const r = segWrap.getBoundingClientRect();
    const i = Math.max(0, Math.min(LAST, Math.floor(((e.clientX - r.left) / r.width) * S.length)));
    if (i !== (trans ? trans.to : level)) goTo(i);
  };
  segWrap.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    dragging = true;
    pick(e);
    const b = btns[trans ? trans.to : level];
    if (b) b.focus({ preventScroll: true });
    try { segWrap.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
  });
  segWrap.addEventListener("pointermove", (e) => { if (dragging) pick(e); });
  const endDrag = () => { dragging = false; };
  segWrap.addEventListener("pointerup", endDrag);
  segWrap.addEventListener("pointercancel", endDrag);

  document.addEventListener("visibilitychange", kick);
  if (typeof IntersectionObserver !== "undefined") {
    new IntersectionObserver((es) => {
      for (const e of es) visible = e.isIntersecting;
      kick();
    }, { threshold: 0 }).observe(ctx.el);
  }
  ctx.onMotionPref(() => {
    if (!motionOK()) { playing = false; queue = []; trans = null; level = LAST; bgKey = ""; }
    syncControls(); draw(performance.now()); kick();
  });

  // ------------------------------------------------------------- render ----
  function render() {
    stage.style.minHeight = "";        // the loader's placeholder height; the figure sizes itself once drawn
    L = layout();
    C = colors();
    sizeCanvas();
    C.grad = threadGradient(ctx2d);
    makeSprite();
    bgKey = "";
    placeText();
    canvas.setAttribute("aria-label", describe(trans ? trans.to : level));
    syncControls();
    if (hover) showCard();
    draw(performance.now());
    kick();
  }

  if (document.fonts && document.fonts.ready) { try { await document.fonts.ready; } catch (e) { /* ignore */ } }
  render();
  loadPairs();                         // small (~33 KB): fetch now so the first hover card is instant

  // Autoplay once, the first time the hero is in view.
  ctx.onVisible(() => { if (!played && motionOK() && !ctx.static) play({ firstView: true }); }, { threshold: 0.35 });

  return { render };
}
