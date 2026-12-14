/**
 * neuron-explorer: a gallery of real Rosetta Neurons.
 *
 * DATA:
 *   - static/rosetta/data/examples_language.json : 28 Pythia neurons (20 annotated Rosetta, 4 unannotated
 *     Rosetta, 4 non-Rosetta), their matched partner units, Pearson r, and per-token activations of every
 *     model on the same text (Pile validation). Labels and example words = the paper's LLM annotations.
 *     Token shading = activation / that unit's max over its stored top-20 contexts (max_activation_top20),
 *     negatives clamped to 0, as the file's _meta.activation_semantics recommends.
 *   - static/rosetta/data/examples_vision.json : Rosetta pairs (DiT vs OpenCLIP, paper Figs. 14-18) and
 *     OpenCLIP ViT-L/14 Rosetta vs non-Rosetta units (Figs. 21/22). No r is shown for vision, as in the paper.
 *   Unit ids shown are the paper's caption ids (layer/unit fields).
 *   - static/rosetta/img/neuron-explorer/*_map.png : the activation maps of those figures, decoded from
 *     their viridis colouring back to 0-255 (per-image min-max, as drawn in the paper) so they can be
 *     recoloured on the page (viridis, as in the paper).
 */

export const css = true;

const FAMILY_SHORT = { pythia: "Pythia", gpt2: "GPT2", opt: "OPT", qwen: "Qwen2.5" };
const SCALES = ["160M", "410M", "2.8B", "6.9B", "12B"];
const DEFAULT_NEURON = "pythia-160m_L0_U2626";   // "Abbreviated months": one crisp peak (" Nov") in all three models
const SHOW_CONTRAST = false;   // vision "Rosetta vs. Non-Rosetta" view (Figs. 21/22): hidden for now, code and data kept
const MAX_CTX = 5;   // always the top 5 contexts by rank

// On-screen px per CSS px: the page may be scaled with CSS `zoom` (static/css/media.css),
// and getBoundingClientRect()/clientX are in on-screen px. 1 when the page is not zoomed.
const pageZoom = () => {
  const h = document.documentElement;
  return (h.getBoundingClientRect().width / h.offsetWidth) || 1;
};

export default async function mount(stage, ctx) {
  const lang = await ctx.data("examples_language.json");
  // data-mode="contrast": a standalone Rosetta vs. Non-Rosetta figure (paper Figs. 19/20 for Pythia-6.9B,
  // Figs. 21/22 for OpenCLIP ViT-L/14), one layer at a time
  const CONTRAST = ctx.opts.mode === "contrast";
  let vis = null;   // loaded on first use

  // ---------------------------------------------------------------- helpers
  const h = (tag, cls, attrs, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (attrs) for (const [k, v] of Object.entries(attrs)) if (v != null && v !== false) e.setAttribute(k, v === true ? "" : v);
    if (text != null) e.textContent = text;
    return e;
  };
  const chip = (text, extra = "") => h("span", `viz-chip viz-chip--quiet ${extra}`, null, text);
  const uid = (L, U) => `L${L}/U${U}`;
  const motionOK = () => !ctx.reducedMotion;
  const isPhone = () => ctx.width() < 560;

  // ---------------------------------------------------------------- language model
  const neurons = lang.neurons.map((n) => {
    const models = [{ model: n.anchor.model, display: n.anchor.display, family: "pythia", layer: n.anchor.layer,
      unit: n.anchor.unit, max: n.anchor.max_activation_top20, r: null, anchor: true }]
      .concat(n.partners.map((p) => ({ model: p.model, display: p.display, family: p.family, layer: p.layer,
        unit: p.unit, max: p.max_activation_top20, r: p.correlation, anchor: false })));
    return { ...n, models };
  });
  const byId = new Map(neurons.map((n) => [n.id, n]));
  const labeled = (s) => neurons.filter((n) => n.scale === s && n.kind === "rosetta" && n.label);
  // kept in the data for later use, not shown in the explorer for now (see drawLanguageControls)
  const extraRosetta = neurons.filter((n) => n.kind === "rosetta" && !n.label);   // unannotated 6.9B Rosetta units (paper Fig. 19)
  const nonRosetta = neurons.filter((n) => n.kind === "non_rosetta");             // 6.9B non-Rosetta units (paper Fig. 20)
  // contrast mode: one Rosetta and one non-Rosetta Pythia-6.9B unit from the same layer
  const LPAIRS = [...new Set(extraRosetta.map((n) => n.anchor.layer))].sort((a, b) => a - b)
    .map((L) => ({ L, ros: extraRosetta.find((n) => n.anchor.layer === L), non: nonRosetta.find((n) => n.anchor.layer === L) }))
    .filter((p) => p.ros && p.non);

  // ---------------------------------------------------------------- state
  const startId = byId.has(ctx.opts.neuron) ? ctx.opts.neuron : DEFAULT_NEURON;
  const state = {
    mode: ctx.opts.view === "vision" ? "vision" : "language",
    scale: byId.get(startId).scale,
    neuron: startId,
    showAll: false,
    // Rosetta vs. Non-Rosetta (OpenCLIP ViT-L/14) view: kept, hidden for now; set SHOW_CONTRAST to bring it back
    vMode: CONTRAST || (SHOW_CONTRAST && ctx.opts.vmode === "contrast") ? "contrast" : "pairs",
    lLayer: CONTRAST && LPAIRS.length ? LPAIRS[0].L : null,
    vScale: /^1[4-8]$/.test(ctx.opts.vscale || "") ? ctx.opts.vscale : "14",
    vPair: null,
    vLayer: [0, 8, 14].includes(+ctx.opts.vlayer) && ctx.opts.vlayer != null ? +ctx.opts.vlayer : 14,
  };
  let firstPaint = true;

  // ---------------------------------------------------------------- DOM skeleton
  const root = h("div", "ne-root");
  stage.append(root);
  const top = h("div", "ne-controls");
  const sub = h("div", "ne-sub");
  const panel = h("div", "ne-panel", { "aria-live": "polite" });
  const tip = h("div", "viz-tooltip", { role: "tooltip" });
  root.append(top, sub, panel, tip);

  function segControl(items, current, onPick, label) {
    const g = h("div", "viz-seg", { role: "group", "aria-label": label });
    for (const it of items) {
      const b = h("button", null, { type: "button", "aria-pressed": String(it.id === current) }, it.label);
      b.addEventListener("click", () => onPick(it.id));
      g.append(b);
    }
    return g;
  }

  // ================================================================ LANGUAGE
  function trioText(scale) {
    const n = neurons.find((x) => x.scale === scale && x.kind === "rosetta");
    return n ? n.models.map((m) => m.display).join(" · ") : "";
  }

  function pill(n, { mono = false, text } = {}) {
    const b = h("button", "ne-pill", { type: "button", "aria-pressed": String(n.id === state.neuron) });
    b.append(h("span", `ne-dot${n.kind === "non_rosetta" ? " is-non" : ""}`, { "aria-hidden": "true" }));
    b.append(h("span", mono ? "ne-mono" : null, null, text || n.label));
    b.setAttribute("aria-label", `${n.kind === "non_rosetta" ? "Non-Rosetta" : "Rosetta"} neuron ${n.label || uid(n.anchor.layer, n.anchor.unit)}`);
    b.addEventListener("click", () => { state.neuron = n.id; state.showAll = false; drawLanguage(true); });
    return b;
  }

  function drawLanguageControls() {
    sub.replaceChildren();
    const scaleSeg = segControl(SCALES.map((s) => ({ id: s, label: `~${s}` })), state.scale, (s) => {
      state.scale = s;
      const first = labeled(s)[0];
      if (first) state.neuron = first.id;
      state.showAll = false;
      drawLanguage(true);
    }, "Model scale");
    const row = h("div", "ne-controls");
    row.append(scaleSeg, h("span", "ne-trio", null, trioText(state.scale)));
    sub.append(row);

    const pills = h("div", "ne-pills", { role: "group", "aria-label": `Rosetta neurons at ${state.scale}` });
    labeled(state.scale).forEach((n) => pills.append(pill(n)));
    sub.append(pills);
    // only the annotated Rosetta Neurons are listed (the unannotated and non-Rosetta 6.9B units are not shown)
  }

  function orderedContexts(n) {
    // the neuron's top contexts in rank order (0 = strongest); only the top MAX_CTX are shown
    return [...n.contexts].sort((a, b) => a.rank - b.rank);
  }

  function visibleText(t) {
    // Literal token text with visible control characters: newline -> ↵, tab -> ⇥, \r dropped;
    // a token that is only spaces (code indentation) shows them as faint middle dots.
    const frag = document.createDocumentFragment();
    const allSpace = /^[ \t\r\n]+$/.test(t);
    const parts = t.replace(/\r/g, "").split(/(\n|\t| +)/);
    for (const p of parts) {
      if (!p) continue;
      if (p === "\n") frag.append(h("span", "ne-ws", null, "↵"));
      else if (p === "\t") frag.append(h("span", "ne-ws", null, "⇥"));
      else if (allSpace && /^ +$/.test(p)) frag.append(h("span", "ne-ws", null, "·".repeat(p.length)));
      else frag.append(document.createTextNode(p));
    }
    return frag;
  }

  // Byte-level BPE splits a multi-byte character (’, “, è) over two tokens and each piece was stored with the
  // whole character, so it would show twice ("““If"): drop the repeat from the second piece, merging the two
  // (max activation) when nothing else is left.
  function undouble(tokens, focus) {
    const out = [], idx = [];
    tokens.forEach((tk) => {
      const prev = out[out.length - 1];
      let t = tk.t;
      const c = prev && prev.t ? prev.t[prev.t.length - 1] : "";
      if (c && c.charCodeAt(0) > 127 && t.startsWith(c)) {
        t = t.slice(c.length);
        if (!t) { out[out.length - 1] = { ...prev, a: Math.max(prev.a || 0, tk.a || 0) }; idx.push(out.length - 1); return; }
      }
      out.push({ ...tk, t }); idx.push(out.length - 1);
    });
    const [f0, f1] = focus || [0, 0];
    return { tokens: out, focus: f1 > f0 ? [idx[f0], idx[f1 - 1] + 1] : [0, 0] };
  }

  function stripFor(model, entry0) {
    const entry = undouble(entry0.tokens, entry0.focus);
    const strip = h("div", "ne-strip");
    const line = h("div", "ne-line");
    const [f0, f1] = entry.focus || [0, 0];
    entry.tokens.forEach((tk, i) => {
      const s = h("span", "ne-tok");
      s.append(visibleText(tk.t));
      const a = Math.max(0, Math.min(1, (tk.a || 0) / (model.max || 1)));
      s.__a = a;
      s.__d = { model: model.display, t: tk.t, raw: tk.a, max: model.max };
      s.__dist = i < f0 ? f0 - i : i >= f1 ? i - f1 + 1 : 0;
      if (i >= f0 && i < f1) s.classList.add("is-focus");
      line.append(s);
    });
    strip.append(line);
    strip.__line = line;
    strip.__focus = [f0, f1];
    return strip;
  }

  function alignStrips() {
    const strips = panel.querySelectorAll(".ne-strip");
    let cx = null, W = 0;
    const reach = [];                       // how far each row's text extends left/right of its peak
    strips.forEach((strip) => {
      const line = strip.__line;
      if (!line) return;
      const toks = line.children;
      const [f0, f1] = strip.__focus;
      const a = toks[f0], b = toks[Math.max(f0, f1 - 1)];
      if (!a || !b) return;
      const center = (a.offsetLeft + b.offsetLeft + b.offsetWidth) / 2;
      W = strip.clientWidth;
      line.style.transform = `translateX(${Math.round(W / 2 - center)}px)`;
      const first = toks[0], last = toks[toks.length - 1];
      reach.push(center - first.offsetLeft, last.offsetLeft + last.offsetWidth - center);
      if (cx == null) {
        const sr = strip.getBoundingClientRect(), pr = panel.querySelector(".ne-ctxs").getBoundingClientRect();
        cx = (sr.left - pr.left) / pageZoom() + W / 2;
      }
    });
    // One visible window for every row: the same half-width on both sides of the peak, so all rows
    // are the same length. It is set by the shorter rows (20th percentile of their reach), so rows
    // rarely end before the window does, and never exceeds the strip.
    if (reach.length && W) {
      reach.sort((x, y) => x - y);
      const q = reach[Math.floor(0.2 * (reach.length - 1))];
      const half = Math.max(90, Math.min(W / 2 - 4, q));
      panel.style.setProperty("--ne-half", `${Math.round(half)}px`);
    }
    if (cx != null) panel.querySelectorAll(".ne-guide").forEach((g) => { g.style.left = `${Math.round(cx)}px`; });
  }

  function ripple(animate) {
    const toks = panel.querySelectorAll(".ne-tok");
    if (!animate || !motionOK()) {
      toks.forEach((t) => { t.style.transition = "none"; t.style.setProperty("--a", t.__a.toFixed(3)); });
      requestAnimationFrame(() => toks.forEach((t) => { t.style.transition = ""; }));
      return;
    }
    toks.forEach((t) => { t.style.transition = "none"; t.style.setProperty("--a", "0"); });
    requestAnimationFrame(() => requestAnimationFrame(() => {
      toks.forEach((t) => {
        t.style.transition = "";
        t.style.transitionDelay = `${Math.min(14, t.__dist) * 38 + (t.__ctx || 0) * 70}ms`;
        t.style.setProperty("--a", t.__a.toFixed(3));
      });
    }));
  }

  function drawLanguagePanel(animate) {
    const n = byId.get(state.neuron);
    panel.replaceChildren();
    const isNon = n.kind === "non_rosetta";

    // head: kind + label + annotation examples | model table
    const head = h("div", "ne-head");
    const left = h("div");
    if (n.label) {
      left.append(h("div", "ne-title", null, n.label));
      if (n.label_examples && n.label_examples.length) {
        const ex = h("div", "ne-examples");
        ex.append(h("span", "ne-examples-label", null, "e.g."));
        n.label_examples.forEach((w) => ex.append(chip(w)));
        left.append(ex);
      }
    } else if (isNon) {
      left.append(h("div", "ne-title is-muted", null, "Unannotated"));
      left.append(h("div", "ne-note", null, "Not among the Rosetta Neurons matched across Pythia-6.9B, Qwen2.5-7B and OPT-6.7B, so only its own activations are shown."));
    } else {
      left.append(h("div", "ne-title is-muted", null, "Unannotated"));
    }
    const table = h("div", "ne-models", { role: "table", "aria-label": "Matched units" });
    n.models.forEach((m) => {
      table.append(h("span", "ne-mname", null, m.display), chip(uid(m.layer, m.unit)));
    });
    head.append(left, table);
    panel.append(head);

    // contexts
    const list = h("div", "ne-ctxs");
    list.append(h("div", "ne-guide", { "aria-hidden": "true" }));
    const cs = orderedContexts(n);
    const shown = cs.slice(0, MAX_CTX);
    shown.forEach((c, ci) => {
      const g = h("div", "ne-ctx", { role: "group", "aria-label": `Context ${ci + 1}: ${c.text.replace(/\s+/g, " ").trim()}` });
      n.models.forEach((m) => {
        const entry = c.models.find((e) => e.model === m.model);
        g.append(h("div", "ne-rname", null, FAMILY_SHORT[m.family] || m.display));
        if (entry && entry.tokens && entry.tokens.length) {
          const s = stripFor(m, entry);
          s.querySelectorAll(".ne-tok").forEach((t) => { t.__ctx = ci; });
          g.append(s);
        } else {
          g.append(h("div", "ne-missing", null, "No activations stored for this context"));
        }
      });
      list.append(g);
    });
    panel.append(list);
    alignStrips();
    ripple(animate);
  }

  // ---- contrast mode (language): Rosetta block above a same-layer non-Rosetta block, Pythia-6.9B only
  function drawContrastLangControls() {
    sub.replaceChildren();
    const row = h("div", "ne-controls");
    row.append(segControl(LPAIRS.map((p) => ({ id: p.L, label: `Layer ${p.L}` })), state.lLayer,
      (L) => { state.lLayer = L; drawLanguage(true); }, "Layer"));
    row.append(h("span", "ne-trio", null, "Pythia-6.9B"));
    sub.append(row);
  }
  function drawContrastLangPanel(animate) {
    panel.replaceChildren();
    const p = LPAIRS.find((x) => x.L === state.lLayer) || LPAIRS[0];
    [[p.ros, false], [p.non, true]].forEach(([n, isNon], bi) => {
      const kind = isNon ? "Non-Rosetta" : "Rosetta";
      const block = h("div", "ne-vblock");
      const lab = h("div", "ne-vrow-label");
      lab.append(h("span", `ne-kind${isNon ? " is-non" : ""}`, null, kind), chip(uid(n.anchor.layer, n.anchor.unit)));
      block.append(lab);
      const m = n.models[0];                       // the Pythia-6.9B unit itself
      const list = h("div", "ne-ctxs is-single");
      list.append(h("div", "ne-guide", { "aria-hidden": "true" }));
      orderedContexts(n).slice(0, MAX_CTX).forEach((c, ci) => {
        const g = h("div", "ne-ctx", { role: "group", "aria-label": `${kind} neuron, context ${ci + 1}: ${c.text.replace(/\s+/g, " ").trim()}` });
        const entry = c.models.find((e) => e.model === m.model);
        if (entry && entry.tokens && entry.tokens.length) {
          const st = stripFor(m, entry);
          st.querySelectorAll(".ne-tok").forEach((t) => { t.__ctx = ci + bi * MAX_CTX; });
          g.append(st);
        } else {
          g.append(h("div", "ne-missing", null, "No activations stored for this context"));
        }
        list.append(g);
      });
      block.append(list);
      if (!isNon) block.style.marginBottom = "18px";
      panel.append(block);
    });
    alignStrips();
    ripple(animate);
  }

  function drawLanguage(animate) {
    if (CONTRAST) { drawTop(); drawContrastLangControls(); drawContrastLangPanel(animate); return; }
    drawTop();
    drawLanguageControls();
    drawLanguagePanel(animate);
  }

  // tooltip for tokens (pointer only; the fallback text and aria labels carry the content)
  panel.addEventListener("pointerover", (ev) => {
    const t = ev.target.closest && ev.target.closest(".ne-tok");
    if (!t || !t.__d) return;
    const d = t.__d;
    tip.replaceChildren();
    tip.append(h("b", null, null, d.model), document.createTextNode("  "));
    const lit = h("span", "ne-mono", null, JSON.stringify(d.t).slice(1, -1));
    tip.append(lit, h("br"), document.createTextNode(`Activation ${d.raw.toFixed(2)}`),
      h("span", null, { style: "color:var(--viz-ink-2)" }, `  (top-20 max ${d.max.toFixed(2)})`));
    const rr = root.getBoundingClientRect(), tr = t.getBoundingClientRect();
    tip.classList.add("is-on");
    const tw = tip.offsetWidth;
    const z = pageZoom();
    let x = (tr.left - rr.left + tr.width / 2) / z - tw / 2;
    x = Math.max(0, Math.min(rr.width / z - tw, x));
    tip.style.left = `${x}px`;
    tip.style.top = `${(tr.top - rr.top) / z - tip.offsetHeight - 8}px`;
  });
  panel.addEventListener("pointerout", (ev) => {
    if (ev.target.closest && ev.target.closest(".ne-tok")) tip.classList.remove("is-on");
  });

  // ================================================================ VISION
  const imgCache = new Map();
  function loadImg(src) {
    if (!imgCache.has(src)) {
      imgCache.set(src, new Promise((res, rej) => {
        const i = new Image();
        i.decoding = "async";
        i.onload = () => res(i);
        i.onerror = () => rej(new Error(`image failed: ${src}`));
        i.src = src;
      }));
    }
    return imgCache.get(src);
  }
  const hexRGB = (s, fb) => {
    s = (s || "").trim();
    const m = s.match(/^#([0-9a-f]{6})$/i);
    if (m) return [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16));
    const r = s.match(/(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
    return r ? [+r[1], +r[2], +r[3]] : fb;
  };

  // Activation overlay: viridis(s) blended 50/50 over the colour photo, as in the paper's figures
  // (s = decoded map value in [0, 1], scaled per image).
  // viridis colormap (polynomial fit to matplotlib's viridis), t in [0, 1] -> [r, g, b] 0..255
  function viridis(t) {
    const c = [[0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
      [0.1050930431085774, 1.404613529898575, 1.384590162594685],
      [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
      [-4.634230498983486, -5.799100973351585, -19.33244095627987],
      [6.228269936347081, 14.17993336680509, 56.69055260068105],
      [4.776384997670288, -13.74514537774601, -65.35303263337234],
      [-5.435455855934631, 4.645852612178535, 26.3124352495832]];
    return [0, 1, 2].map((k) => {
      let v = c[6][k];
      for (let j = 5; j >= 0; j--) v = c[j][k] + t * v;
      return Math.max(0, Math.min(255, Math.round(255 * v)));
    });
  }

  async function paintTile(canvas, photoSrc, mapSrc) {
    try {
      const [ph, mp] = await Promise.all([loadImg(photoSrc), loadImg(mapSrc)]);
      const S = 224;
      canvas.width = S; canvas.height = S;
      const g = canvas.getContext("2d", { willReadFrequently: true });
      g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
      g.drawImage(mp, 0, 0, S, S);
      const M = g.getImageData(0, 0, S, S).data;
      g.drawImage(ph, 0, 0, S, S);
      const img = g.getImageData(0, 0, S, S);
      const P = img.data;
      // viridis heatmap blended half-and-half over the colour photo, as in the paper's figures
      for (let i = 0; i < P.length; i += 4) {
        const [vr, vg, vb] = viridis(M[i] / 255);
        P[i] = 0.5 * P[i] + 0.5 * vr;
        P[i + 1] = 0.5 * P[i + 1] + 0.5 * vg;
        P[i + 2] = 0.5 * P[i + 2] + 0.5 * vb;
      }
      g.putImageData(img, 0, 0);
      canvas.classList.add("is-ready");
    } catch (e) {
      console.error("[neuron-explorer]", e);
    }
  }

  function tile(photo, map, overlay, alt) {
    const t = h("div", "ne-tile", { tabindex: "0", role: "img", "aria-label": alt });
    const c = h("canvas", null, { "aria-hidden": "true" });
    const raw = h("img", null, { src: ctx.asset(photo), alt: "", loading: "lazy", decoding: "async", "aria-hidden": "true" });
    t.append(c, raw);
    // Previews cannot read pixels across origins. Draw the published overlay
    // directly and keep the original photo available on hover, focus and tap.
    t.__paint = async () => {
      if (new URL(raw.src).origin === location.origin) {
        return paintTile(c, raw.src, ctx.asset(map));
      }
      try {
        const img = await loadImg(ctx.asset(overlay));
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        c.getContext("2d").drawImage(img, 0, 0);
        c.classList.add("is-ready");
      } catch (error) {
        t.classList.add("is-raw");
        console.error("[neuron-explorer]", error);
      }
    };
    t.addEventListener("click", () => t.classList.toggle("is-raw"));
    return t;
  }
  const mapPath = (p) => "img/neuron-explorer/" + p.split("/").pop().replace(/\.(jpg|png)$/, ".png");
  const vitlMap = (overlay) => "img/neuron-explorer/" + overlay.split("/").pop().replace("_overlay.jpg", "_map.png");

  const PAIR_SCALES = [
    // labelled by approximate model scale, like the language scales (the exact pair is named next to the buttons)
    { id: "14", label: "~150M" }, { id: "15", label: "~400M" }, { id: "16", label: "~1B" },
    { id: "17", label: "~1.6B" }, { id: "18", label: "~4B" },
  ];
  const pairsOf = (s) => vis.pairs.filter((p) => String(p.figure).startsWith(s));

  function drawVisionControls() {
    sub.replaceChildren();
    if (SHOW_CONTRAST && !CONTRAST) {
      const row = h("div", "ne-controls");
      row.append(segControl([{ id: "pairs", label: "Matched Pairs" }, { id: "contrast", label: "Rosetta vs. Non-Rosetta" }],
        state.vMode, (m) => { state.vMode = m; drawVision(); }, "Vision view"));
      sub.append(row);
    }
    if (state.vMode === "pairs") {
      const r2 = h("div", "ne-controls");
      r2.append(segControl(PAIR_SCALES.map((x) => ({ id: x.id, label: x.label })), state.vScale, (s) => { state.vScale = s; state.vPair = pairsOf(s)[0].id; drawVision(); }, "Model scale"));
      const p0 = pairsOf(state.vScale)[0];
      r2.append(h("span", "ne-trio", null, `${p0.gen.display} · ${p0.disc.display}`));
      sub.append(r2);
      // one pill per pair, named by what both units respond to (as the language neurons are)
      const pills = h("div", "ne-pills", { role: "group", "aria-label": `Rosetta pairs at ${PAIR_SCALES.find((x) => x.id === state.vScale).label}` });
      pairsOf(state.vScale).forEach((p) => {
        const b = h("button", "ne-pill", { type: "button", "aria-pressed": String(p.id === state.vPair),
          "aria-label": `Rosetta pair: ${p.label}. ${p.gen.display} ${uid(p.gen.layer, p.gen.unit)} and ${p.disc.display} ${uid(p.disc.layer, p.disc.unit)}` });
        b.append(h("span", "ne-dot", { "aria-hidden": "true" }), h("span", null, null, p.label));
        b.addEventListener("click", () => { state.vPair = p.id; drawVision(); });
        pills.append(b);
      });
      sub.append(pills);
    } else {
      const r2 = h("div", "ne-controls");
      const layers = [0, 8, 14];
      r2.append(segControl(layers.map((l) => ({ id: l, label: `Layer ${l}` })), state.vLayer, (l) => { state.vLayer = l; drawVision(); }, "Layer"));
      r2.append(h("span", "ne-trio", null, "OpenCLIP ViT-L/14"));
      sub.append(r2);
    }
  }

  function drawPairs() {
    const p = vis.pairs.find((x) => x.id === state.vPair);
    panel.replaceChildren();
    const head = h("div", "ne-head");
    const left = h("div");
    left.append(h("div", "ne-title", null, p.label || `${p.gen.display} and ${p.disc.display}`));
    const table = h("div", "ne-models", { role: "table", "aria-label": "Matched units" });
    // no r: the paper prints none for vision pairs
    table.append(h("span", "ne-mname", null, p.gen.display), chip(uid(p.gen.layer, p.gen.unit)));
    table.append(h("span", "ne-mname", null, p.disc.display), chip(uid(p.disc.layer, p.disc.unit)));
    head.append(left, table);
    panel.append(head);

    const W = panel.clientWidth - 2 * (isPhone() ? 10 : 18);
    const gut = isPhone() ? 58 : 76;
    const cols = p.rows.length;
    const size = Math.min(236, Math.floor((W - gut - 10 * cols) / cols));
    const grid = h("div", "ne-vgrid");
    grid.style.gridTemplateColumns = `${gut}px repeat(${cols}, ${size}px)`;
    const tiles = [];
    [["gen", p.gen], ["disc", p.disc]].forEach(([k, m]) => {
      const nm = h("div", "ne-rname");
      nm.append(h("b", null, null, k === "gen" ? "DiT" : "OpenCLIP"));
      grid.append(nm);
      p.rows.forEach((row, i) => {
        const t = tile(row.image, mapPath(row[`${k}_map`]), row[`${k}_overlay`], `${m.display} activation on top image ${i + 1}`);
        tiles.push(t); grid.append(t);
      });
    });
    panel.append(grid);
    tiles.forEach((t) => t.__paint());
  }

  function drawContrast() {
    panel.replaceChildren();
    const L = state.vLayer;
    const ros = vis.vitl_single_model.find((v) => v.kind === "rosetta" && v.model.layer === L && v.rosetta_status_verified);
    const non = vis.vitl_single_model.find((v) => v.kind === "non_rosetta" && v.model.layer === L);
    const W = panel.clientWidth - 2 * (isPhone() ? 10 : 18);
    const perRow = isPhone() ? 3 : 6;
    const size = Math.min(150, Math.floor((W - 10 * (perRow - 1)) / perRow));
    const tiles = [];
    [[ros, false], [non, true]].forEach(([v, isNon]) => {
      if (!v) return;
      const block = h("div", "ne-vblock");
      const lab = h("div", "ne-vrow-label");
      lab.append(h("span", `ne-kind${isNon ? " is-non" : ""}`, null, isNon ? "Non-Rosetta" : "Rosetta"));
      lab.append(chip(uid(v.model.layer, v.model.unit)));   // paper's caption id (Fig. 21/22)
      block.append(lab);
      // the unit's top-6 images by activation rank (the same rule for both populations)
      const imgs = [...v.images].sort((a, b) => a.rank - b.rank).slice(0, 6);
      const grid = h("div", "ne-vgrid");
      grid.style.gridTemplateColumns = `repeat(${perRow}, ${size}px)`;
      grid.style.marginTop = "8px";
      imgs.forEach((im, i) => {
        const t = tile(im.image, vitlMap(im.overlay), im.overlay, `${isNon ? "Non-Rosetta" : "Rosetta"} unit activation on top image ${i + 1}`);
        tiles.push(t); grid.append(t);
      });
      block.append(grid);
      block.style.marginBottom = isNon ? "0" : "18px";
      panel.append(block);
    });
    tiles.forEach((t) => t.__paint());
  }

  async function drawVision() {
    drawTop();
    if (!vis) {
      panel.replaceChildren(h("div", "ne-note", null, "Loading images…"));
      vis = await ctx.data("examples_vision.json");
    }
    if (!state.vPair || !pairsOf(state.vScale).some((p) => p.id === state.vPair)) state.vPair = pairsOf(state.vScale)[0].id;
    drawVisionControls();
    if (state.vMode === "pairs") drawPairs(); else drawContrast();
  }

  // ================================================================ top + render
  function drawTop() {
    top.replaceChildren(segControl([{ id: "language", label: "Language" }, { id: "vision", label: "Vision" }], state.mode, (m) => {
      if (m === state.mode) return;
      state.mode = m;
      tip.classList.remove("is-on");
      m === "language" ? drawLanguage(true) : drawVision();
    }, "Modality"));
  }

  function render(reason) {
    if (state.mode === "language") {
      if (reason === "resize" || reason === "fonts") { alignStrips(); return; }
      if (reason === "theme") return;               // CSS variables repaint the tokens
      drawLanguage(false);
    } else {
      drawVision();                                  // tiles are canvases: repaint for theme and size
    }
  }

  // first frame: complete and static; the ripple only starts when the figure is in view
  if (state.mode === "language") drawLanguage(false); else await drawVision();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => render("fonts"));
  if (state.mode === "language" && motionOK()) {
    panel.querySelectorAll(".ne-tok").forEach((t) => { t.style.transition = "none"; t.style.setProperty("--a", "0"); });
    ctx.onVisible(() => { if (firstPaint && state.mode === "language") ripple(true); firstPaint = false; }, { threshold: 0.35 });
  }

  return { render };
}
