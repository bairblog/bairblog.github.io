/**
 * doctype-firing — the paper's document-type firing figure for Pythia (Fig 31), animated. Two tabs: Rosetta Neurons (31a) and random non-Rosetta neurons (31b, mean and 95% CI).
 *
 * Grouped bars: five Pile source categories x six Pythia sizes (viridis, 160M -> 12B), normalized firing rate on y
 * (share of a population's top-20 contexts from a category / the category's token share; 1.0x = corpus baseline).
 * Shaded backdrops mark the specialized (Code, Math, Formal / Science) and broad (General Prose, Conversational)
 * text domains, as in the paper.
 *
 * Animation: on first view the bars grow size by size (160M first), so the drift toward Code and Math plays out
 * left to right within each group. Switching tabs morphs every bar to its new height.
 *
 * DATA: data/doctype_firing.json, pythia_rosetta / pythia_random (the paper's figure values).
 */

export const css = true;

const CATS = ["Code", "Math", "Formal / Science", "General Prose", "Conversational"];
const N_SPECIAL = 3;            // first three categories sit on the "specialized" backdrop, as in the paper
const Y_MAX = 2.0;

// What each category contains: its Pile subsets (paper Table 4) and three short excerpts per category, copied
// verbatim (whitespace aside: soft line wraps joined, tabs as spaces) from documents in the Pile validation set
// (~/rosetta-neuron-scaling/pile/val.jsonl.zst). Picked by hand to be short and clean; subsets with personal
// details (Enron Emails, Ubuntu IRC handles) and copyrighted books (Books3, BookCorpus2) were skipped.
const EXAMPLES = {
  "Code": [
    { src: "GitHub (C)", code: true, text: "struct perf_pmu {\n    char *name;\n    __u32 type;\n    struct list_head format;\n    struct list_head list;\n};" },
    { src: "GitHub (JavaScript)", code: true, text: "var factory = {};\nfactory.all = function () {\n  return contacts;\n};" },
    { src: "GitHub (Go)", code: true, text: "const (\n    // Unknown defines default public constant to use for \"enum\" like struct\n    // comparisons when no value was defined.\n    Unknown    = iota\n    unknownStr = \"unknown\"\n    ssrcStr    = \"ssrc\"\n\n    receiveMTU = 8192\n)" },
  ],
  "Math": [
    { src: "DM Mathematics", code: true, text: "Simplify (4*sqrt(10)/sqrt(5))**2 + 3.\n35" },
    { src: "DM Mathematics", code: true, text: "Calculate the least common multiple of 3180 and 85860.\n85860" },
    { src: "DM Mathematics", code: true, text: "Two letters picked without replacement from {v: 5, g: 9}. Give prob of picking 2 v.\n10/91" },
  ],
  "Formal / Science": [
    { src: "ArXiv", text: "We propose new signals for the direct detection of ultralight dark matter such as the axion. Axion or axion like particle (ALP) dark matter may be thought of as a background, classical field." },
    { src: "PubMed Abstracts", text: "The Gram-positive soil bacterium Bacillus subtilis encounters changing environmental conditions in its habitat. The access to oxygen determines the mode of energy generation." },
    { src: "FreeLaw", text: "This is an appeal from a judgment entered in a civil action tried by the Chittenden County Court on December 6, 1972. Jury trial was waived and following a hearing by the court plaintiff was awarded damages in the amount of $14,839.05 and its costs." },
  ],
  "General Prose": [
    { src: "Wikipedia", text: "Upper Macdonald is a small village 108 km north of Sydney, in the state of New South Wales, Australia. It is located in the City of Hawkesbury on the Macdonald River (a tributary of the Hawkesbury River) north of St Albans. The village used to be known as Howick." },
    { src: "Gutenberg (PG-19)", text: "It was a fine, warm morning in May, and some of the cargo had got into his hair and settled in streaks on his hot, good-humored face." },
    { src: "OpenWebText2", text: "Each video clip lasts for 16 seconds and is accompanied by music. Video content ranges from a rain storm in Los Angeles to penguins in Antarctica to a hippopotamus in Botswana." },
  ],
  "Conversational": [
    { src: "OpenSubtitles", text: "\"Hey.\" \"Ohh!\" \"You scared me.\" \"Sorry.\" \"I hit a wall.\" \"Whoa, oh.\" \"Give me a second.\"" },
    { src: "HackerNews", text: "The east bay python meetup is pretty relaxed, and has grown quite a bit in the last year." },
    { src: "YouTube Subtitles", text: "You might not want to watch this one while you're eating because today, we're talking about rotting food. Yay." },
  ],
};

// On-screen px per CSS px: the page may be scaled with CSS `zoom` (static/css/media.css),
// and getBoundingClientRect()/clientX are in on-screen px. 1 when the page is not zoomed.
const pageZoom = () => {
  const h = document.documentElement;
  return (h.getBoundingClientRect().width / h.offsetWidth) || 1;
};

export default async function mount(stage, ctx) {
  const [d3, D] = await Promise.all([ctx.d3(), ctx.data("doctype_firing.json")]);
  stage.style.minHeight = "";
  const SETS = {
    rosetta: { name: "Rosetta Neurons", title: "Rosetta Neuron Firing by Document Type", vals: D.pythia_rosetta.values },
    random: { name: "Non-Rosetta Neurons", title: "Random Non-Rosetta Neuron Firing by Document Type",
      vals: D.pythia_random.values, lo: D.pythia_random.ci_low, hi: D.pythia_random.ci_high },
  };
  const SIZES = D.pythia_rosetta.sizes;                        // 160M ... 12B
  const nS = SIZES.length, nC = CATS.length;
  const color = (s) => d3.interpolateViridis(0.04 + 0.9 * (s / (nS - 1)));

  // ---- DOM ------------------------------------------------------------------
  const root = d3.select(stage).append("div").attr("class", "dtf");
  const controls = root.append("div").attr("class", "viz-controls dtf-controls");
  const seg = controls.append("div").attr("class", "viz-seg").attr("role", "group").attr("aria-label", "Neuron population");
  const tabBtns = seg.selectAll("button").data(["rosetta", "random"]).join("button").attr("type", "button")
    .text((d) => SETS[d].name);
  const replayBtn = controls.append("button").attr("type", "button").attr("class", "viz-btn dtf-replay")
    .attr("aria-label", "Replay the animation").html('<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M12.6 1.6v3.1H9.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg><span>Replay</span>');

  const title = root.append("p").attr("class", "dtf-title");
  const legend = root.append("div").attr("class", "dtf-legend").attr("aria-hidden", "true");
  legend.append("span").attr("class", "dtf-legend-h").text("Pythia Model Size");
  legend.selectAll("span.dtf-key").data(SIZES).join("span").attr("class", "dtf-key")
    .html((d, i) => `<i style="background:${color(i)}"></i>${d}`);

  const svg = root.append("svg").attr("class", "dtf-svg").attr("role", "img").attr("aria-labelledby", ctx.uid("dt"));
  const desc = svg.append("desc").attr("id", ctx.uid("dt"));
  const gBack = svg.append("g");
  const gGrid = svg.append("g").attr("class", "viz-grid");
  const gY = svg.append("g").attr("class", "viz-axis");
  const gX = svg.append("g").attr("class", "viz-axis dtf-xaxis");
  const gBars = svg.append("g");
  const gErr = svg.append("g").attr("class", "dtf-err");
  const base = svg.append("line").attr("class", "dtf-base");
  const baseLab = svg.append("text").attr("class", "dtf-note dtf-baselab");
  const yLab = svg.append("text").attr("class", "viz-axis-label").attr("text-anchor", "middle");
  const xLab = svg.append("text").attr("class", "viz-axis-label").attr("text-anchor", "middle").text("Text Source Category");
  svg.node().appendChild(baseLab.node());
  const gHit = svg.append("g").attr("class", "dtf-hits");
  const pop = root.append("div").attr("class", "dtf-pop").attr("role", "dialog").attr("aria-live", "polite").attr("hidden", "");
  const live = root.append("div").attr("class", "dtf-sr").attr("aria-live", "polite");
  let active = -1;

  // ---- state ------------------------------------------------------------------
  let set = "rosetta";
  let from = SETS.rosetta.vals.map((r) => r.map(() => 0));   // per-size, per-category heights being drawn
  let cur = from.map((r) => r.slice());
  let grow = ctx.reducedMotion ? 1 : 0;                       // 0..1 build-up (size by size)
  let errOn = 0;
  let cancel = () => {};
  let G = null;

  function render() {
    const W = Math.max(300, ctx.width());
    const narrow = W < 560;
    const m = { top: 8, right: 8, bottom: narrow ? 60 : 62, left: narrow ? 54 : 72 };
    const H = Math.round(Math.max(320, Math.min(440, W * 0.48)));
    const x0 = m.left, x1 = W - m.right, y0 = m.top, y1 = H - m.bottom;
    svg.attr("width", W).attr("height", H).attr("viewBox", `0 0 ${W} ${H}`);
    root.classed("is-narrow", narrow);

    const xc = d3.scaleBand().domain(CATS).range([x0, x1]).paddingInner(0.18).paddingOuter(0.09);
    const xs = d3.scaleBand().domain(d3.range(nS)).range([0, xc.bandwidth()]).paddingInner(0.06);
    const y = d3.scaleLinear().domain([0, Y_MAX]).range([y1, y0]);

    // backdrops: specialized (first three groups) and broad (last two), split midway between groups
    const step = xc.step();
    const split = xc(CATS[N_SPECIAL]) - (step - xc.bandwidth()) / 2;
    const back = [
      { x: x0, w: split - x0, cls: "is-special", label: "Specialized text domains" },
      { x: split, w: x1 - split, cls: "is-broad", label: "Broad text domains" },
    ];
    const bg = gBack.selectAll("g").data(back).join((e) => { const g = e.append("g"); g.append("rect"); g.append("text"); return g; });
    bg.select("rect").attr("class", (d) => `dtf-back ${d.cls}`).attr("x", (d) => d.x).attr("y", y0).attr("width", (d) => d.w).attr("height", y1 - y0);
    bg.select("text").attr("class", "dtf-note dtf-domain").attr("text-anchor", "middle").attr("x", (d) => d.x + d.w / 2).attr("y", y0 + (narrow ? 20 : 24))
      .text((d) => (narrow ? d.label.replace(" text domains", "") : d.label));

    const yt = d3.range(0, Y_MAX + 1e-9, 0.5);
    gGrid.selectAll("line").data(yt.slice(1)).join("line")
      .attr("x1", x0).attr("x2", x1).attr("y1", (d) => Math.round(y(d)) + 0.5).attr("y2", (d) => Math.round(y(d)) + 0.5);
    gY.attr("transform", `translate(${x0},0)`).call(d3.axisLeft(y).tickValues(yt).tickFormat((d) => `${d.toFixed(1)}×`).tickSize(5).tickSizeOuter(0));
    gX.attr("transform", `translate(0,${y1})`).call(d3.axisBottom(xc).tickSize(0).tickPadding(10).tickSizeOuter(0));
    gX.selectAll(".tick text").text((d) => (narrow ? ({ "Formal / Science": "Formal", "General Prose": "Prose", Conversational: "Conv." }[d] || d) : d));

    base.attr("x1", x0).attr("x2", x1).attr("y1", y(1)).attr("y2", y(1));
    baseLab.attr("x", x0 + 8).attr("y", y(1) - 6).text("Corpus Baseline");
    yLab.attr("transform", `translate(${narrow ? 12 : 16},${(y0 + y1) / 2}) rotate(-90)`).text("Normalized Firing Rate");
    xLab.attr("x", (x0 + x1) / 2).attr("y", H - 6);

    const cells = [];
    for (let s = 0; s < nS; s++) for (let c = 0; c < nC; c++) cells.push({ s, c });
    gBars.selectAll("rect").data(cells).join("rect").attr("class", "dtf-bar")
      .attr("x", (d) => xc(CATS[d.c]) + xs(d.s)).attr("width", xs.bandwidth()).attr("fill", (d) => color(d.s));
    gErr.selectAll("line").data(cells).join("line")
      .attr("x1", (d) => xc(CATS[d.c]) + xs(d.s) + xs.bandwidth() / 2).attr("x2", (d) => xc(CATS[d.c]) + xs(d.s) + xs.bandwidth() / 2);

    gHit.selectAll("rect").data(CATS).join("rect").attr("fill", "transparent")
      .attr("x", (d) => xc(d) - (step - xc.bandwidth()) / 2).attr("width", step)
      .attr("y", y0).attr("height", y1 - y0 + 30);

    G = { y, y1, y0, xc, step, W };
    draw();
  }

  // size s grows during [s * 0.11, s * 0.11 + 0.45] of the build-up
  const growOf = (s) => { const t = Math.max(0, Math.min(1, (grow - s * 0.11) / 0.45)); return 1 - Math.pow(1 - t, 3); };

  function draw() {
    if (!G) return;
    const { y, y1 } = G;
    gBars.selectAll("rect").style("opacity", (d) => (active < 0 || d.c === active ? 1 : 0.28))
      .attr("y", (d) => y(cur[d.s][d.c] * growOf(d.s)))
      .attr("height", (d) => Math.max(0, y1 - y(cur[d.s][d.c] * growOf(d.s))));
    const S = SETS.random;
    gErr.selectAll("line")
      .attr("y1", (d) => y(S.lo[d.s][d.c])).attr("y2", (d) => y(S.hi[d.s][d.c]))
      .style("opacity", (d) => errOn * growOf(d.s) * (active < 0 || d.c === active ? 1 : 0.28));
    gX.selectAll(".tick text").classed("is-active", (d) => CATS.indexOf(d) === active);
  }

  function describe() {
    const S = SETS[set];
    desc.text(`${S.title}, Pythia. ` + SIZES.map((sz, s) => `${sz}: ` + CATS.map((c, i) => `${c} ${S.vals[s][i].toFixed(2)}×`).join(", ")).join("; ") + ".");
    title.text(S.title);
    tabBtns.attr("aria-pressed", (d) => String(d === set));
  }

  function build() {
    cancel();
    from = SETS[set].vals; cur = from.map((r) => r.slice()); errOn = set === "random" ? 1 : 0;
    if (ctx.reducedMotion) { grow = 1; draw(); return; }
    grow = 0; draw();
    cancel = ctx.animate(2400, (p) => { grow = p; draw(); }, { ease: (t) => t });
  }

  function morph(to) {
    cancel();
    const a = cur.map((r) => r.slice()), b = SETS[to].vals;
    const e0 = errOn, e1 = to === "random" ? 1 : 0;
    if (grow < 1 || ctx.reducedMotion) { grow = 1; cur = b.map((r) => r.slice()); errOn = e1; draw(); return; }
    cancel = ctx.animate(900, (p) => {
      const t = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
      cur = a.map((r, s) => r.map((v, c) => v + (b[s][c] - v) * t));
      errOn = e0 + (e1 - e0) * t;
      draw();
    }, { ease: (t) => t });
  }

  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  // Pop-up beside the hovered / tapped group; its body scrolls. It stays open while the pointer is on the group
  // or on the pop-up itself, so the reader can move into it and scroll.
  function showPop() {
    if (active < 0 || !G) { pop.attr("hidden", ""); return; }
    const c = CATS[active];
    const NAME = { Github: "GitHub", YoutubeSubtitles: "YouTubeSubtitles" };   // spelled as in the paper's Table 4
    const subsets = D.corpus_share.pile_subsets[c].map((x) => NAME[x] || x);
    pop.attr("hidden", null).html(
      `<div class="dtf-p-head"><b>${c}</b>` +
      `<button type="button" class="dtf-close" aria-label="Close">×</button></div>` +
      `<div class="dtf-p-body">` +
      `<div class="dtf-p-subsets"><span class="dtf-p-lab">Pile subsets</span>${subsets.map((x) => `<span class="dtf-chip">${esc(x)}</span>`).join("")}</div>` +
      `<div class="dtf-p-note">Excerpts from documents in the Pile validation set</div>` +
      `<div class="dtf-p-cards">${EXAMPLES[c].map((e) =>
        `<div class="dtf-card"><span class="dtf-card-src">${esc(e.src)}</span><p class="${e.code ? "is-code" : ""}">${esc(e.text)}</p></div>`).join("")}</div>` +
      `</div>`);
    pop.select(".dtf-close").on("click", (ev) => { ev.stopPropagation(); setActive(-1); });
    // place it: beside the group (right if it fits, else left); centred over the plot on narrow screens
    const { xc, step, y0 } = G;   // y1 used below for narrow screens
    const rootBox = root.node().getBoundingClientRect(), svgBox = svg.node().getBoundingClientRect();
    const z = pageZoom();
    const sx = (svgBox.left - rootBox.left) / z, sy = (svgBox.top - rootBox.top) / z;
    const RW = rootBox.width / z, pw = Math.min(360, RW - 8);
    pop.style("width", `${pw}px`);
    const gl = sx + xc(c) - (step - xc.bandwidth()) / 2, gr = gl + step;
    let left;
    if (RW < 640) left = (RW - pw) / 2;
    else if (gr + 8 + pw <= RW) left = gr + 8;
    else left = Math.max(0, gl - 8 - pw);
    // on narrow screens it opens under the axis, so the highlighted bars stay visible
    const top = RW < 640 ? sy + G.y1 + 30 : sy + y0 + 4;
    pop.style("left", `${left}px`).style("top", `${top}px`);
    pop.node().scrollTop = 0;
  }
  // Hover previews a category; a click (or tap) pins it open until the reader closes it
  // (x, the same category again, a click elsewhere, or Escape). While pinned, hovering other groups does nothing.
  let closeT = 0, pinned = false;
  const setActive = (i) => {
    clearTimeout(closeT);
    if (i < 0) pinned = false;
    pop.classed("is-pinned", pinned);
    if (i !== active) { active = i; draw(); showPop(); pop.classed("is-pinned", pinned); }
  };
  const closeSoon = () => { if (pinned) return; clearTimeout(closeT); closeT = setTimeout(() => setActive(-1), 220); };
  gHit.on("pointerover", (ev) => {
    if (pinned || ev.pointerType !== "mouse" || !ev.target.__data__) return;
    setActive(CATS.indexOf(ev.target.__data__));
  });
  gHit.on("pointerleave", (ev) => { if (ev.pointerType === "mouse") closeSoon(); });
  pop.on("pointerenter", (ev) => { if (ev.pointerType === "mouse") clearTimeout(closeT); })
    .on("pointerleave", (ev) => { if (ev.pointerType === "mouse") closeSoon(); });
  gHit.on("click", (ev) => {
    const i = CATS.indexOf(ev.target.__data__);
    if (i < 0) return;
    if (pinned && i === active) { setActive(-1); return; }     // clicking the pinned category again unpins it
    pinned = true;
    setActive(i);
  });
  // a click / tap elsewhere closes it; so does Escape
  document.addEventListener("pointerdown", (ev) => {
    if (active < 0) return;
    if (pop.node().contains(ev.target) || gHit.node().contains(ev.target)) return;
    setActive(-1);
  });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && active >= 0) setActive(-1); });

  tabBtns.on("click", (ev, d) => {
    if (d === set) return;
    set = d; describe(); morph(d);
    live.text(SETS[d].title);
  });
  replayBtn.on("click", build);

  describe();
  cur = SETS.rosetta.vals.map((r) => r.slice());
  render();
  if (ctx.reducedMotion) { grow = 1; draw(); }
  else ctx.onVisible(() => build(), { threshold: 0.4 });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(render);
  window.addEventListener("resize", () => { if (active >= 0) showPop(); });
  ctx.onMotionPref((reduced) => { if (reduced) { cancel(); grow = 1; cur = SETS[set].vals.map((r) => r.slice()); errOn = set === "random" ? 1 : 0; draw(); } });
  replayBtn.attr("hidden", ctx.reducedMotion ? "" : null);
  return { render };
}
