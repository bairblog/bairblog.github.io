/**
 * polarization — the Neuron Polarization Effect (paper Sec 5, Figs 6, 29, 30).
 *
 * Default mode: two panels side by side. Left: language (Pythia). Right: vision (OpenCLIP).
 *   A measure toggle drives both panels: pre-activation kurtosis (modality-agnostic), or the
 *   modality-specific proxies (Pythia: vocabulary-space kurtosis; OpenCLIP: VLM-judge rate). A scale cursor sweeps both plots
 *   left to right in sync; the Rosetta (blue) and non-Rosetta (red) lines pull apart as it moves.
 * data-mode="ablation": the Pythia-160M ablation bar chart (Fig 30) on its own.
 *
 * DATA (every plotted number comes from these files):
 *   data/kurtosis_vocab.json            Fig 6a (Pythia); tooltips round to 1 dp.
 *   data/kurtosis_preact_language.json  Fig 29a, Pythia pre-activation kurtosis (paper table values).
 *   data/kurtosis_preact_vision.json    Fig 29b, OpenCLIP pre-activation kurtosis (paper table values).
 *   data/monosemanticity_vision.json    Fig 6b (OpenCLIP): VLM-judge rate with 95% CI half-widths.
 *   data/ablation_ppl.json              Fig 30: Pythia-160M Pile perplexity 12.47 / 15.75 +- 0.12 / 103.80.
 */

export const css = true;

const SANS = '"Helvetica Neue", Helvetica, Arial, sans-serif';
const rd = (d) => (v) => (v + Math.sign(v) * 1e-9).toFixed(d);   // round half up
const fmtNeurons = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1000)}K`);
const fmtInt = (n) => n.toLocaleString("en-US");

function buildViews(kv, kpl, kpv, mono) {
  const Y_VOCAB = { label: "Vocabulary-Space Kurtosis", long: "mean excess kurtosis in vocabulary space", fmt: rd(1) };
  const Y_PRE = { label: "Pre-Activation Kurtosis", long: "mean excess kurtosis of pre-activations", fmt: rd(2) };
  const Y_MONO = { label: "VLM-Judged Monosemantic Rate", long: "share of neurons a VLM judge rates monosemantic", fmt: rd(2), ci: rd(2), mono: true };
  const P = kv.families.Pythia;
  const pythiaShort = ["160M", "410M", "1.4B", "2.8B", "6.9B", "12B"];
  const ocShort = ["B/16", "L/14", "H/14", "bigG/14", "EVA-E/14"];
  const ocFull = ["OpenCLIP ViT-B/16", "OpenCLIP ViT-L/14", "OpenCLIP ViT-H/14", "OpenCLIP ViT-bigG/14", "OpenCLIP EVA-02-CLIP-E/14 (4.4B)"];
  const m = mono.openclip;
  const pyPre = { title: "Language", tag: "Pythia", family: "Pythia", x: kpl.neurons, ros: kpl.rosetta, non: kpl.non_rosetta,
    short: pythiaShort, full: kpl.models, y: Y_PRE };
  const ocPre = { title: "Vision", tag: "OpenCLIP", family: "OpenCLIP", x: kpv.x, ros: kpv.rosetta, non: kpv.non_rosetta,
    short: ocShort, full: ocFull, y: Y_PRE };
  const pyVocab = { title: "Language", tag: "Pythia", family: "Pythia", x: P.neurons,
    ros: P.rosetta_mean_excess_kurtosis, non: P.non_rosetta_mean_excess_kurtosis, short: pythiaShort, full: P.models, y: Y_VOCAB };
  const ocJudge = { title: "Vision", tag: "OpenCLIP", family: "OpenCLIP", x: m.x, ros: m.rosetta.rate, non: m.non_rosetta.rate,
    rosCI: m.rosetta.ci95_half, nonCI: m.non_rosetta.ci95_half, short: ocShort, full: ocFull, y: Y_MONO };
  return {
    preact: { name: "Pre-Activation Kurtosis", left: pyPre, right: ocPre },
    specific: { name: "Modality-Specific Proxies", left: pyVocab, right: ocJudge },
  };
}

/** Greedy label culling: keep the last, drop any label that would touch its kept neighbour. */
function cullLabels(px, widths, minGap) {
  const n = px.length, keep = new Array(n).fill(false);
  keep[n - 1] = true;
  let lastRight = -Infinity;
  const leftOfLast = px[n - 1] - widths[n - 1] / 2 - minGap;
  for (let i = 0; i < n - 1; i++) {
    const l = px[i] - widths[i] / 2, r = px[i] + widths[i] / 2;
    if (l >= lastRight + minGap && r <= leftOfLast) { keep[i] = true; lastRight = r; }
  }
  return keep;
}

// ---------------------------------------------------------------------------
// One line plot (Rosetta vs non-Rosetta against model size). Sweep state is shared.
// ---------------------------------------------------------------------------
function makePlot(d3, ctx, parent, shared, textW) {
  const box = parent.append("div").attr("class", "pol-panel");
  const head = box.append("p").attr("class", "pol-ptitle");
  const gradId = ctx.uid("gap"), clipId = ctx.uid("clip"), tId = ctx.uid("t"), dId = ctx.uid("d");
  const svg = box.append("svg").attr("class", "pol-svg").attr("role", "img")
    .attr("aria-labelledby", `${tId} ${dId}`);
  const svgTitle = svg.append("desc").attr("id", tId);
  const svgDesc = svg.append("desc").attr("id", dId);
  const defs = svg.append("defs");
  const grad = defs.append("linearGradient").attr("id", gradId).attr("gradientUnits", "userSpaceOnUse").attr("x1", 0).attr("x2", 0);
  const gStopTop = grad.append("stop").attr("offset", "0%");
  const gStopBot = grad.append("stop").attr("offset", "100%");
  const clipRect = defs.append("clipPath").attr("id", clipId).append("rect");

  const field = svg.append("rect").attr("class", "viz-field");
  const gGridY = svg.append("g").attr("class", "viz-grid");
  const gGridX = svg.append("g").attr("class", "viz-grid");
  const gYAxis = svg.append("g").attr("class", "viz-axis");
  const gXAxis = svg.append("g").attr("class", "viz-axis pol-xaxis");
  const yLabel = svg.append("text").attr("class", "viz-axis-label pol-ylabel");
  const xLabel = svg.append("text").attr("class", "viz-axis-label pol-xlabel").attr("text-anchor", "middle");
  const gData = svg.append("g").attr("clip-path", `url(#${clipId})`);
  const band = gData.append("path").attr("class", "pol-band").attr("fill", `url(#${gradId})`);
  const lineNon = gData.append("path").attr("class", "viz-line is-nonrosetta");
  const lineRos = gData.append("path").attr("class", "viz-line is-rosetta");
  const gErr = svg.append("g").attr("class", "pol-err");
  const gPts = svg.append("g");
  const cursor = svg.append("line").attr("class", "pol-cursor");
  const headNon = svg.append("circle").attr("class", "viz-point is-nonrosetta pol-head");
  const headRos = svg.append("circle").attr("class", "viz-point is-rosetta pol-head");
  const nameRos = svg.append("text").attr("class", "viz-name is-rosetta").text("Rosetta");
  const nameNon = svg.append("text").attr("class", "viz-name is-nonrosetta").text("Non-Rosetta");
  const tip = box.append("div").attr("class", "viz-tooltip pol-tip").attr("aria-hidden", "true");

  let G = null, v = null, hoverIdx = null;

  function render(W, H, narrow) {
    const n = v.x.length;
    head.html(`${v.title} <span class="pol-tag">${v.tag}</span>`);
    const m = { top: 22, right: narrow ? 92 : 100, bottom: 50, left: narrow ? 40 : 48 };
    const x0 = m.left, x1 = W - m.right, y0 = m.top, y1 = H - m.bottom;
    svg.attr("width", W).attr("height", H).attr("viewBox", `0 0 ${W} ${H}`);
    svgTitle.text(`${v.family}: ${v.y.long} of Rosetta and non-Rosetta neurons versus model size.`);
    const ciFmt = v.y.ci || v.y.fmt;
    svgDesc.text(v.x.map((_, i) => `${v.full[i]}: Rosetta ${v.y.fmt(v.ros[i])}${v.rosCI ? ` ± ${ciFmt(v.rosCI[i])}` : ""}, ` +
      `non-Rosetta ${v.y.fmt(v.non[i])}${v.nonCI ? ` ± ${ciFmt(v.nonCI[i])}` : ""}`).join("; ") +
      ".");

    const [xa, xb] = d3.extent(v.x);
    const pad = Math.max(0.06, 0.07 * Math.log10(xb / xa));
    const x = d3.scaleLog().domain([xa / 10 ** pad, xb * 10 ** pad]).range([x0, x1]);
    const hi = d3.max([...v.ros.map((d, i) => d + (v.rosCI ? v.rosCI[i] : 0)), ...v.non.map((d, i) => d + (v.nonCI ? v.nonCI[i] : 0))]);
    const y = d3.scaleLinear().domain([0, hi * 1.04]).nice(narrow ? 4 : 5).range([y1, y0]);

    field.attr("x", x0).attr("y", y0).attr("width", x1 - x0).attr("height", y1 - y0);
    clipRect.attr("y", y0 - 10).attr("height", y1 - y0 + 20);
    grad.attr("y1", y0).attr("y2", y1);

    const yt = y.ticks(narrow ? 4 : 5);
    gGridY.selectAll("line").data(yt).join("line")
      .attr("x1", x0).attr("x2", x1).attr("y1", (d) => Math.round(y(d)) + 0.5).attr("y2", (d) => Math.round(y(d)) + 0.5);
    // log x axis as in the paper's Fig 6: labelled majors at 5x10^4, 1x10^5, 5x10^5, ... inside the data range,
    // unlabelled minor ticks at the other multiples of each power of ten
    const [da, db] = x.domain();
    const majors = [], minors = [];
    for (let k = Math.floor(Math.log10(da)); k <= Math.ceil(Math.log10(db)); k++) {
      for (let mlt = 1; mlt <= 9; mlt++) {
        const t = mlt * 10 ** k;
        if (t < da || t > db) continue;
        if ((mlt === 1 || mlt === 5) && t >= xa && t <= xb) majors.push({ t, mlt, k }); else minors.push(t);
      }
    }
    gGridX.selectAll("line").data(majors).join("line")
      .attr("y1", y0).attr("y2", y1).attr("x1", (d) => Math.round(x(d.t)) + 0.5).attr("x2", (d) => Math.round(x(d.t)) + 0.5);
    gYAxis.attr("transform", `translate(${x0},0)`)
      .call(d3.axisLeft(y).tickValues(yt).tickSizeOuter(0).tickSize(5).tickPadding(6)
        .tickFormat((d) => (v.y.mono ? d3.format(".1f")(d) : d3.format("~g")(d))));
    yLabel.attr("x", (x0 + x1) / 2).attr("y", 10).attr("text-anchor", "middle").text(v.y.label);

    gXAxis.attr("transform", `translate(0,${y1})`);
    gXAxis.selectAll("path.domain").data([0]).join("path").attr("class", "domain").attr("d", `M${x0},0.5H${x1}`);
    const px = v.x.map((d) => x(d));
    gXAxis.selectAll("line.pol-minor").data(minors).join("line").attr("class", "pol-minor")
      .attr("x1", (d) => Math.round(x(d)) + 0.5).attr("x2", (d) => Math.round(x(d)) + 0.5).attr("y1", 0).attr("y2", 3);
    const ticks = gXAxis.selectAll("g.tick").data(majors).join((e) => {
      const g = e.append("g").attr("class", "tick");
      g.append("line"); g.append("text").attr("class", "pol-tname");
      return g;
    });
    ticks.attr("transform", (d) => `translate(${Math.round(x(d.t)) + 0.5},0)`);
    ticks.select("line").attr("y2", 5);
    ticks.select(".pol-tname").attr("y", 21).attr("text-anchor", "middle")
      .html((d) => `${d.mlt}\u00d710<tspan class="pol-sup" dy="-0.45em">${d.k}</tspan>`);
    xLabel.attr("x", (x0 + x1) / 2).attr("y", H - 6).text("Model Size (# Neurons)");

    const yVal = (arr, xv) => {
      const lx = Math.log10(xv);
      if (lx <= Math.log10(v.x[0])) return arr[0];
      for (let i = 1; i < n; i++) {
        const a = Math.log10(v.x[i - 1]), b = Math.log10(v.x[i]);
        if (lx <= b) { const t = (lx - a) / (b - a); return arr[i - 1] + t * (arr[i] - arr[i - 1]); }
      }
      return arr[n - 1];
    };
    const line = d3.line().x((d, i) => x(v.x[i])).y((d) => y(d));
    lineRos.attr("d", line(v.ros));
    lineNon.attr("d", line(v.non));
    band.attr("d", d3.area().x((d, i) => x(v.x[i])).y0((d, i) => y(v.non[i])).y1((d) => y(d))(v.ros));

    const pts = v.x.map((xv, i) => ({ i, xv, px: x(xv), ry: y(v.ros[i]), ny: y(v.non[i]) }));
    gErr.selectAll("line.e-ros").data(v.rosCI ? pts : []).join("line").attr("class", "e-ros viz-err is-rosetta")
      .attr("x1", (d) => d.px - 1.5).attr("x2", (d) => d.px - 1.5)
      .attr("y1", (d) => y(v.ros[d.i] - v.rosCI[d.i])).attr("y2", (d) => y(v.ros[d.i] + v.rosCI[d.i]));
    gErr.selectAll("line.e-non").data(v.nonCI ? pts : []).join("line").attr("class", "e-non viz-err is-nonrosetta")
      .attr("x1", (d) => d.px + 1.5).attr("x2", (d) => d.px + 1.5)
      .attr("y1", (d) => y(Math.max(0, v.non[d.i] - v.nonCI[d.i]))).attr("y2", (d) => y(v.non[d.i] + v.nonCI[d.i]));
    gPts.selectAll("circle.p-non").data(pts).join("circle").attr("class", "p-non viz-point is-nonrosetta")
      .attr("cx", (d) => d.px).attr("cy", (d) => d.ny);
    gPts.selectAll("circle.p-ros").data(pts).join("circle").attr("class", "p-ros viz-point is-rosetta")
      .attr("cx", (d) => d.px).attr("cy", (d) => d.ry);

    const T = ctx.tokens({ rt: ["--viz-rosetta-tint", "#d6e6ff"], nt: ["--viz-nonrosetta-tint", "#fed5d7"] });
    gStopTop.attr("stop-color", T.rt);
    gStopBot.attr("stop-color", T.nt);

    G = { x, y, pts, px, x0, x1, y0, y1, yVal, W };
    update();
  }

  function update() {
    if (!G) return;
    const { x, y, pts, x0, y0, y1, yVal, px } = G;
    const n = v.x.length;
    const { progress, sweeping } = shared;
    const la = Math.log10(v.x[0]), lb = Math.log10(v.x[n - 1]);
    const cx = 10 ** (la + progress * (lb - la));
    const cpx = x(cx);
    const done = !sweeping && progress >= 1;
    clipRect.attr("x", x0 - 10).attr("width", Math.max(0, cpx - x0 + 10 + (done ? 20 : 0)));

    const grow = (d) => Math.max(0, Math.min(1, (cpx - d.px) / 14 + 1));
    const big = (d) => (hoverIdx === d.i ? 1.35 : 1);
    gPts.selectAll("circle.p-ros").attr("r", (d) => 4.5 * grow(d) * big(d));
    gPts.selectAll("circle.p-non").attr("r", (d) => 4.5 * grow(d) * big(d));
    gErr.selectAll("line").style("opacity", (d) => 0.5 * grow(d));

    const hr = yVal(v.ros, cx), hn = yVal(v.non, cx);
    headRos.attr("cx", cpx).attr("cy", y(hr)).attr("r", sweeping ? 5.5 : 0);
    headNon.attr("cx", cpx).attr("cy", y(hn)).attr("r", sweeping ? 5.5 : 0);

    if (sweeping) cursor.attr("x1", cpx).attr("x2", cpx).attr("y1", y0).attr("y2", y1).style("opacity", 1);
    else if (hoverIdx !== null) {
      const hx = pts[hoverIdx].px;
      cursor.attr("x1", hx).attr("x2", hx).attr("y1", y0).attr("y2", y1).style("opacity", 1);
    } else cursor.style("opacity", 0);

    const nameX = Math.min(cpx, x(v.x[n - 1])) + 10;
    let yr = y(hr), yn = y(hn);
    const minSep = 17;
    if (Math.abs(yr - yn) < minSep) { const mid = (yr + yn) / 2; yr = mid - minSep / 2; yn = mid + minSep / 2; }
    yr = Math.max(y0 + 4, Math.min(y1 - 4, yr));
    yn = Math.max(y0 + 4, Math.min(y1 + 4, yn));
    nameRos.attr("x", nameX).attr("y", yr).attr("dy", "0.35em");
    nameNon.attr("x", nameX).attr("y", yn).attr("dy", "0.35em");
  }


  return {
    box,
    setView(nv) { v = nv; hoverIdx = null; tip.classed("is-on", false); },
    render, update,
    clearHover() { hoverIdx = null; tip.classed("is-on", false); },
  };
}

// ---------------------------------------------------------------------------
// Ablation bar chart (Fig 30), mounted on its own with data-mode="ablation".
// ---------------------------------------------------------------------------
function mountAblation(d3, ctx, stage, abl) {
  const root = d3.select(stage).append("div").attr("class", "pol pol-abl");
  const sideSvg = root.append("svg").attr("class", "pol-side-svg").attr("role", "group").attr("aria-labelledby", ctx.uid("at"));
  sideSvg.append("desc").attr("id", ctx.uid("at")).text(
    `Ablation in Pythia-160M: Pile validation perplexity is ${abl.conditions[0].ppl} with no ablation, ` +
    `${abl.conditions[1].ppl} ± ${abl.conditions[1].err} after ablating ${fmtInt(abl.n_ablated)} layer-matched non-Rosetta neurons, ` +
    `and ${abl.conditions[2].ppl.toFixed(2)} after ablating the ${fmtInt(abl.n_ablated)} Rosetta neurons.`);
  const sTitle = sideSvg.append("text").attr("class", "viz-name pol-side-title").attr("aria-hidden", "true");
  const sSub = sideSvg.append("text").attr("class", "viz-note pol-side-sub").attr("aria-hidden", "true");
  const sField = sideSvg.append("rect").attr("class", "viz-field");
  const sGrid = sideSvg.append("g").attr("class", "viz-grid");
  const sAxis = sideSvg.append("g").attr("class", "viz-axis").attr("aria-hidden", "true");
  const sXLabel = sideSvg.append("text").attr("class", "viz-axis-label").attr("text-anchor", "end").attr("aria-hidden", "true");
  const sRows = sideSvg.append("g");
  const sTip = root.append("div").attr("class", "viz-tooltip pol-tip").attr("aria-hidden", "true");

  let barT = ctx.reducedMotion ? 1 : 0, barsShown = false, cancelBars = () => {}, S = null;
  const c = abl.conditions;
  const rows = [
    { key: "none", label: "No Ablation", ppl: c[0].ppl, err: null, cls: "is-null" },
    { key: "non", label: "Non-Rosetta", ppl: c[1].ppl, err: c[1].err, cls: "is-nonrosetta" },
    { key: "ros", label: "Rosetta (Matched Against GPT-2)", ppl: c[2].ppl, err: null, cls: "is-rosetta" },
  ];

  function render() {
    const W = Math.min(Math.max(300, ctx.width()), 720);
    const narrow = W < 520;
    root.style("max-width", `${W}px`);
    const m = { top: 58, right: 56, bottom: 46, left: 6 };
    const labelH = 20, barH = 24, rowGap = 16;
    const inner = rows.length * (labelH + barH) + (rows.length - 1) * rowGap + 18;
    const H = m.top + inner + m.bottom;
    const x0 = m.left + 1, x1 = W - m.right, y0 = m.top, y1 = H - m.bottom;
    sideSvg.attr("width", W).attr("height", H).attr("viewBox", `0 0 ${W} ${H}`);
    sTitle.attr("x", 0).attr("y", 14).text("Ablation, Pythia-160M");
    sSub.attr("x", 0).attr("y", 34).text(`${fmtInt(abl.n_ablated)} of ${fmtInt(abl.n_neurons_total)} neurons removed`);
    const x = d3.scaleLinear().domain([0, 110]).range([x0, x1]);
    sField.attr("x", x0).attr("y", y0).attr("width", x1 - x0).attr("height", y1 - y0);
    const xt = [0, 25, 50, 75, 100];
    sGrid.selectAll("line").data(xt.slice(1)).join("line")
      .attr("x1", (d) => Math.round(x(d)) + 0.5).attr("x2", (d) => Math.round(x(d)) + 0.5).attr("y1", y0).attr("y2", y1);
    sAxis.attr("transform", `translate(0,${y1})`)
      .call(d3.axisBottom(x).tickValues(narrow ? [0, 50, 100] : xt).tickSizeOuter(0).tickSize(5).tickPadding(5));
    sAxis.selectAll("path.pol-lspine").data([0]).join("path").attr("class", "domain pol-lspine").attr("d", `M${x0 - 0.5},${-(y1 - y0)}V0`);
    sXLabel.attr("x", x1).attr("y", H - 6).text("Pile Perplexity");

    const top = y0 + 9;
    const rowY = (i) => top + i * (labelH + barH + rowGap);
    const g = sRows.selectAll("g.row").data(rows, (d) => d.key).join((e) => {
      const r = e.append("g").attr("class", "row").attr("tabindex", 0).attr("role", "img");
      r.append("rect").attr("class", "pol-bar-focus").attr("fill", "none").attr("rx", 4);
      r.append("text").attr("class", "viz-name pol-bar-name");
      r.append("path").attr("class", "pol-bar");
      r.append("line").attr("class", "viz-err pol-bar-err");
      r.append("text").attr("class", "pol-bar-val");
      r.append("rect").attr("class", "pol-bar-hit").attr("fill", "transparent");
      return r;
    });
    g.attr("transform", (d, i) => `translate(0,${rowY(i)})`)
      .attr("aria-label", (d) => `${d.label}: perplexity ${d.ppl.toFixed(2)}${d.err ? ` ± ${d.err}` : ""}`);
    g.select(".pol-bar-name").attr("x", x0 + 8).attr("y", labelH - 6).attr("class", (d) => `viz-name pol-bar-name ${d.cls}`).text((d) => d.label);
    g.select(".pol-bar").attr("class", (d) => `pol-bar ${d.cls}`);
    g.select(".pol-bar-hit").attr("x", x0).attr("y", 0).attr("width", x1 - x0).attr("height", labelH + barH);
    g.select(".pol-bar-focus").attr("x", x0 - 4).attr("y", -3).attr("width", W - x0 + 2).attr("height", labelH + barH + 6);
    S = { x, x0, labelH, barH, g };
    g.on("pointerenter focus", (ev, d) => showTip(ev.currentTarget, d)).on("pointerleave blur", () => sTip.classed("is-on", false));
    updateBars();
  }
  function updateBars() {
    if (!S) return;
    const { x, x0, labelH, barH, g } = S;
    const order = { none: 0, non: 1, ros: 2 };
    const local = (d) => { const t = Math.max(0, Math.min(1, (barT - order[d.key] * 0.12) / 0.76)); return 1 - Math.pow(1 - t, 3); };
    g.select(".pol-bar").attr("d", (d) => {
      const w = Math.max(0, (x(d.ppl) - x0) * local(d));
      const r = Math.min(4, w), yT = labelH, h = barH;
      return `M${x0},${yT}H${x0 + w - r}Q${x0 + w},${yT} ${x0 + w},${yT + r}V${yT + h - r}Q${x0 + w},${yT + h} ${x0 + w - r},${yT + h}H${x0}Z`;
    });
    g.select(".pol-bar-err").attr("y1", labelH + barH / 2).attr("y2", labelH + barH / 2)
      .attr("x1", (d) => (d.err ? x(d.ppl - d.err) : 0)).attr("x2", (d) => (d.err ? x(d.ppl + d.err) : 0))
      .style("display", (d) => (d.err ? null : "none")).attr("class", "viz-err pol-bar-err is-nonrosetta")
      .style("opacity", (d) => 0.5 * (local(d) >= 1 ? 1 : 0));
    g.select(".pol-bar-val").attr("y", labelH + barH / 2).attr("dy", "0.35em")
      .attr("x", (d) => x0 + (x(d.ppl) - x0) * local(d) + 6).text((d) => d.ppl.toFixed(2))
      .style("opacity", (d) => Math.max(0, (local(d) - 0.6) / 0.4));
  }
  function showTip(node, d) {
    const box = root.node().getBoundingClientRect(), r = node.getBoundingClientRect();
    const body = {
      none: `<b>No ablation</b><br>Perplexity <span class="viz-num">${c[0].ppl.toFixed(2)}</span>`,
      non: `<b>Non-Rosetta ablated</b><br>Perplexity <span class="viz-num">${c[1].ppl.toFixed(2)} ± ${c[1].err.toFixed(2)}</span><br>5 random layer-matched sets of ${fmtInt(abl.n_ablated)}`,
      ros: `<b>Rosetta ablated</b><br>Perplexity <span class="viz-num">${c[2].ppl.toFixed(2)}</span><br>${(c[2].ppl / c[0].ppl).toFixed(1)}× the intact model`,
    }[d.key];
    sTip.html(body).classed("is-on", true);
    const tw = sTip.node().offsetWidth;
    const z = pageZoom();
    sTip.style("left", `${Math.min(box.width / z - tw, Math.max(0, (r.left - box.left) / z + 40))}px`)
      .style("top", `${(r.top - box.top) / z - sTip.node().offsetHeight - 6}px`);
  }
  function growBars() {
    if (barsShown) return;
    barsShown = true;
    if (ctx.reducedMotion) { barT = 1; updateBars(); return; }
    cancelBars = ctx.animate(1500, (p) => { barT = p; updateBars(); }, { ease: (t) => t });
  }
  render();
  if (ctx.reducedMotion) { barT = 1; updateBars(); }
  else ctx.onVisible(growBars, { threshold: 0.5 });
  ctx.onMotionPref((reduced) => { if (reduced) { cancelBars(); barT = 1; barsShown = true; updateBars(); } });
  return { render };
}

// ---------------------------------------------------------------------------
// On-screen px per CSS px: the page may be scaled with CSS `zoom` (static/css/media.css),
// and getBoundingClientRect()/clientX are in on-screen px. 1 when the page is not zoomed.
const pageZoom = () => {
  const h = document.documentElement;
  return (h.getBoundingClientRect().width / h.offsetWidth) || 1;
};

export default async function mount(stage, ctx) {
  const d3 = await ctx.d3();
  stage.style.minHeight = "";
  if ((ctx.opts && ctx.opts.mode) === "ablation") return mountAblation(d3, ctx, stage, await ctx.data("ablation_ppl.json"));

  const [kv, kpl, kpv, mono] = await Promise.all([
    ctx.data("kurtosis_vocab.json"), ctx.data("kurtosis_preact_language.json"),
    ctx.data("kurtosis_preact_vision.json"), ctx.data("monosemanticity_vision.json"),
  ]);
  const VIEWS = buildViews(kv, kpl, kpv, mono);
  let modality = "preact";

  const mctx = document.createElement("canvas").getContext("2d");
  const textW = (s, size = 13, weight = 300) => { mctx.font = `${weight} ${size}px ${SANS}`; return mctx.measureText(s).width; };

  const root = d3.select(stage).append("div").attr("class", "pol");
  const controls = root.append("div").attr("class", "viz-controls pol-controls");
  const segMod = controls.append("div").attr("class", "viz-seg").attr("role", "group").attr("aria-label", "Selectivity measure");
  const modBtns = segMod.selectAll("button").data(["preact", "specific"]).join("button")
    .attr("type", "button").text((d) => VIEWS[d].name);
  const replayBtn = controls.append("button").attr("type", "button").attr("class", "viz-btn pol-replay")
    .attr("aria-label", "Replay the scale sweep").html('<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M12.6 1.6v3.1H9.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg><span>Replay</span>');
  const panels = root.append("div").attr("class", "pol-panels");
  const live = root.append("div").attr("class", "pol-sr").attr("aria-live", "polite");

  const shared = { progress: 1, sweeping: false };
  let cancelSweep = () => {};
  const plots = [makePlot(d3, ctx, panels, shared, textW), makePlot(d3, ctx, panels, shared, textW)];

  function setViews() {
    const V = VIEWS[modality];
    plots[0].setView(V.left); plots[1].setView(V.right);
    modBtns.attr("aria-pressed", (d) => String(d === modality));
  }

  function render() {
    const full = Math.max(300, ctx.width());
    const wide = full >= 760, narrow = full < 520;
    // Each plot keeps a wide right margin for its "Rosetta" / "Non-Rosetta" labels, which pulls the plot
    // areas left of the column's centre. Side by side, inset the figure on the left by the difference
    // between the right and left plot margins (100 - 48) so the plots sit centred under the text.
    const inset = wide ? 52 : 0;
    root.style("padding-left", inset ? `${inset}px` : null);
    const W = full - inset;
    const gap = wide ? 36 : 0;
    const pw = wide ? Math.floor((W - gap) / 2) : W;
    panels.classed("is-wide", wide);
    root.classed("is-narrow", narrow);
    modBtns.text((d) => (narrow ? (d === "preact" ? "Pre-Activation" : "Modality-Specific") : VIEWS[d].name));
    const H = Math.round(Math.max(280, Math.min(380, pw * 0.72)));
    plots.forEach((p) => { p.box.style("width", `${pw}px`); p.render(pw, H, narrow || pw < 470); });
  }

  function startSweep(delay = 0) {
    cancelSweep();
    plots.forEach((p) => p.clearHover());
    if (ctx.reducedMotion) { shared.progress = 1; shared.sweeping = false; plots.forEach((p) => p.update()); return; }
    shared.progress = 0; shared.sweeping = true; plots.forEach((p) => p.update());
    let cancelled = false, cancelInner = () => {};
    const t = setTimeout(() => {
      if (cancelled) return;
      cancelInner = ctx.animate(2600, (p) => { shared.progress = p; plots.forEach((q) => q.update()); }, {
        ease: (t) => t * t * (3 - 2 * t),
        onDone: () => { shared.sweeping = false; shared.progress = 1; plots.forEach((q) => q.update()); },
      });
    }, delay);
    cancelSweep = () => { cancelled = true; clearTimeout(t); cancelInner(); shared.sweeping = false; };
  }

  modBtns.on("click", (ev, d) => {
    if (d === modality) return;
    modality = d; setViews(); render(); startSweep(0);
    const V = VIEWS[modality];
    live.text(`${V.name}: Pythia (language) and OpenCLIP (vision).`);
  });
  replayBtn.on("click", () => startSweep(0));

  setViews();
  render();
  if (!ctx.reducedMotion) {
    shared.progress = 0; shared.sweeping = false; plots.forEach((p) => p.update());
    ctx.onVisible(() => startSweep(450), { threshold: 0.45 });
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => render());
  ctx.onMotionPref((reduced) => { if (reduced) { cancelSweep(); shared.progress = 1; render(); } });
  return { render };
}
