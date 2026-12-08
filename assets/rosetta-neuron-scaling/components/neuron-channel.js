/**
 * neuron-channel — one strip, one slider: how many features share a neuron.
 *
 * Left: features feed the neuron's incoming weights; its output is drawn as the
 * distribution of its activation. Each feature is continuous and heavy-tailed
 * (Pareto, tail exponent A); the neuron sums the K features feeding it (random
 * signs, scaled by 1/sqrt K), so with one feature the activation is Zipf-like and
 * as K grows it turns Gaussian (central limit theorem).
 * Right: the neuron's top-activating text examples. With one feature they are all
 * about one concept (monosemantic); as features pile in they mix unrelated
 * concepts (polysemantic). The sequences and activations are illustrative.
 *
 * Samples come from a seeded generator, so the figure is identical on every load.
 */

export const css = true;

const A = 5;                                   // Pareto tail exponent; finite variance needs A > 2
const MU = A / (A - 1);
const SD = Math.sqrt(A / ((A - 1) ** 2 * (A - 2)));
const NS = 12000;
const KS = [1, 2, 3, 5, 10, 20, 50, 100];
const K_DEFAULT = 0;

// Illustrative top-activating examples. "word|a" sets a token's activation (0..1); bare words are 0.
const POOL = {
  Medical: [
    "The new radiologist|.95 studied|.2 that scan|.8 and",
    "After examining|.45 the X-ray|.9 , the doctor|1",
    "the patient's|.3 MRI|.95 showed|.2 a small lesion|.7",
    "prescribed|.6 antibiotics|.9 for the infection|.75",
    "the surgeon|.85 reviewed the biopsy|1 results",
  ],
  Legal: [
    "later the jury|.7 found|.3 the defendant|1 guilty|.8",
    "the judge|.8 denied the appeal|.9 on Monday",
    "filed a motion|.6 to dismiss|.75 the case|.5",
  ],
  Desserts: [
    "was an amazing|.2 gelato|.9 with a cherry|.85 flavor|.8",
    "chocolate|.7 cake|.9 with vanilla|.6 frosting|.85",
    "a scoop|.4 of pistachio|.8 ice cream|.95",
  ],
  Sports: ["scored the winning|.4 goal|.95 in overtime|.6", "the pitcher|.85 threw a fastball|.9"],
  Code: ["return|.3 JSON.parse|.9 ( data|.4 )", "for ( let i|.6 = 0 ; i|.6 < n"],
  Weather: ["heavy rain|.9 expected|.3 this afternoon|.4", "a cold front|.85 moves in tonight"],
  Music: ["the guitarist|.85 played a long solo|.9", "her new album|.8 drops Friday"],
  Finance: ["stocks|.85 fell sharply after the earnings|.8 report", "the bond|.8 yields rose|.6 again"],
};

/** Five top examples for a neuron fed by K features. */
function examplesFor(K) {
  const pick = (pairs) => pairs.map(([c, i]) => ({ c, t: POOL[c][i] }));
  if (K === 1) return POOL.Medical.map((t) => ({ c: "Medical", t }));
  if (K === 2) return pick([["Medical", 0], ["Legal", 0], ["Medical", 1], ["Legal", 1], ["Medical", 2]]);
  if (K === 3) return pick([["Medical", 0], ["Legal", 0], ["Desserts", 0], ["Medical", 1], ["Legal", 1]]);
  // many features: five different concepts, varying with K
  const order = {
    5: ["Medical", "Legal", "Desserts", "Sports", "Code"],
    10: ["Legal", "Weather", "Medical", "Code", "Desserts"],
    20: ["Sports", "Medical", "Finance", "Desserts", "Music"],
    50: ["Weather", "Code", "Legal", "Music", "Medical"],
    100: ["Finance", "Desserts", "Sports", "Medical", "Weather"],
  }[K];
  return order.map((c, i) => ({ c, t: POOL[c][i % 2 === 1 && POOL[c][1] ? 1 : 0] }));
}

function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pareto = (rnd) => ((1 - rnd()) ** (-1 / A) - MU) / SD;

function excessKurtosis(xs) {
  let m = 0; for (const x of xs) m += x; m /= xs.length;
  let m2 = 0, m4 = 0;
  for (const x of xs) { const d = (x - m) ** 2; m2 += d; m4 += d * d; }
  m2 /= xs.length; m4 /= xs.length;
  return m4 / (m2 * m2) - 3;
}
const gauss = (v) => Math.exp(-0.5 * v * v) / Math.sqrt(2 * Math.PI);

export default async function mount(stage, ctx) {
  const d3 = await ctx.d3();

  // ---- activation samples for each K ------------------------------------------
  // Activation = Medical (weight 1, kept fixed) + each other feature at weight W_OTHER.
  // Nothing is rescaled, so the signal stays the same while the noise from the others grows.
  const W_OTHER = 0.35;
  const rnd = mulberry32(20261204);
  const med = new Float32Array(NS), noise = new Float64Array(NS);
  const acts = {}, kurt = {}, stats = {};
  for (let k = 1; k <= KS[KS.length - 1]; k++) {
    const sign = rnd() < 0.5 ? -1 : 1;
    for (let i = 0; i < NS; i++) {
      const z = pareto(rnd);
      if (k === 1) med[i] = z; else noise[i] += sign * W_OTHER * z;
    }
    if (KS.includes(k)) {
      const out = new Float32Array(NS);
      let m = 0, v = 0;
      for (let i = 0; i < NS; i++) { out[i] = med[i] + noise[i]; m += out[i]; }
      m /= NS; for (let i = 0; i < NS; i++) v += (out[i] - m) ** 2;
      acts[k] = out; kurt[k] = excessKurtosis(out); stats[k] = { m, sd: Math.sqrt(v / NS) };
    }
  }

  // ---- DOM ------------------------------------------------------------------------
  const st = { ki: K_DEFAULT };
  const root = d3.select(stage).append("div").attr("class", "nc-root");
  const ctl = root.append("div").attr("class", "viz-controls nc-controls");
  const sid = ctx.uid("k");
  ctl.append("label").attr("class", "nc-slabel").attr("for", sid).text("Features sharing this neuron");
  const input = ctl.append("input").attr("type", "range").attr("class", "viz-range nc-range").attr("id", sid)
    .attr("min", 0).attr("max", KS.length - 1).attr("step", 1).property("value", st.ki);
  const readout = ctl.append("output").attr("class", "viz-readout nc-readout").attr("for", sid);
  const badge = ctl.append("span").attr("class", "nc-badge");

  const strip = root.append("div").attr("class", "nc-strip");
  const left = strip.append("div").attr("class", "nc-cell nc-left");
  const right = strip.append("div").attr("class", "nc-cell nc-right");
  right.append("p").attr("class", "nc-ptitle-h").text("Top-activating examples");
  const list = right.append("div").attr("class", "nc-examples");
  const live = root.append("div").attr("class", "nc-sr").attr("aria-live", "polite");


  function drawLeft() {
    const K = KS[st.ki];
    left.selectAll("svg").remove();
    const W = Math.max(280, Math.round(left.node().clientWidth));
    const narrow = W < 430;                       // phones: distribution goes under the diagram
    const DH = 236, H = narrow ? DH + 230 : DH;
    const svg = left.append("svg").attr("class", "nc-svg").attr("width", W).attr("height", H)
      .attr("viewBox", `0 0 ${W} ${H}`).attr("role", "img")
      .attr("aria-label", `${K} feature${K > 1 ? "s" : ""} feed the neuron; its activation distribution is ${K === 1 ? "heavy-tailed" : K >= 20 ? "close to Gaussian" : "becoming Gaussian"}.`);

    // diagram: features -> incoming weights
    const cy = narrow ? 112 : 122, R = 30, fx = 2, tw = 68, x1 = fx + tw + 6, cx = x1 + 40 + R;
    const names = K === 1 ? ["Medical"] : K === 2 ? ["Medical", "Legal"] : ["Medical", "Legal", "Desserts"];
    const more = K > 3 ? K - 3 : 0;
    const rows = names.length + (more ? 1 : 0);
    const gap = rows === 1 ? 0 : Math.min(48, 150 / (rows - 1));
    const y0 = cy - gap * (rows - 1) / 2;
    const ahId = ctx.uid("ah");
    svg.append("defs").append("marker").attr("id", ahId).attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5)
      .attr("markerUnits", "userSpaceOnUse").attr("markerWidth", 9).attr("markerHeight", 9).attr("orient", "auto")
      .append("path").attr("d", "M0,0 L10,5 L0,10 z").attr("class", "nc-head");
    const ah = `url(#${ahId})`;
    const items = names.map((n, i) => ({ n, y: y0 + i * gap }));
    if (more) items.push({ n: `+ ${more} more`, y: y0 + names.length * gap, more: true });
    for (const it of items) {
      svg.append("text").attr("class", it.more ? "nc-more" : it.n === "Medical" ? "nc-feat nc-feat-med" : "nc-feat")
        .attr("x", fx).attr("y", it.y + 5).text(it.n);
      const dx = cx - x1, dy = cy - it.y, L = Math.hypot(dx, dy);
      svg.append("line").attr("class", "nc-arrow").attr("x1", x1).attr("y1", it.y)
        .attr("x2", cx - dx / L * (R + 3)).attr("y2", cy - dy / L * (R + 3))
        .classed("nc-arrow-med", it.n === "Medical")
        .style("stroke-width", it.n === "Medical" ? 2.4 : 1.6).style("opacity", it.more ? 0.5 : 1).attr("marker-end", ah);
    }
    svg.append("circle").attr("class", "nc-node").attr("cx", cx).attr("cy", cy).attr("r", R);
    svg.append("text").attr("class", "nc-node-t").attr("x", cx).attr("y", cy - 2).attr("text-anchor", "middle").text("Incoming");
    svg.append("text").attr("class", "nc-node-t").attr("x", cx).attr("y", cy + 12).attr("text-anchor", "middle").text("Weights");

    // output: the activation distribution
    const top = narrow ? DH : 0;
    const hx0 = narrow ? 8 : cx + R + 40, hx1 = W - 6, hy1 = top + 50, hy0 = H - 38;
    if (narrow) svg.append("line").attr("class", "nc-arrow").attr("x1", cx).attr("y1", cy + R + 3).attr("x2", cx).attr("y2", top + 6)
      .style("stroke-width", 2).attr("marker-end", ah);
    else svg.append("line").attr("class", "nc-arrow").attr("x1", cx + R + 3).attr("y1", cy).attr("x2", hx0 - 6).attr("y2", cy)
      .style("stroke-width", 2).attr("marker-end", ah);
    svg.append("text").attr("class", "nc-ptitle").attr("x", hx0).attr("y", top + 22).text("Neuron Activation Distribution");
    const lg = svg.append("g").attr("class", "nc-legend").attr("transform", `translate(${hx0},${top + 40})`);
    lg.append("rect").attr("class", "nc-med-key").attr("x", 0).attr("y", -9).attr("width", 12).attr("height", 10);
    lg.append("text").attr("class", "nc-note").attr("x", 16).attr("y", 0).text("Medical alone");
    lg.append("rect").attr("class", "nc-bar-oth").attr("x", 108).attr("y", -9).attr("width", 10).attr("height", 10);
    lg.append("text").attr("class", "nc-note").attr("x", 122).attr("y", 0).text("Medical + others");
    svg.append("rect").attr("class", "nc-field").attr("x", hx0).attr("y", hy1).attr("width", hx1 - hx0).attr("height", hy0 - hy1);
    // Gaussian key in the plot's empty top-right corner
    svg.append("text").attr("class", "nc-note").attr("x", hx1 - 6).attr("y", hy1 + 15).attr("text-anchor", "end").text("Gaussian");
    svg.append("line").attr("class", "nc-gauss").attr("x1", hx1 - 84).attr("x2", hx1 - 60).attr("y1", hy1 + 11).attr("y2", hy1 + 11);

    // fixed axis, so the noise visibly spreads while Medical keeps its width; each shape scaled to the same peak
    const lo = -9, hi = 11, nb = 80, bw = (hi - lo) / nb;
    const histOf = (arr) => {
      const c = new Array(nb).fill(0);
      for (const v of arr) { const b = Math.floor((v - lo) / bw); if (b >= 0 && b < nb) c[b]++; }
      return c;
    };
    const tot = histOf(acts[K]), sig = histOf(med);
    const totMax = d3.max(tot), sigMax = d3.max(sig);
    const x = d3.scaleLinear().domain([lo, hi]).range([hx0, hx1]);
    const y = d3.scaleLinear().domain([0, 1.08]).range([hy0, hy1]);
    const bx = (i) => x(lo + i * bw) + 0.3, bwid = Math.max(0.5, x(lo + bw) - x(lo) - 0.6);
    svg.append("g").selectAll("rect").data(tot).join("rect").attr("class", "nc-bar-oth")
      .attr("x", (d, i) => bx(i)).attr("width", bwid)
      .attr("y", (d) => y(d / totMax)).attr("height", (d) => hy0 - y(d / totMax));
    const { m, sd } = stats[K];
    const gpk = 1 / (sd * Math.sqrt(2 * Math.PI));                  // Gaussian with the neuron's mean and sd,
    const gScale = (NS * bw) / totMax;                              // in the same units as the grey bars
    svg.append("path").attr("class", "nc-gauss")
      .attr("d", d3.line().x((v) => x(v)).y((v) => y(Math.min(1.08, gScale * gpk * Math.exp(-0.5 * ((v - m) / sd) ** 2))))
        (d3.range(lo, hi + 0.001, 0.05)));
    // Medical alone: a step outline over the bars
    const step = [];
    sig.forEach((c, i) => { const h = c / sigMax; step.push([lo + i * bw, h], [lo + (i + 1) * bw, h]); });
    svg.append("path").attr("class", "nc-med-fill")
      .attr("d", d3.area().x((d) => x(d[0])).y0(hy0).y1((d) => y(d[1]))(step));
    svg.append("path").attr("class", "nc-med-line")
      .attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1]))(step));
    svg.append("g").attr("class", "nc-axis").attr("transform", `translate(0,${hy0})`)
      .call(d3.axisBottom(x).tickValues([-8, -4, 0, 4, 8]).tickSize(4).tickSizeOuter(0));
    svg.append("text").attr("class", "nc-alab").attr("x", (hx0 + hx1) / 2).attr("y", H - 4).attr("text-anchor", "middle")
      .text("Activation Value");
  }

  function drawRight() {
    const K = KS[st.ki];
    const rowsSel = list.selectAll(".nc-ex").data(examplesFor(K)).join((en) => {
      const r = en.append("div").attr("class", "nc-ex");
      r.append("span").attr("class", "nc-rank");
      r.append("span").attr("class", "nc-seq");
      r.append("span").attr("class", "nc-tag");
      return r;
    });
    rowsSel.select(".nc-rank").text((d, i) => `#${i + 1}`);
    rowsSel.select(".nc-tag").text((d) => d.c.toLowerCase());
    rowsSel.select(".nc-seq").each(function (d) {
      const toks = d.t.split(" ").map((w) => { const [tok, a] = w.split("|"); return { tok, a: a ? +a : 0 }; });
      d3.select(this).selectAll(".nc-tok").data(toks).join("span").attr("class", "nc-tok")
        .style("background", (t) => (t.a > 0 ? `rgba(var(--viz-act-rgb, 252, 113, 0), ${(0.12 + 0.73 * t.a).toFixed(2)})` : null))
        .text((t) => t.tok);
    });
  }

  function render() {
    const K = KS[st.ki];
    readout.text(`${K}`);
    badge.text(K === 1 ? "monosemantic" : "polysemantic").classed("is-mono", K === 1);
    drawLeft(); drawRight();
    live.text(`${K} feature${K > 1 ? "s" : ""}; excess kurtosis ${kurt[K].toFixed(1)}; top examples span ${new Set(examplesFor(K).map((e) => e.c)).size} concept(s).`);
  }
  input.on("input", function () { st.ki = +this.value; render(); });
  render();
  return { render };
}
