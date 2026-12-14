/**
 * Rosetta component loader.
 *
 * Included on every post (ssg/post.py -> _rosetta_head). It finds each
 *
 *   <div class="rv-figure" data-component="NAME" ...> ... </div>
 *
 * in the page, dynamic-imports ./NAME.js (only for names present on the
 * page), and calls the module's default export:
 *
 *   export default function mount(stage, ctx) { ...; return { render } }
 *
 * `stage` is an empty <div class="rv-stage"> inside the placeholder. If the
 * returned object has render(reason), the loader calls it again on theme
 * change ('theme') and on width change ('resize'). See README.md here and
 * AUTHORING.md for the full contract.
 *
 * Keep images same-origin for canvas pixel reads and SVG fetches in previews.
 */

const COMPONENTS_URL = new URL("./", import.meta.url);      // .../static/rosetta/components/
const ROSETTA_URL    = new URL("../", import.meta.url);     // .../static/rosetta/
const IMAGE_BASE = ROSETTA_URL.origin === "https://bair.berkeley.edu"
  ? "https://bair.berkeley.edu/static/blog/rosetta-neuron-scaling/"
  : ROSETTA_URL;
const DATA_URL       = new URL("data/", ROSETTA_URL);       // .../static/rosetta/data/
const D3_URL         = new URL("vendor/d3.v7.9.0.min.js", ROSETTA_URL);
const NAME_RE        = /^[a-z0-9][a-z0-9-]*$/;

// ---------------------------------------------------------------------------
// Shared, page-wide services
// ---------------------------------------------------------------------------

const jsonCache = new Map();
function fetchJSON(url) {
  const key = String(url);
  if (!jsonCache.has(key)) {
    jsonCache.set(key, fetch(key).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${key}`);
      return r.json();
    }));
  }
  return jsonCache.get(key);
}

const textCache = new Map();
function fetchText(url) {
  const key = String(url);
  if (!textCache.has(key)) {
    textCache.set(key, fetch(key).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${key}`);
      return r.text();
    }));
  }
  return textCache.get(key);
}

let d3Promise = null;
function loadD3() {
  if (window.d3 && window.d3.version) return Promise.resolve(window.d3);
  if (!d3Promise) {
    d3Promise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = D3_URL.href;
      s.onload = () => resolve(window.d3);
      s.onerror = () => reject(new Error(`could not load ${D3_URL.href}`));
      document.head.appendChild(s);
    });
  }
  return d3Promise;
}

const cssLoaded = new Map();
function loadCSS(url) {
  const key = String(url);
  if (!cssLoaded.has(key)) {
    cssLoaded.set(key, new Promise((resolve, reject) => {
      const l = document.createElement("link");
      l.rel = "stylesheet";
      l.href = key;
      l.onload = () => resolve();
      l.onerror = () => reject(new Error(`could not load ${key}`));
      document.head.appendChild(l);
    }));
  }
  return cssLoaded.get(key);
}

// Theme: the site's single source of truth is <html data-theme="dark|light">,
// set from localStorage on DOMContentLoaded and flipped by toggleTheme().
const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";
const themeSubs = new Set();
let lastDark = isDark();
new MutationObserver(() => {
  const d = isDark();
  if (d === lastDark) return;
  lastDark = d;
  themeSubs.forEach((fn) => { try { fn(d); } catch (e) { console.error("[rosetta] theme handler:", e); } });
}).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

// Reduced motion: live media query.
const motionMQ = window.matchMedia("(prefers-reduced-motion: reduce)");

// Static mode: every figure shows its final frame immediately (no scroll-
// triggered or timed animation). On under automation (Playwright sets
// navigator.webdriver, so full-page screenshots are deterministic) or with
// ?static in the URL. Add ?motion to keep animations under automation.
const params = new URLSearchParams(location.search);
const STATIC = params.has("static") || (navigator.webdriver === true && !params.has("motion"));
if (STATIC) document.documentElement.setAttribute("data-rv-static", "");
const motionSubs = new Set();
motionMQ.addEventListener("change", () => motionSubs.forEach((fn) => fn(motionMQ.matches)));

let uidCounter = 0;

// ---------------------------------------------------------------------------
// Per-instance context
// ---------------------------------------------------------------------------

function makeContext(el, stage, name) {
  const resizeSubs = new Set();
  let lastWidth = Math.round(stage.clientWidth);
  let rafPending = false;
  const ro = new ResizeObserver(() => {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      const w = Math.round(stage.clientWidth);
      if (w === lastWidth || w === 0) return;
      lastWidth = w;
      resizeSubs.forEach((fn) => { try { fn(w); } catch (e) { console.error(`[rosetta] ${name} resize:`, e); } });
    });
  });
  ro.observe(stage);

  const instance = ++uidCounter;

  const ctx = {
    name,
    el,                          // the placeholder <div class="rv-figure">
    stage,                       // where to draw (empty div)
    opts: { ...el.dataset },     // all data-* attributes (camelCased), strings
    base: ROSETTA_URL.href,      // .../static/rosetta/

    /** Absolute URL for a path relative to static/rosetta/ (e.g. "img/x.png"). */
    asset: (path) => new URL(path, IMAGE_BASE).href,
    /** fetch + parse static/rosetta/data/<file> (cached, shared across components). */
    data: (file) => fetchJSON(new URL(file, DATA_URL)),
    /** fetch + parse any JSON path relative to static/rosetta/. */
    json: (path) => fetchJSON(new URL(path, ROSETTA_URL)),
    /** fetch text (CSV/TSV) relative to static/rosetta/data/. */
    text: (file) => fetchText(new URL(file, DATA_URL)),
    /** Promise<d3> from the vendored d3 v7.9.0 (loaded once per page). */
    d3: loadD3,

    /** Current width of the stage in CSS px. */
    width: () => stage.clientWidth,
    /** True when the site is in dark mode. */
    get dark() { return isDark(); },
    /** True when the user asked for reduced motion, or in static mode. */
    get reducedMotion() { return motionMQ.matches || STATIC; },
    /** True under automation / ?static: draw final frames, start nothing. */
    static: STATIC,

    /** Read a CSS custom property as resolved at the stage (theme-aware). */
    token(prop, fallback = "") {
      const v = getComputedStyle(stage).getPropertyValue(prop).trim();
      return v || fallback;
    },
    /** Read many tokens: ctx.tokens({ fg: ['--rv-fg', '#222'], ... }). */
    tokens(spec) {
      const cs = getComputedStyle(stage);
      const out = {};
      for (const [k, [prop, fb]] of Object.entries(spec)) {
        out[k] = cs.getPropertyValue(prop).trim() || fb;
      }
      return out;
    },

    /** Subscribe to theme flips; fn(isDark). */
    onTheme(fn) { themeSubs.add(fn); return () => themeSubs.delete(fn); },
    /** Subscribe to stage width changes (rAF-coalesced); fn(width). */
    onResize(fn) { resizeSubs.add(fn); return () => resizeSubs.delete(fn); },
    /** Subscribe to reduced-motion preference flips; fn(reduced). */
    onMotionPref(fn) { motionSubs.add(fn); return () => motionSubs.delete(fn); },

    /**
     * Call fn once when the figure scrolls into view (>= threshold visible).
     * Use only to START an animation; always draw a complete static frame first.
     */
    onVisible(fn, { threshold = 0.25, once = true } = {}) {
      if (STATIC) { fn(); return () => {}; }
      const io = new IntersectionObserver((entries) => {
        for (const e of entries) {
          if (!e.isIntersecting) continue;
          fn();
          if (once) io.disconnect();
        }
      }, { threshold });
      io.observe(el);
      return () => io.disconnect();
    },

    /**
     * Tween helper that honours reduced motion: step(t) for t in [0,1].
     * With reduced motion, step(1) runs immediately. Returns cancel().
     */
    animate(durationMs, step, { ease = (t) => 1 - Math.pow(1 - t, 3), onDone } = {}) {
      if (motionMQ.matches || STATIC || durationMs <= 0) { step(1); onDone && onDone(); return () => {}; }
      let raf = 0, t0 = null, cancelled = false;
      const tick = (now) => {
        if (cancelled) return;
        if (t0 === null) t0 = now;
        const t = Math.min(1, (now - t0) / durationMs);
        step(ease(t));
        if (t < 1) raf = requestAnimationFrame(tick); else onDone && onDone();
      };
      raf = requestAnimationFrame(tick);
      return () => { cancelled = true; cancelAnimationFrame(raf); };
    },

    /** Page-unique id for SVG <defs> (gradients, clipPaths, markers). */
    uid(suffix = "") { return `rv-${name}-${instance}${suffix ? "-" + suffix : ""}`; },

    /** Typeset LaTeX into an element with KaTeX (falls back to plain text). */
    tex(target, latex, { display = false } = {}) {
      if (window.katex) {
        try { window.katex.render(latex, target, { throwOnError: false, displayMode: display, macros: window.LATEX_MACROS || {} }); return; }
        catch (e) { /* fall through */ }
      }
      target.textContent = latex;
    },
  };
  return ctx;
}

// ---------------------------------------------------------------------------
// Mounting
// ---------------------------------------------------------------------------

const ERROR_NOTE = "Interactive figure could not load. A text description follows.";

/**
 * Degrade a placeholder whose component failed: drop whatever the component
 * drew, collapse the reserved height, and show the notice and then the
 * fallback text (in that order, so "a text description follows" is true).
 * The caption stays where it is, below.
 */
function showFailure(el, stage) {
  el.classList.remove("rv-loading", "rv-mounted");
  el.classList.add("rv-error");
  if (stage) {
    stage.replaceChildren();
    stage.style.minHeight = "";
    stage.hidden = true;
  }
  if (!el.querySelector(":scope > .rv-error-note")) {
    const note = document.createElement("p");
    note.className = "rv-error-note";
    note.setAttribute("role", "status");
    note.textContent = ERROR_NOTE;
    const fallback = el.querySelector(":scope > .rv-fallback");
    el.insertBefore(note, fallback || stage || el.querySelector(":scope > .rv-caption") || null);
  }
}

async function mountOne(el) {
  const name = (el.dataset.component || "").trim();
  if (!NAME_RE.test(name) || name === "index") {
    console.error(`[rosetta] bad data-component name: "${name}"`);
    showFailure(el, el.querySelector(":scope > .rv-stage"));
    return;
  }
  if (el.__rvMounted) return;
  el.__rvMounted = true;

  // Create the stage before the caption (if any), so captions sit below.
  let stage = el.querySelector(":scope > .rv-stage");
  if (!stage) {
    stage = document.createElement("div");
    stage.className = "rv-stage viz";   // .viz = viz-theme.css base scope (fonts, ink, axes, controls)
    const caption = el.querySelector(":scope > .rv-caption");
    el.insertBefore(stage, caption || null);
  }
  stage.classList.add("viz");
  if (el.dataset.height) stage.style.minHeight = `${parseInt(el.dataset.height, 10)}px`;
  el.classList.add("rv-loading");

  try {
    const mod = await import(new URL(`${name}.js`, COMPONENTS_URL).href);
    if (mod.css) await loadCSS(new URL(`${name}.css`, COMPONENTS_URL));
    if (typeof mod.default !== "function") throw new Error(`${name}.js has no default export function`);
    const ctx = makeContext(el, stage, name);
    const api = (await mod.default(stage, ctx)) || {};
    if (typeof api.render === "function") {
      ctx.onTheme(() => api.render("theme"));
      ctx.onResize(() => api.render("resize"));
    }
    el.classList.remove("rv-loading");
    el.classList.add("rv-mounted");
    el.__rvApi = api;
  } catch (err) {
    console.error(`[rosetta] component "${name}" failed:`, err);
    showFailure(el, stage);
  }
}

// Lazy mounting: a figure's module, CSS, d3 and data are fetched only when
// it comes within LAZY_MARGIN of the viewport, so a reader at the title does
// not download every figure. Eager (all at once) under automation, so
// screenshots and audits stay deterministic (?lazy forces lazy there), with
// ?eager, without IntersectionObserver, and before printing.
const LAZY_MARGIN = "1200px 0px";
const LAZY = "IntersectionObserver" in window && !params.has("eager")
  && (navigator.webdriver !== true || params.has("lazy"));

function markReady(count) {
  document.documentElement.setAttribute("data-rv-ready", "true");
  document.dispatchEvent(new CustomEvent("rv:ready", { detail: { count } }));
}

async function mountAll(root = document, { lazy = false } = {}) {
  const els = Array.from(root.querySelectorAll("[data-component]"));
  if (!lazy) {
    await Promise.all(els.map(mountOne));
    markReady(els.length);
    return;
  }
  // data-rv-ready / rv:ready still mean "every figure on the page mounted".
  const pending = new Set(els);
  const done = [];
  let io = null;
  const mount = (el) => {
    if (!pending.delete(el)) return;
    if (io) io.unobserve(el);
    done.push(mountOne(el));
    if (pending.size === 0) {
      if (io) io.disconnect();
      Promise.all(done).then(() => markReady(els.length));
    }
  };
  io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) mount(e.target);
  }, { rootMargin: LAZY_MARGIN });
  els.forEach((el) => io.observe(el));
  window.addEventListener("beforeprint", () => Array.from(pending).forEach(mount), { once: true });
  if (els.length === 0) markReady(0);
}

window.RosettaComponents = {
  mountAll, mountOne, loadD3,
  data: (file) => fetchJSON(new URL(file, DATA_URL)),   // debugging: RosettaComponents.data("x.json")
};

// Wait for DOMContentLoaded so the site's theme script has set data-theme and
// KaTeX auto-render has already run over the static page.
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => mountAll(document, { lazy: LAZY }));
} else {
  mountAll(document, { lazy: LAZY });
}
