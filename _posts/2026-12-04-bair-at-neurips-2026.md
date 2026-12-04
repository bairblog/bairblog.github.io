---
layout:             post
title:              "BAIR at NeurIPS 2026"
date:               2026-12-04  9:00:00
author:             Berkeley AI Research Editors
# PRODUCTION (uncomment after uploading to /static/blog/bair-at-neurips-2026/):
# img: https://bair.berkeley.edu/static/blog/bair-at-neurips-2026/cover.jpg
# PREVIEW (github.io) - use until server static upload:
img:                https://bair.berkeley.edu/static/blog/bair-at-neurips-2026/cover.jpg
excerpt_separator:  <!--more-->
visible:            True
show_comments:      False
---

<!-- twitter -->
<meta name="twitter:title" content="BAIR at NeurIPS 2026">
<meta name="twitter:card" content="summary_large_image">
<!-- PRODUCTION: <meta name="twitter:image" content="https://bair.berkeley.edu/static/blog/bair-at-neurips-2026/cover.jpg"> -->
<meta name="twitter:image" content="https://bair.berkeley.edu/static/blog/bair-at-neurips-2026/cover.jpg">

<meta name="keywords" content="NeurIPS, machine learning, conference, schedule, BAIR">
<meta name="description" content="BAIR at NeurIPS 2026: a day-by-day schedule of Berkeley faculty, student and postdoc research, December 6–13 in Sydney, Atlanta and Paris, with full author lists.">
<meta name="author" content="Berkeley AI Research Editors">

<p style="text-align:center;"><img class="conf-card" src="https://bair.berkeley.edu/static/blog/bair-at-neurips-2026/cover.jpg" alt="The NeurIPS logo: an arc of purple, neuron-like connected dots beside the words Neural Information Processing Systems" width="100%"></p>

The Conference on Neural Information Processing Systems (NeurIPS) takes place December 6–12, 2026, in Sydney, Australia, with satellite sites in Atlanta and Paris running December 9–13. BAIR faculty, postdocs and students will be presenting research at various sessions, including five oral presentations and 12 spotlight papers. See below for the full schedule of sessions with BAIR members, including papers co-authored with collaborators at other universities and companies.

<!--more-->

<style>
.neurips { font-size: 0.95rem; text-align: left; }
.neurips [hidden] { display: none !important; }
.neurips p, .neurips ul, .neurips li { text-align: left; }
.neurips a { word-break: break-word; }
.neurips-sans, .neurips-meta, .neurips-stat, .neurips-nav, .neurips-jump, .neurips-tools, .neurips-time, .neurips-tag, .neurips-line,
.neurips-day-sub, .neurips-venue, .neurips-also, .neurips-sources, .neurips-more summary { font-family: 'Lato', 'Helvetica Neue', Helvetica, sans-serif; }
.neurips-meta { color: #555; margin: 0 0 1.2em; }
.neurips-meta span + span::before { content: "·"; margin: 0 0.5em; color: #aaa; }

.neurips-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.6rem; margin: 0 0 1.4em; }
.neurips-stat { border: 1px solid #e3e3e3; border-radius: 6px; padding: 0.7rem 0.8rem; line-height: 1.25; }
.neurips-stat strong { display: block; font-size: 1.7rem; font-weight: 900; color: #003262; }
.neurips-stat span { display: block; font-size: 0.8rem; color: #333; }
.neurips-stat small { display: block; font-size: 0.75rem; color: #777; }

.neurips-nav { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin: 0 0 1.2em; }
.neurips-nav a { border: 1px solid #cfd8e3; border-radius: 4px; padding: 0.3rem 0.7rem; text-decoration: none; font-weight: 700; font-size: 0.85rem; }
.neurips-nav a small { font-weight: 400; color: #777; margin-left: 0.3em; }
.neurips-nav a:hover, .neurips-jump a:hover { background: #f2f6fb; }
.neurips-nav-note { font-size: 0.8rem; color: #777; flex-basis: 100%; }

.neurips-notes { background: #f7f7f7; border-left: 3px solid #FDB515; padding: 0.8rem 1rem; margin: 0 0 1.4em; font-size: 0.85rem; }
.neurips-notes p { margin: 0 0 0.5em; }
.neurips-notes p:last-child { margin-bottom: 0; }

.neurips-tools { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: flex-end; margin: 0 0 0.4em; font-size: 0.85rem; }
.neurips-tools label { display: block; font-size: 0.75rem; color: #555; margin-bottom: 0.2em; }
.neurips-tools .neurips-field { flex: 1 1 9rem; }
.neurips-tools .neurips-field-wide { flex: 2 1 14rem; }
.neurips-tools input, .neurips-tools select { width: 100%; font: inherit; padding: 0.35rem 0.5rem; border: 1px solid #ccc; border-radius: 4px; height: auto; margin: 0; background: #fff; }
.neurips-tools button { font: inherit; padding: 0.35rem 0.8rem; border: 1px solid #ccc; border-radius: 4px; background: #fff; cursor: pointer; }
.neurips-status { font-family: 'Lato', 'Helvetica Neue', Helvetica, sans-serif; font-size: 0.75rem; color: #777; margin: 0 0 1.5em; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5em; }
.neurips-empty { padding: 1rem; border: 1px dashed #ccc; border-radius: 6px; text-align: center; }

.neurips-day { margin-top: 2.2em; }
.neurips-day > h2 { border-bottom: 2px solid #003262; padding-bottom: 0.3rem; margin-bottom: 0.2rem; }
.neurips-day-sub { font-size: 0.8rem; color: #666; margin: 0 0 0.6em; }
.neurips-day-sub span + span::before { content: "·"; margin: 0 0.5em; color: #aaa; }
.neurips-jump { display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0 0 0.8em; font-size: 0.75rem; }
.neurips-jump a { border: 1px solid #e0e6ee; border-radius: 3px; padding: 0.1rem 0.45rem; text-decoration: none; white-space: nowrap; }
.neurips-jump a small { color: #777; margin-left: 0.3em; }

.neurips-session { display: grid; grid-template-columns: 7.5rem 1fr; gap: 1rem; padding: 1rem 0; border-top: 1px solid #eee; }
.neurips-session:first-of-type { border-top: 0; }
.neurips-body { min-width: 0; }
.neurips-time { font-weight: 700; font-size: 0.9rem; line-height: 1.3; }
.neurips-time small { display: block; font-weight: 400; font-size: 0.7rem; color: #777; text-transform: uppercase; letter-spacing: 0.03em; }
.neurips-tag { display: inline-block; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; padding: 0.1rem 0.45rem; border-radius: 3px; background: #eef2f7; color: #003262; margin-right: 0.3em; }
.neurips-tag.k-site { background: #fff; color: #333; box-shadow: inset 0 0 0 1px #c9c9c9; }
.neurips-tag.k-tutorial { background: #FDB515; color: #1a1a1a; }
.neurips-tag.k-oral, .neurips-tag.b-oral { background: #003262; color: #fff; }
.neurips-tag.b-spotlight { background: #3b7ea1; color: #fff; }
.neurips-tag.k-poster { background: #eef2f7; color: #003262; }
.neurips-tag.b-track { background: #e7f3ec; color: #145a32; }
.neurips-tag.k-workshop { background: #f1ecf7; color: #4a2a75; }
.neurips-session h3 { margin: 0.35rem 0 0.15rem; font-size: 1.05rem; }
.neurips-venue { font-size: 0.8rem; color: #666; margin: 0 0 0.8em; }

.neurips-paper, .neurips-appearance { margin: 0 0 0.95em; }
.neurips-paper h4, .neurips-appearance h4 { font-size: 0.92rem; margin: 0 0 0.15em; line-height: 1.35; font-family: 'Lato', 'Helvetica Neue', Helvetica, sans-serif; font-weight: 700; }
.neurips-line { font-size: 0.72rem; color: #666; margin: 0 0 0.2em; line-height: 1.7; }
.neurips-line .neurips-tag { font-size: 0.65rem; }
.neurips-board { display: inline-block; color: #555; border: 1px solid #ddd; border-radius: 3px; padding: 0 0.35rem; margin-right: 0.4em; line-height: 1.5; }
.neurips-authors { font-size: 0.82rem; margin: 0 0 0.2em; line-height: 1.45; }
.neurips-more summary { cursor: pointer; font-size: 0.75rem; color: #3b7ea1; margin: 0.1em 0; }
.neurips-also, .neurips-sources, .neurips-see { font-size: 0.75rem; color: #666; margin: 0 0 0.15em; }
.neurips-see { font-family: 'Lato', 'Helvetica Neue', Helvetica, sans-serif; font-style: italic; }
.neurips-appearance p { font-size: 0.85rem; margin: 0 0 0.2em; }

.neurips-about { margin-top: 2.5em; border-top: 2px solid #003262; padding-top: 0.5em; font-size: 0.85rem; }
.neurips-about-links { font-family: 'Lato', 'Helvetica Neue', Helvetica, sans-serif; display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; }

@media (max-width: 40em) {
  .neurips-stats { grid-template-columns: repeat(2, 1fr); }
  .neurips-session { grid-template-columns: 1fr; gap: 0.3rem; }
  .neurips-time small { display: inline; margin-left: 0.4em; }
  .neurips-time { font-size: 1rem; }
  .neurips-tools .neurips-field-wide { flex-basis: 100%; }
  .neurips-venue, .neurips-also, .neurips-sources, .neurips-line, .neurips-tag, .neurips-time small,
  .neurips-day-sub, .neurips-stat small, .neurips-nav-note, .neurips-see, .neurips-jump, .neurips-more summary { font-size: 0.8rem; }
  .neurips-line .neurips-tag { font-size: 0.7rem; }
  .neurips-authors { font-size: 0.9rem; }
  .neurips-jump a { padding: 0.25rem 0.5rem; }
}
@media print {
  .neurips-tools, .neurips-status, .neurips-nav, .neurips-jump, .neurips-empty { display: none !important; }
}
</style>

{%- assign c = site.data.neurips2026 -%}
{%- assign seen = "," -%}
<div class="neurips" id="schedule">

<p class="neurips-meta">{% for m in c.meta %}<span>{% if forloop.first %}<strong>{{ m }}</strong>{% else %}{{ m }}{% endif %}</span>{% endfor %}</p>

<div class="neurips-stats">
{%- for s in c.stats %}
<div class="neurips-stat"><strong>{{ s.num }}</strong><span>{{ s.label | escape }}</span>{% if s.sub != "" %}<small>{{ s.sub | escape }}</small>{% endif %}</div>
{%- endfor %}
</div>

<nav class="neurips-nav" aria-label="Jump to day">
{%- for d in c.days %}
<a href="#{{ d.id }}">{{ d.name | slice: 0, 3 }}<small>Dec {{ d.date }}</small></a>
{%- endfor %}
<span class="neurips-nav-note">{{ c.nav_note }}</span>
</nav>

<div class="neurips-notes">
{%- for n in c.notes %}
<p>{{ n }}</p>
{%- endfor %}
</div>

<div class="neurips-tools" hidden>
<div class="neurips-field neurips-field-wide"><label for="neurips-search">Find a paper or person</label><input id="neurips-search" type="search" placeholder="Search titles, authors, poster numbers…" autocomplete="off"></div>
<div class="neurips-field"><label for="neurips-site">Site</label><select id="neurips-site"><option value="">All sites</option><option value="sydney">Sydney</option><option value="paris">Paris</option><option value="atlanta">Atlanta</option></select></div>
<div class="neurips-field"><label for="neurips-type">Session or paper type</label><select id="neurips-type"><option value="">All sessions</option><option value="oral">Oral sessions</option><option value="poster">Poster sessions</option><option value="event">Tutorials &amp; workshops</option><option value="spotlight">Spotlight papers</option><option value="ed">Evaluations &amp; Datasets Track</option><option value="position">Position Paper Track</option></select></div>
<button type="button" id="neurips-reset">Reset</button>
</div>
<p class="neurips-status"><span id="neurips-status" role="status" aria-live="polite">Showing all sessions</span><span>{{ c.updated }}</span></p>
<div class="neurips-empty" id="neurips-empty" hidden><strong>No matching sessions.</strong><br>Try a surname, a shorter paper title, or reset the filters.</div>

{%- for d in c.days %}
<section class="neurips-day" id="{{ d.id }}" aria-labelledby="{{ d.id }}-title">
<h2 id="{{ d.id }}-title"><span class="neurips-day-name">{{ d.name }}</span>, December <span class="neurips-date">{{ d.date }}</span></h2>
<p class="neurips-day-sub"><span class="neurips-eyebrow">{{ d.eyebrow | escape }}</span><span class="neurips-count">{{ d.count }}</span></p>
{%- if d.sessions.size > 1 %}
<p class="neurips-jump">{% for s in d.sessions %}<a href="#{{ s.id }}">{{ s.site_name }} · {{ s.short | escape }}{% if s.count %}<small>{{ s.items.size }}</small>{% endif %}</a>{% endfor %}</p>
{%- endif %}
{%- for s in d.sessions %}
<section class="neurips-session" data-kind="{{ s.kind }}" data-site="{{ s.site }}" id="{{ s.id }}">
<div class="neurips-time"><span>{{ s.time }}</span><small>{{ s.time_note }} · {{ s.site_name }}</small></div>
<div class="neurips-body">
<div class="neurips-head">
<span class="neurips-tag k-site">{{ s.site_name }}</span><span class="neurips-tag k-{{ s.kind }}">{{ s.tag | escape }}</span>
<h3>{{ s.title | escape }}</h3>
<p class="neurips-venue">{{ s.venue | escape }}{% if s.count %} · <span class="neurips-n">{{ s.count }}</span>{% endif %}</p>
</div>
{%- for it in s.items %}
{%- if it.paper %}
{%- assign p = c.papers[it.paper] %}
{%- assign purl = it.url | default: p.url %}
{%- capture key %},{{ it.paper }},{% endcapture %}
{%- if seen contains key %}{% assign repeat = true %}{% else %}{% assign repeat = false %}{% assign seen = seen | append: it.paper | append: "," %}{% endif %}
<article class="neurips-paper{% if repeat %} neurips-repeat{% endif %}" data-paper="{{ it.paper }}"{% if p.tier %} data-tier="{{ p.tier | downcase }}"{% endif %}{% if p.track_id %} data-track="{{ p.track_id }}"{% endif %}{% unless repeat %} id="paper-{{ it.paper }}"{% endunless %}>
<p class="neurips-line"><span class="neurips-board">{{ it.board | escape }}</span>{% if p.tier %}<span class="neurips-tag b-{{ p.tier | downcase }}">{{ p.tier }}</span>{% endif %}{% if p.track %}<span class="neurips-tag b-track">{{ p.track | escape }}</span>{% endif %}{% for l in p.sources %}{% if l.url != purl %}<a href="{{ l.url }}" target="_blank" rel="noopener noreferrer">{{ l.text | escape }} ↗</a>{% endif %}{% endfor %}</p>
<h4><a href="{{ purl }}" target="_blank" rel="noopener noreferrer">{{ p.title | escape }}</a></h4>
{%- if repeat %}
<span class="neurips-authors" hidden>{{ p.authors | escape }}</span>
<p class="neurips-see">Authors listed under <a href="#paper-{{ it.paper }}">{{ p.first_at | escape }}</a></p>
{%- elsif p.authors_more %}
<div class="neurips-authors">{{ p.authors_head | escape }},
<details class="neurips-more"><summary>and {{ p.authors_more }} more authors</summary>{{ p.authors_rest | escape }}</details></div>
<p class="neurips-also">Listed with a UC Berkeley affiliation: {{ p.berkeley_authors | escape }}</p>
{%- else %}
<p class="neurips-authors">{{ p.authors | escape }}</p>
{%- endif %}
{%- for a in it.also %}
<p class="neurips-also">{{ a | escape }}</p>
{%- endfor %}
</article>
{%- elsif it.speaker %}
<div class="neurips-appearance">
<h4>{{ it.speaker | escape }}</h4>
{%- if it.blurb %}<p class="neurips-blurb">{{ it.blurb | escape }}</p>{% endif %}
<p class="neurips-sources"><a href="{{ it.source.url }}" target="_blank" rel="noopener noreferrer">{{ it.source.text | escape }} ↗</a></p>
</div>
{%- endif %}
{%- endfor %}
</div>
</section>
{%- endfor %}
</section>
{%- endfor %}

<div class="neurips-about" id="about-this-schedule">
<h2>About this schedule</h2>
{%- for f in c.footer %}
<p>{{ f }}</p>
{%- endfor %}
<p class="neurips-about-links">{% for l in c.footer_links %}<a href="{{ l.url }}" target="_blank" rel="noopener noreferrer">{{ l.text | escape }} ↗</a>{% endfor %}<a href="#schedule">Back to top ↑</a></p>
</div>

</div>

<script>
(function () {
  "use strict";
  var root = document.querySelector(".neurips");
  if (!root) return;
  function byId(id) { return document.getElementById(id); }
  function list(sel, el) { return Array.prototype.slice.call((el || root).querySelectorAll(sel)); }
  function norm(s) { return s.normalize("NFKD").replace(/[̀-ͯ]/g, "").toLowerCase(); }
  var search = byId("neurips-search"), site = byId("neurips-site"), type = byId("neurips-type");
  var status = byId("neurips-status"), empty = byId("neurips-empty");
  var all = {};
  /* Search text is built once, before the page's math typesetting rewrites any titles. */
  var sessions = list(".neurips-session").map(function (el) {
    var head = norm(el.querySelector(".neurips-time").textContent + " " + el.querySelector(".neurips-head").textContent);
    var cards = list(".neurips-paper", el).map(function (c) {
      all[c.getAttribute("data-paper")] = 1;
      return { el: c, id: c.getAttribute("data-paper"), tier: c.getAttribute("data-tier") || "",
        track: c.getAttribute("data-track") || "", hay: head + " " + norm(c.textContent) };
    });
    var n = el.querySelector(".neurips-n");
    return { el: el, kind: el.getAttribute("data-kind"), site: el.getAttribute("data-site"), cards: cards,
      n: n, label: n ? n.textContent : "", hay: norm(el.textContent), chip: root.querySelector('.neurips-jump a[href="#' + el.id + '"]') };
  });
  var days = list(".neurips-day").map(function (el) { return { el: el, sessions: list(".neurips-session", el), jump: el.querySelector(".neurips-jump") }; });
  var total = Object.keys(all).length;
  function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }
  function filter() {
    var tokens = norm(search.value.trim()).split(/\s+/).filter(Boolean), t = type.value, where = site.value;
    var perPaper = t === "spotlight" || t === "ed" || t === "position";
    var shown = {}, visible = 0;
    function has(hay) { return tokens.every(function (k) { return hay.indexOf(k) !== -1; }); }
    sessions.forEach(function (s) {
      var ok = !where || s.site === where;
      if (ok && t && !perPaper) ok = t === "event" ? (s.kind === "tutorial" || s.kind === "workshop") : s.kind === t;
      var any = false;
      if (s.cards.length) {
        var m = 0;
        s.cards.forEach(function (c) {
          var hit = ok && (!perPaper || c.tier === t || c.track === t) && has(c.hay);
          c.el.hidden = !hit;
          if (hit) { m++; shown[c.id] = 1; }
        });
        any = m > 0;
        if (s.n) s.n.textContent = m === s.cards.length || m === 0 ? s.label : m + " of " + s.label;
      } else {
        any = ok && !perPaper && has(s.hay);
      }
      s.el.hidden = !any;
      if (s.chip) s.chip.hidden = !any;
      if (any) visible++;
    });
    days.forEach(function (d) {
      var left = d.sessions.filter(function (s) { return !s.hidden; }).length;
      d.el.hidden = left === 0;
      if (d.jump) d.jump.hidden = left < 2;
    });
    empty.hidden = visible > 0;
    status.textContent = (!tokens.length && !t && !where) ? "Showing all " + plural(total, "paper") + " in " + plural(visible, "session")
      : plural(Object.keys(shown).length, "paper") + " in " + plural(visible, "matching session");
  }
  function reset() { search.value = ""; site.value = ""; type.value = ""; filter(); }
  root.querySelector(".neurips-tools").hidden = false;
  search.addEventListener("input", filter);
  site.addEventListener("change", filter);
  type.addEventListener("change", filter);
  byId("neurips-reset").addEventListener("click", function () { reset(); search.focus(); });
  list(".neurips-nav a, .neurips-see a").forEach(function (a) { a.addEventListener("click", reset); });
  window.addEventListener("beforeprint", reset);
  filter();
})();
</script>
