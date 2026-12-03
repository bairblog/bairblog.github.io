/*
 * Figure captions are sized from the figure they describe.
 *
 * css/bair-minimal.css (section 7) sets one caption format for posts and for the
 * teasers on the list pages. CSS cannot size a caption to a picture that is itself
 * sized in per cent, so this script measures the picture, video or frame above each
 * caption and hands the caption that width, centred under the figure, through custom
 * properties.
 * Without the script a caption is a centred block of readable width.
 *
 * It also gives a label the authors typed ("Figure 2:", "Fig. 2.", "Table 1:") the
 * look of the automatic one: "Figure 2." in the label weight and colour.
 *
 * The caption selectors repeat the ones in the stylesheet: change both together.
 */
(function () {
  'use strict';

  var SCOPE = '#main-content :is(.post-content, .posts) ';
  var CAPTIONS = [
    'figcaption',
    'p > :is(img:not([align="left"], [align="right"]), video, iframe, a:has(> img)) ~ :is(i, em)',
    'p:has(> img, > video, > iframe, > a > img) + p[style*="center"] > :is(i, em):only-child',
    '[class*="fig-cap"]'
  ];
  var SELECTOR = CAPTIONS.map(function (caption) { return SCOPE + caption; }).join(', ');
  var MEDIA = 'img:not([align="left"]):not([align="right"]), video, iframe, svg, canvas, table';
  // A caption under a small picture is never narrower than this many ems.
  var MIN_EM = 22;

  function collect(node, into) {
    if (node.matches(MEDIA)) { into.push(node); return; }
    var inner = node.querySelectorAll(MEDIA);
    for (var i = 0; i < inner.length; i++) { into.push(inner[i]); }
  }

  // The media a caption belongs to: what stands before it, back to the previous caption.
  // A caption in a block of its own belongs to the block straight before it.
  function mediaFor(caption, known) {
    var found = [];
    if (caption.matches('figcaption')) {
      var figure = caption.closest('figure');
      // A figcaption outside a figure is treated like any other caption below.
      if (figure) { collect(figure, found); return found; }
    }
    var node = caption;
    for (var level = 0; level < 3; level++) {
      for (var prev = node.previousElementSibling; prev; prev = prev.previousElementSibling) {
        if (known.has(prev)) {
          // A second caption under the same figure shares the first one's media.
          if (level === 0 && !found.length) { return known.get(prev); }
          break;
        }
        if (prev.querySelector(SELECTOR)) { break; }
        var before = found.length;
        collect(prev, found);
        if (level > 0 && (found.length > before || prev.textContent.trim() !== '')) { break; }
      }
      if (found.length) { return found; }
      node = node.parentElement;
      if (!node || node.matches('.post-content, .posts, .post, #main-content')) { break; }
    }
    return found;
  }

  // The inner box of the block a caption is laid out in.
  function column(caption) {
    var node = caption.parentElement;
    while (node && node.parentElement) {
      var display = getComputedStyle(node).display;
      if (display !== 'inline' && display !== 'contents') { break; }
      node = node.parentElement;
    }
    if (!node) { return null; }
    var style = getComputedStyle(node);
    var rect = node.getBoundingClientRect();
    var left = rect.left + parseFloat(style.borderLeftWidth) + parseFloat(style.paddingLeft);
    var right = rect.right - parseFloat(style.borderRightWidth) - parseFloat(style.paddingRight);
    return right > left ? { left: left, right: right } : null;
  }

  function measure(caption, media) {
    var left = Infinity;
    var right = -Infinity;
    media.forEach(function (node) {
      var rect = node.getBoundingClientRect();
      if (rect.width < 1 || rect.height < 1) { return; }
      left = Math.min(left, rect.left);
      right = Math.max(right, rect.right);
    });
    var box = column(caption);
    if (!box || right <= left) { return null; }
    var least = Math.min(MIN_EM * parseFloat(getComputedStyle(caption).fontSize), box.right - box.left);
    if (right - left < least) {
      var middle = (left + right) / 2;
      left = middle - least / 2;
      right = middle + least / 2;
    }
    // The caption stays inside its column.
    if (left < box.left) { right += box.left - left; left = box.left; }
    if (right > box.right) { left = Math.max(box.left, left - (right - box.right)); right = box.right; }
    return { width: right - left, offset: left - box.left };
  }

  function apply(caption, size) {
    var style = caption.style;
    if (!size) {
      style.removeProperty('--bm-figure-width');
      style.removeProperty('--bm-figure-offset');
      style.removeProperty('--bm-figure-max');
      return;
    }
    style.setProperty('--bm-figure-width', size.width.toFixed(1) + 'px');
    style.setProperty('--bm-figure-offset', size.offset.toFixed(1) + 'px');
    style.setProperty('--bm-figure-max', '100%');
  }

  // "Fig. 2:" or "Figure 2 -" typed at the start of a caption becomes "Figure 2." in
  // the label style, so typed and automatic labels read the same.
  var LABEL = /^(\s*)(Figure|Fig|Table|Algorithm|Listing|Video|Eq|Equation)\.?\s*(\d+[a-z]?)\s*[:.\u2013\u2014-]?\s*/i;
  var NAMES = { fig: 'Figure', eq: 'Equation' };

  function label(caption) {
    if (caption.querySelector('.bm-figure-label')) { return; }
    var walker = document.createTreeWalker(caption, NodeFilter.SHOW_TEXT);
    var node = walker.nextNode();
    while (node && node.nodeValue.trim() === '') { node = walker.nextNode(); }
    if (!node) { return; }
    var match = LABEL.exec(node.nodeValue);
    if (!match) { return; }
    var word = match[2].toLowerCase();
    var name = NAMES[word] || word.charAt(0).toUpperCase() + word.slice(1);
    var span = document.createElement('span');
    span.className = 'bm-figure-label';
    span.textContent = name + ' ' + match[3] + '.';
    var rest = document.createTextNode(' ' + node.nodeValue.slice(match[0].length));
    var parent = node.parentNode;
    // A label the authors set in bold keeps one weight: the span replaces the bold text.
    parent.insertBefore(span, node);
    parent.insertBefore(rest, node);
    parent.removeChild(node);
  }

  function start() {
    var root = document.getElementById('main-content');
    var captions;
    try {
      captions = root ? Array.prototype.slice.call(document.querySelectorAll(SELECTOR)) : [];
    } catch (error) {
      return; // a browser without :has(): the stylesheet's centred block stays
    }
    // A caption with no words is not a caption: it is taken out, so it gets no
    // "Figure N." of its own and does not use up a number.
    captions = captions.filter(function (caption) {
      if (caption.textContent.trim() !== '') { return true; }
      caption.classList.add('bm-caption-empty');
      return false;
    });
    if (!captions.length) { return; }
    captions.forEach(label);

    var known = new Map();
    captions.forEach(function (caption) { known.set(caption, []); });
    captions.forEach(function (caption) { known.set(caption, mediaFor(caption, known)); });

    var waiting = false;
    function update() {
      waiting = false;
      // Read every size first, then write, so the page is laid out once.
      var sizes = captions.map(function (caption) { return measure(caption, known.get(caption)); });
      captions.forEach(function (caption, index) { apply(caption, sizes[index]); });
    }
    function schedule() {
      if (waiting) { return; }
      waiting = true;
      requestAnimationFrame(update);
    }

    if (typeof ResizeObserver === 'function') {
      var observer = new ResizeObserver(schedule);
      observer.observe(root);
      known.forEach(function (media) { media.forEach(function (node) { observer.observe(node); }); });
    } else {
      window.addEventListener('resize', schedule);
      window.addEventListener('load', schedule);
    }
    schedule();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
