/* References in a post.
   A "References" (or "Bibliography") heading and the list under it are folded
   into one small, closed disclosure box. An in-text citation that points at an
   entry shows that entry in a small card on hover or keyboard focus, and
   following the citation opens the box and goes to the entry.
   Generated footnotes use the same disclosure as a "Notes" section.
   Without this script the heading and list stay as the author wrote them. */
(function () {
  'use strict';

  var article = document.querySelector('.post-content');
  if (!article) { return; }

  var HEADINGS = 'H1,H2,H3,H4';
  var boxes = Array.prototype.slice.call(article.querySelectorAll('details.post-refs'));

  function isHeading(el) {
    return HEADINGS.split(',').indexOf(el.tagName) !== -1;
  }

  function fold(heading) {
    var items = [];
    var el = heading.nextElementSibling;
    while (el && !isHeading(el) && !el.matches('.post-links, .post-disclosure, .footnotes')) {
      items.push(el);
      el = el.nextElementSibling;
    }
    if (!items.length) { return; }

    var box = document.createElement('details');
    box.className = 'post-refs';
    if (heading.id) { box.id = heading.id; }

    var summary = document.createElement('summary');
    var label = document.createElement('span');
    label.className = 'post-refs__label';
    label.textContent = heading.textContent.trim();
    summary.appendChild(label);

    heading.parentNode.insertBefore(box, heading);
    box.appendChild(summary);
    items.forEach(function (item) { box.appendChild(item); });
    heading.parentNode.removeChild(heading);

    var count = box.querySelectorAll('ol > li, ul > li').length;
    if (count) {
      var n = document.createElement('span');
      n.className = 'post-refs__count';
      n.textContent = String(count);
      summary.appendChild(n);
    }
    boxes.push(box);
  }

  Array.prototype.forEach.call(article.querySelectorAll(HEADINGS), function (h) {
    if (h.parentNode === article && /^(references|bibliography)$/i.test(h.textContent.trim())) {
      fold(h);
    }
  });
  Array.prototype.forEach.call(article.querySelectorAll('.footnotes'), function (notes) {
    if (notes.closest('details.post-refs')) { return; }
    var box = document.createElement('details');
    box.className = 'post-refs post-notes';
    var summary = document.createElement('summary');
    var label = document.createElement('span');
    label.className = 'post-refs__label';
    label.textContent = 'Notes';
    summary.appendChild(label);
    var list = notes.querySelector('ol');
    if (list) {
      var count = document.createElement('span');
      count.className = 'post-refs__count';
      count.textContent = String(list.children.length);
      summary.appendChild(count);
    }
    notes.parentNode.insertBefore(box, notes);
    box.appendChild(summary);
    box.appendChild(notes);
    // Keep notes alongside the bibliography, ahead of links and the citation.
    var references = article.querySelectorAll('details.post-refs:not(.post-notes)');
    if (references.length) {
      var anchor = references[references.length - 1];
      while (anchor.nextElementSibling && anchor.nextElementSibling.matches('.post-notes')) {
        anchor = anchor.nextElementSibling;
      }
      anchor.parentNode.insertBefore(box, anchor.nextSibling);
    }
    boxes.push(box);
  });
  if (!boxes.length) { return; }

  function entryFor(hash) {
    if (!hash || hash.length < 2) { return null; }
    var target;
    try { target = document.getElementById(decodeURIComponent(hash.slice(1))); } catch (e) { return null; }
    if (!target) { return null; }
    for (var i = 0; i < boxes.length; i++) {
      if (boxes[i] === target || boxes[i].contains(target)) { return { box: boxes[i], target: target }; }
    }
    return null;
  }

  function reveal(hash, scroll) {
    var found = entryFor(hash);
    if (!found) { return; }
    found.box.open = true;
    if (scroll) { found.target.scrollIntoView({ block: 'center' }); }
  }

  reveal(location.hash, true);
  window.addEventListener('hashchange', function () { reveal(location.hash, true); });
  window.addEventListener('beforeprint', function () {
    boxes.forEach(function (box) { box.open = true; });
  });

  /* The card shown beside an in-text citation. */
  var card = document.createElement('div');
  card.className = 'post-refs-card';
  card.setAttribute('role', 'tooltip');
  card.id = 'post-refs-card';
  card.hidden = true;
  document.body.appendChild(card);

  var hideTimer = null;
  var current = null;

  function show(link, entry) {
    clearTimeout(hideTimer);
    current = link;
    card.innerHTML = entry.innerHTML;
    card.hidden = false;
    link.setAttribute('aria-describedby', card.id);

    var r = link.getBoundingClientRect();
    var width = card.offsetWidth;
    var left = r.left + window.pageXOffset + r.width / 2 - width / 2;
    var max = window.pageXOffset + document.documentElement.clientWidth - width - 12;
    left = Math.max(window.pageXOffset + 12, Math.min(left, max));
    var top = r.bottom + window.pageYOffset + 6;
    if (r.bottom + card.offsetHeight + 12 > window.innerHeight && r.top > card.offsetHeight + 12) {
      top = r.top + window.pageYOffset - card.offsetHeight - 6;
    }
    card.style.left = left + 'px';
    card.style.top = top + 'px';
  }

  function hide() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(function () {
      card.hidden = true;
      if (current) { current.removeAttribute('aria-describedby'); current = null; }
    }, 180);
  }

  card.addEventListener('mouseenter', function () { clearTimeout(hideTimer); });
  card.addEventListener('mouseleave', hide);
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && !card.hidden) { card.hidden = true; }
  });

  Array.prototype.forEach.call(article.querySelectorAll('a[href^="#"]'), function (link) {
    var found = entryFor(link.getAttribute('href'));
    if (!found || found.target === found.box || found.box.contains(link)) { return; }
    link.classList.add('post-cite');
    link.addEventListener('mouseenter', function () { show(link, found.target); });
    link.addEventListener('focus', function () { show(link, found.target); });
    link.addEventListener('mouseleave', hide);
    link.addEventListener('blur', hide);
    link.addEventListener('click', function () {
      card.hidden = true;
      found.box.open = true;
    });
  });
})();
