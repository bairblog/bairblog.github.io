/* Reveal collapsed appendix sections when following a figure/equation link. */
(function () {
  'use strict';
  var article = document.querySelector('.population-serving');
  if (!article) { return; }
  function reveal(hash) {
    if (!hash || hash.charAt(0) !== '#') { return; }
    var target;
    try { target = document.getElementById(decodeURIComponent(hash.slice(1))); }
    catch (e) { return; }
    if (!target || !article.contains(target)) { return; }
    for (var node = target; node && node !== article; node = node.parentElement) {
      if (node.tagName === 'DETAILS') { node.open = true; }
    }
    target.scrollIntoView({ block: 'start' });
  }
  article.addEventListener('click', function (event) {
    var link = event.target.closest('a[href^="#"]');
    if (link) { reveal(link.getAttribute('href')); }
  });
  window.addEventListener('hashchange', function () { reveal(location.hash); });
  window.addEventListener('beforeprint', function () {
    article.querySelectorAll('details').forEach(function (box) { box.open = true; });
  });
  reveal(location.hash);
})();
