/* A play/pause button and a position slider under a looping, silent video.
   Add data-scrub to the <video>, and data-speed="2" to play it at twice the
   recorded speed. Without this script the video keeps the
   browser's own controls. */
(function () {
  'use strict';
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  Array.prototype.forEach.call(document.querySelectorAll('video[data-scrub]'), function (video) {
    var bar = document.createElement('span');
    bar.className = 'scrub';

    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'scrub__button';

    var slider = document.createElement('input');
    slider.type = 'range';
    slider.className = 'scrub__slider';
    slider.min = '0';
    slider.max = '1000';
    slider.step = '1';
    slider.value = '0';
    slider.setAttribute('aria-label', 'Position in the animation');

    bar.appendChild(button);
    bar.appendChild(slider);
    video.removeAttribute('controls');
    video.parentNode.insertBefore(bar, video.nextSibling);

    var speed = parseFloat(video.getAttribute('data-speed'));
    if (speed > 0) {
      video.defaultPlaybackRate = speed;
      video.playbackRate = speed;
    }

    var dragging = false;
    var resume = false;

    function label() {
      button.textContent = video.paused ? 'Play' : 'Pause';
    }
    function follow() {
      if (!dragging && video.duration) {
        slider.value = String(Math.round(video.currentTime / video.duration * 1000));
      }
      if (!video.paused) { requestAnimationFrame(follow); }
    }
    function seek() {
      if (video.duration) { video.currentTime = slider.value / 1000 * video.duration; }
    }

    button.addEventListener('click', function () {
      if (video.paused) { video.play(); } else { video.pause(); }
    });
    video.addEventListener('click', function () { button.click(); });
    video.addEventListener('play', function () { label(); requestAnimationFrame(follow); });
    video.addEventListener('pause', label);
    video.addEventListener('seeked', follow);

    slider.addEventListener('pointerdown', function () {
      dragging = true;
      resume = !video.paused;
      video.pause();
    });
    slider.addEventListener('input', seek);
    function release() {
      if (!dragging) { return; }
      dragging = false;
      if (resume) { video.play(); }
    }
    slider.addEventListener('pointerup', release);
    slider.addEventListener('pointercancel', release);
    slider.addEventListener('keydown', function () { video.pause(); });

    if (still) {
      video.removeAttribute('autoplay');
      video.pause();
    } else if (video.paused) {
      var started = video.play();
      if (started && started.catch) { started.catch(function () {}); }
    }
    label();
  });
})();
