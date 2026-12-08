// Neural Render Proxies — project page scripts (no dependencies)

// Copy BibTeX to clipboard
(function () {
  const btn = document.getElementById('copy-bibtex');
  const text = document.getElementById('bibtex-text');
  if (!btn || !text) return;

  btn.addEventListener('click', async () => {
    const value = text.innerText;
    try {
      await navigator.clipboard.writeText(value);
    } catch (e) {
      // Fallback for older browsers / non-secure contexts
      const ta = document.createElement('textarea');
      ta.value = value;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    const original = btn.textContent;
    btn.textContent = 'Copied!';
    btn.classList.add('copied');
    setTimeout(() => {
      btn.textContent = original;
      btn.classList.remove('copied');
    }, 1500);
  });
})();

// Result videos: play while on screen, pause when scrolled away; click to toggle.
(function () {
  const videos = document.querySelectorAll('video.result-video');
  if (!videos.length) return;

  // Fallback: if IntersectionObserver is unavailable, just play everything.
  if (!('IntersectionObserver' in window)) {
    videos.forEach((v) => { v.setAttribute('preload', 'metadata'); v.play().catch(() => {}); });
    return;
  }

  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      const v = entry.target;
      if (entry.isIntersecting) {
        if (v.dataset.userPaused !== 'true') v.play().catch(() => {});
      } else {
        if (v.dataset.userPaused !== 'true') v.pause();
      }
    });
  }, { threshold: 0.25, rootMargin: '150px 0px' });

  videos.forEach((v) => {
    io.observe(v);

    // Manually paused clips stay paused when scrolled back into view.
    const frame = v.closest('.video-frame') || v;
    frame.addEventListener('click', () => {
      if (v.paused) {
        v.dataset.userPaused = 'false';
        frame.classList.remove('is-paused');
        v.play().catch(() => {});
      } else {
        v.dataset.userPaused = 'true';
        frame.classList.add('is-paused');
        v.pause();
      }
    });
  });
})();
