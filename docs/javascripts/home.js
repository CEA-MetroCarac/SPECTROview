/* Zero-dependency DeepSeek-inspired homepage interactions for SPECTROview MkDocs. */
(function () {
  "use strict";

  var prefersReducedMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var isFinePointer =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  function hasHome() {
    return Boolean(document.querySelector(".sv-hero, .sv-home"));
  }

  /* 1. Accessible ARIA tab switcher (Hero window, Bento cards, Spotlights, AI panel) */
  function initTabs() {
    var groups = document.querySelectorAll("[data-sv-tabs]");
    groups.forEach(function (group) {
      if (group.getAttribute("data-sv-tabs-bound") === "true") {
        return;
      }
      group.setAttribute("data-sv-tabs-bound", "true");

      var tabs = Array.prototype.slice.call(
        group.querySelectorAll('[role="tab"][data-sv-tab-target]')
      );
      if (!tabs.length) {
        return;
      }
      var statusEl = group.querySelector("[data-sv-status]");

      function activate(targetTab, focusTab) {
        var targetId = targetTab.getAttribute("data-sv-tab-target");
        tabs.forEach(function (tab) {
          var isSelected = tab === targetTab;
          tab.classList.toggle("is-active", isSelected);
          tab.setAttribute("aria-selected", isSelected ? "true" : "false");
          tab.setAttribute("tabindex", isSelected ? "0" : "-1");

          var panelId = tab.getAttribute("data-sv-tab-target");
          if (panelId) {
            var panel = document.getElementById(panelId);
            if (panel) {
              panel.hidden = panelId !== targetId;
              panel.classList.toggle("is-active", panelId === targetId);
            }
          }
        });

        if (statusEl) {
          var statusText = targetTab.getAttribute("data-sv-status-text");
          if (statusText) {
            statusEl.textContent = statusText;
          }
        }

        if (focusTab && typeof targetTab.focus === "function") {
          targetTab.focus();
        }
      }

      tabs.forEach(function (tab, index) {
        tab.addEventListener("click", function () {
          activate(tab, false);
        });
        tab.addEventListener("keydown", function (ev) {
          var nextIdx = -1;
          if (ev.key === "ArrowRight") {
            nextIdx = (index + 1) % tabs.length;
          } else if (ev.key === "ArrowLeft") {
            nextIdx = (index - 1 + tabs.length) % tabs.length;
          } else if (ev.key === "Home") {
            nextIdx = 0;
          } else if (ev.key === "End") {
            nextIdx = tabs.length - 1;
          }
          if (nextIdx >= 0) {
            ev.preventDefault();
            activate(tabs[nextIdx], true);
          }
        });
      });
    });
  }

  /* 2. Progressive scroll-reveal */
  function initReveals() {
    var nodes = Array.prototype.slice.call(
      document.querySelectorAll("[data-sv-reveal]")
    );
    if (!nodes.length) {
      return;
    }

    if (prefersReducedMotion || typeof window.IntersectionObserver === "undefined") {
      nodes.forEach(function (el) {
        el.classList.add("is-visible");
      });
      return;
    }

    var observer = new window.IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.04, rootMargin: "0px 0px -24px 0px" }
    );

    nodes.forEach(function (el) {
      observer.observe(el);
    });
  }

  /* 3. Pointer-tracking subtle radial spotlight on desktop cards */
  function initCardSpotlight() {
    if (!isFinePointer || prefersReducedMotion) {
      return;
    }
    var targets = document.querySelectorAll(".sv-card, .sv-dev-card, .sv-spotlight-panel");
    targets.forEach(function (el) {
      if (el.getAttribute("data-sv-spot-bound") === "true") {
        return;
      }
      el.setAttribute("data-sv-spot-bound", "true");
      el.addEventListener("pointermove", function (ev) {
        var rect = el.getBoundingClientRect();
        var x = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * 100;
        var y = ((ev.clientY - rect.top) / Math.max(rect.height, 1)) * 100;
        el.style.setProperty("--mx", x.toFixed(1) + "%");
        el.style.setProperty("--my", y.toFixed(1) + "%");
      });
    });
  }

  /* 4. Smooth scroll-linked flattening of 3D-tilted authentic desktop window */
  function initHeroTilt() {
    var win = document.querySelector("[data-sv-hero-window]");
    if (!win || prefersReducedMotion) {
      return;
    }
    var rafId = null;

    function updateTilt() {
      rafId = null;
      if (window.innerWidth <= 768) {
        win.style.setProperty("--sv-tilt", "0deg");
        win.style.setProperty("--sv-tilt-scale", "1");
        return;
      }
      var rect = win.getBoundingClientRect();
      var vh = window.innerHeight || 900;
      // 0 when window top is below 62% viewport height -> 1 once centered/above
      var progress = Math.max(0, Math.min(1, (vh * 0.65 - rect.top) / (vh * 0.42)));
      var tilt = (1 - progress) * 4.5;
      var scale = 0.985 + progress * 0.015;
      win.style.setProperty("--sv-tilt", tilt.toFixed(2) + "deg");
      win.style.setProperty("--sv-tilt-scale", scale.toFixed(4));
    }

    function schedule() {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(updateTilt);
      }
    }

    updateTilt();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });
  }

  /* 5. Pause/Resume toggles on CSS-animated demo cards */
  function initPauseToggles() {
    var containers = document.querySelectorAll("[data-sv-pausable]");
    containers.forEach(function (box) {
      if (box.getAttribute("data-sv-pause-bound") === "true") {
        return;
      }
      box.setAttribute("data-sv-pause-bound", "true");
      var btn = box.querySelector(".sv-demo-toggle");
      if (!btn) {
        return;
      }
      btn.addEventListener("click", function () {
        var isPaused = box.classList.toggle("is-paused");
        btn.setAttribute("aria-pressed", isPaused ? "true" : "false");
        btn.setAttribute(
          "aria-label",
          isPaused
            ? (btn.getAttribute("data-label-play") || "Resume demo")
            : (btn.getAttribute("data-label-pause") || "Pause demo")
        );
      });
    });
  }

  /* 6. DeepSeek-style 3-lane Gantt + clickable Ledger + Result/Timing Inspector */
  function initMcpTrace() {
    var traces = document.querySelectorAll("[data-sv-trace]");
    traces.forEach(function (trace) {
      if (trace.getAttribute("data-sv-trace-bound") === "true") {
        return;
      }
      trace.setAttribute("data-sv-trace-bound", "true");

      var rows = Array.prototype.slice.call(trace.querySelectorAll(".sv-ledger__row"));
      var spans = Array.prototype.slice.call(trace.querySelectorAll(".sv-gantt__span[data-step]"));
      var pauseBtn = trace.querySelector(".sv-demo-toggle");
      var inspTabs = Array.prototype.slice.call(trace.querySelectorAll(".sv-inspector__tab"));
      var inspBody = trace.querySelector(".sv-inspector__body");

      if (!rows.length) {
        return;
      }

      var activeIdx = 0;
      var activeInspMode = "result";
      var paused = prefersReducedMotion;
      var inView = false;
      var timerId = null;

      function updateInspector() {
        if (!inspBody) {
          return;
        }
        var row = rows[activeIdx];
        var key = activeInspMode === "timing" ? "data-timing" : "data-result";
        inspBody.textContent = row.getAttribute(key) || "";
      }

      function applyStep(idx) {
        activeIdx = idx;
        rows.forEach(function (row, i) {
          row.classList.toggle("is-active", i === idx);
          row.classList.toggle("is-done", i < idx);
        });
        spans.forEach(function (sp) {
          var st = parseInt(sp.getAttribute("data-step"), 10);
          sp.classList.toggle("is-active", st === idx);
        });
        updateInspector();
      }

      function stopTimer() {
        if (timerId !== null) {
          window.clearInterval(timerId);
          timerId = null;
        }
      }

      function startTimer() {
        stopTimer();
        if (paused || !inView || prefersReducedMotion) {
          return;
        }
        timerId = window.setInterval(function () {
          applyStep((activeIdx + 1) % rows.length);
        }, 2500);
      }

      function syncPauseUi() {
        trace.classList.toggle("is-paused", paused);
        if (pauseBtn) {
          pauseBtn.setAttribute("aria-pressed", paused ? "true" : "false");
          pauseBtn.setAttribute(
            "aria-label",
            paused
              ? (pauseBtn.getAttribute("data-label-play") || "Resume trace")
              : (pauseBtn.getAttribute("data-label-pause") || "Pause trace")
          );
        }
      }

      if (pauseBtn) {
        pauseBtn.addEventListener("click", function () {
          paused = !paused;
          syncPauseUi();
          if (paused) {
            stopTimer();
          } else {
            startTimer();
          }
        });
      }

      rows.forEach(function (row, i) {
        row.addEventListener("click", function () {
          paused = true;
          syncPauseUi();
          stopTimer();
          applyStep(i);
        });
      });

      inspTabs.forEach(function (tab) {
        tab.addEventListener("click", function () {
          activeInspMode = tab.getAttribute("data-insp") || "result";
          inspTabs.forEach(function (t) {
            t.classList.toggle("is-active", t === tab);
          });
          updateInspector();
        });
      });

      applyStep(prefersReducedMotion ? rows.length - 1 : 0);
      syncPauseUi();

      if (prefersReducedMotion) {
        return;
      }

      if (typeof window.IntersectionObserver !== "undefined") {
        var obs = new window.IntersectionObserver(
          function (entries) {
            entries.forEach(function (entry) {
              inView = entry.isIntersecting;
              if (inView) {
                startTimer();
              } else {
                stopTimer();
              }
            });
          },
          { threshold: 0.18 }
        );
        obs.observe(trace);
      } else {
        inView = true;
        startTimer();
      }
    });
  }

  /* 7. Lightweight ambient canvases (hero spectral shimmer + closing starfield) */
  function startParticleCanvas(canvas, opts) {
    if (!canvas || canvas.getAttribute("data-sv-canvas-bound") === "true") {
      return;
    }
    if (prefersReducedMotion || window.innerWidth < 768) {
      return;
    }
    canvas.setAttribute("data-sv-canvas-bound", "true");

    var ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var width = 0;
    var height = 0;
    var rafId = null;
    var active = false;
    var dots = [];
    var count = opts.count || 48;

    function resize() {
      var rect = canvas.getBoundingClientRect();
      width = Math.max(1, Math.round(rect.width));
      height = Math.max(1, Math.round(rect.height));
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      dots = [];
      for (var i = 0; i < count; i++) {
        dots.push({
          x: Math.random() * width,
          y: Math.random() * height,
          r: 0.8 + Math.random() * (opts.maxR || 1.6),
          vx: (Math.random() - 0.5) * (opts.speed || 0.22),
          vy: (Math.random() - 0.5) * (opts.speed || 0.16),
          a: 0.22 + Math.random() * 0.55,
          phase: Math.random() * Math.PI * 2,
          color: i % 3 === 0 ? "103,153,254" : (i % 3 === 1 ? "56,189,248" : "226,232,240")
        });
      }
    }

    function tick(ts) {
      if (!active || document.hidden || window.innerWidth < 768) {
        rafId = null;
        return;
      }
      ctx.clearRect(0, 0, width, height);

      if (opts.wave) {
        var t = ts * 0.00045;
        ctx.save();
        ctx.beginPath();
        var midY = height * 0.24;
        for (var x = 0; x <= width; x += 8) {
          var norm = x / width;
          var peak = Math.exp(-Math.pow((norm - 0.72) / 0.065, 2)) * 46
                   + Math.exp(-Math.pow((norm - 0.28) / 0.09, 2)) * 24;
          var y = midY - peak + Math.sin(norm * 14 + t) * 4.5 + Math.cos(norm * 7 - t * 0.8) * 3;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        var grad = ctx.createLinearGradient(0, 0, width, 0);
        grad.addColorStop(0, "rgba(56,189,248,0)");
        grad.addColorStop(0.28, "rgba(103,153,254,0.22)");
        grad.addColorStop(0.72, "rgba(56,189,248,0.34)");
        grad.addColorStop(1, "rgba(56,189,248,0)");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.3;
        ctx.stroke();
        ctx.restore();
      }

      for (var i = 0; i < dots.length; i++) {
        var d = dots[i];
        d.x += d.vx;
        d.y += d.vy;
        if (d.x < -8) d.x = width + 8;
        if (d.x > width + 8) d.x = -8;
        if (d.y < -8) d.y = height + 8;
        if (d.y > height + 8) d.y = -8;
        var pulse = 0.65 + 0.35 * Math.sin(ts * 0.0014 + d.phase);
        ctx.fillStyle = "rgba(" + d.color + "," + (d.a * pulse).toFixed(3) + ")";
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
        ctx.fill();
      }

      rafId = window.requestAnimationFrame(tick);
    }

    function setActive(next) {
      active = next;
      if (active && rafId === null && !document.hidden) {
        rafId = window.requestAnimationFrame(tick);
      } else if (!active && rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    resize();
    window.addEventListener("resize", resize, { passive: true });
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) {
        if (rafId !== null) {
          window.cancelAnimationFrame(rafId);
          rafId = null;
        }
      } else if (active && rafId === null) {
        rafId = window.requestAnimationFrame(tick);
      }
    });

    if (typeof window.IntersectionObserver !== "undefined") {
      var obs = new window.IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            setActive(entry.isIntersecting);
          });
        },
        { threshold: 0.02 }
      );
      obs.observe(canvas);
    } else {
      setActive(true);
    }
  }

  function initAmbientCanvases() {
    startParticleCanvas(document.querySelector(".sv-hero__canvas"), {
      count: 34,
      maxR: 1.4,
      speed: 0.18,
      wave: true
    });
    startParticleCanvas(document.querySelector(".sv-eco__canvas"), {
      count: 58,
      maxR: 1.6,
      speed: 0.24,
      wave: false
    });
  }

  /* 8. One-click copy buttons */
  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      try {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        resolve();
      } catch (err) {
        reject(err);
      }
    });
  }

  function initCopyButtons() {
    var buttons = document.querySelectorAll("[data-sv-copy]");
    buttons.forEach(function (btn) {
      if (btn.getAttribute("data-sv-copy-bound") === "true") {
        return;
      }
      btn.setAttribute("data-sv-copy-bound", "true");

      var defaultLabel = btn.textContent.trim();
      var copiedLabel = btn.getAttribute("data-sv-copied") || "Copied";
      var timeoutId = null;

      btn.addEventListener("click", function () {
        var text = btn.getAttribute("data-sv-copy") || "";
        if (!text) {
          var box = btn.closest(".sv-cmd-box");
          var codeEl = box ? box.querySelector("code") : null;
          if (codeEl) {
            text = codeEl.textContent || "";
          }
        }
        text = text.trim();
        if (!text) {
          return;
        }
        copyText(text).then(function () {
          btn.textContent = copiedLabel;
          btn.classList.add("is-copied");
          if (timeoutId !== null) {
            window.clearTimeout(timeoutId);
          }
          timeoutId = window.setTimeout(function () {
            btn.textContent = defaultLabel;
            btn.classList.remove("is-copied");
          }, 1800);
        });
      });
    });
  }

  function initHome() {
    if (!hasHome()) {
      return;
    }
    document.documentElement.classList.add("sv-js");
    initTabs();
    initReveals();
    initCardSpotlight();
    initHeroTilt();
    initPauseToggles();
    initMcpTrace();
    initAmbientCanvases();
    initCopyButtons();
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(initHome);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initHome);
  } else {
    initHome();
  }
})();
