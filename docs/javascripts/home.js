/* Zero-dependency homepage interactions for SPECTROview MkDocs. */
(function () {
  "use strict";

  var prefersReducedMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function hasHome() {
    return Boolean(document.querySelector(".sv-hero, .sv-home"));
  }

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
      { threshold: 0.01, rootMargin: "0px 0px 0px 0px" }
    );

    nodes.forEach(function (el) {
      observer.observe(el);
    });
  }

  function initTrace() {
    var traces = document.querySelectorAll("[data-sv-trace]");
    traces.forEach(function (trace) {
      if (trace.getAttribute("data-sv-trace-bound") === "true") {
        return;
      }
      trace.setAttribute("data-sv-trace-bound", "true");

      var steps = Array.prototype.slice.call(
        trace.querySelectorAll(".sv-trace__step")
      );
      if (!steps.length) {
        return;
      }
      var pauseBtn = trace.querySelector(".sv-trace__pause");
      var activeIndex = 0;
      var paused = prefersReducedMotion;
      var inView = false;
      var timerId = null;

      function applyStep(idx) {
        steps.forEach(function (step, i) {
          step.classList.toggle("is-active", !prefersReducedMotion && i === idx);
          step.classList.toggle("is-done", prefersReducedMotion || i < idx);
        });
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
          activeIndex = (activeIndex + 1) % steps.length;
          applyStep(activeIndex);
        }, 2300);
      }

      function updatePauseUi() {
        trace.classList.toggle("is-paused", paused);
        if (pauseBtn) {
          pauseBtn.setAttribute("aria-pressed", paused ? "true" : "false");
          pauseBtn.setAttribute(
            "aria-label",
            paused
              ? (pauseBtn.getAttribute("data-label-play") || "Play trace animation")
              : (pauseBtn.getAttribute("data-label-pause") || "Pause trace animation")
          );
        }
      }

      if (pauseBtn) {
        pauseBtn.addEventListener("click", function () {
          paused = !paused;
          updatePauseUi();
          if (paused) {
            stopTimer();
          } else {
            startTimer();
          }
        });
      }

      steps.forEach(function (step, i) {
        step.addEventListener("click", function () {
          activeIndex = i;
          paused = true;
          updatePauseUi();
          stopTimer();
          applyStep(activeIndex);
        });
      });

      if (prefersReducedMotion) {
        applyStep(steps.length - 1);
        updatePauseUi();
        return;
      }

      applyStep(0);
      updatePauseUi();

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
          { threshold: 0.2 }
        );
        obs.observe(trace);
      } else {
        inView = true;
        startTimer();
      }
    });
  }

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
        var targetId = btn.getAttribute("data-sv-copy-target");
        var text = "";
        if (targetId) {
          var targetEl = document.getElementById(targetId);
          if (targetEl) {
            text = targetEl.textContent || "";
          }
        }
        if (!text) {
          text = btn.getAttribute("data-sv-copy") || "";
        }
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
    initTrace();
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
