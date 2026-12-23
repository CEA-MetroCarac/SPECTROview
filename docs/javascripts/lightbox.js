/* Zero-dependency click-to-zoom lightbox for SPECTROview gallery cards. */
(function () {
  "use strict";

  var overlay = null;
  var imgEl = null;
  var titleEl = null;
  var badgeEl = null;
  var descEl = null;
  var counterEl = null;
  var prevBtn = null;
  var nextBtn = null;
  var closeBtn = null;

  var galleryItems = [];
  var currentIndex = -1;
  var lastFocusedEl = null;
  var previousOverflow = "";

  function ensureOverlay() {
    if (overlay) {
      return overlay;
    }

    overlay = document.createElement("div");
    overlay.className = "viz-lightbox";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-label", "Image preview");
    overlay.hidden = true;

    overlay.innerHTML =
      '<button type="button" class="viz-lightbox__close" aria-label="Close">&times;</button>' +
      '<button type="button" class="viz-lightbox__nav viz-lightbox__prev" aria-label="Previous">&#8249;</button>' +
      '<div class="viz-lightbox__stage">' +
      '  <img class="viz-lightbox__img" src="" alt="">' +
      '</div>' +
      '<button type="button" class="viz-lightbox__nav viz-lightbox__next" aria-label="Next">&#8250;</button>' +
      '<div class="viz-lightbox__caption">' +
      '  <div class="viz-lightbox__caption-top">' +
      '    <div class="viz-lightbox__title-group">' +
      '      <span class="viz-lightbox__title"></span>' +
      '      <span class="viz-lightbox__badge" hidden></span>' +
      '    </div>' +
      '    <span class="viz-lightbox__counter"></span>' +
      '  </div>' +
      '  <p class="viz-lightbox__desc"></p>' +
      '</div>';

    imgEl = overlay.querySelector(".viz-lightbox__img");
    titleEl = overlay.querySelector(".viz-lightbox__title");
    badgeEl = overlay.querySelector(".viz-lightbox__badge");
    descEl = overlay.querySelector(".viz-lightbox__desc");
    counterEl = overlay.querySelector(".viz-lightbox__counter");
    prevBtn = overlay.querySelector(".viz-lightbox__prev");
    nextBtn = overlay.querySelector(".viz-lightbox__next");
    closeBtn = overlay.querySelector(".viz-lightbox__close");

    closeBtn.addEventListener("click", closeLightbox);
    prevBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      step(-1);
    });
    nextBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      step(1);
    });

    overlay.addEventListener("click", function (ev) {
      if (ev.target === overlay) {
        closeLightbox();
      }
    });

    document.addEventListener("keydown", function (ev) {
      if (!overlay || overlay.hidden) {
        return;
      }
      if (ev.key === "Escape") {
        closeLightbox();
      } else if (ev.key === "ArrowLeft") {
        step(-1);
      } else if (ev.key === "ArrowRight") {
        step(1);
      }
    });

    document.body.appendChild(overlay);
    return overlay;
  }

  function renderCurrent() {
    if (!galleryItems.length || currentIndex < 0) {
      return;
    }
    var item = galleryItems[currentIndex];
    imgEl.src = item.src;
    imgEl.alt = item.alt;
    imgEl.classList.toggle("is-dark-plot", Boolean(item.isDark));
    titleEl.textContent = item.title || item.alt || "";

    if (item.badge) {
      badgeEl.textContent = item.badge;
      badgeEl.hidden = false;
    } else {
      badgeEl.textContent = "";
      badgeEl.hidden = true;
    }

    descEl.textContent = item.desc || "";
    descEl.hidden = !item.desc;
    counterEl.textContent = (currentIndex + 1) + " / " + galleryItems.length;

    var hasMultiple = galleryItems.length > 1;
    prevBtn.hidden = !hasMultiple;
    nextBtn.hidden = !hasMultiple;
  }

  function openLightbox(index, triggerEl) {
    ensureOverlay();
    if (!galleryItems.length) {
      return;
    }
    lastFocusedEl = triggerEl || document.activeElement;
    currentIndex = (index + galleryItems.length) % galleryItems.length;
    renderCurrent();

    previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    overlay.hidden = false;

    window.requestAnimationFrame(function () {
      overlay.classList.add("is-open");
      closeBtn.focus();
    });
  }

  function closeLightbox() {
    if (!overlay || overlay.hidden) {
      return;
    }
    overlay.classList.remove("is-open");
    overlay.hidden = true;
    document.body.style.overflow = previousOverflow;
    if (lastFocusedEl && typeof lastFocusedEl.focus === "function") {
      lastFocusedEl.focus();
    }
    lastFocusedEl = null;
  }

  function step(delta) {
    if (!galleryItems.length) {
      return;
    }
    currentIndex = (currentIndex + delta + galleryItems.length) % galleryItems.length;
    renderCurrent();
  }

  function collectMetadata(img) {
    var card = img.closest(".viz-card");
    var zoomWrap = img.closest(".sv-zoomable");
    var titleNode = card ? card.querySelector(".viz-card__title") : null;
    var badgeNode = card ? card.querySelector(".viz-badge") : null;
    var descNode = card ? card.querySelector(".viz-card__desc") : null;

    return {
      src: img.currentSrc || img.src,
      alt: img.getAttribute("alt") || "",
      title: titleNode
        ? titleNode.textContent.trim()
        : (zoomWrap && zoomWrap.getAttribute("data-title")) || "",
      badge: badgeNode
        ? badgeNode.textContent.trim()
        : (zoomWrap && zoomWrap.getAttribute("data-badge")) || "",
      desc: descNode
        ? descNode.textContent.trim()
        : (zoomWrap && zoomWrap.getAttribute("data-desc")) || "",
      isDark: Boolean(img.closest(".sv-card__stage--dark")),
    };
  }

  function bindGallery() {
    var images = document.querySelectorAll(".viz-card__media img, .sv-zoomable img");
    galleryItems = [];

    images.forEach(function (img, idx) {
      var media = img.closest(".viz-card__media") || img.closest(".sv-zoomable");
      var meta = collectMetadata(img);
      galleryItems.push(meta);

      if (!media || media.getAttribute("data-viz-bound") === "true") {
        return;
      }

      media.setAttribute("data-viz-bound", "true");
      media.setAttribute("tabindex", "0");
      media.setAttribute("role", "button");
      media.setAttribute("aria-label", meta.title || meta.alt || "Preview image");

      media.addEventListener("click", function () {
        galleryItems[idx] = collectMetadata(img);
        openLightbox(idx, media);
      });

      media.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          galleryItems[idx] = collectMetadata(img);
          openLightbox(idx, media);
        }
      });
    });
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(bindGallery);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bindGallery);
  } else {
    bindGallery();
  }
})();
