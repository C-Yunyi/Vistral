// EgoStream demo-wall gallery: fetches static/demo_manifest.json, renders a
// filterable grid of exo|warp|generated|GT comparison clips, and plays each
// video only while its card is on screen (IntersectionObserver) to keep
// 25+ simultaneous <video> elements cheap.

(function () {
  const DOMAIN_LABELS = {
    cooking: "Cooking",
    cycling: "Cycling",
    basketball: "Basketball",
    health: "Health",
    music: "Music",
  };

  async function loadManifest(url) {
    const res = await fetch(url || "static/demo_manifest.json", { cache: "no-store" });
    if (!res.ok) throw new Error("manifest unavailable");
    return res.json();
  }

  function titleFromTake(take) {
    return take
      .replace(/_/g, " ")
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function cardTemplate(item) {
    const card = document.createElement("article");
    card.className = "demo-card";
    card.dataset.domain = item.domain;

    const mediaWrap = document.createElement("div");
    mediaWrap.className = "media-wrap";

    const video = document.createElement("video");
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = "none";
    video.poster = item.poster;
    const source = document.createElement("source");
    source.src = item.video;
    source.type = "video/mp4";
    video.appendChild(source);

    const badge = document.createElement("span");
    badge.className = "domain-badge";
    badge.textContent = DOMAIN_LABELS[item.domain] || item.domain;

    mediaWrap.appendChild(video);
    mediaWrap.appendChild(badge);
    card.appendChild(mediaWrap);

    const body = document.createElement("div");
    body.className = "card-body";

    const meta = document.createElement("div");
    meta.className = "card-meta";
    const camEl = document.createElement("span");
    camEl.textContent = item.cam;
    const lenEl = document.createElement("span");
    lenEl.textContent = "30s";
    meta.appendChild(camEl);
    meta.appendChild(lenEl);

    const h3 = document.createElement("h3");
    h3.textContent = titleFromTake(item.take);

    body.appendChild(meta);
    body.appendChild(h3);
    card.appendChild(body);

    return { card, video };
  }

  function setupIntersectionPlay(entries) {
    const observer = new IntersectionObserver(
      (observed) => {
        observed.forEach((entry) => {
          const video = entry.target;
          if (entry.isIntersecting) {
            if (!video.getAttribute("src") && video.querySelector("source")) {
              video.load();
            }
            video.play().catch(() => {});
          } else {
            video.pause();
          }
        });
      },
      { threshold: 0.25 }
    );
    entries.forEach(({ video }) => observer.observe(video));
    return observer;
  }

  function updateCount(entries) {
    const countEl = document.getElementById("demoCount");
    if (!countEl) return;
    const visible = entries.filter(({ card }) => card.style.display !== "none").length;
    countEl.textContent = `${visible} streaming rollouts`;
  }

  function setupFilters(entries) {
    const tabsWrap = document.getElementById("demoFilters");
    if (!tabsWrap) return;
    const domains = Array.from(new Set(entries.map((e) => e.item.domain)));
    const makeTab = (label, value, active) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-chip" + (active ? " is-active" : "");
      btn.textContent = label;
      btn.dataset.value = value;
      btn.setAttribute("aria-pressed", String(active));
      return btn;
    };

    tabsWrap.appendChild(makeTab("All", "all", true));
    domains.forEach((d) => {
      tabsWrap.appendChild(makeTab(DOMAIN_LABELS[d] || d, d, false));
    });

    tabsWrap.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".filter-chip");
      if (!btn) return;
      tabsWrap.querySelectorAll(".filter-chip").forEach((b) => {
        b.classList.remove("is-active");
        b.setAttribute("aria-pressed", "false");
      });
      btn.classList.add("is-active");
      btn.setAttribute("aria-pressed", "true");
      const value = btn.dataset.value;
      entries.forEach(({ card, item }) => {
        card.style.display = value === "all" || item.domain === value ? "" : "none";
      });
      updateCount(entries);
    });
  }

  async function init() {
    const grid = document.getElementById("demoGrid");
    if (!grid) return;
    let manifest;
    try {
      manifest = await loadManifest();
    } catch (err) {
      grid.innerHTML = '<p class="demo-wall-empty">Demo videos unavailable.</p>';
      return;
    }

    const entries = manifest.map((item) => {
      const { card, video } = cardTemplate(item);
      grid.appendChild(card);
      return { card, video, item };
    });

    setupIntersectionPlay(entries);
    setupFilters(entries);
    updateCount(entries);
    setupWallToggle();
  }

  // Secondary wall (seen split): same cards, no filters / count / collapse.
  async function initSeenWall() {
    const grid = document.getElementById("demoGridSeen");
    if (!grid) return;
    let manifest;
    try {
      manifest = await loadManifest("static/demo_manifest_seen.json");
    } catch (err) {
      grid.innerHTML = '<p class="demo-wall-empty">Demo videos unavailable.</p>';
      return;
    }
    const entries = manifest.map((item) => {
      const { card, video } = cardTemplate(item);
      grid.appendChild(card);
      return { card, video, item };
    });
    setupIntersectionPlay(entries);
  }

  function setupWallToggle() {
    const collapse = document.getElementById("demoWallCollapse");
    const toggle = document.getElementById("demoWallToggle");
    if (!collapse || !toggle) return;
    toggle.addEventListener("click", () => {
      const expanded = collapse.classList.toggle("is-expanded");
      toggle.textContent = expanded ? "Show fewer" : "Show all videos";
      if (!expanded) {
        collapse.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  }

  async function initHeroMosaic() {
    const wrap = document.getElementById("heroMosaic");
    if (!wrap) return;
    let tiles;
    try {
      const res = await fetch("static/mosaic_manifest.json", { cache: "no-store" });
      if (!res.ok) throw new Error("mosaic manifest unavailable");
      tiles = await res.json();
    } catch (err) {
      return; // hero-shade + dark background still look fine without the mosaic
    }

    tiles.forEach((tile) => {
      const video = document.createElement("video");
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.autoplay = true;
      video.preload = "auto";
      video.src = tile.video;
      // Desync tiles so they don't all loop in lockstep — start each one at
      // a random point once it has metadata (duration) available.
      video.addEventListener("loadedmetadata", () => {
        if (video.duration && isFinite(video.duration)) {
          video.currentTime = Math.random() * video.duration;
        }
      });
      video.play().catch(() => {});
      wrap.appendChild(video);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    init();
    initSeenWall();
    initHeroMosaic();
  });
})();
