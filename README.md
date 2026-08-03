# Vistral Project Webpage

Source for the **Vistral** project page (displayed name; the underlying code
repo is still `EgoStream` — see [Naming](#naming) below): a custom-built (not
template-based) static site with a full-bleed hero mosaic of ~75 small
looping square fisheye clips, and a 34-clip video wall (exo input / warp
prior / Vistral output / ground truth, 2x2 grid per take) spanning cooking
and cycling scenes from Ego-Exo4D. All clips are genuinely fisheye (448x448,
visible corner vignetting from the native Aria projection) — not a
rectangular crop. EPFL red (`#FF0000`) is the single accent color; headings
use `Google Sans`, body text `Noto Sans` (matching the font pairing from the
cs503-compositional-diffusion-webpage template). The hero title ("Vistral")
uses a custom CSS wordmark: a white-to-red gradient text-fill with a red
underline rule, no image asset.

## Local preview

```bash
python -m http.server 8000
```

Then open `http://localhost:8000`.

## Naming

The paper/project display name is **Vistral**; the GitHub code repository
this page links to and cites is still `C-Yunyi/EgoStream` (unchanged, since
renaming the repo is a separate decision left to you). If you rename the repo
too, update the two `https://github.com/C-Yunyi/EgoStream` links and the
BibTeX `url` field in `index.html`.

## Structure

- `index.html` — all page content (hero, abstract, method, evaluation +
  Vistral-vs-EgoX comparison, video wall, BibTeX, acknowledgements).
- `static/css/index.css` — the entire custom stylesheet (no Bulma/Bootstrap).
- `static/js/gallery.js` — fetches `static/demo_manifest.json` and renders the
  filterable, lazy-playing video-wall grid (plays a card's video only while it
  is on screen, via `IntersectionObserver`); also fetches
  `static/mosaic_manifest.json` and populates the hero background mosaic.
- `static/demo/<take>__<cam>__fs<frame_start>[__unseen]/` — one
  `composite.mp4` (2x2 grid, 448x448) + `poster.jpg` per video-wall clip.
- `static/mosaic/<take>__<cam>__fs<frame_start>[__unseen].mp4` — one small
  (200x200, 12s, ~30-100KB) single-view Vistral output clip per hero-mosaic
  tile.
- `static/demo_manifest.json`, `static/mosaic_manifest.json` — catalogs
  consumed by `gallery.js`.
- `static/figures/egostream_pipeline.jpg` — method figure (from the main
  `EgoStream` repo's `assets/`).

## Regenerating the demo / mosaic videos

Both are built from existing inference outputs in `Stream_WAH_warprope/runs/`:

- **Seen split** (`qwen_recaption_seen_test_infer/<take>__<cam>__fs<fs>__v2_full_4block[_warp|_gt].mp4`)
  — the base 27 items (`static/demo_manifest.json` / `mosaic_manifest.json`
  entries without an `__unseen` suffix).
- **Unseen split** (`qwen_recaption_unseen_test_infer/<take>__<cam>__fs<fs>__v1_ego_action_only[_warp|_gt].mp4`)
  — the additional 7 gallery items + ~48 mosaic-only tiles (entries with an
  `__unseen` suffix), added to fill out the hero mosaic and add scene variety.

Both source runs are already **square (448x448)**, preserving the real
fisheye vignette — unlike an earlier iteration of this page that used a
different (rectangular, 640x384, cropped) inference run.

The video-wall clips additionally pair each take with the matching
exocentric segment extracted directly from the Ego-Exo4D source video at
`frame_aligned_videos/downscaled/448/<cam>.mp4`, frames
`[frame_start : frame_start + N]` (same indexing the inference script uses,
frames relabeled to 16 fps — no time resampling, matching how the inference
outputs were themselves encoded). The one-off build scripts (not checked in
here) did, per clip:

**Video wall** (`composite.mp4`): extract the matching exo segment with
`ffmpeg` (`trim` + `setpts` to relabel to 16 fps without resampling, then
center-crop-resize to 448x448) → composite exo / warp / generated / GT into a
2x2 grid via `filter_complex` (`hstack` + `vstack`, 224x224 per quadrant) →
poster frame via `ffmpeg -ss 1.5 -vframes 1`.

**Hero mosaic** (`mosaic/<id>.mp4`): trim the generated-output clip to the
first 12s, scale to 200x200 @ 12fps, `crf 32`.

Domain is inferred from the take name (`"bike" in take` → cycling,
`"cooking"`/`"omelet"` in take → cooking); other Ego-Exo4D domains (soccer,
climbing, dance, etc.) are intentionally excluded per current scope.

## Not yet done

- No git repo has been initialized here — publish (new repo, or a `gh-pages`
  branch of `EgoStream`) is intentionally left to you.
- No "Paper / PDF" link is included: `EgoStream_Report.pdf` in
  `Stream_WAH_warprope/` is only valid through page 5 (Abstract/Intro/Method,
  written under the old "EgoStream" title) — everything from page 6 onward is
  unrelated content from a different paper (looks like a LaTeX/Overleaf
  mixup). Fix the PDF (and update its title to "Vistral") before linking it.
