#!/usr/bin/env python
"""Claim 1 — Method A (zero new compute): does divergence from the non-drifting
exo anchor PREDICT autoregressive drift, and does it rise BEFORE perceptual
collapse?

Inputs per take dir (already produced by streaming inference):
  out.mp4      generated ego stream  (drifts)
  out_warp.mp4 exo->ego warp = non-drifting anchor P_spatial
  out_gt.mp4   GT ego stream

Per chunk N (33 frames):
  e_N (DRIFT)        = distance(gen, GT)               # how bad the frame got
  g_N (DISAGREEMENT) = distance(gen, warp) on warp-valid region   # divergence from anchor
distance = 0.5*(1-SSIM_gray) + 0.5*colorL1  (cv2/numpy, no lpips/skimage).

Claim 1 holds if g_N rises with positive LEAD TIME before e_N collapses, and
corr(g_N, future e) peaks at a positive lag. CPU, ~seconds for 10 takes.
"""
import argparse, glob, json, os
import numpy as np
import cv2
import imageio.v2 as iio

CHUNK = 33
VALID_THRESH = 8          # warp grayscale > this  => covered (not a hole)


# ---------- metrics (dependency-light) ----------
def _gauss(x):
    return cv2.GaussianBlur(x, (11, 11), 1.5)

def ssim_map(a_gray, b_gray):
    a = a_gray.astype(np.float64); b = b_gray.astype(np.float64)
    C1 = (0.01 * 255) ** 2; C2 = (0.03 * 255) ** 2
    mu_a = _gauss(a); mu_b = _gauss(b)
    mu_a2 = mu_a * mu_a; mu_b2 = mu_b * mu_b; mu_ab = mu_a * mu_b
    sa = _gauss(a * a) - mu_a2
    sb = _gauss(b * b) - mu_b2
    sab = _gauss(a * b) - mu_ab
    s = ((2 * mu_ab + C1) * (2 * sab + C2)) / ((mu_a2 + mu_b2 + C1) * (sa + sb + C2) + 1e-12)
    return s  # per-pixel SSIM in [-1,1]

def dist_maps(a_rgb, b_rgb):
    """Return (struct_dist, color_dist) per-pixel maps in [0,1]-ish."""
    ag = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY)
    struct = (1.0 - ssim_map(ag, bg)) * 0.5            # ->[0,1]
    color = np.abs(a_rgb.astype(np.float64) - b_rgb.astype(np.float64)).mean(-1) / 255.0
    return struct, color

def masked_mean(m, mask=None):
    if mask is None:
        return float(m.mean())
    s = mask.sum()
    return float((m * mask).sum() / s) if s > 0 else np.nan


# ---------- per-take ----------
def load(p):
    r = iio.get_reader(p); fr = [np.asarray(f)[..., :3] for f in r]; r.close()
    return fr

def analyse_take(tdir, frames_per_chunk_sample=5):
    gen = load(os.path.join(tdir, "out.mp4"))
    warp = load(os.path.join(tdir, "out_warp.mp4"))
    gt = load(os.path.join(tdir, "out_gt.mp4"))
    n = min(len(gen), len(warp), len(gt))
    nchunks = n // CHUNK
    e = np.zeros(nchunks); g = np.zeros(nchunks); cov = np.zeros(nchunks)
    for c in range(nchunks):
        idxs = np.linspace(c * CHUNK, (c + 1) * CHUNK - 1, frames_per_chunk_sample).astype(int)
        es, gs, cvs = [], [], []
        for i in idxs:
            G, W, T = gen[i], warp[i], gt[i]
            # DRIFT: gen vs GT (all pixels valid)
            sd, cd = dist_maps(G, T)
            es.append(0.5 * sd.mean() + 0.5 * cd.mean())
            # DISAGREEMENT: gen vs warp on warp-valid region
            wgray = cv2.cvtColor(W, cv2.COLOR_RGB2GRAY)
            mask = (wgray > VALID_THRESH).astype(np.float64)
            sd2, cd2 = dist_maps(G, W)
            gs.append(0.5 * masked_mean(sd2, mask) + 0.5 * masked_mean(cd2, mask))
            cvs.append(float(mask.mean()))
        e[c] = np.nanmean(es); g[c] = np.nanmean(gs); cov[c] = np.nanmean(cvs)
    return e, g, cov


# ---------- lead-time / correlation ----------
def onset(curve, base_k=2, n_std=1.0):
    base = curve[:base_k]
    thr = base.mean() + n_std * (curve[:base_k].std() + 1e-6)
    above = np.where(curve > thr)[0]
    return int(above[0]) if len(above) else None

def xcorr_peak_lag(g, e, max_lag=4):
    g = (g - g.mean()) / (g.std() + 1e-9)
    e = (e - e.mean()) / (e.std() + 1e-9)
    best_lag, best = 0, -2
    for L in range(0, max_lag + 1):
        if len(g) - L < 3: break
        c = float(np.corrcoef(g[:len(g) - L], e[L:])[0, 1])
        if c > best: best, best_lag = c, L
    return best_lag, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/infer_egox_sink_aug025_step5000_30s")
    ap.add_argument("--n_takes", type=int, default=10)
    ap.add_argument("--out", default="logs/claim1_methodA")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dirs = sorted([d for d in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(d)])
    # diverse pick across domains
    doms = {}
    for d in dirs:
        b = os.path.basename(d)
        key = b.split("_")[0] + ("_basket" if "basketball" in b else
              "_bike" if "bike" in b else "_omelet" if "omelet" in b else "_cook")
        doms.setdefault(key, []).append(d)
    sel = []
    keys = list(doms)
    i = 0
    while len(sel) < args.n_takes and any(doms.values()):
        k = keys[i % len(keys)]
        if doms[k]:
            sel.append(doms[k].pop(0))
        i += 1
        if i > 1000: break
    sel = sel[:args.n_takes]
    print(json.dumps({"selected": [os.path.basename(s) for s in sel]}), flush=True)

    rows, leads, lags, pooled_g, pooled_e = [], [], [], [], []
    for d in sel:
        e, g, cov = analyse_take(d)
        e_on, g_on = onset(e), onset(g)
        drifted = e_on is not None
        lead = (e_on - g_on) if (drifted and g_on is not None) else None
        lag, peak = xcorr_peak_lag(g, e)
        if drifted and lead is not None:
            leads.append(lead)
        lags.append(lag)
        pooled_g += list(g); pooled_e += list(e)
        rows.append(dict(take=os.path.basename(d), nchunks=len(e),
                         e_onset=e_on, g_onset=g_on, lead=lead,
                         xcorr_lag=lag, xcorr_peak=round(peak, 3),
                         e=[round(x, 4) for x in e], g=[round(x, 4) for x in g],
                         cov=[round(x, 3) for x in cov]))
        print(json.dumps({"take": os.path.basename(d), "e_onset": e_on, "g_onset": g_on,
                          "lead(chunks)": lead, "xcorr_lag": lag, "xcorr_peak": round(peak, 3)}),
              flush=True)

    pooled_g = np.array(pooled_g); pooled_e = np.array(pooled_e)
    pooled_corr = float(np.corrcoef(pooled_g, pooled_e)[0, 1])
    summary = dict(
        n_takes=len(sel),
        n_drifted=int(sum(1 for r in rows if r["e_onset"] is not None)),
        leads=leads,
        median_lead=(float(np.median(leads)) if leads else None),
        frac_positive_lead=(float(np.mean([l > 0 for l in leads])) if leads else None),
        frac_nonneg_lead=(float(np.mean([l >= 0 for l in leads])) if leads else None),
        median_xcorr_lag=float(np.median(lags)),
        frac_xcorr_lag_positive=float(np.mean([l > 0 for l in lags])),
        pooled_corr_g_e=round(pooled_corr, 3),
    )
    print("==== SUMMARY ====")
    print(json.dumps(summary, indent=2), flush=True)
    json.dump(dict(summary=summary, takes=rows), open(os.path.join(args.out, "claim1_methodA.json"), "w"), indent=2)
    print("saved ->", os.path.join(args.out, "claim1_methodA.json"))


if __name__ == "__main__":
    main()
