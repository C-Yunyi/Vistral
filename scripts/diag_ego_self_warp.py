#!/usr/bin/env python
"""DIAGNOSTIC: ego self-warp via Pi3X (real geometry, NOT identity leak).

For each take we load a 66-frame window [prev_chunk(0..32) | official(33..65)],
run Pi3X on the *ego* (fisheye) frames to get per-frame pinhole depth/K, then warp
the last prev-chunk frame (src=32) forward onto each official-window ego pose using
the GT ego trajectory. This is the deployable temporal self-warp: at inference the
previous chunk is already generated, so this warp is available.

Output per take: a montage, one row per target frame, 3 panels:
    [ ego_source(frame32) | ego_self_warp(32->tgt) | ego_gt(tgt) ]
Coverage (warp mask) is printed per target so we can see how fast holes open up.

Run on a GPU node (needs the Pi3X model).
"""
import argparse, csv, os
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw

from warp_as_history_rfm.training import exo_ego_data as D

# Aria ego is a SQUARE fisheye (center-cropped, downscaled). Work at a square
# resolution so the FisheyeRadTanThinPrism intrinsics apply directly.
SQ = 448


# --- Fisheye math inlined (the installed package copy lacks unproject_*) ---
def _project_fisheye(points, intr):
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    valid = z > 1e-4
    z_safe = np.where(valid, z, 1.0)
    mx = x / z_safe; my = y / z_safe
    r = np.sqrt(mx**2 + my**2)
    theta = np.arctan(r); t2 = theta**2
    k = intr.k
    poly = 1.0 + k[0]*t2 + k[1]*t2**2 + k[2]*t2**3 + k[3]*t2**4 + k[4]*t2**5 + k[5]*t2**6
    theta_d = theta * poly
    safe_r = np.where(r > 1e-7, r, 1.0)
    cdist = np.where(r > 1e-7, theta_d / safe_r, 1.0)
    xd = cdist * mx; yd = cdist * my
    r2 = xd**2 + yd**2; p0, p1 = intr.p[0], intr.p[1]
    xd2 = xd + (2.0*p0*xd*yd + p1*(r2 + 2.0*xd**2))
    yd2 = yd + (p0*(r2 + 2.0*yd**2) + 2.0*p1*xd*yd)
    r2o = mx**2 + my**2; s = intr.s
    xd2 = xd2 + s[0]*r2o + s[1]*r2o**2
    yd2 = yd2 + s[2]*r2o + s[3]*r2o**2
    u = intr.f * xd2 + intr.cx
    v = intr.f * yd2 + intr.cy
    return u, v, valid


def _unproject_fisheye(u, v, intr):
    xd = (np.asarray(u, np.float64) - intr.cx) / intr.f
    yd = (np.asarray(v, np.float64) - intr.cy) / intr.f
    theta_d = np.sqrt(xd**2 + yd**2)
    k = intr.k; theta = theta_d.copy()
    for _ in range(10):
        t2 = theta**2
        poly = 1.0 + k[0]*t2 + k[1]*t2**2 + k[2]*t2**3 + k[3]*t2**4 + k[4]*t2**5 + k[5]*t2**6
        dpoly = (1.0 + 3.0*k[0]*t2 + 5.0*k[1]*t2**2 + 7.0*k[2]*t2**3 +
                 9.0*k[3]*t2**4 + 11.0*k[4]*t2**5 + 13.0*k[5]*t2**6)
        theta = theta - (theta*poly - theta_d) / (dpoly + 1e-12)
    theta = np.clip(theta, 0.0, np.pi/2 - 1e-4)
    r = np.tan(theta)
    safe = np.where(theta_d > 1e-7, theta_d, 1.0)
    mx = np.where(theta_d > 1e-7, r*xd/safe, 0.0)
    my = np.where(theta_d > 1e-7, r*yd/safe, 0.0)
    return np.stack([mx, my, np.ones(len(mx))], axis=-1).astype(np.float64)


def pose(ego_calib, abs_idx):
    return D.get_ego_world_pose(ego_calib, abs_idx)


def _scale_intr(intr, ratio):
    """Scale fisheye intrinsics to another square resolution (distortion coeffs are
    dimensionless, only f/cx/cy scale). Returns a shim with the same fields."""
    return SimpleNamespace(f=intr.f * ratio, cx=intr.cx * ratio, cy=intr.cy * ratio,
                           k=intr.k, p=intr.p, s=intr.s)


def ego_self_warp(src_pil_sq, depth_src, intr_sq, T_src, T_tgt, S_out):
    """Geometrically-correct ego->ego warp (square fisheye).

    Source pixels (video orientation) -> sensor orientation -> fisheye UNproject
    (ego model) -> scale by Pi3X z-depth -> relative SE3 -> fisheye project (target)
    -> sensor->video rotation -> z-buffer forward splat. dt=0 must reproduce source.
    """
    hp, wp = depth_src.shape                       # Pi3X square depth resolution
    src_np = np.array(src_pil_sq.resize((wp, hp), Image.BILINEAR), dtype=np.uint8)
    intr_p = _scale_intr(intr_sq, hp / float(SQ))  # intrinsics at depth resolution

    uu, vv = np.meshgrid(np.arange(wp), np.arange(hp))   # VIDEO-orientation pixel grid
    uu = uu.flatten(); vv = vv.flatten()
    # video -> sensor (pipeline maps sensor->video as u_vid=rsq-1-v_sen, v_vid=u_sen)
    u_sen = vv.astype(np.float64)
    v_sen = (wp - 1 - uu).astype(np.float64)
    dirs = _unproject_fisheye(u_sen, v_sen, intr_p)             # (N,3), z==1
    z = depth_src.flatten()
    pts = dirs * z[:, None]                          # z-depth convention
    valid = (z > 0.01) & np.isfinite(pts).all(axis=-1)

    T_ego_exo = D._se3_inverse_np(T_tgt) @ T_src
    ph = np.concatenate([pts[valid], np.ones((int(valid.sum()), 1))], axis=-1)
    pts_t = (T_ego_exo @ ph.T).T[:, :3]
    intr_out = _scale_intr(intr_sq, S_out / float(SQ))
    u, v, pv = _project_fisheye(pts_t, intr_out)               # target sensor coords

    u_src = uu[valid]; v_src = vv[valid]
    ui = np.round(u).astype(np.int32); vi = np.round(v).astype(np.int32)
    ib = pv & (ui >= 0) & (ui < S_out) & (vi >= 0) & (vi < S_out)
    u_dst = (S_out - 1 - vi)[ib]; v_dst = ui[ib]   # sensor -> video (90deg CW)
    zt = pts_t[valid][ib, 2]
    colors = src_np[v_src[ib], u_src[ib]]
    order = np.argsort(zt)[::-1]
    lin = v_dst[order].astype(np.int64) * S_out + u_dst[order].astype(np.int64)
    flat = np.zeros((S_out * S_out, 3), np.uint8); flat[lin] = colors[order]
    mflat = np.zeros(S_out * S_out, np.uint8); mflat[lin] = 255
    warped = Image.fromarray(flat.reshape(S_out, S_out, 3))
    cov = float((mflat > 0).mean())
    return warped, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/mnt/vita/scratch/vita-students/users/yunyi/code/"
                    "Warp-as-History/data/training/egox_split_train.csv")
    ap.add_argument("--takes", default="bike,basketball,cooking",
                    help="comma-separated substrings; first match each is used")
    ap.add_argument("--out", default="logs/ego_self_warp_view")
    ap.add_argument("--num_frames", type=int, default=33)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = list(csv.DictReader(open(args.csv)))
    wants = [s.strip() for s in args.takes.split(",") if s.strip()]
    sel = []
    for w in wants:
        for r in rows:
            if w in r.get("take_name", "").lower():
                sel.append(r); break
    print("selected:", [r["take_name"] for r in sel], flush=True)

    cfg = D.Pi3XWarpRendererConfig(
        pi3_pixel_limit=int(D.CAMERA_CONTROL_PI3_PIXEL_LIMIT), conf_threshold=0.1)
    renderer = D.Pi3XWarpRenderer(cfg)

    nf = args.num_frames
    for r in sel:
        take = r["take_name"]; ego_path = r["ego_video"]
        traj_dir = r["traj_dir"]; fs = int(r.get("frame_start", 0) or 0)
        # backward window: prev chunk + official window
        if fs >= nf:
            start_abs = fs - nf
            src = nf - 1                     # last frame of prev chunk
            # dt=0 row is a geometry sanity check (must ~reproduce the source frame)
            tgt_idxs = [src, nf, nf + nf // 2, 2 * nf - 1]
            n_load = 2 * nf
        else:
            start_abs = fs
            src = 0
            tgt_idxs = [0, nf // 4, nf // 2, nf - 1]
            n_load = nf

        # SQUARE load so the fisheye intrinsics apply directly (no stretch).
        ego_frames = D.load_online_video_frames(
            ego_path, height=SQ, width=SQ, frame_stride=1,
            max_video_frames=n_load, start_frame=start_abs)
        if len(ego_frames) < n_load:
            print(f"  {take}: only {len(ego_frames)} frames, skip", flush=True); continue

        ego_tensors = [D.online_pil_to_tensor(f).unsqueeze(0) for f in ego_frames]
        geom = renderer.estimate_keyframe_geometry(ego_tensors, device="cuda")
        kg = geom["keyframe_geometries"]
        depth = [np.asarray(g["depth_map"], dtype=np.float32) for g in kg]

        ego_calib = D.load_ego_calib(traj_dir, target_size=SQ)
        T_src = pose(ego_calib, start_abs + src)

        GAP = 6
        grid = Image.new("RGB", (SQ * 3 + GAP * 2, SQ * len(tgt_idxs) + GAP * (len(tgt_idxs) - 1)),
                         (20, 20, 20))
        src_pil = ego_frames[src]
        print(f"  {take} fs={fs} src_abs={start_abs+src} depth_hw={depth[src].shape}", flush=True)
        for ri, tgt in enumerate(tgt_idxs):
            T_tgt = pose(ego_calib, start_abs + tgt)
            warped, cov = ego_self_warp(
                ego_frames[src], depth[src],
                ego_calib.intrinsics, T_src, T_tgt, SQ,
            )
            y = ri * (SQ + GAP)
            grid.paste(src_pil, (0, y))
            grid.paste(warped, (SQ + GAP, y))
            grid.paste(ego_frames[tgt], (2 * (SQ + GAP), y))
            d = ImageDraw.Draw(grid)
            d.text((SQ + GAP + 4, y + 4), f"tgt={tgt} dt={tgt-src} cov={cov:.2f}",
                   fill=(255, 255, 0))
            print(f"     tgt={tgt} dt={tgt-src} coverage={cov:.2f}", flush=True)
        safe = take.replace("/", "_")
        outp = os.path.join(args.out, f"{safe}_egoselfwarp.png")
        grid.save(outp)
        print(f"   saved -> {outp}", flush=True)
    print("Layout per row: [ ego_source(frame32) | ego_self_warp | ego_gt ]", flush=True)


if __name__ == "__main__":
    main()
