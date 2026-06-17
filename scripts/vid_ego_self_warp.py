#!/usr/bin/env python
"""VIDEO version of diag_ego_self_warp: ego self-warp via Pi3X (real geometry).

Same geometry as diag_ego_self_warp.py, but instead of a 4-row montage it warps the
last prev-chunk ego frame (src=nf-1) onto EVERY frame of the window and writes a
side-by-side video:

    [ ego_source(frame32) | ego_self_warp(32->t) | ego_gt(t) ]

The logical sequence is dt=0 (sanity, must reproduce source) then the full official
window. To make a watchable ~30s clip we hold each logical frame for several output
frames (out_fps fixed, reps chosen so total duration ~= --seconds).

Run on a GPU node (needs the Pi3X model). cv2 (opencv image) writes the mp4.
"""
import argparse, csv, os
from types import SimpleNamespace
import numpy as np
import cv2
from PIL import Image

from warp_as_history_rfm.training import exo_ego_data as D

SQ = 448  # Aria ego is a SQUARE fisheye; work at square res so intrinsics apply directly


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
    return SimpleNamespace(f=intr.f * ratio, cx=intr.cx * ratio, cy=intr.cy * ratio,
                           k=intr.k, p=intr.p, s=intr.s)


def ego_self_warp(src_pil_sq, depth_src, intr_sq, T_src, T_tgt, S_out):
    """Geometrically-correct ego->ego warp (square fisheye). dt=0 reproduces source."""
    hp, wp = depth_src.shape
    src_np = np.array(src_pil_sq.resize((wp, hp), Image.BILINEAR), dtype=np.uint8)
    intr_p = _scale_intr(intr_sq, hp / float(SQ))

    uu, vv = np.meshgrid(np.arange(wp), np.arange(hp))
    uu = uu.flatten(); vv = vv.flatten()
    u_sen = vv.astype(np.float64)
    v_sen = (wp - 1 - uu).astype(np.float64)
    dirs = _unproject_fisheye(u_sen, v_sen, intr_p)
    z = depth_src.flatten()
    pts = dirs * z[:, None]
    valid = (z > 0.01) & np.isfinite(pts).all(axis=-1)

    T_ego_exo = D._se3_inverse_np(T_tgt) @ T_src
    ph = np.concatenate([pts[valid], np.ones((int(valid.sum()), 1))], axis=-1)
    pts_t = (T_ego_exo @ ph.T).T[:, :3]
    intr_out = _scale_intr(intr_sq, S_out / float(SQ))
    u, v, pv = _project_fisheye(pts_t, intr_out)

    u_src = uu[valid]; v_src = vv[valid]
    ui = np.round(u).astype(np.int32); vi = np.round(v).astype(np.int32)
    ib = pv & (ui >= 0) & (ui < S_out) & (vi >= 0) & (vi < S_out)
    u_dst = (S_out - 1 - vi)[ib]; v_dst = ui[ib]
    zt = pts_t[valid][ib, 2]
    colors = src_np[v_src[ib], u_src[ib]]
    order = np.argsort(zt)[::-1]
    lin = v_dst[order].astype(np.int64) * S_out + u_dst[order].astype(np.int64)
    flat = np.zeros((S_out * S_out, 3), np.uint8); flat[lin] = colors[order]
    mflat = np.zeros(S_out * S_out, np.uint8); mflat[lin] = 255
    warped = Image.fromarray(flat.reshape(S_out, S_out, 3))
    cov = float((mflat > 0).mean())
    return warped, cov


def triptych_bgr(src_pil, warp_pil, gt_pil, label, gap=6):
    canvas = np.full((SQ, SQ * 3 + gap * 2, 3), 20, np.uint8)
    canvas[:, 0:SQ] = np.array(src_pil)[:, :, ::-1]
    canvas[:, SQ + gap:2 * SQ + gap] = np.array(warp_pil)[:, :, ::-1]
    canvas[:, 2 * (SQ + gap):] = np.array(gt_pil)[:, :, ::-1]
    cv2.putText(canvas, label, (SQ + gap + 6, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "source", (6, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(canvas, "ego self-warp", (SQ + gap + 6, SQ - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(canvas, "ego gt", (2 * (SQ + gap) + 6, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (200, 200, 200), 2, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/mnt/vita/scratch/vita-students/users/yunyi/code/"
                    "Warp-as-History/data/training/egox_split_train.csv")
    ap.add_argument("--takes", default="bike,basketball,cooking,soccer")
    ap.add_argument("--out", default="logs/ego_self_warp_view")
    ap.add_argument("--num_frames", type=int, default=33)
    ap.add_argument("--seconds", type=float, default=30.0, help="target clip duration")
    ap.add_argument("--out_fps", type=int, default=10, help="encoded fps (frames held to hit --seconds)")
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
        if fs >= nf:
            start_abs = fs - nf
            src = nf - 1
            tgt_idxs = list(range(src, 2 * nf))   # dt=0 sanity then full official window
            n_load = 2 * nf
        else:
            start_abs = fs
            src = 0
            tgt_idxs = list(range(0, nf))
            n_load = nf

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
        src_pil = ego_frames[src]
        print(f"  {take} fs={fs} src_abs={start_abs+src} depth_hw={depth[src].shape} "
              f"nlogical={len(tgt_idxs)}", flush=True)

        # hold each logical frame for `reps` encoded frames to reach ~--seconds
        reps = max(1, round(args.out_fps * args.seconds / len(tgt_idxs)))
        W = SQ * 3 + 6 * 2
        safe = take.replace("/", "_")
        outp = os.path.join(args.out, f"{safe}_egoselfwarp.mp4")
        vw = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"),
                             float(args.out_fps), (W, SQ))
        for tgt in tgt_idxs:
            T_tgt = pose(ego_calib, start_abs + tgt)
            warped, cov = ego_self_warp(src_pil, depth[src], ego_calib.intrinsics,
                                        T_src, T_tgt, SQ)
            label = f"tgt={tgt} dt={tgt-src} cov={cov:.2f}"
            frame = triptych_bgr(src_pil, warped, ego_frames[tgt], label)
            for _ in range(reps):
                vw.write(frame)
            print(f"     tgt={tgt} dt={tgt-src} coverage={cov:.2f}", flush=True)
        vw.release()
        dur = len(tgt_idxs) * reps / float(args.out_fps)
        print(f"   saved -> {outp}  ({dur:.1f}s @ {args.out_fps}fps, reps={reps})", flush=True)
    print("Layout: [ ego_source | ego_self_warp | ego_gt ]", flush=True)


if __name__ == "__main__":
    main()
