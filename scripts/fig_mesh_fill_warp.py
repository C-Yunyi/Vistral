"""Compare point-splat warp (holey) vs mesh-fill warp (hole-free) for exo->ego.

Same frame, same Pi3X geometry, same GT poses/calib. The only difference is:
  - baseline:  one 3D point per exo pixel -> fisheye splat  (holes)
  - mesh fill: subdivide each exo pixel-quad into KxK bilinear samples,
               break quads across depth discontinuities, then fisheye splat
               (the dense samples bridge the gaps -> no holes)

Outputs (no matplotlib needed in the GPU job):
  ego_warp_compare.png        [holey | filled | GT ego] strip
  ego_warp_holey.png / ego_warp_filled.png
  exo_cloud_sparse.{npz,ply}  one point per pixel
  exo_cloud_dense.{npz,ply}   mesh-subdivided points
Render the 3D scatter figure later, locally:
  python scripts/fig_mesh_fill_warp.py --render_clouds OUTDIR
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _save_ply(path, P, C):
    C = C.astype(np.uint8)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(P)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(P, C):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def mesh_fill_warp(exo_np, depth_map, exo_intr, pi3x_h, pi3x_w,
                   T_ego_exo, ego_intr, target_h, target_w,
                   samples_per_axis=3, depth_rtol=0.05, exo_size=None):
    """Returns (warped_pil, mask_pil, coverage, dense_pts_exo, dense_colors)."""
    from warp_as_history_rfm.cross_view_warp import (
        scale_kannala_proportional, unproject_kannala, project_fisheye_radtan)

    # --- unproject exo pixels -> 3D in exo cam frame (GT fisheye) ---
    W0, H0 = exo_size
    intr_pi3x = scale_kannala_proportional(exo_intr, W0, H0, pi3x_w, pi3x_h)
    u = np.tile(np.arange(pi3x_w, dtype=np.float32), pi3x_h)
    v = np.repeat(np.arange(pi3x_h, dtype=np.float32), pi3x_w)
    pts = unproject_kannala(u, v, depth_map.flatten(), intr_pi3x).reshape(pi3x_h, pi3x_w, 3)
    valid = (pts[..., 2] > 0.01) & np.isfinite(pts).all(-1)
    depth = pts[..., 2]

    # --- quad mask: 4 corners valid AND no depth discontinuity (mesh break) ---
    qv = valid[:-1, :-1] & valid[1:, :-1] & valid[1:, 1:] & valid[:-1, 1:]
    d00, d10, d11, d01 = depth[:-1, :-1], depth[1:, :-1], depth[1:, 1:], depth[:-1, 1:]
    dmax = np.maximum.reduce([d00, d10, d11, d01])
    dmin = np.minimum.reduce([d00, d10, d11, d01])
    qv = qv & ((dmax - dmin) <= depth_rtol * np.maximum(dmin, 1e-6))

    def corners(a):
        return a[:-1, :-1][qv], a[1:, :-1][qv], a[1:, 1:][qv], a[:-1, 1:][qv]
    p00, p10, p11, p01 = corners(pts)
    cf = exo_np.astype(np.float32)
    c00, c10, c11, c01 = corners(cf)

    # --- subdivide each quad into KxK bilinear samples ---
    offs = (np.arange(samples_per_axis, dtype=np.float32) + 0.5) / samples_per_axis
    Plist, Clist = [], []
    for sv in offs:
        for su in offs:
            w00 = (1 - sv) * (1 - su); w10 = sv * (1 - su); w11 = sv * su; w01 = (1 - sv) * su
            Plist.append(w00 * p00 + w10 * p10 + w11 * p11 + w01 * p01)
            Clist.append(w00 * c00 + w10 * c10 + w11 * c11 + w01 * c01)
    P = np.concatenate(Plist, 0).astype(np.float64)
    C = np.clip(np.concatenate(Clist, 0), 0, 255).astype(np.uint8)

    # --- transform to ego, fisheye project, 90 CW rotate, z-buffer splat ---
    Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
    Pe = (T_ego_exo @ Ph.T).T[:, :3]
    u_ego, v_ego, pv = project_fisheye_radtan(Pe, ego_intr)
    render_sq = target_h
    ui = np.round(u_ego).astype(np.int32); vi = np.round(v_ego).astype(np.int32)
    inb = pv & (ui >= 0) & (ui < render_sq) & (vi >= 0) & (vi < render_sq)
    u_dst = (render_sq - 1 - vi)[inb]; v_dst = ui[inb]
    depth_dst = Pe[inb, 2].astype(np.float32); col = C[inb]
    order = np.argsort(depth_dst)[::-1]
    lin = v_dst[order].astype(np.int64) * render_sq + u_dst[order].astype(np.int64)
    flat = np.zeros((render_sq * render_sq, 3), np.uint8); flat[lin] = col[order]
    warped = flat.reshape(render_sq, render_sq, 3)
    mflat = np.zeros(render_sq * render_sq, np.uint8); mflat[lin] = 255
    mask = mflat.reshape(render_sq, render_sq)
    cov = float((mask > 0).mean())

    warped_pil = Image.fromarray(warped, "RGB")
    mask_pil = Image.fromarray(mask, "L")
    if target_w != render_sq or target_h != render_sq:
        warped_pil = warped_pil.resize((target_w, target_h), Image.BILINEAR)
        mask_pil = mask_pil.resize((target_w, target_h), Image.NEAREST)
    # also return sparse (one per valid pixel) for the cloud figure
    return warped_pil, mask_pil, cov, P, C, pts[valid], exo_np[valid]


def compute(args):
    import torch
    from warp_as_history_rfm.training.data import load_online_video_frames, online_pil_to_tensor
    from warp_as_history_rfm.camera_warp import (
        Pi3XWarpRenderer, Pi3XWarpRendererConfig, CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    from warp_as_history_rfm.cross_view_warp import (
        load_exo_calib_for_size, load_ego_calib, get_ego_world_pose)
    from warp_as_history_rfm.training.exo_ego_data import _cross_view_warp_single, _se3_inverse_np

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W = 384, 640
    print(f"device={dev}")

    exo = load_online_video_frames(str(args.exo_video), height=H, width=W,
                                   frame_stride=1, max_video_frames=args.frame + 1)[args.frame]
    ego = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                   frame_stride=1, max_video_frames=args.frame + 1)[args.frame]

    exo_calib = load_exo_calib_for_size(args.traj_dir, cam_uid=args.cam_uid, target_w=W, target_h=H)
    ego_calib = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam
    T_world_ego = get_ego_world_pose(ego_calib, args.frame)
    T_ego_exo = _se3_inverse_np(T_world_ego) @ T_world_exo

    print("running Pi3X ...")
    rend = Pi3XWarpRenderer(Pi3XWarpRendererConfig(
        pi3_pixel_limit=CAMERA_CONTROL_PI3_PIXEL_LIMIT, conf_threshold=0.1))
    geo = rend.estimate_keyframe_geometry([online_pil_to_tensor(exo).unsqueeze(0)], device=dev)
    g = geo["keyframe_geometries"][0]
    depth = np.asarray(g["depth_map"], np.float32)
    Kpi = np.asarray(g["intrinsic"], np.float64)
    ph, pw = int(g["render_height"]), int(g["render_width"])
    print(f"pi3x {ph}x{pw}")

    # --- baseline holey warp (existing path) ---
    holey, hmask = _cross_view_warp_single(
        exo, depth, Kpi, ph, pw, T_world_exo, T_world_ego,
        ego_calib.intrinsics, H, W, exo_intr=exo_calib.intrinsics)
    cov_holey = float((np.array(hmask.convert("L")) > 0).mean())

    # --- mesh-fill warp ---
    exo_np = np.array(exo.resize((pw, ph), Image.BILINEAR), dtype=np.uint8)
    filled, fmask, cov_filled, Pdense, Cdense, Psparse, Csparse = mesh_fill_warp(
        exo_np, depth, exo_calib.intrinsics, ph, pw, T_ego_exo, ego_calib.intrinsics,
        H, W, samples_per_axis=args.samples_per_axis, depth_rtol=args.depth_rtol,
        exo_size=exo.size)

    print(json.dumps({"coverage_holey": round(cov_holey, 4),
                      "coverage_filled": round(cov_filled, 4),
                      "sparse_pts": int(len(Psparse)), "dense_pts": int(len(Pdense))}))

    # --- save ego warp images + comparison strip ---
    holey.save(os.path.join(args.out_dir, "ego_warp_holey.png"))
    filled.save(os.path.join(args.out_dir, "ego_warp_filled.png"))
    strip = np.concatenate([np.array(holey), np.array(filled), np.array(ego)], axis=1)
    Image.fromarray(strip).save(os.path.join(args.out_dir, "ego_warp_compare.png"))
    print("saved ego_warp_compare.png  [holey | filled | GT ego]")

    # --- save exo clouds for local 3D render ---
    np.savez_compressed(os.path.join(args.out_dir, "exo_cloud_sparse.npz"),
                        points=Psparse.astype(np.float32), colors=Csparse, frame=exo_np)
    np.savez_compressed(os.path.join(args.out_dir, "exo_cloud_dense.npz"),
                        points=Pdense.astype(np.float32), colors=Cdense, frame=exo_np)
    _save_ply(os.path.join(args.out_dir, "exo_cloud_sparse.ply"), Psparse, Csparse)
    _save_ply(os.path.join(args.out_dir, "exo_cloud_dense.ply"), Pdense, Cdense)
    print("saved exo_cloud_{sparse,dense}.{npz,ply}")


def render_clouds(out_dir, max_pts=120000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    fig = plt.figure(figsize=(13, 6))
    for col, tag, title in [(0, "sparse", "Before: one point per pixel\n(point-splat, holes)"),
                            (1, "dense", "After: mesh-subdivided\n(triangle fill, dense)")]:
        d = np.load(os.path.join(out_dir, f"exo_cloud_{tag}.npz"))
        P = d["points"].astype(np.float32); C = d["colors"].astype(np.float32) / 255.0
        if len(P) > max_pts:
            s = np.random.RandomState(0).choice(len(P), max_pts, replace=False); P, C = P[s], C[s]
        z = P[:, 2]; lo, hi = np.percentile(z, [1, 99]); m = (z > lo) & (z < hi)
        P, C = P[m], C[m]
        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        ax.scatter(P[:, 0], P[:, 2], -P[:, 1], c=C, s=1.0, marker=".", linewidths=0, depthshade=False)
        ax.set_title(title, fontsize=12); ax.view_init(elev=14, azim=-72)
        ax.set_box_aspect((1, 1, 1)); ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("-Y")
    fig.tight_layout()
    out = os.path.join(out_dir, "exo_cloud_compare.png")
    fig.savefig(out, dpi=200, bbox_inches="tight"); print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exo_video"); ap.add_argument("--ego_video")
    ap.add_argument("--traj_dir"); ap.add_argument("--cam_uid", default="cam02")
    ap.add_argument("--frame", type=int, default=3800)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--samples_per_axis", type=int, default=3)
    ap.add_argument("--depth_rtol", type=float, default=0.05)
    ap.add_argument("--render_clouds", default=None)
    args = ap.parse_args()
    if args.render_clouds:
        render_clouds(args.render_clouds); return
    compute(args)
    try:
        render_clouds(args.out_dir)
    except Exception as e:
        print(f"[skip cloud render] {e}; render later with --render_clouds {args.out_dir}")


if __name__ == "__main__":
    main()
