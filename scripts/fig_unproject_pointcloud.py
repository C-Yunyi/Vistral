"""Paper figure: 2D exo pixels -> back-projected 3D point cloud (no mesh).

Two stages so the GPU job stays light (no matplotlib needed there):

  # stage 1 (GPU): run Pi3X, dump points/colors/frame to .npz and .ply
  python scripts/fig_unproject_pointcloud.py --exo_video CAM.mp4 --frame 3800 \
      --out_dir OUT

  # stage 2 (local CPU, needs matplotlib): render the figure from the .npz
  python scripts/fig_unproject_pointcloud.py --from_npz OUT/exo_pointcloud.npz \
      --out_dir OUT
"""
import os, sys, argparse
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def compute(args):
    import imageio.v2 as iio
    import torch
    from warp_as_history_rfm.camera_warp import Pi3XWarpRenderer, Pi3XWarpRendererConfig

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(min(32, os.cpu_count()))
    print(f"device={dev}")

    r = iio.get_reader(args.exo_video)
    frame = r.get_data(args.frame); r.close()
    print(f"exo frame {args.frame}: {frame.shape}")
    img = torch.from_numpy(frame).float().permute(2, 0, 1)[None] / 255.0 * 2 - 1  # [1,3,H,W] in [-1,1]

    print("running Pi3X ...")
    renderer = Pi3XWarpRenderer(Pi3XWarpRendererConfig())
    geo = renderer.estimate_first_frame_geometry(img, device=dev)
    pts = np.asarray(geo["point_map_world"], dtype=np.float32)   # (h,w,3)
    rgb = np.asarray(geo["source_rgb_u8"], dtype=np.uint8)       # (h,w,3)
    valid = np.asarray(geo["valid_mask"], dtype=bool)            # (h,w)
    depth = np.asarray(geo["depth_map"], dtype=np.float32)       # (h,w)
    h, w = valid.shape
    print(f"pi3x render {h}x{w}, valid pts {int(valid.sum())}/{valid.size}")

    P = pts[valid]
    C = rgb[valid]

    npz = os.path.join(args.out_dir, "exo_pointcloud.npz")
    np.savez_compressed(npz, points=P, colors=C, frame=frame, depth=depth,
                        valid=valid, render_hw=np.array([h, w]))
    print("saved", npz)

    ply = os.path.join(args.out_dir, "exo_pointcloud.ply")
    with open(ply, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(P)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(P, C):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    print("saved", ply)
    return npz


def render(npz_path, out_dir, max_pts=60000):
    os.makedirs(out_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    d = np.load(npz_path)
    P = d["points"].astype(np.float32)
    C = d["colors"].astype(np.float32) / 255.0
    frame = d["frame"]
    if len(P) > max_pts:
        sel = np.random.RandomState(0).choice(len(P), max_pts, replace=False)
        P, C = P[sel], C[sel]

    z = P[:, 2]; lo, hi = np.percentile(z, [1, 99])
    m = (z > lo) & (z < hi)
    P, C = P[m], C[m]

    fig = plt.figure(figsize=(13, 5))
    ax0 = fig.add_subplot(1, 2, 1)
    ax0.imshow(frame); ax0.set_title("Exo RGB (2D pixel grid)", fontsize=13)
    ax0.set_xticks([]); ax0.set_yticks([])

    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    ax1.scatter(P[:, 0], P[:, 2], -P[:, 1], c=C, s=1.2, marker=".",
                linewidths=0, depthshade=False)
    ax1.set_title("Back-projected 3D points\n(one point per pixel, no mesh)", fontsize=13)
    ax1.set_xlabel("X"); ax1.set_ylabel("Z (depth)"); ax1.set_zlabel("-Y")
    ax1.view_init(elev=18, azim=-72)
    ax1.set_box_aspect((1, 1, 1)); ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    out = os.path.join(out_dir, "fig_unproject_pointcloud.png")
    fig.savefig(out, dpi=200, bbox_inches="tight"); print("saved", out)

    fig2 = plt.figure(figsize=(7, 6))
    axz = fig2.add_subplot(111, projection="3d")
    axz.scatter(P[:, 0], P[:, 2], -P[:, 1], c=C, s=2.5, marker=".",
                linewidths=0, depthshade=False)
    axz.view_init(elev=8, azim=-100)
    axz.set_box_aspect((1, 1, 1))
    axz.set_xlabel("X"); axz.set_ylabel("Z"); axz.set_zlabel("-Y")
    axz.set_title("Oblique view — discrete points, no surface", fontsize=12)
    out2 = os.path.join(out_dir, "fig_unproject_pointcloud_oblique.png")
    fig2.savefig(out2, dpi=200, bbox_inches="tight"); print("saved", out2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exo_video")
    ap.add_argument("--frame", type=int, default=3800)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--from_npz", default=None,
                    help="Skip Pi3X; render the figure from an existing .npz.")
    ap.add_argument("--max_pts", type=int, default=60000)
    args = ap.parse_args()

    if args.from_npz:
        render(args.from_npz, args.out_dir, args.max_pts)
        return
    npz = compute(args)
    try:
        render(npz, args.out_dir, args.max_pts)
    except Exception as e:
        print(f"[skip render] matplotlib not available here ({e}); "
              f"render later with --from_npz {npz}")


if __name__ == "__main__":
    main()
