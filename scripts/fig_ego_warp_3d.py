"""3D view of the ego warp: exo points transported into the ego camera frame,
restricted to what the ego sees (= the warp), plus the ego camera frustum.
The 2D out_warp image is the projection of this point set onto the ego image plane.
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

OUT = "figures/cam_traj"


def to_plot(P):
    P = np.asarray(P)
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], axis=-1)


def draw_frustum(ax, center, R, color, label, depth=0.6, hf=0.4, lw=2.4):
    corners = np.array([[-hf, -hf, depth], [hf, -hf, depth],
                        [hf, hf, depth], [-hf, hf, depth]])
    cw = (R @ corners.T).T + center
    ap = to_plot(center); cp = to_plot(cw)
    for c in cp:
        ax.plot([ap[0], c[0]], [ap[1], c[1]], [ap[2], c[2]], color=color, lw=lw)
    loop = np.vstack([cp, cp[0]])
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=color, lw=lw)
    ax.scatter([ap[0]], [ap[1]], [ap[2]], color=color, s=45, edgecolors="k", linewidths=0.6)
    ax.text(ap[0], ap[1], ap[2] - 0.5, label, color=color, fontsize=12, fontweight="bold", ha="center")


def main():
    d = np.load(os.path.join(OUT, "ego_warp_points.npz"))
    P = d["points"].astype(np.float32); C = d["colors"].astype(np.float32) / 255.0
    if len(P) > 120000:
        s = np.random.RandomState(0).choice(len(P), 120000, replace=False); P, C = P[s], C[s]
    z = P[:, 2]; m = (z > np.percentile(z, 1)) & (z < np.percentile(z, 99)); P, C = P[m], C[m]
    Pp = to_plot(P)

    fig = plt.figure(figsize=(7.5, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Pp[:, 0], Pp[:, 1], Pp[:, 2], c=C, s=1.0, marker=".", linewidths=0,
               depthshade=False, alpha=0.75)
    draw_frustum(ax, np.zeros(3), np.eye(3), color="#d62728", label="Ego cam")
    ax.view_init(elev=14, azim=-72)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("-Y")
    fig.tight_layout()
    out = os.path.join(OUT, "ego_warp_3d.png")
    fig.savefig(out, dpi=220, bbox_inches="tight"); print("saved", out)


if __name__ == "__main__":
    main()
