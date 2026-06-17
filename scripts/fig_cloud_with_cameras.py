"""Left-half sparse exo point cloud + simulated camera frustums (exo & ego).

No title. Cloud is in the exo camera frame; exo cam sits at the origin looking
+Z, ego cam is placed by the GT relative pose T_exo_ego.
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

OUT = "figures/mesh_fill_warp"


def to_plot(P):
    """exo (x,y,z) -> plot axes (X, Z, -Y)."""
    P = np.asarray(P)
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], axis=-1)


def draw_frustum(ax, center, R, color, label, depth=2.2, half_fov_deg=30, lw=2.6,
                 label_offset=(0, 0, 0.5)):
    h = np.tan(np.deg2rad(half_fov_deg)) * depth
    corners_local = np.array([[-h, -h, depth], [h, -h, depth],
                              [h, h, depth], [-h, h, depth]])
    corners = (R @ corners_local.T).T + center            # (4,3) exo frame
    apex = center
    cp = to_plot(corners); ap = to_plot(apex)
    # apex -> corners
    for c in cp:
        ax.plot([ap[0], c[0]], [ap[1], c[1]], [ap[2], c[2]], color=color, lw=lw)
    # image-plane rectangle
    loop = np.vstack([cp, cp[0]])
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=color, lw=lw)
    ax.scatter([ap[0]], [ap[1]], [ap[2]], color=color, s=55, marker="o",
               edgecolors="k", linewidths=0.6, depthshade=False)
    lp = ap + np.array(label_offset)
    ax.text(lp[0], lp[1], lp[2], label, color=color, fontsize=13,
            fontweight="bold", ha="center")


def main():
    d = np.load(os.path.join(OUT, "exo_cloud_sparse.npz"))
    P = d["points"].astype(np.float32); C = d["colors"].astype(np.float32) / 255.0
    rng = np.random.RandomState(0)
    if len(P) > 120000:
        s = rng.choice(len(P), 120000, replace=False); P, C = P[s], C[s]
    z = P[:, 2]; lo, hi = np.percentile(z, [1, 99]); m = (z > lo) & (z < hi)
    P, C = P[m], C[m]
    Pp = to_plot(P)

    T_exo_ego = np.load(os.path.join(OUT, "T_exo_ego.npy"))
    ego_c = T_exo_ego[:3, 3]; ego_R = T_exo_ego[:3, :3]

    fig = plt.figure(figsize=(7.5, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Pp[:, 0], Pp[:, 1], Pp[:, 2], c=C, s=1.1, marker=".",
               linewidths=0, depthshade=False, alpha=0.7)

    # (camera frustums disabled — clean point cloud only)

    ax.view_init(elev=14, azim=-72)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("-Y")
    fig.tight_layout()
    out = os.path.join(OUT, "exo_cloud_left_clean.png")
    fig.savefig(out, dpi=220, bbox_inches="tight"); print("saved", out)


if __name__ == "__main__":
    main()
