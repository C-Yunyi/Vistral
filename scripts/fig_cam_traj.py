"""Ego camera trajectory: a sequence of frustums colored by time (blue->red).

Axes follow the camera convention X (Right), Y (Down), Z (forward).
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa
from mpl_toolkits.mplot3d.art3d import Line3DCollection

OUT = "figures/cam_traj"


def to_plot(P):
    """camera (x,y,z) -> matplotlib axes (X, Z, Y); Y axis inverted later."""
    P = np.asarray(P)
    return np.stack([P[..., 0], P[..., 2], P[..., 1]], axis=-1)


def pyramid_edges(center, R, df, hf):
    """Wireframe camera frustum: returns line segments (in plot coords)."""
    base = np.array([[-hf, -hf, df], [hf, -hf, df], [hf, hf, df], [-hf, hf, df]])
    bw = (R @ base.T).T + center
    pts = np.vstack([center, bw])                      # 0=apex, 1..4=corners
    eidx = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    pp = to_plot(pts)
    return [[pp[a], pp[b]] for a, b in eidx]


def main():
    rel = np.load(os.path.join(OUT, "rel_poses.npy"))   # (N,4,4)
    C = rel[:, :3, 3]
    N = len(rel)
    df, hf = 0.09, 0.05                 # frustum depth / half-size (abs units)

    # pick cameras by SPATIAL spacing (greedy): only draw a frustum once the
    # camera has moved >= min_dist from the last drawn one. This spreads out the
    # frustums where the camera dwells (e.g. the blue start cluster).
    min_dist = 0.085
    idxs = [0]
    picked = [C[0]]
    for i in range(1, N):
        if min(np.linalg.norm(C[i] - p) for p in picked) >= min_dist:
            idxs.append(i); picked.append(C[i])
    if idxs[-1] != N - 1:
        idxs.append(N - 1)
    idxs = np.array(idxs)
    # custom soft colormap: light purple -> blue -> green -> yellow -> red
    import matplotlib.colors as mcolors
    anchors = [(0.78, 0.65, 0.90),   # light purple
               (0.32, 0.48, 0.86),   # blue
               (0.36, 0.73, 0.46),   # green
               (0.94, 0.83, 0.32),   # yellow
               (0.86, 0.30, 0.28)]   # red
    cols = mcolors.LinearSegmentedColormap.from_list("pbgyr", anchors, N=256)(
        np.linspace(0, 1, 256))[:, :3]
    hsv = mcolors.rgb_to_hsv(cols); hsv[:, 1] *= 1.45      # boost saturation
    cols = mcolors.hsv_to_rgb(np.clip(hsv, 0, 1))
    cols = 0.95 * cols + 0.05          # tiny lightening only
    cmap = mcolors.ListedColormap(cols)

    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    # trajectory polyline (light gray)
    Cp = to_plot(C)
    ax.plot(Cp[:, 0], Cp[:, 1], Cp[:, 2], color="0.75", lw=1.3, alpha=0.85, zorder=1)

    n_draw = len(idxs)
    for k, i in enumerate(idxs):
        t = k / (n_draw - 1)             # color by drawn order -> full gradient along path
        col = list(cmap(t))
        col[3] = 0.9 - 0.45 * t          # red end more transparent
        edges = pyramid_edges(C[i], rel[i, :3, :3], df, hf)
        lc = Line3DCollection(edges, colors=[col], linewidths=1.5)
        lc.set_zorder(2)
        ax.add_collection3d(lc)

    ax.set_xlabel("X (Right)", labelpad=8)
    ax.set_ylabel("Z (forward)", labelpad=8)
    ax.set_zlabel("Y (Down)", labelpad=4)
    ax.invert_zaxis()                    # Y points down
    # clean look: white panes, faint grid
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor("0.85")
        a._axinfo["grid"].update(color="0.9", linewidth=0.6)
    ax.view_init(elev=18, azim=-68)
    # equalize aspect around the data
    P = to_plot(C)
    mins, maxs = P.min(0) - df, P.max(0) + df
    ctr = (mins + maxs) / 2; r = (maxs - mins).max() / 2
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[1] - r, ctr[1] + r)
    ax.set_zlim(ctr[2] + r, ctr[2] - r)  # inverted

    # colorbar = time
    sm = cm.ScalarMappable(cmap=cmap); sm.set_array([0, 1])
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", shrink=0.5,
                      pad=0.02, aspect=35)
    cb.set_label("time (frame order)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(OUT, "ego_cam_trajectory.png")
    fig.savefig(out, dpi=220, bbox_inches="tight"); print("saved", out)


if __name__ == "__main__":
    main()
