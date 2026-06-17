"""Open3D (COLMAP/NeRF-style) render: exo point cloud + ego camera trajectory.

Offscreen-rendered (needs a GL/EGL context -> run on a GPU node). Builds:
  - the exo point cloud (in exo camera frame)
  - a polyline through the ego trajectory
  - per-frame camera frustums, colored blue->red by time
"""
import os, numpy as np
import open3d as o3d
import matplotlib

OUT = "figures/cam_traj"
W_IMG, H_IMG = 1600, 1200


def frustum_lineset(pose, df, hf, color):
    """Manual camera frustum (apex + 4 image-plane corners), pose = cam->world."""
    pts_local = np.array([[0, 0, 0],
                          [-hf, -hf, df], [hf, -hf, df], [hf, hf, df], [-hf, hf, df]])
    R, t = pose[:3, :3], pose[:3, 3]
    pts = (R @ pts_local.T).T + t
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts),
        lines=o3d.utility.Vector2iVector(lines))
    ls.colors = o3d.utility.Vector3dVector(np.tile(color, (len(lines), 1)))
    return ls


def main():
    # --- point cloud ---
    d = np.load(os.path.join(OUT, "..", "mesh_fill_warp", "exo_cloud_sparse.npz"))
    P = d["points"].astype(np.float64); C = d["colors"].astype(np.float64) / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(P)
    pcd.colors = o3d.utility.Vector3dVector(C)
    pcd = pcd.voxel_down_sample(voxel_size=0.02)
    # clip far depth outliers for framing
    pts = np.asarray(pcd.points)
    z = pts[:, 2]; keep = (z > np.percentile(z, 1)) & (z < np.percentile(z, 99))
    pcd = pcd.select_by_index(np.where(keep)[0])

    # --- trajectory ---
    poses = np.load(os.path.join(OUT, "ego_poses_in_exo.npy"))
    ctr = poses[:, :3, 3]
    traj = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(ctr),
        lines=o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(ctr) - 1)]))
    traj.colors = o3d.utility.Vector3dVector(np.tile([0.3, 0.3, 0.3], (len(ctr) - 1, 1)))

    # --- frustums, arc-length sampled, colored by time ---
    seg = np.linalg.norm(np.diff(ctr, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n_cams = 16
    idxs = np.unique(np.searchsorted(s, np.linspace(0, s[-1], n_cams)).clip(0, len(poses) - 1))
    cmap = matplotlib.colormaps["jet"]
    frustums = [frustum_lineset(poses[i], df=0.38, hf=0.23,
                                color=np.array(cmap(k / (len(idxs) - 1))[:3]))
                for k, i in enumerate(idxs)]
    traj.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 0], (len(ctr) - 1, 1)))

    # --- offscreen render ---
    r = o3d.visualization.rendering.OffscreenRenderer(W_IMG, H_IMG)
    r.scene.set_background([1, 1, 1, 1])
    r.scene.scene.set_sun_light([0.577, -0.577, -0.577], [1, 1, 1], 60000)
    r.scene.scene.enable_sun_light(True)

    mp = o3d.visualization.rendering.MaterialRecord(); mp.shader = "defaultUnlit"; mp.point_size = 2.5
    ml = o3d.visualization.rendering.MaterialRecord(); ml.shader = "unlitLine"; ml.line_width = 4.0
    mlc = o3d.visualization.rendering.MaterialRecord(); mlc.shader = "unlitLine"; mlc.line_width = 7.0
    r.scene.add_geometry("pcd", pcd, mp)
    r.scene.add_geometry("traj", traj, ml)
    for i, f in enumerate(frustums):
        r.scene.add_geometry(f"cam{i}", f, mlc)

    # camera: look at scene centroid from an oblique angle
    bb = pcd.get_axis_aligned_bounding_box()
    center = bb.get_center()
    ext = np.linalg.norm(bb.get_extent())
    eye = center + np.array([0.7, -0.55, -1.0]) * ext * 0.42
    r.setup_camera(60.0, center, eye, np.array([0.0, -1.0, 0.0]))

    img = r.render_to_image()
    out = os.path.join(OUT, "open3d_traj.png")
    o3d.io.write_image(out, img)
    print("saved", out)


if __name__ == "__main__":
    main()
