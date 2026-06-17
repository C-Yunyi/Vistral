import sys, numpy as np
sys.path.insert(0, ".")
from warp_as_history_rfm.cross_view_warp import load_ego_calib, project_fisheye_radtan
from warp_as_history_rfm.training.exo_ego_data import _se3_inverse_np

TAKE = "/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_01_2"
H = 384
d = np.load("figures/mesh_fill_warp/exo_cloud_sparse.npz")
P_exo = d["points"].astype(np.float64); C = d["colors"]
T_exo_ego = np.load("figures/mesh_fill_warp/T_exo_ego.npy")
T_ego_exo = _se3_inverse_np(T_exo_ego)

# exo points -> ego camera frame
Ph = np.concatenate([P_exo, np.ones((len(P_exo), 1))], 1)
P_ego = (T_ego_exo @ Ph.T).T[:, :3]

ego_calib = load_ego_calib(TAKE + "/trajectory", target_size=H)
u, v, valid = project_fisheye_radtan(P_ego, ego_calib.intrinsics)
keep = valid & (P_ego[:, 2] > 0.01) & (u >= 0) & (u < H) & (v >= 0) & (v < H)
print(f"warp-contributing points: {int(keep.sum())}/{len(keep)} ({keep.mean()*100:.1f}%)")

np.savez_compressed("figures/cam_traj/ego_warp_points.npz",
                    points=P_ego[keep].astype(np.float32), colors=C[keep])
