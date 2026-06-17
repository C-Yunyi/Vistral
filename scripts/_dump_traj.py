import sys, numpy as np
sys.path.insert(0, ".")
from warp_as_history_rfm.cross_view_warp import load_ego_calib, get_ego_world_pose
from warp_as_history_rfm.training.exo_ego_data import _se3_inverse_np

TAKE = "/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_01_2"
traj = TAKE + "/trajectory"
H = 384
start, span = 3800, 495          # this test case's window (fs3800, ~30s clip)
ego_calib = load_ego_calib(traj, target_size=H)

frames = np.arange(start, start + span)
Ts = np.stack([get_ego_world_pose(ego_calib, int(f)) for f in frames])  # (N,4,4) world
T_ref = Ts[0]
rel = np.einsum("ij,njk->nik", _se3_inverse_np(T_ref), Ts)              # relative to frame 0
np.save("figures/cam_traj/rel_poses.npy", rel.astype(np.float64))
np.save("figures/cam_traj/frames.npy", frames)
c = rel[:, :3, 3]
print("centers extent:", np.round(c.min(0), 3), "->", np.round(c.max(0), 3))
print("path length:", round(float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()), 3))
