import sys, numpy as np
sys.path.insert(0, ".")
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib_for_size, load_ego_calib, get_ego_world_pose)
from warp_as_history_rfm.training.exo_ego_data import _se3_inverse_np

TAKE = "/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_01_2"
traj = TAKE + "/trajectory"
H, W = 384, 640
start, span = 3800, 495
exo_calib = load_exo_calib_for_size(traj, cam_uid="cam02", target_w=W, target_h=H)
ego_calib = load_ego_calib(traj, target_size=H)
T_world_exo = exo_calib.T_world_cam
Tinv_exo = _se3_inverse_np(T_world_exo)

frames = np.arange(start, start + span)
# ego camera pose expressed in the EXO camera frame (same frame as the point cloud)
poses_exo = np.stack([Tinv_exo @ get_ego_world_pose(ego_calib, int(f)) for f in frames])
np.save("figures/cam_traj/ego_poses_in_exo.npy", poses_exo.astype(np.float64))
np.save("figures/cam_traj/frames.npy", frames)
c = poses_exo[:, :3, 3]
print("ego centers in exo frame extent:", np.round(c.min(0), 3), "->", np.round(c.max(0), 3))
