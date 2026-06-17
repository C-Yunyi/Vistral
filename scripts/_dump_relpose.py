import sys, numpy as np
sys.path.insert(0, ".")
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib_for_size, load_ego_calib, get_ego_world_pose)
from warp_as_history_rfm.training.exo_ego_data import _se3_inverse_np

TAKE = "/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_01_2"
traj = TAKE + "/trajectory"
H, W = 384, 640
frame = 3800
exo_calib = load_exo_calib_for_size(traj, cam_uid="cam02", target_w=W, target_h=H)
ego_calib = load_ego_calib(traj, target_size=H)
T_world_exo = exo_calib.T_world_cam
T_world_ego = get_ego_world_pose(ego_calib, frame)
T_ego_exo = _se3_inverse_np(T_world_ego) @ T_world_exo
T_exo_ego = _se3_inverse_np(T_ego_exo)   # ego camera pose expressed in exo frame
# ego pinhole-ish fov from ego intrinsics (fisheye); approximate half-fov for frustum
np.save("figures/mesh_fill_warp/T_exo_ego.npy", T_exo_ego.astype(np.float64))
print("T_exo_ego=\n", np.round(T_exo_ego, 3))
print("ego center in exo frame:", np.round(T_exo_ego[:3, 3], 3))
