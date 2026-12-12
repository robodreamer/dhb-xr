"""Batched trajectory optimizer (scipy/numpy; PyTorch optional for future autodiff)."""

import numpy as np
from typing import List, Dict, Any
from scipy.optimize import minimize

from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.decoder.dhb_dr import decode_dhb_dr
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.core import geometry as geom

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class BatchedTrajectoryOptimizer:
    """
    Optimize invariants so decoded trajectory matches goal pose(s).
    Uses scipy.optimize; device is ignored (numpy backend).

    The demo is encoded with trajectory-relative initial frames by default
    (``use_default_initial_frames=False``). Its natural linear frame is carried to
    each ``init_pose`` by the rotation between the demo's first orientation and
    the init orientation, so adaptation does not depend on the demo's world
    orientation. ``use_default_initial_frames=True`` restores the legacy
    identity-axis encoding and decode.
    """

    def __init__(
        self,
        device: str = "cpu",
        dhb_method: str = "double_reflection",
        use_default_initial_frames: bool = False,
    ):
        self.device = device
        self.dhb_method = DHBMethod.DOUBLE_REFLECTION if dhb_method == "double_reflection" else DHBMethod.ORIGINAL
        self.k = 4 if self.dhb_method == DHBMethod.DOUBLE_REFLECTION else 3
        self.use_default_initial_frames = bool(use_default_initial_frames)

    def optimize(
        self,
        demo_positions: np.ndarray,
        demo_quaternions: np.ndarray,
        init_poses: List[Dict[str, np.ndarray]],
        goal_poses: List[Dict[str, np.ndarray]],
        num_steps: int = 100,
        lr: float = 1e-2,
    ) -> tuple:
        """
        For each batch item: optimize U so decode(U, init_pose) ends at goal_pose.
        Returns (adapted_positions, adapted_quaternions) (B, N', 3), (B, N', 4).
        """
        legacy = self.use_default_initial_frames
        demo_quaternions = np.asarray(demo_quaternions, dtype=np.float64)
        out = encode_dhb_dr(
            demo_positions,
            demo_quaternions,
            method=EncodingMethod.POSITION,
            use_default_initial_frames=legacy,
            dhb_method=self.dhb_method,
        )
        demo_linear_frame = out["linear_frame_initial"][:3, :3]
        angular_frame = out["angular_frame_initial"][:3, :3]
        demo_start_rot = geom.quat_to_rot(demo_quaternions[0])
        U_demo = np.concatenate([
            out["linear_motion_invariants"],
            out["angular_motion_invariants"],
        ], axis=1)
        B = len(init_poses)
        n_inv, total_dim = U_demo.shape[0], U_demo.shape[1]
        pos_list = []
        quat_list = []
        for b in range(B):
            init_pos = np.asarray(init_poses[b]["position"]).reshape(3)
            init_quat = np.asarray(init_poses[b]["quaternion"]).reshape(4)
            goal_pos = np.asarray(goal_poses[b]["position"]).reshape(3)
            goal_quat = np.asarray(goal_poses[b]["quaternion"]).reshape(4)
            if legacy:
                frame_kwargs = {}
            else:
                # Carry the demo's natural linear frame to the new start orientation.
                # The angular frame is built from body-frame rotation increments and
                # is already independent of the world orientation.
                align = geom.quat_to_rot(init_quat) @ demo_start_rot.T
                frame_kwargs = {
                    "initial_linear_frame": align @ demo_linear_frame,
                    "initial_angular_frame": angular_frame,
                }

            def loss(u_flat):
                U = u_flat.reshape(n_inv, total_dim)
                lin, ang = U[:, : self.k], U[:, self.k :]
                decoded = decode_dhb_dr(
                    lin,
                    ang,
                    {"position": init_pos, "quaternion": init_quat},
                    method=EncodingMethod.POSITION,
                    dhb_method=self.dhb_method,
                    drop_padded=legacy,
                    **frame_kwargs,
                )
                pos = decoded["positions"]
                quat = decoded["quaternions"]
                loss_p = np.sum((pos[-1] - goal_pos) ** 2)
                R_diff = geom.quat_to_rot(goal_quat).T @ geom.quat_to_rot(quat[-1])
                rvec = geom.rot_to_axis_angle(R_diff)
                loss_r = np.sum(rvec ** 2)
                return loss_p + loss_r

            res = minimize(loss, U_demo.ravel(), method="L-BFGS-B", options={"maxiter": num_steps})
            U_opt = res.x.reshape(n_inv, total_dim)
            lin, ang = U_opt[:, : self.k], U_opt[:, self.k :]
            decoded = decode_dhb_dr(
                lin,
                ang,
                {"position": init_pos, "quaternion": init_quat},
                method=EncodingMethod.POSITION,
                dhb_method=self.dhb_method,
                drop_padded=legacy,
                **frame_kwargs,
            )
            pos_list.append(decoded["positions"])
            quat_list.append(decoded["quaternions"])
        return np.stack(pos_list), np.stack(quat_list)
