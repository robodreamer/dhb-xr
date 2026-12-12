"""Tests for the scipy-backed batched trajectory optimizer."""

import numpy as np

from dhb_xr.core import geometry as geom
from dhb_xr.optimization.torch_solver import BatchedTrajectoryOptimizer


def _demo(n=40):
    s = np.linspace(0.0, 1.0, n)
    positions = np.column_stack([0.3 * np.cos(np.pi * s), 0.3 * np.sin(np.pi * s), 0.1 * s])
    quats = np.array([geom.axis_angle_to_quat([0.3 * v, -0.2 * v, 0.5 * v**2]) for v in s])
    return positions, quats


def _transform(positions, quats, rotation, translation):
    moved = positions @ rotation.T + translation
    moved_quats = np.array([geom.rot_to_quat(rotation @ geom.quat_to_rot(q)) for q in quats])
    return moved, moved_quats


def _pose(position, quaternion):
    return {"position": position, "quaternion": quaternion}


def test_optimizer_defaults_to_trajectory_relative_frames():
    assert BatchedTrajectoryOptimizer().use_default_initial_frames is False


def test_optimizer_reproduces_rigidly_moved_demo():
    """Adapting to the demo's own endpoints after a rigid move returns the moved demo."""
    positions, quats = _demo()
    optimizer = BatchedTrajectoryOptimizer(device="cpu")
    rng = np.random.default_rng(0)
    init_poses, goal_poses, expected = [], [], []
    for _ in range(2):
        axis = rng.standard_normal(3)
        rotation = geom.axis_angle_to_rot(axis / np.linalg.norm(axis) * rng.uniform(0.2, 3.0))
        moved, moved_quats = _transform(positions, quats, rotation, rng.standard_normal(3))
        init_poses.append(_pose(moved[0], moved_quats[0]))
        goal_poses.append(_pose(moved[-1], moved_quats[-1]))
        expected.append(moved)
    adapted, adapted_quats = optimizer.optimize(
        positions, quats, init_poses, goal_poses, num_steps=10
    )
    assert adapted.shape == (2, len(positions), 3)
    assert adapted_quats.shape == (2, len(positions), 4)
    for b in range(2):
        assert np.abs(adapted[b] - expected[b]).max() < 1e-5


def test_optimizer_legacy_default_frames_opt_in_reaches_goal():
    positions, quats = _demo()
    optimizer = BatchedTrajectoryOptimizer(device="cpu", use_default_initial_frames=True)
    goal = positions[-1] + np.array([0.02, -0.01, 0.03])
    adapted, _ = optimizer.optimize(
        positions,
        quats,
        [_pose(positions[0], quats[0])],
        [_pose(goal, quats[-1])],
        num_steps=50,
    )
    assert adapted.shape == (1, len(positions), 3)
    assert np.linalg.norm(adapted[0, -1] - goal) < 1e-3
