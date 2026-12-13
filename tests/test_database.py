"""Tests for motion database."""

import json
import os
import tempfile

import numpy as np
import pytest
from dhb_xr.core import geometry as geom
from dhb_xr.database.motion_db import MotionDatabase, HAS_FAISS
from dhb_xr.database.similarity import invariant_distance, soft_dtw_distance


def _make_trajectory(n=30, seed=None):
    """Helper: generate a random trajectory (positions, quaternions)."""
    rng = np.random.default_rng(seed)
    positions = np.cumsum(rng.standard_normal((n, 3)) * 0.01, axis=0)
    quaternions = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
    return positions, quaternions


def test_motion_db_add_retrieve():
    db = MotionDatabase(use_faiss=False)
    n = 30
    for _ in range(3):
        positions = np.cumsum(np.random.randn(n, 3) * 0.01, axis=0)
        quaternions = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
        db.add(positions, quaternions, metadata={"id": _})
    assert len(db.invariants_list) == 3
    query_pos = db.invariants_list[0]
    from dhb_xr.encoder.dhb_dr import encode_dhb_dr
    from dhb_xr.core.types import DHBMethod
    # Build a trajectory from first stored invariants (we need positions/quat for retrieve)
    pos = np.cumsum(np.random.randn(n, 3) * 0.01, axis=0)
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
    results = db.retrieve(pos, quat, k=2)
    assert len(results) == 2
    inv, meta, dist = results[0]
    assert inv.shape[0] == db.invariants_list[0].shape[0]


# --- Bug 1: FAISS retrieval is dead code ---

@pytest.mark.skipif(not HAS_FAISS, reason="faiss not installed")
def test_faiss_retrieve_uses_index():
    """retrieve() with use_faiss=True should query the FAISS index, not brute-force."""
    db = MotionDatabase(use_faiss=True)
    n = 30
    # Add several trajectories with the same length
    seeds = [10, 20, 30, 40, 50]
    for i, s in enumerate(seeds):
        pos, quat = _make_trajectory(n, seed=s)
        db.add(pos, quat, metadata={"id": i})

    assert db.index is not None
    assert db.index.ntotal == len(seeds)

    # Query with one of the stored trajectories; FAISS should return results
    query_pos, query_quat = _make_trajectory(n, seed=10)
    results = db.retrieve(query_pos, query_quat, k=3)
    assert len(results) == 3
    # The closest match should be id=0 (same seed)
    _, meta, dist = results[0]
    assert meta["id"] == 0
    assert dist < results[1][2]  # closest is strictly closer


def test_faiss_retrieve_code_path_is_used():
    """When use_faiss=True and index exists, retrieve() must query the index (not brute-force)."""
    from unittest.mock import MagicMock, patch

    # FAISS ranks by flat L2, so the index is only consulted for the l2 metric.
    db = MotionDatabase(use_faiss=False, retrieval_metric="l2")
    n = 30
    seeds = [10, 20, 30]
    for i, s in enumerate(seeds):
        pos, quat = _make_trajectory(n, seed=s)
        db.add(pos, quat, metadata={"id": i})

    # Simulate having a FAISS index
    db.use_faiss = True
    dim = db.invariants_list[0].flatten().shape[0]
    db.embedding_dim = dim

    mock_index = MagicMock()
    # Return distances and indices for k=2
    mock_index.search.return_value = (
        np.array([[0.0, 1.5]], dtype=np.float32),  # distances
        np.array([[0, 2]], dtype=np.int64),          # indices
    )
    db.index = mock_index

    query_pos, query_quat = _make_trajectory(n, seed=10)
    results = db.retrieve(query_pos, query_quat, k=2)

    # The FAISS index.search MUST have been called
    mock_index.search.assert_called_once()
    assert len(results) == 2
    # Results should come from FAISS indices (0 and 2)
    assert results[0][1] == db.metadata_list[0]
    assert results[1][1] == db.metadata_list[2]


# --- Bug 2: No persistence ---

def test_save_and_load_roundtrip():
    """MotionDatabase.save() then load() should restore invariants and metadata."""
    db = MotionDatabase(use_faiss=False)
    n = 30
    for i in range(3):
        pos, quat = _make_trajectory(n, seed=i + 100)
        db.add(pos, quat, metadata={"id": i, "name": f"traj_{i}"})

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_db")
        db.save(path)

        # Verify files exist
        assert os.path.exists(path + ".npz")
        assert os.path.exists(path + ".json")

        # Load into a new database
        db2 = MotionDatabase.load(path)
        assert len(db2.invariants_list) == 3
        assert len(db2.metadata_list) == 3
        for i in range(3):
            np.testing.assert_array_almost_equal(db.invariants_list[i], db2.invariants_list[i])
            assert db.metadata_list[i] == db2.metadata_list[i]


# --- Bug 3: Soft-DTW gamma parameter ignored ---

def test_soft_dtw_fallback_varies_with_gamma():
    """The fallback DTW implementation should produce different results for different gamma values.

    With hard DTW (gamma ignored), changing gamma has no effect.
    With soft-DTW, larger gamma -> smoother min -> larger distance.
    """
    rng = np.random.default_rng(42)
    U = rng.standard_normal((10, 4))
    V = rng.standard_normal((12, 4))

    d_small_gamma = soft_dtw_distance(U, V, gamma=0.01)
    d_large_gamma = soft_dtw_distance(U, V, gamma=10.0)

    # If gamma were ignored, these would be equal. They must differ.
    assert d_small_gamma != pytest.approx(d_large_gamma, rel=1e-6), \
        "soft_dtw_distance ignores gamma parameter (returns same value for different gammas)"


# --- Bug 4: Variable-length L2 distance ---

def test_invariant_distance_mismatched_lengths():
    """invariant_distance should handle sequences of different lengths via interpolation."""
    rng = np.random.default_rng(99)
    U = rng.standard_normal((20, 8))
    V = rng.standard_normal((30, 8))

    # Currently this would assert-fail. After fix, it should return a finite distance.
    dist = invariant_distance(U, V)
    assert np.isfinite(dist)
    assert dist > 0.0


def test_invariant_distance_equal_lengths_unchanged():
    """invariant_distance with equal-length inputs should work as before."""
    rng = np.random.default_rng(77)
    U = rng.standard_normal((20, 8))
    V = rng.standard_normal((20, 8))

    dist = invariant_distance(U, V)
    # Should match the manual L2 computation
    expected = float(np.sqrt(np.sum((U - V) ** 2)))
    assert dist == pytest.approx(expected, rel=1e-10)


# --- Trajectory-relative initial frames (default) ---------------------------


def _shape_family(n=50):
    """Five distinct synthetic shapes with orientation turning about a changing axis."""
    s = np.linspace(0.0, 1.0, n)
    paths = {
        "line": np.column_stack([s, 0.02 * np.sin(3 * s), 0.01 * s**2]),
        "arc": np.column_stack([0.3 * np.cos(np.pi * s), 0.3 * np.sin(np.pi * s), 0.05 * s]),
        "circle": np.column_stack(
            [0.25 * np.cos(2 * np.pi * s), 0.25 * np.sin(2 * np.pi * s), 0.01 * s]
        ),
        "figure8": np.column_stack(
            [0.3 * np.sin(2 * np.pi * s), 0.15 * np.sin(4 * np.pi * s), 0.05 * s]
        ),
        "helix": np.column_stack(
            [0.2 * np.cos(4 * np.pi * s), 0.2 * np.sin(4 * np.pi * s), 0.3 * s]
        ),
    }
    quats = np.array(
        [geom.axis_angle_to_quat([0.4 * np.sin(3 * v), -0.3 * v, 0.6 * v**2]) for v in s]
    )
    return {name: (positions, quats) for name, positions in paths.items()}


def _random_se3(rng):
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    return geom.axis_angle_to_rot(axis * rng.uniform(0.1, np.pi)), rng.standard_normal(3) * 0.5


def _transform(positions, quats, rotation, translation):
    moved_positions = positions @ rotation.T + translation
    moved_quats = np.array([geom.rot_to_quat(rotation @ geom.quat_to_rot(q)) for q in quats])
    return moved_positions, moved_quats


def test_default_encoding_uses_trajectory_relative_frames():
    positions, quats = _make_trajectory(30, seed=1)
    db = MotionDatabase(use_faiss=False)
    assert db.use_default_initial_frames is False
    db.add(positions, quats)
    assert db.invariants_list[0].shape == (30, 8)

    legacy = MotionDatabase(use_faiss=False, use_default_initial_frames=True)
    legacy.add(positions, quats)
    # Legacy identity-axis encoding pads two leading rows.
    assert legacy.invariants_list[0].shape == (32, 8)


def test_retrieval_rank_is_invariant_to_random_world_transforms():
    rng = np.random.default_rng(42)
    shapes = _shape_family()
    db = MotionDatabase(use_faiss=False)
    for name, (positions, quats) in shapes.items():
        db.add(positions, quats, metadata={"id": name})
    for _ in range(10):
        rotation, translation = _random_se3(rng)
        for name, (positions, quats) in shapes.items():
            reference = [meta["id"] for _, meta, _ in db.retrieve(positions, quats, k=5)]
            moved = _transform(positions, quats, rotation, translation)
            ranked = [meta["id"] for _, meta, _ in db.retrieve(*moved, k=5)]
            assert ranked[0] == name
            assert ranked == reference


def test_save_load_preserves_encoding_mode():
    for flag in (False, True):
        db = MotionDatabase(use_faiss=False, use_default_initial_frames=flag)
        db.add(*_make_trajectory(30, seed=5), metadata={"id": 0})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "db")
            db.save(path)
            restored = MotionDatabase.load(path)
        assert restored.use_default_initial_frames is flag


def test_load_without_encoding_mode_assumes_legacy_default_frames():
    """Databases saved before the mode was persisted were encoded with default frames."""
    db = MotionDatabase(use_faiss=False, use_default_initial_frames=True)
    db.add(*_make_trajectory(30, seed=6), metadata={"id": 0})
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "legacy_db")
        db.save(path)
        with open(path + ".json") as f:
            meta = json.load(f)
        meta.pop("use_default_initial_frames")
        with open(path + ".json", "w") as f:
            json.dump(meta, f)
        restored = MotionDatabase.load(path)
    assert restored.use_default_initial_frames is True
    results = restored.retrieve(*_make_trajectory(30, seed=6), k=1)
    assert results[0][2] < 1e-6
