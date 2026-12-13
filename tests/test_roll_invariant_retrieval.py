"""Roll-invariant retrieval: constant roll-gauge quotient of DHB-DR invariants.

The roll gauge (initial y axis) of trajectory-relative DHB-DR frames is set by
the first few samples. Position noise or a nearly straight start leaves it
poorly determined, which rotates every `(ry, rz)` pair of a query relative to
the stored entry of the same shape. These tests pin down the quotient metric
that removes that single degree of freedom and its retrieval effect.
"""

import json
import os
import tempfile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dhb_xr.core import geometry as geom
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.database import (
    RETRIEVAL_METRICS,
    MotionDatabase,
    invariant_distance,
    roll_alignment,
    roll_invariant_distance,
)
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.preprocessing import smooth_and_resample_by_arclength
from dhb_xr.primitives import (
    ActionTiming,
    ContactMode,
    EndEffectorCommand,
    EndEffectorCommandType,
    EvidenceLevel,
    MotionPath,
    PrimitiveCandidate,
    PrimitiveEvidence,
    PrimitiveFamily,
    PrimitiveMemory,
    ScheduledEndEffectorAction,
)


def _shape_family(n=60):
    s = np.linspace(0.0, 1.0, n)
    paths = {
        "line": np.c_[s, 0.02 * np.sin(3 * s), 0.01 * s**2],
        "arc": np.c_[0.3 * np.cos(np.pi * s), 0.3 * np.sin(np.pi * s), 0.05 * s],
        "circle": np.c_[0.25 * np.cos(2 * np.pi * s), 0.25 * np.sin(2 * np.pi * s), 0.01 * s],
        "figure8": np.c_[0.3 * np.sin(2 * np.pi * s), 0.15 * np.sin(4 * np.pi * s), 0.05 * s],
        "helix": np.c_[0.2 * np.cos(4 * np.pi * s), 0.2 * np.sin(4 * np.pi * s), 0.3 * s],
        "s_curve": np.c_[0.5 * s, 0.1 * np.sin(2 * np.pi * s), 0.02 * s**3],
        "wave3d": np.c_[0.4 * s, 0.1 * np.sin(2 * np.pi * s), 0.05 * np.sin(4 * np.pi * s)],
        "lift_place": np.c_[0.4 * s, 0.02 * s, 0.15 * np.sin(np.pi * s)],
        "spiral_in": np.c_[
            (0.3 - 0.2 * s) * np.cos(3 * np.pi * s),
            (0.3 - 0.2 * s) * np.sin(3 * np.pi * s),
            0.02 * s,
        ],
        "zigzag": np.c_[0.5 * s, 0.06 * np.sin(6 * np.pi * s), 0.01 * s],
        "hook": np.c_[0.4 * s - 0.2 * s**3, 0.25 * s**2, 0.05 * s],
        "corkscrew": np.c_[0.5 * s, 0.05 * np.cos(6 * np.pi * s), 0.05 * np.sin(6 * np.pi * s)],
    }
    quats = np.array(
        [geom.axis_angle_to_quat([0.4 * np.sin(3 * v), -0.3 * v, 0.6 * v**2]) for v in s]
    )
    return {name: (p, quats) for name, p in paths.items()}


def _transform(positions, quats, rotation, translation):
    moved = positions @ rotation.T + translation
    moved_q = np.array([geom.rot_to_quat(rotation @ geom.quat_to_rot(q)) for q in quats])
    return moved, moved_q


def _encode(positions, quats, **kwargs):
    out = encode_dhb_dr(
        positions,
        quats,
        method=EncodingMethod.POSITION,
        use_default_initial_frames=False,
        dhb_method=DHBMethod.DOUBLE_REFLECTION,
        **kwargs,
    )
    return np.concatenate(
        [out["linear_motion_invariants"], out["angular_motion_invariants"]], axis=1
    )


def _roll_block(u, phis):
    """Apply R_rel -> Rx(-phi) R_rel Rx(phi) to every row of each 4-column block."""
    v = np.array(u, dtype=np.float64, copy=True)
    for b, phi in enumerate(phis):
        start = 4 * b
        rx = Rotation.from_rotvec([phi, 0.0, 0.0])
        rel = Rotation.from_euler("xyz", v[:, start + 1 : start + 4])
        v[:, start + 1 : start + 4] = (rx.inv() * rel * rx).as_euler("xyz")
    return v


def _smooth(positions, quats):
    p, q, _ = smooth_and_resample_by_arclength(
        positions, quats, num_samples=len(positions), window=15
    )
    return p, q


# ---------------------------------------------------------------- distance


def test_roll_invariant_distance_is_zero_for_identical_and_symmetric():
    shapes = _shape_family()
    u = _encode(*shapes["helix"])
    v = _encode(*shapes["figure8"])
    assert roll_invariant_distance(u, u) == pytest.approx(0.0, abs=1e-12)
    assert roll_invariant_distance(u, v) == pytest.approx(roll_invariant_distance(v, u), rel=1e-12)
    assert roll_invariant_distance(u, v) > 0.1


def test_roll_invariant_distance_ignores_constant_roll_per_block():
    u = _encode(*_shape_family()["corkscrew"])
    v = _roll_block(u, [0.9, -2.1])
    assert invariant_distance(u, v) > 0.5
    assert roll_invariant_distance(u, v) < 1e-6
    # v's (ry, rz) were turned by -phi; turning them back by +phi recovers u.
    np.testing.assert_allclose(roll_alignment(u, v), [0.9, -2.1], atol=1e-9)
    np.testing.assert_allclose(roll_alignment(v, u), [-0.9, 2.1], atol=1e-9)


def test_roll_invariant_distance_never_exceeds_l2_in_rotvec_units():
    """phi = 0 is a candidate, so the quotient distance is a lower bound of the rotvec L2."""
    shapes = _shape_family()
    names = list(shapes)
    for a, b in zip(names, names[1:]):
        u, v = _encode(*shapes[a]), _encode(*shapes[b])
        diff = []
        for start in (0, 4):
            ru = Rotation.from_euler("xyz", u[:, start + 1 : start + 4]).as_rotvec()
            rv = Rotation.from_euler("xyz", v[:, start + 1 : start + 4]).as_rotvec()
            diff += [u[:, start] - v[:, start], *(ru - rv).T]
        l2_rotvec = float(np.sqrt(sum(np.sum(d**2) for d in diff)))
        assert roll_invariant_distance(u, v) <= l2_rotvec + 1e-12


def test_encoder_roll_gauge_change_is_a_constant_block_roll():
    """A rotated initial gauge only rolls the linear block; the quotient removes it exactly."""
    positions, quats = _shape_family()["wave3d"]
    u = _encode(positions, quats)
    first = positions[1] - positions[0]
    x = first / np.linalg.norm(first)
    base = encode_dhb_dr(
        positions, quats, method=EncodingMethod.POSITION, use_default_initial_frames=False
    )["linear_frame_initial"][:3, :3]
    assert np.allclose(base[:, 0], x)
    for phi in (0.3, 1.7, -2.6):
        rolled = base @ geom.axis_angle_to_rot([phi, 0.0, 0.0])
        v = _encode(positions, quats, initial_linear_frame=rolled)
        assert invariant_distance(u, v) > 1e-2
        assert roll_invariant_distance(u, v) < 1e-6
        assert roll_alignment(u, v)[1] == pytest.approx(0.0, abs=1e-9)


def test_roll_invariant_distance_handles_different_lengths_and_no_bend():
    shapes = _shape_family()
    u = _encode(*shapes["arc"])
    v = _encode(*_smooth_resample(shapes["arc"], 45))
    assert roll_invariant_distance(u, v) < 0.5 * invariant_distance(u, _encode(*shapes["helix"]))
    straight = np.zeros((10, 8))
    straight[:, 0] = 0.01
    assert roll_invariant_distance(straight, straight) == 0.0
    np.testing.assert_array_equal(roll_alignment(straight, straight), [0.0, 0.0])


def _smooth_resample(shape, samples):
    p, q, _ = smooth_and_resample_by_arclength(shape[0], shape[1], num_samples=samples, window=5)
    return p, q


@pytest.mark.parametrize("bad", [np.zeros((5, 3)), np.zeros((5, 6)), np.zeros(8)])
def test_roll_invariant_distance_rejects_non_dr_shapes(bad):
    good = np.zeros((5, bad.shape[-1] if bad.ndim == 2 else 8))
    with pytest.raises(ValueError):
        roll_invariant_distance(bad, good)


# ---------------------------------------------------------------- MotionDatabase


def test_motion_database_metric_defaults_and_validation():
    assert RETRIEVAL_METRICS == ("roll_invariant", "l2")
    assert MotionDatabase().retrieval_metric == "roll_invariant"
    assert MotionDatabase(use_faiss=True).retrieval_metric == "l2"
    assert MotionDatabase(dhb_method="original").retrieval_metric == "l2"
    assert MotionDatabase(retrieval_metric="l2").retrieval_metric == "l2"
    with pytest.raises(ValueError):
        MotionDatabase(retrieval_metric="cosine")
    with pytest.raises(ValueError):
        MotionDatabase(dhb_method="original", retrieval_metric="roll_invariant")
    with pytest.raises(ValueError):
        MotionDatabase(use_default_initial_frames=True, initial_frame_method="svd")


def test_motion_database_svd_initial_frames_are_forwarded():
    positions, quats = _shape_family()["line"]
    db = MotionDatabase(initial_frame_method="svd")
    db.add(positions, quats, metadata={"id": "line"})
    expected = _encode(positions, quats, initial_frame_method="svd").astype(np.float32)
    np.testing.assert_array_equal(db.invariants_list[0], expected)


def _noisy_rotated_top1(metric, seeds, sigma=0.002, trials=5, **db_kwargs):
    shapes = _shape_family()
    db = MotionDatabase(use_faiss=False, retrieval_metric=metric, **db_kwargs)
    for name, (p, q) in shapes.items():
        db.add(*_smooth(p, q), metadata={"id": name})
    hits = total = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for _ in range(trials):
            rotation = Rotation.random(random_state=rng).as_matrix()
            translation = rng.normal(0.0, 0.5, 3)
            for name, (p, q) in shapes.items():
                mp, mq = _transform(p, q, rotation, translation)
                mp = mp + rng.normal(0.0, sigma, mp.shape)
                got = db.retrieve(*_smooth(mp, mq), k=1)[0][1]["id"]
                hits += got == name
                total += 1
    return hits / total


def test_noisy_rotated_retrieval_clears_target_at_2mm():
    """Quantitative gate: >= 95% top-1 at sigma = 2 mm after smoothing (12 classes)."""
    assert _noisy_rotated_top1("roll_invariant", seeds=(3, 4)) >= 0.95


def test_clean_rotated_retrieval_rank_is_unchanged_under_roll_metric():
    rng = np.random.default_rng(11)
    shapes = _shape_family()
    db = MotionDatabase(use_faiss=False)
    for name, (p, q) in shapes.items():
        db.add(p, q, metadata={"id": name})
    for _ in range(5):
        rotation = Rotation.random(random_state=rng).as_matrix()
        translation = rng.normal(0.0, 0.5, 3)
        for name, (p, q) in shapes.items():
            reference = [m["id"] for _, m, _ in db.retrieve(p, q, k=5)]
            ranked = [
                m["id"] for _, m, _ in db.retrieve(*_transform(p, q, rotation, translation), k=5)
            ]
            assert ranked[0] == name
            assert ranked == reference


def test_roll_metric_does_not_query_faiss_index():
    from unittest.mock import MagicMock

    shapes = _shape_family()
    db = MotionDatabase(use_faiss=False)
    for name, (p, q) in shapes.items():
        db.add(p, q, metadata={"id": name})
    db.use_faiss = True
    db.embedding_dim = db.invariants_list[0].size
    db.index = MagicMock()
    assert db.retrieve(*shapes["arc"], k=1)[0][1]["id"] == "arc"
    db.index.search.assert_not_called()


def test_motion_database_save_load_persists_metric_and_legacy_files_stay_l2():
    shapes = _shape_family()
    for metric in RETRIEVAL_METRICS:
        db = MotionDatabase(retrieval_metric=metric, initial_frame_method="svd")
        for name, (p, q) in shapes.items():
            db.add(p, q, metadata={"id": name})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "db")
            db.save(path)
            restored = MotionDatabase.load(path)
            assert restored.retrieval_metric == metric
            assert restored.initial_frame_method == "svd"
            with open(path + ".json") as f:
                meta = json.load(f)
            meta.pop("retrieval_metric")
            meta.pop("initial_frame_method")
            with open(path + ".json", "w") as f:
                json.dump(meta, f)
            legacy = MotionDatabase.load(path)
            override = MotionDatabase.load(path, retrieval_metric="roll_invariant")
        assert legacy.retrieval_metric == "l2"
        assert legacy.initial_frame_method == "difference"
        assert override.retrieval_metric == "roll_invariant"
        for loaded in (legacy, override):
            for a, b in zip(loaded.invariants_list, db.invariants_list):
                np.testing.assert_array_equal(a, b)


def test_legacy_l2_metric_reproduces_previous_ranking_exactly():
    shapes = _shape_family()
    db = MotionDatabase(retrieval_metric="l2")
    for name, (p, q) in shapes.items():
        db.add(p, q, metadata={"id": name})
    query = _encode(*shapes["hook"])
    expected = sorted(
        (invariant_distance(query, u), m["id"])
        for u, m in zip(db.invariants_list, db.metadata_list)
    )
    got = db.retrieve(*shapes["hook"], k=len(shapes))
    assert [m["id"] for _, m, _ in got] == [name for _, name in expected]
    np.testing.assert_allclose([d for _, _, d in got], [d for d, _ in expected], rtol=1e-12)


# ---------------------------------------------------------------- PrimitiveMemory


def _candidate(name, positions, quats):
    return PrimitiveCandidate(
        primitive_id=name,
        family=PrimitiveFamily.DHB_MEMORY,
        evidence=PrimitiveEvidence(
            EvidenceLevel.PLANNED, "synthetic-test", source_revision="abc123", license_id="MIT"
        ),
        motion=MotionPath(positions, quats, np.linspace(0.0, 1.0, len(positions))),
        end_effector_actions=(
            ScheduledEndEffectorAction(
                EndEffectorCommand(EndEffectorCommandType.RELEASE), ActionTiming.AFTER_MOTION
            ),
        ),
        contact_mode=ContactMode.FREE_SPACE,
    )


def test_primitive_memory_metric_defaults_and_noisy_retrieval():
    with pytest.raises(ValueError):
        PrimitiveMemory(retrieval_metric="cosine")
    shapes = _shape_family()
    memories = {m: PrimitiveMemory(retrieval_metric=m) for m in (None, "l2")}
    assert memories[None].retrieval_metric == "roll_invariant"
    for memory in memories.values():
        for name, (p, q) in shapes.items():
            memory.add(_candidate(name, *_smooth(p, q)), entry_id=name)
    rng = np.random.default_rng(3)
    hits = total = 0
    for _ in range(5):
        rotation = Rotation.random(random_state=rng).as_matrix()
        translation = rng.normal(0.0, 0.5, 3)
        for name, (p, q) in shapes.items():
            mp, mq = _transform(p, q, rotation, translation)
            mp = mp + rng.normal(0.0, 0.002, mp.shape)
            query = _candidate("query", *_smooth(mp, mq))
            match = memories[None].retrieve(query, k=1)[0]
            hits += match.record.entry_id == name
            total += 1
            assert (
                match.geometric_distance
                <= memories["l2"].retrieve(query, k=12)[-1].geometric_distance
            )
    assert hits / total >= 0.95


def test_primitive_memory_save_load_metric_and_legacy_payload(tmp_path):
    p, q = _shape_family()["arc"]
    memory = PrimitiveMemory()
    memory.add(_candidate("arc", p, q), entry_id="arc")
    path = tmp_path / "memory.json"
    memory.save(path)
    assert PrimitiveMemory.load(path).retrieval_metric == "roll_invariant"
    payload = json.loads(path.read_text())
    assert payload["retrieval_metric"] == "roll_invariant"
    payload.pop("retrieval_metric")
    path.write_text(json.dumps(payload))
    legacy = PrimitiveMemory.load(path)
    assert legacy.retrieval_metric == "l2"
    assert (
        PrimitiveMemory.load(path, retrieval_metric="roll_invariant").retrieval_metric
        == "roll_invariant"
    )
    np.testing.assert_array_equal(legacy.get("arc").invariants, memory.get("arc").invariants)


def test_vectorized_euler_to_rotvec_matches_scipy():
    from dhb_xr.database.similarity import _euler_xyz_to_rotvec

    rng = np.random.default_rng(0)
    angles = np.r_[
        rng.uniform(-np.pi, np.pi, (5000, 3)),
        rng.normal(0.0, 1e-7, (200, 3)),
        np.zeros((3, 3)),
    ]
    ours = Rotation.from_rotvec(_euler_xyz_to_rotvec(angles))
    ref = Rotation.from_euler("xyz", angles)
    assert (ours.inv() * ref).magnitude().max() < 1e-12


def test_cached_retrieval_distances_match_standalone_distance():
    shapes = _shape_family()
    db = MotionDatabase()
    for name, (p, q) in shapes.items():
        db.add(p, q, metadata={"id": name})
    query_p, query_q = shapes["figure8"]
    query = db._encode(query_p, query_q)
    for _ in range(2):  # second pass hits the feature cache
        got = {m["id"]: d for _, m, d in db.retrieve(query_p, query_q, k=len(shapes))}
        for stored, meta in zip(db.invariants_list, db.metadata_list):
            assert got[meta["id"]] == pytest.approx(
                roll_invariant_distance(query, stored), abs=1e-12
            )
    # Replacing a stored array invalidates its cached features.
    db.invariants_list[0] = db.invariants_list[1].copy()
    first = db.retrieve(query_p, query_q, k=len(shapes))
    dists = {m["id"]: d for _, m, d in first}
    assert dists["line"] == pytest.approx(dists["arc"], abs=1e-12)
    # A stored entry of a different length uses the interpolating path.
    shorter = smooth_and_resample_by_arclength(query_p, query_q, num_samples=45, window=5)
    db.add(shorter[0], shorter[1], metadata={"id": "figure8_45"})
    ranked = [m["id"] for _, m, _ in db.retrieve(query_p, query_q, k=2)]
    assert ranked == ["figure8", "figure8_45"]
