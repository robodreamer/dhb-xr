"""Tests for persistent FATROP obstacle slots, warm starts, and capped RTI updates.

The first group runs on CPU-only installs (the OCP build is stubbed or only
CasADi is needed). The second group solves real problems with Rockit and
CasADi's FATROP plugin and is skipped when Rockit is not installed.
"""

import numpy as np
import pytest

from dhb_xr.optimization import fatrop_solver
from dhb_xr.optimization.fatrop_solver import FatropTrajectoryGenerator
from dhb_xr.optimization.relational_fatrop import (
    DEFAULT_WARM_START_MU_INIT,
    PersistentRelationalFatropRetargeter,
    SphereObstacle,
    _push_out_of_obstacles,
    _sample_clearance,
    _segment_clearance,
)
from dhb_xr.primitives import RelationalPoseAnchor

IDENTITY_WXYZ = np.array([1.0, 0.0, 0.0, 0.0])


@pytest.fixture
def stub_ocp(monkeypatch):
    """Skip the Rockit/CasADi OCP build so validation runs on CPU-only installs."""
    monkeypatch.setattr(fatrop_solver, "HAS_ROCKIT", True)
    monkeypatch.setattr(FatropTrajectoryGenerator, "_build_ocp", lambda self: None)


def _reference(samples=16):
    phase = np.linspace(0.0, 1.0, samples)
    positions = np.column_stack(
        [0.6 * phase, 0.12 * np.sin(np.pi * phase), 0.05 * (1.0 - np.cos(np.pi * phase))]
    )
    quaternions = np.tile(IDENTITY_WXYZ, (samples, 1))
    return positions, quaternions


def _request(positions, quaternions, anchors=(), goal_shift=(0.0, 0.0, 0.0)):
    return {
        "start_position": positions[0],
        "start_quaternion_wxyz": quaternions[0],
        "goal_position": positions[-1] + np.asarray(goal_shift),
        "goal_quaternion_wxyz": quaternions[-1],
        "relational_anchors": tuple(anchors),
    }


class TestGeneratorValidation:
    def test_defaults_add_no_obstacle_slots(self, stub_ocp):
        generator = FatropTrajectoryGenerator(N=10)
        assert generator.max_obstacles == 0
        assert generator.warm_start_mu_init == pytest.approx(1.0e-6)
        assert generator.feasibility_tol == pytest.approx(1.0e-6)

    @pytest.mark.parametrize("value", [-1, 1.5, True])
    def test_max_obstacles_must_be_a_non_negative_integer(self, stub_ocp, value):
        with pytest.raises(ValueError, match="max_obstacles"):
            FatropTrajectoryGenerator(
                N=10,
                enable_relational_anchors=True,
                compile_repeated_solve=True,
                max_obstacles=value,
            )

    def test_obstacle_slots_require_the_persistent_solver(self, stub_ocp):
        with pytest.raises(ValueError, match="compile_repeated_solve=True"):
            FatropTrajectoryGenerator(N=10, max_obstacles=2)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"warm_start_mu_init": 0.0},
            {"warm_start_mu_init": float("nan")},
            {"feasibility_tol": -1.0},
            {"obstacle_step_limit_scale": 0.5},
        ],
    )
    def test_solver_tuning_values_are_validated(self, stub_ocp, kwargs):
        with pytest.raises(ValueError):
            FatropTrajectoryGenerator(N=10, **kwargs)

    def test_non_compiled_generate_rejects_persistent_only_options(self, stub_ocp):
        generator = FatropTrajectoryGenerator(N=10)
        invariants = np.zeros((10, 4))
        base = {
            "demo_lin_invariants": invariants,
            "demo_ang_invariants": invariants,
            "start_pos": np.zeros(3),
            "start_rot": np.eye(3),
            "goal_pos": np.ones(3),
            "goal_rot": np.eye(3),
        }
        for extra in (
            {"warm_start": True},
            {"max_iter": 2},
            {"warm_start_mu_init": 1.0e-3},
            {"obstacle_centers": np.zeros((1, 3)), "obstacle_radii": np.ones(1)},
        ):
            with pytest.raises(ValueError, match="compile_repeated_solve=True"):
                generator.generate(**base, **extra)

    def test_docstring_states_the_warm_start_limits(self):
        doc = FatropTrajectoryGenerator.__init__.__doc__
        assert "primal only" in doc
        assert "lam_g0" in doc
        assert "max_obstacles" in doc


class TestObstacleSlotValues:
    def _generator(self, stub_ocp, slots=3):
        generator = FatropTrajectoryGenerator(
            N=5,
            enable_relational_anchors=True,
            compile_repeated_solve=True,
            max_obstacles=slots,
        )
        reference = np.column_stack([np.linspace(0.0, 0.4, 5), np.zeros((5, 2))])
        return generator, reference

    def test_unused_slots_are_parked(self, stub_ocp):
        generator, reference = self._generator(stub_ocp)
        values = generator._obstacle_slot_values(None, None, reference, reference[0], reference[-1])
        np.testing.assert_array_equal(values["obstacle_active"], np.zeros((1, 3)))
        assert values["obstacle_step_limit"][0, 0] == fatrop_solver._PARKED_STEP_LIMIT

    def test_active_slots_inflate_radius_by_half_the_step_limit(self, stub_ocp):
        generator, reference = self._generator(stub_ocp)
        values = generator._obstacle_slot_values(
            [[0.2, 0.2, 0.0]], [0.05], reference, reference[0], reference[-1]
        )
        step_limit = 1.5 * 0.1
        np.testing.assert_allclose(values["obstacle_step_limit"], [[step_limit]])
        np.testing.assert_array_equal(values["obstacle_active"], [[1.0, 0.0, 0.0]])
        np.testing.assert_allclose(
            values["obstacle_inv_radius_sq"][0, 0], 1.0 / (0.05 + 0.5 * step_limit) ** 2
        )
        np.testing.assert_allclose(values["obstacle_centers"][:, 0], [0.2, 0.2, 0.0])

    @pytest.mark.parametrize(
        "centers, radii, match",
        [
            (np.zeros((4, 3)), np.ones(4), "persistent slots"),
            (np.zeros((2, 3)), np.ones(1), "same length"),
            ([[0.2, 0.2, 0.0]], [0.0], "finite and positive"),
            ([[np.nan, 0.2, 0.0]], [0.1], "finite"),
            ([[0.2, 0.2, 0.0]], None, "together"),
        ],
    )
    def test_invalid_obstacles_are_rejected(self, stub_ocp, centers, radii, match):
        generator, reference = self._generator(stub_ocp)
        with pytest.raises(ValueError, match=match):
            generator._obstacle_slot_values(centers, radii, reference, reference[0], reference[-1])

    def test_start_must_clear_radius_plus_half_step(self, stub_ocp):
        generator, reference = self._generator(stub_ocp)
        with pytest.raises(ValueError, match="start position"):
            generator._obstacle_slot_values(
                [[0.0, 0.1, 0.0]], [0.05], reference, reference[0], reference[-1]
            )


class TestSelectionPacking:
    def test_selection_index_round_trips_named_values(self):
        ca = pytest.importorskip("casadi")
        a = ca.MX.sym("a", 2, 2)
        b = ca.MX.sym("b", 3)
        target = ca.vertcat(b, ca.vec(a))
        layout_exprs = [("a", a), ("b", b)]
        index = fatrop_solver._selection_index(layout_exprs, target, "test")
        values = {"a": np.array([[1.0, 2.0], [3.0, 4.0]]), "b": np.array([5.0, 6.0, 7.0])}
        packed = fatrop_solver._pack_selection(
            values, [(name, expr.shape) for name, expr in layout_exprs], index
        )
        np.testing.assert_array_equal(packed, [5.0, 6.0, 7.0, 1.0, 3.0, 2.0, 4.0])

    def test_selection_index_rejects_non_selection_maps(self):
        ca = pytest.importorskip("casadi")
        x = ca.MX.sym("x", 2)
        with pytest.raises(RuntimeError, match="plain selection"):
            fatrop_solver._selection_index([("s", x[0] + x[1])], x, "test")

    def test_equality_rows_follow_bounds(self):
        ca = pytest.importorskip("casadi")
        p = ca.MX.sym("p", 2)
        bounds = ca.Function(
            "bounds", [p], [ca.vertcat(p[0], -ca.inf), ca.vertcat(p[0], p[1] * 0.0)]
        )
        flags = fatrop_solver._equality_rows(bounds, (2, 1))
        np.testing.assert_array_equal(flags, [True, False])


class TestRetargeterHelpers:
    def test_sphere_obstacle_validates_and_freezes(self):
        obstacle = SphereObstacle([0.1, 0.2, 0.3], 0.05)
        assert obstacle.radius == pytest.approx(0.05)
        with pytest.raises(ValueError):
            obstacle.center[0] = 1.0
        with pytest.raises(ValueError, match="center"):
            SphereObstacle([0.0, 0.0], 0.1)
        with pytest.raises(ValueError, match="radius"):
            SphereObstacle([0.0, 0.0, 0.0], -0.1)

    def test_segment_clearance_sees_cuts_between_samples(self):
        path = np.array([[-1.0, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 0.0, 0.0]])
        obstacle = SphereObstacle([0.0, 0.0, 0.0], 0.1)
        assert _sample_clearance(path, (obstacle,)) == pytest.approx(0.1)
        assert _segment_clearance(path, (obstacle,)) == pytest.approx(-0.1)
        assert _sample_clearance(path, ()) is None
        assert _segment_clearance(path, ()) is None

    def test_push_out_moves_interior_samples_only(self):
        positions, _ = _reference(16)
        obstacle = SphereObstacle(positions[7], 0.03)
        guess = _push_out_of_obstacles(positions, (obstacle,), (0.03,), 1.5)
        np.testing.assert_array_equal(guess[0], positions[0])
        np.testing.assert_array_equal(guess[-1], positions[-1])
        assert np.min(np.linalg.norm(guess[1:-1] - obstacle.center, axis=1)) >= 1.05 * 0.03

    def test_mode_specific_warm_start_barrier_defaults(self, stub_ocp):
        positions, quaternions = _reference()
        for mode in ("dhb", "cartesian"):
            retargeter = PersistentRelationalFatropRetargeter(
                positions, quaternions, samples=16, regularization=mode
            )
            assert retargeter.generator.warm_start_mu_init == DEFAULT_WARM_START_MU_INIT[mode]
            assert retargeter.max_obstacles == 0

    def test_request_validation_runs_before_solving(self, stub_ocp):
        positions, quaternions = _reference()
        retargeter = PersistentRelationalFatropRetargeter(
            positions, quaternions, samples=16, regularization="dhb", max_obstacles=1
        )
        request = _request(positions, quaternions)
        far = SphereObstacle([5.0, 5.0, 5.0], 0.1)
        with pytest.raises(ValueError, match="persistent"):
            retargeter.generate(**request, obstacles=(far, far))
        with pytest.raises(ValueError, match="start position"):
            retargeter.generate(**request, obstacles=(SphereObstacle(positions[0], 0.01),))
        with pytest.raises(TypeError):
            retargeter.generate(**request, obstacles=((0.0, 0.0, 0.0),))
        anchor = RelationalPoseAnchor(0.5, positions[8], IDENTITY_WXYZ, "mid")
        with pytest.raises(ValueError, match="anchor 'mid'"):
            retargeter.generate(
                **_request(positions, quaternions, (anchor,)),
                obstacles=(SphereObstacle(positions[8], 0.02),),
            )
        with pytest.raises(ValueError, match="previous solve"):
            retargeter.generate(**request, rti_iterations=2)
        with pytest.raises(ValueError, match="positive integer"):
            retargeter.generate(**request, rti_iterations=0)

    def test_constructor_validation(self, stub_ocp):
        positions, quaternions = _reference()
        with pytest.raises(ValueError, match="obstacle_margin"):
            PersistentRelationalFatropRetargeter(
                positions, quaternions, samples=16, regularization="dhb", obstacle_margin=-0.1
            )
        with pytest.raises(ValueError, match="obstacle_seed_mu_inits"):
            PersistentRelationalFatropRetargeter(
                positions,
                quaternions,
                samples=16,
                regularization="dhb",
                obstacle_seed_mu_inits=(0.0,),
            )


# ---------------------------------------------------------------------------
# Real CPU FATROP solves
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fatrop_reference():
    pytest.importorskip("rockit")
    return _reference(16)


@pytest.fixture(scope="module")
def slot_retargeter(fatrop_reference):
    positions, quaternions = fatrop_reference
    return PersistentRelationalFatropRetargeter(
        positions, quaternions, samples=16, regularization="cartesian", max_obstacles=2
    )


def test_parked_slots_match_a_graph_without_slots(fatrop_reference):
    positions, quaternions = fatrop_reference
    anchor = RelationalPoseAnchor(0.5, positions[8] + [0.0, 0.02, 0.0], IDENTITY_WXYZ, "mid")
    request = _request(positions, quaternions, (anchor,), goal_shift=(0.0, 0.02, 0.0))
    for mode in ("dhb", "cartesian"):
        plain = PersistentRelationalFatropRetargeter(
            positions, quaternions, samples=16, regularization=mode
        ).generate(**request)
        parked = PersistentRelationalFatropRetargeter(
            positions, quaternions, samples=16, regularization=mode, max_obstacles=3
        ).generate(**request)
        assert plain["success"] and parked["success"]
        np.testing.assert_allclose(parked["positions"], plain["positions"], atol=1.0e-8)
        assert parked["min_obstacle_clearance_m"] is None


def test_obstacles_move_between_requests_without_rebuilds(fatrop_reference, slot_retargeter):
    positions, quaternions = fatrop_reference
    request = _request(positions, quaternions)
    retargeter = slot_retargeter
    free = retargeter.generate(**request)
    graph = retargeter.generator._repeated
    ocp = retargeter.generator.ocp
    centers = [positions[5], positions[8] + [0.0, 0.01, 0.0], positions[10]]
    for center in centers:
        obstacle = SphereObstacle(center, 0.03)
        before = float(np.min(np.linalg.norm(free["positions"][1:-1] - center, axis=1))) - 0.03
        assert before < 0.0
        result = retargeter.generate(**request, obstacles=(obstacle,))
        assert result["success"], result["solve_attempts"]
        assert result["min_segment_clearance_m"] >= -1.0e-6
        assert result["min_obstacle_clearance_m"] >= result["min_segment_clearance_m"] - 1.0e-12
        assert result["raw_endpoint_error_m"] < 1.0e-6
        assert result["max_constraint_violation"] <= 1.0e-6
        assert result["ocp_build_count"] == 1
        assert result["active_obstacle_count"] == 1
    assert retargeter.generator._repeated is graph
    assert retargeter.generator.ocp is ocp


def test_warm_start_needs_fewer_iterations_than_cold_solves(fatrop_reference):
    positions, quaternions = fatrop_reference
    obstacle = SphereObstacle(positions[7], 0.03)
    cold = PersistentRelationalFatropRetargeter(
        positions, quaternions, samples=16, regularization="dhb", max_obstacles=1
    )
    warm = PersistentRelationalFatropRetargeter(
        positions, quaternions, samples=16, regularization="dhb", max_obstacles=1
    )
    first = _request(positions, quaternions)
    assert warm.generate(**first, obstacles=(obstacle,))["success"]
    cold_iterations = []
    warm_iterations = []
    for step in range(1, 4):
        request = _request(positions, quaternions, goal_shift=(0.0, 0.003 * step, 0.0))
        cold_result = cold.generate(**request, obstacles=(obstacle,))
        warm_result = warm.generate(**request, obstacles=(obstacle,), warm_start=True)
        assert cold_result["success"] and warm_result["success"]
        assert warm_result["warm_started"]
        assert warm_result["solve_strategy"] == "warm"
        assert warm_result["min_segment_clearance_m"] >= -1.0e-6
        assert warm_result["raw_endpoint_error_m"] < 1.0e-6
        cold_iterations.append(cold_result["solver_iterations"])
        warm_iterations.append(warm_result["solver_iterations"])
    assert sum(warm_iterations) < sum(cold_iterations)


def test_fatrop_ignores_passed_dual_multipliers(fatrop_reference):
    """Document the solver limit: CasADi's FATROP plugin does not consume lam_g0."""
    positions, quaternions = fatrop_reference
    retargeter = PersistentRelationalFatropRetargeter(
        positions, quaternions, samples=16, regularization="dhb"
    )
    request = _request(positions, quaternions)
    assert retargeter.generate(**request)["success"]
    generator = retargeter.generator
    stored = {key: value.copy() for key, value in generator._last_solution.items()}
    assert np.any(stored["lam_g"] != 0.0)
    shifted = _request(positions, quaternions, goal_shift=(0.0, 0.01, 0.0))
    with_duals = retargeter.generate(**shifted, warm_start=True)
    generator._last_solution = {"x": stored["x"], "lam_g": np.zeros_like(stored["lam_g"])}
    without_duals = retargeter.generate(**shifted, warm_start=True)
    assert with_duals["solver_iterations"] == without_duals["solver_iterations"]
    np.testing.assert_array_equal(with_duals["positions"], without_duals["positions"])


def test_rti_updates_are_capped_and_flagged(fatrop_reference):
    positions, quaternions = fatrop_reference
    retargeter = PersistentRelationalFatropRetargeter(
        positions, quaternions, samples=16, regularization="dhb", max_obstacles=1
    )
    obstacle = SphereObstacle(positions[7], 0.03)
    assert retargeter.generate(**_request(positions, quaternions), obstacles=(obstacle,))["success"]
    for iterations in (1, 2, 3):
        request = _request(positions, quaternions, goal_shift=(0.0, 0.002 * iterations, 0.0))
        result = retargeter.generate(**request, obstacles=(obstacle,), rti_iterations=iterations)
        assert result["warm_started"]
        assert result["rti_iterations"] == iterations
        assert result["solve_strategy"] == f"rti({iterations})"
        assert len(result["solve_attempts"]) == 1
        assert result["final_solver_iterations"] <= iterations
        if not result["success"]:
            assert result["iteration_cap_reached"] or result["max_constraint_violation"] > 1.0e-6
        assert result["ocp_build_count"] == 1


def test_compiled_and_rockit_paths_solve_the_same_problem(fatrop_reference):
    positions, _ = fatrop_reference
    n = 16
    common = {"N": n, "enable_relational_anchors": True}
    compiled = FatropTrajectoryGenerator(compile_repeated_solve=True, **common)
    direct = FatropTrajectoryGenerator(compile_repeated_solve=False, **common)
    invariants = np.zeros((n, 4))
    invariants[:, 0] = 0.6 / (n - 1)
    start = np.zeros(3)
    goal = np.array([0.6, 0.0, 0.0])
    reference = np.linspace(start, goal, n)
    mask = np.zeros(n)
    mask[8] = 1.0
    anchors = reference.copy()
    anchors[8] += [0.0, 0.03, 0.0]
    kwargs = {
        "demo_lin_invariants": invariants,
        "demo_ang_invariants": np.zeros((n, 4)),
        "start_pos": start,
        "start_rot": np.eye(3),
        "goal_pos": goal,
        "goal_rot": np.eye(3),
        "position_reference": reference,
        "anchor_positions": anchors,
        "anchor_mask": mask,
    }
    a = compiled.generate(**kwargs)
    b = direct.generate(**kwargs)
    assert a["success"] and b["success"]
    np.testing.assert_allclose(a["positions"], b["positions"], atol=1.0e-6)


def test_ipopt_backend_supports_warm_starts(fatrop_reference):
    positions, quaternions = fatrop_reference
    retargeter = PersistentRelationalFatropRetargeter(
        positions,
        quaternions,
        samples=16,
        regularization="cartesian",
        use_fatrop=False,
        max_obstacles=1,
    )
    obstacle = SphereObstacle(positions[7], 0.03)
    first = retargeter.generate(**_request(positions, quaternions), obstacles=(obstacle,))
    second = retargeter.generate(
        **_request(positions, quaternions, goal_shift=(0.0, 0.003, 0.0)),
        obstacles=(obstacle,),
        warm_start=True,
    )
    assert first["success"] and second["success"]
    assert second["solver"] == "ipopt" and second["warm_started"]
    assert second["min_segment_clearance_m"] >= -1.0e-6


def test_failed_warm_solve_falls_back_to_the_cold_strategy(fatrop_reference, monkeypatch):
    positions, quaternions = fatrop_reference
    retargeter = PersistentRelationalFatropRetargeter(
        positions, quaternions, samples=16, regularization="dhb", max_obstacles=1
    )
    obstacle = SphereObstacle(positions[7], 0.03)
    assert retargeter.generate(**_request(positions, quaternions), obstacles=(obstacle,))["success"]
    generator = retargeter.generator
    original = generator.generate

    def failing_warm(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("warm_start") and kwargs.get("warm_start_mu_init") is None:
            result = {**result, "success": False}
        return result

    monkeypatch.setattr(generator, "generate", failing_warm)
    result = retargeter.generate(
        **_request(positions, quaternions, goal_shift=(0.0, 0.003, 0.0)),
        obstacles=(obstacle,),
        warm_start=True,
    )
    strategies = [attempt["strategy"] for attempt in result["solve_attempts"]]
    assert strategies[0] == "warm" and strategies[1].startswith("obstacle_free_seed")
    assert result["success"]
    assert result["solver_iterations"] == sum(a["iterations"] for a in result["solve_attempts"])
