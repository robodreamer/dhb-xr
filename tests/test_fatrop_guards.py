"""CPU-only API guard tests for the FATROP generator.

These tests do not need Rockit or FATROP: the OCP build is stubbed out so only
argument validation and the explicit not-implemented guards are exercised. One
extra test runs against the real OCP when Rockit is installed.
"""

import inspect

import numpy as np
import pytest

from dhb_xr.optimization import fatrop_solver
from dhb_xr.optimization.constraints import box_bounds_constraint, sphere_obstacle_constraint
from dhb_xr.optimization.fatrop_solver import (
    ConstrainedTrajectoryGenerator,
    FatropTrajectoryGenerator,
)
from dhb_xr.optimization.relational_fatrop import PersistentRelationalFatropRetargeter


@pytest.fixture
def stub_ocp(monkeypatch):
    """Skip the Rockit/CasADi OCP build so guards run on CPU-only installs."""
    monkeypatch.setattr(fatrop_solver, "HAS_ROCKIT", True)
    monkeypatch.setattr(FatropTrajectoryGenerator, "_build_ocp", lambda self: None)


class TestSmoothnessGuard:
    def test_default_is_zero_and_constructs_cleanly(self, stub_ocp, recwarn):
        default = inspect.signature(FatropTrajectoryGenerator.__init__).parameters["w_smoothness"]
        assert default.default == 0.0
        generator = FatropTrajectoryGenerator(N=10)
        assert generator.w_smoothness == 0.0
        assert len(recwarn) == 0

    def test_explicit_zero_is_accepted(self, stub_ocp):
        assert FatropTrajectoryGenerator(N=10, w_smoothness=0.0).w_smoothness == 0.0

    @pytest.mark.parametrize("value", [0.01, 1.0, -0.5, float("nan")])
    def test_nonzero_raises_not_implemented(self, stub_ocp, value):
        with pytest.raises(NotImplementedError, match="w_smoothness is not implemented"):
            FatropTrajectoryGenerator(N=10, w_smoothness=value)

    def test_constrained_generator_inherits_guard(self, stub_ocp):
        with pytest.raises(NotImplementedError, match="w_smoothness"):
            ConstrainedTrajectoryGenerator(N=10, w_smoothness=0.01)


class TestCompiledSolveGuard:
    def test_compile_without_anchors_raises_value_error(self, stub_ocp):
        with pytest.raises(ValueError, match="requires relational anchors"):
            FatropTrajectoryGenerator(N=10, compile_repeated_solve=True)

    def test_compile_with_anchors_is_accepted(self, stub_ocp):
        generator = FatropTrajectoryGenerator(
            N=10, enable_relational_anchors=True, compile_repeated_solve=True
        )
        assert generator.compile_repeated_solve
        assert generator.enable_relational_anchors

    def test_anchors_without_compile_is_accepted(self, stub_ocp):
        generator = FatropTrajectoryGenerator(N=10, enable_relational_anchors=True)
        assert not generator.compile_repeated_solve

    def test_docstring_documents_primal_only_warm_start(self):
        doc = FatropTrajectoryGenerator.__init__.__doc__
        assert "primal only" in doc
        assert "enable_relational_anchors=True" in doc


class TestObstacleGuard:
    def test_add_sphere_obstacle_raises_and_leaves_state_unchanged(self, stub_ocp):
        generator = ConstrainedTrajectoryGenerator(N=10)
        with pytest.raises(NotImplementedError, match="Obstacle constraints are not implemented"):
            generator.add_sphere_obstacle(center=[0.5, 0.0, 0.0], radius=0.1)
        assert generator.obstacles == []

    def test_rebuild_with_obstacles_raises(self, stub_ocp):
        generator = ConstrainedTrajectoryGenerator(N=10)
        with pytest.raises(NotImplementedError, match="silently ignored"):
            generator._rebuild_with_obstacles()

    def test_constructor_and_clear_obstacles_still_work(self, stub_ocp):
        generator = ConstrainedTrajectoryGenerator(N=10)
        assert generator.obstacles == []
        generator.clear_obstacles()
        assert generator.obstacles == []
        assert isinstance(generator, FatropTrajectoryGenerator)


class TestRelationalRetargeterDefaults:
    def test_construction_does_not_trip_guards(self, stub_ocp, recwarn):
        n = 20
        t = np.linspace(0.0, 1.0, n)
        positions = np.column_stack([t, 0.1 * np.sin(2.0 * np.pi * t), np.zeros(n)])
        quaternions = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
        retargeter = PersistentRelationalFatropRetargeter(
            positions, quaternions, samples=16, regularization="dhb"
        )
        generator = retargeter.generator
        assert generator.enable_relational_anchors
        assert generator.compile_repeated_solve
        assert generator.w_smoothness == 0.0
        assert len(recwarn) == 0


class TestConstraintHelpers:
    def test_sphere_constraint_sign(self):
        c = sphere_obstacle_constraint([0.0, 0.0, 0.0], 1.0)
        values = c(np.array([[2.0, 0.0, 0.0], [0.5, 0.0, 0.0]]))
        assert values[0] > 0.0 > values[1]

    def test_box_constraint_inside_is_nonnegative(self):
        c = box_bounds_constraint([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        assert np.all(c(np.array([[0.5, 0.5, 0.5]])) >= 0.0)
        assert np.any(c(np.array([[1.5, 0.5, 0.5]])) < 0.0)


@pytest.mark.skipif(not fatrop_solver.HAS_ROCKIT, reason="rockit not installed")
class TestRealOcpGuards:
    def test_default_ipopt_generator_builds_and_obstacle_raises(self):
        generator = ConstrainedTrajectoryGenerator(N=10, use_fatrop=False)
        assert generator.w_smoothness == 0.0
        with pytest.raises(NotImplementedError):
            generator.add_sphere_obstacle(center=[0.1, 0.0, 0.0], radius=0.05)
        assert generator.obstacles == []

    def test_real_ocp_rejects_nonzero_smoothness(self):
        with pytest.raises(NotImplementedError):
            FatropTrajectoryGenerator(N=10, use_fatrop=False, w_smoothness=0.01)
