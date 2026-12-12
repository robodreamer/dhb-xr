"""Constraint helpers for trajectory optimization (obstacles, bounds).

These are standalone NumPy callables. They are **not** wired into the FATROP
OCP (``fatrop_solver``), which does not enforce obstacle or bound constraints;
``ConstrainedTrajectoryGenerator.add_sphere_obstacle`` raises
``NotImplementedError`` accordingly.
"""

import numpy as np
from typing import Callable, Optional


def sphere_obstacle_constraint(
    center: np.ndarray,
    radius: float,
) -> Callable[[np.ndarray], float]:
    """Return c(positions) -> per-point squared distance to center minus radius^2.

    Each entry is >= 0 when that point is outside the sphere. This helper is not
    enforced by any solver in this package.
    """
    center = np.asarray(center).reshape(3)

    def c(positions: np.ndarray) -> np.ndarray:
        pos = np.asarray(positions).reshape(-1, 3)
        d2 = np.sum((pos - center) ** 2, axis=1)
        return d2 - radius**2
    return c


def box_bounds_constraint(
    lower: np.ndarray,
    upper: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return c(positions), flattened, with every entry >= 0 when inside the box.

    This helper is not enforced by any solver in this package.
    """
    lower = np.asarray(lower).reshape(3)
    upper = np.asarray(upper).reshape(3)

    def c(positions: np.ndarray) -> np.ndarray:
        pos = np.asarray(positions).reshape(-1, 3)
        return np.concatenate([pos - lower, upper - pos], axis=1).ravel()
    return c
