"""
Preprocessing module for DHB-XR trajectory data.

Provides utilities for preparing trajectories before DHB encoding:
- TrajectoryPreprocessor: Full preprocessing pipeline
- Diagnostics: Trajectory quality analysis
- Cleaning utilities: Smoothing, alignment, zero-motion handling
- Noise-robust smoothing: Savitzky-Golay (positions and SO(3)) with
  arc-length resampling measured on the smoothed curve

Example:
    >>> from dhb_xr.preprocessing import TrajectoryPreprocessor, analyze_trajectory
    >>>
    >>> # Analyze trajectory quality
    >>> diagnostics = analyze_trajectory(positions, quaternions)
    >>> print(f"Detected {diagnostics.num_reversals} reversals")
    >>>
    >>> # Preprocess for encoding
    >>> preprocessor = TrajectoryPreprocessor(align_to_x=True, smooth_reversals=True)
    >>> result = preprocessor.process(positions, quaternions)
    >>> clean_positions, clean_quaternions = result.positions, result.quaternions
"""

from .trajectory_cleaner import (
    TrajectoryPreprocessor,
    ProcessedTrajectory,
    estimate_noise_sigma,
    savgol_smooth_trajectory,
    smooth_and_resample_by_arclength,
)
from .diagnostics import (
    TrajectoryDiagnostics,
    analyze_trajectory,
    detect_reversals,
    detect_zero_motion,
)

__all__ = [
    # Main preprocessor
    "TrajectoryPreprocessor",
    "ProcessedTrajectory",
    # Noise-robust smoothing
    "estimate_noise_sigma",
    "savgol_smooth_trajectory",
    "smooth_and_resample_by_arclength",
    # Diagnostics
    "TrajectoryDiagnostics",
    "analyze_trajectory",
    "detect_reversals",
    "detect_zero_motion",
]
