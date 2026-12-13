"""Motion database: storage, similarity, retrieval."""

__all__ = [
    "MotionDatabase",
    "RETRIEVAL_METRICS",
    "invariant_distance",
    "roll_alignment",
    "roll_invariant_distance",
    "soft_dtw_distance",
]

from dhb_xr.database.similarity import (
    invariant_distance,
    roll_alignment,
    roll_invariant_distance,
    soft_dtw_distance,
)

try:
    from dhb_xr.database.motion_db import RETRIEVAL_METRICS, MotionDatabase
except ImportError:
    MotionDatabase = None
    RETRIEVAL_METRICS = ("roll_invariant", "l2")
