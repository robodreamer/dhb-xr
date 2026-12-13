"""Motion database: store trajectories and invariants, similarity search."""

import json
import numpy as np
from typing import List, Dict, Any, Optional

from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.core.types import DHBMethod, EncodingMethod
from dhb_xr.database.similarity import (
    _roll_invariant_distances,
    invariant_distance,
    soft_dtw_distance,
)

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

RETRIEVAL_METRICS = ("roll_invariant", "l2")
"""Supported ``retrieval_metric`` values for ``MotionDatabase`` and ``PrimitiveMemory``."""


def resolve_retrieval_metric(
    retrieval_metric: Optional[str],
    *,
    double_reflection: bool = True,
    use_faiss: bool = False,
) -> str:
    """Validate ``retrieval_metric`` or pick the default.

    ``None`` selects ``"roll_invariant"`` for DHB-DR encodings and ``"l2"`` when the
    encoding is the original DHB (no roll block) or a FAISS index was requested
    (FAISS ranks by flat L2 only).
    """
    if retrieval_metric is None:
        return "roll_invariant" if double_reflection and not use_faiss else "l2"
    metric = str(retrieval_metric)
    if metric not in RETRIEVAL_METRICS:
        raise ValueError(
            f"retrieval_metric must be one of {RETRIEVAL_METRICS}, got {retrieval_metric!r}"
        )
    if metric == "roll_invariant" and not double_reflection:
        raise ValueError("retrieval_metric='roll_invariant' requires double-reflection invariants")
    return metric


class MotionDatabase:
    """
    Store trajectories as invariants; optional FAISS index for fast retrieval.
    add(trajectory, metadata) -> encode and store
    retrieve(query_trajectory, k) -> top-k similar (by invariant distance or DTW).

    By default trajectories are encoded with trajectory-relative initial frames
    (``use_default_initial_frames=False``), so every stored invariant, including
    the first linear row, is unchanged by a rigid world transform of the
    trajectory. Pass ``use_default_initial_frames=True`` to reproduce the legacy
    identity-axis encoding (which leaks world orientation into the invariants).

    Ranking uses ``retrieval_metric``:

    - ``"roll_invariant"`` (default for double-reflection without FAISS):
      :func:`dhb_xr.database.similarity.roll_invariant_distance`, the L2
      distance minimized over the roll gauge of the transported frames. That
      gauge is set by the first few samples and is poorly determined on nearly
      straight starts or noisy data, so factoring it out makes rank robust to
      position noise. Stored invariants are unchanged; only the ranking
      distance differs.
    - ``"l2"``: the legacy flat L2 distance on the stored invariants
      (:func:`dhb_xr.database.similarity.invariant_distance`). This is the
      only metric a FAISS index can serve, so it is the default when
      ``use_faiss=True`` or for the original DHB method.

    ``initial_frame_method`` is forwarded to :func:`encode_dhb_dr` (``"difference"``
    by default, or ``"svd"`` for a gauge fitted over the first samples; ``"svd"``
    requires ``use_default_initial_frames=False``).
    """

    def __init__(
        self,
        dhb_method: str = "double_reflection",
        use_faiss: bool = False,
        use_default_initial_frames: bool = False,
        retrieval_metric: Optional[str] = None,
        initial_frame_method: str = "difference",
    ):
        self.dhb_method = DHBMethod.DOUBLE_REFLECTION if dhb_method == "double_reflection" else DHBMethod.ORIGINAL
        self.use_default_initial_frames = bool(use_default_initial_frames)
        self.k_inv = 4 if self.dhb_method == DHBMethod.DOUBLE_REFLECTION else 3
        self.use_faiss = use_faiss and HAS_FAISS
        self.retrieval_metric = resolve_retrieval_metric(
            retrieval_metric,
            double_reflection=self.dhb_method == DHBMethod.DOUBLE_REFLECTION,
            use_faiss=bool(use_faiss),
        )
        if initial_frame_method != "difference" and self.use_default_initial_frames:
            raise ValueError(
                "initial_frame_method other than 'difference' requires "
                "use_default_initial_frames=False"
            )
        self.initial_frame_method = str(initial_frame_method)
        self.invariants_list: List[np.ndarray] = []
        self.metadata_list: List[Dict[str, Any]] = []
        self.index: Optional[Any] = None
        self.embedding_dim: Optional[int] = None
        self._roll_cache: Dict[int, Any] = {}

    def add(
        self,
        positions: np.ndarray,
        quaternions: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        U = self._encode(positions, quaternions)
        self.invariants_list.append(U.astype(np.float32))
        self.metadata_list.append(metadata or {})
        if self.use_faiss and U.size > 0:
            flat = U.flatten()
            if self.embedding_dim is None:
                self.embedding_dim = flat.shape[0]
                self.index = faiss.IndexFlatL2(self.embedding_dim)
            emb = flat.reshape(1, -1).astype(np.float32)
            if emb.shape[1] == self.embedding_dim:
                self.index.add(emb)

    def _encode(self, positions: np.ndarray, quaternions: np.ndarray) -> np.ndarray:
        kwargs: Dict[str, Any] = {}
        if self.initial_frame_method != "difference":
            kwargs["initial_frame_method"] = self.initial_frame_method
        out = encode_dhb_dr(
            positions,
            quaternions,
            method=EncodingMethod.POSITION,
            use_default_initial_frames=self.use_default_initial_frames,
            dhb_method=self.dhb_method,
            **kwargs,
        )
        return np.concatenate(
            [
                out["linear_motion_invariants"],
                out["angular_motion_invariants"],
            ],
            axis=1,
        )

    def retrieve(
        self,
        query_positions: np.ndarray,
        query_quaternions: np.ndarray,
        k: int = 10,
        use_dtw: bool = False,
    ) -> List[tuple]:
        U_q = self._encode(query_positions, query_quaternions)
        if use_dtw:
            dists = [soft_dtw_distance(U_q, U) for U in self.invariants_list]
            idx = np.argsort(dists)[:k]
            return [(self.invariants_list[i], self.metadata_list[i], dists[i]) for i in idx]

        if self.retrieval_metric == "roll_invariant":
            dists = _roll_invariant_distances(
                U_q, self.invariants_list, self._roll_cache, list(range(len(self.invariants_list)))
            )
            idx = np.argsort(dists, kind="stable")[:k]
            return [(self.invariants_list[i], self.metadata_list[i], dists[i]) for i in idx]

        # Use FAISS index when available and embeddings match
        if self.use_faiss and self.index is not None and self.embedding_dim is not None:
            flat = U_q.flatten().astype(np.float32)
            if flat.shape[0] == self.embedding_dim:
                q_emb = flat.reshape(1, -1)
                k_actual = min(k, len(self.invariants_list))
                distances, indices = self.index.search(q_emb, k_actual)
                return [
                    (self.invariants_list[indices[0, j]], self.metadata_list[indices[0, j]], float(distances[0, j]))
                    for j in range(k_actual)
                    if indices[0, j] >= 0
                ]

        # Brute-force fallback
        dists = [invariant_distance(U_q, U) for U in self.invariants_list]
        idx = np.argsort(dists)[:k]
        return [(self.invariants_list[i], self.metadata_list[i], dists[i]) for i in idx]

    def save(self, path: str) -> None:
        """Persist the database to disk.  Writes ``<path>.npz`` (invariants) and ``<path>.json`` (metadata)."""
        arrs = {f"inv_{i}": inv for i, inv in enumerate(self.invariants_list)}
        np.savez(path + ".npz", **arrs)
        meta = {
            "dhb_method": "double_reflection" if self.dhb_method == DHBMethod.DOUBLE_REFLECTION else "original",
            "use_default_initial_frames": self.use_default_initial_frames,
            "retrieval_metric": self.retrieval_metric,
            "initial_frame_method": self.initial_frame_method,
            "metadata_list": self.metadata_list,
        }
        with open(path + ".json", "w") as f:
            json.dump(meta, f)

    @classmethod
    def load(cls, path: str, retrieval_metric: Optional[str] = None) -> "MotionDatabase":
        """Load a database from ``<path>.npz`` and ``<path>.json``.

        The ranking metric is restored from the file. Files saved before the
        metric was persisted load with the legacy ``"l2"`` metric so their
        rankings are reproduced exactly; pass ``retrieval_metric`` to override
        (for example ``"roll_invariant"``; the stored invariants work with either).
        """
        with open(path + ".json", "r") as f:
            meta = json.load(f)
        # Files written before the encoding mode was persisted were always encoded
        # with default (identity-axis) initial frames; keep queries consistent.
        db = cls(
            dhb_method=meta["dhb_method"],
            use_faiss=False,
            use_default_initial_frames=meta.get("use_default_initial_frames", True),
            retrieval_metric=(
                retrieval_metric
                if retrieval_metric is not None
                else meta.get("retrieval_metric", "l2")
            ),
            initial_frame_method=meta.get("initial_frame_method", "difference"),
        )
        db.metadata_list = meta["metadata_list"]
        data = np.load(path + ".npz")
        n = len(db.metadata_list)
        db.invariants_list = [data[f"inv_{i}"].astype(np.float32) for i in range(n)]
        return db
