# Motion Database

Database utilities live under `dhb_xr.database`.

## Overview

Store and retrieve trajectories using invariant-based similarity search.

## Main Classes

### MotionDatabase

`MotionDatabase` is provided by `dhb_xr.database.motion_db`.

By default it encodes trajectories with trajectory-relative initial frames
(`use_default_initial_frames=False`), so stored invariants and retrieval rank do
not change when a trajectory is rigidly moved or rotated in the world. Pass
`MotionDatabase(use_default_initial_frames=True)` for the legacy identity-axis
encoding. `save()` records the mode, and files saved without it load in legacy
mode.

`initial_frame_method="svd"` forwards the SVD initial-frame gauge to
`encode_dhb_dr` (trajectory-relative frames only).

### Retrieval metric

`retrieval_metric` selects the distance used to rank stored entries:

| Value | Distance | Default when |
|-------|----------|--------------|
| `"roll_invariant"` | `roll_invariant_distance`: L2 minimized over one constant roll angle per DHB-DR block | double-reflection encoding without FAISS |
| `"l2"` | `invariant_distance`: flat L2 on the stored invariants (previous behavior) | `use_faiss=True` or `dhb_method="original"` |

Each DHB-DR block `[m, rx, ry, rz]` stores a step and the Euler XYZ angles of
the frame-to-frame rotation. The x axis of the transported frame follows the
motion, but its roll about x (the y axis) is fixed only by the first few
samples. On a nearly straight start or with position noise that roll is poorly
determined. Rotating it by a constant `phi` turns every `(ry, rz)` pair (in
rotation-vector form) by `phi` and leaves `m` and `rx` unchanged, so a
noisy query can sit far from the clean entry of the same shape in plain L2.
`roll_invariant_distance` removes that one degree of freedom in closed form
(2-D Procrustes on `ry + i rz`); bend magnitudes and the relative directions
of successive bends still count. `roll_alignment` returns the optimal angles.

Stored invariants are the same under both metrics. `save()` records the
metric; files saved before it was recorded load with `"l2"` so their rankings
are reproduced exactly, and `MotionDatabase.load(path, retrieval_metric="roll_invariant")`
opts them in. FAISS indexes rank by flat L2, so the index is only queried with
`"l2"`; `"roll_invariant"` ranks by brute force.

On 12 path classes under random SE(3) moves with `sigma = 2 mm` position noise
and Savitzky-Golay arc-length smoothing, top-1 retrieval is 100% (600 queries)
with `"roll_invariant"` and 87.3% with `"l2"`; clean retrieval is 100% for both.

## Usage Example

```python
from dhb_xr.database import MotionDatabase
from dhb_xr.preprocessing import smooth_and_resample_by_arclength

db = MotionDatabase()  # retrieval_metric="roll_invariant"

for demo in demos:
    positions, quaternions, _ = smooth_and_resample_by_arclength(
        demo["positions"], demo["quaternions"], window=15
    )
    db.add(positions, quaternions, metadata=demo["metadata"])

query_positions, query_quaternions, _ = smooth_and_resample_by_arclength(
    noisy_positions, noisy_quaternions, window=15
)
for invariants, metadata, distance in db.retrieve(query_positions, query_quaternions, k=5):
    print(metadata, distance)

db.save("motions")
restored = MotionDatabase.load("motions")
```

## Distances

`dhb_xr.database` also exports `invariant_distance`, `roll_invariant_distance`,
`roll_alignment`, and `soft_dtw_distance` for use on invariant arrays directly.
