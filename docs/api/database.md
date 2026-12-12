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

## Usage Example

```python
from dhb_xr.database.motion_db import MotionDatabase
from dhb_xr.encoder.dhb_dr import encode_dhb_dr

# Create database
db = MotionDatabase()

# Add trajectories
for trajectory in trajectories:
    invariants = encode_dhb_dr(trajectory['positions'], trajectory['quaternions'])
    db.add_trajectory(invariants, metadata=trajectory['metadata'])

# Search similar trajectories
query_invariants = encode_dhb_dr(query_positions, query_quaternions)
similar = db.find_similar(query_invariants, k=5)
```
