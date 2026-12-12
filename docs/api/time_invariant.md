# DHB-TI: Time-Invariant Encoding

DHB-TI utilities live in `dhb_xr.encoder.dhb_ti`.

## Overview

DHB-TI (Time-Invariant) encoding creates speed-independent representations by reparameterizing trajectories by arc-length before encoding. This ensures that the same motion executed at different speeds produces similar invariants.

## Main Functions

### encode_dhb_dr_ti

```python
def encode_dhb_dr_ti(
    positions: np.ndarray,
    quaternions: np.ndarray,
    M: int,
    progress_kind: str = "hybrid",
    alpha: float = 0.5,
    method: EncodingMethod = EncodingMethod.POSITION,
    use_default_initial_frames: bool = True,
    dhb_method: DHBMethod = DHBMethod.DOUBLE_REFLECTION,
    savgol_window: Optional[int] = None,
    savgol_order: int = 3,
    **encode_kw,
) -> Dict[str, Any]:
```

Encode trajectory to time-invariant DHB-DR invariants.

**Parameters:**

- `positions`: Trajectory positions (N, 3)
- `quaternions`: Trajectory quaternions (N, 4)
- `M`: Number of points in reparameterized trajectory
- `progress_kind`: Progress measure ("translation", "angular", "hybrid")
- `alpha`: Weight for hybrid progress (0=translation, 1=angular)
- `savgol_window`: Optional odd Savitzky-Golay window (raw samples). When set,
  poses are smoothed before the progress variable is measured. Default
  `None` keeps the previous behavior. `encode_dhb_qr_ti` accepts the same
  option.
- `savgol_order`: Savitzky-Golay polynomial order (default 3)
- Other parameters same as `encode_dhb_dr` (for example
  `initial_frame_method="svd"` with `use_default_initial_frames=False`)

### compute_progress

```python
def compute_progress(
    positions: np.ndarray,
    quaternions: np.ndarray,
    kind: str = "hybrid",
    alpha: float = 0.5,
) -> np.ndarray:
```

Compute progress along trajectory for reparameterization.

### resample_by_progress

```python
def resample_by_progress(
    positions: np.ndarray,
    quaternions: np.ndarray,
    M: int,
    progress: Optional[np.ndarray] = None,
    progress_kind: str = "hybrid",
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
```

Resample trajectory to M points at uniform progress intervals.

## Noisy Demonstrations

Stored DHB angles are per-step angles, so position noise of size sigma at a
step of length ds shows up as angle noise of order sigma / ds, and the arc
length of a raw noisy polyline is biased long. Smooth first, then measure arc
length on the smoothed curve:

```python
from dhb_xr.preprocessing import (
    estimate_noise_sigma,
    smooth_and_resample_by_arclength,
)

sigma = estimate_noise_sigma(positions)  # robust, from second differences
pos_m, quat_m, info = smooth_and_resample_by_arclength(
    positions, quaternions, num_samples=60, window=31, order=3
)
print(info["arc_length_raw"], info["arc_length_smoothed"])
```

Positions are filtered with Savitzky-Golay per coordinate and orientations on
SO(3) (rotation vectors about the window's mean rotation, so there is no
quaternion-sign or pi-wrap artifact). The filter runs over sample index, so it
assumes roughly uniform sampling. The same smoothing is available as
`TrajectoryPreprocessor(savgol_window=..., arclength_samples=...)` and as
`savgol_window=` on `encode_dhb_dr_ti` / `encode_dhb_qr_ti`. Smoothing
changes the path by design: keep the default (off) when you need an exact
round trip of the raw samples.

## Time-Invariance Example

```python
import numpy as np
from dhb_xr.encoder.dhb_ti import encode_dhb_dr_ti
from dhb_xr.core.types import EncodingMethod, DHBMethod

# Create base trajectory
t = np.linspace(0, 2*np.pi, 100)
positions = np.column_stack([np.cos(t), np.sin(t), t * 0.01])
quaternions = np.tile([1, 0, 0, 0], (100, 1))

# Encode at different speeds
speeds = [50, 100, 200]  # Different numbers of points
results = []

for M in speeds:
    result = encode_dhb_dr_ti(
        positions, quaternions, M,
        progress_kind="hybrid",
        method=EncodingMethod.POSITION,
        dhb_method=DHBMethod.DOUBLE_REFLECTION
    )
    results.append(result)

# Compare invariants (should be similar despite different speeds)
for i, (M, result) in enumerate(zip(speeds, results)):
    linear = result.get("linear_motion_invariants")
    print(f"Speed {i+1} (M={M}): linear shape {linear.shape}")

# Invariants should be very similar
linear_a = results[0].get("linear_motion_invariants")
linear_b = results[1].get("linear_motion_invariants")
diff_01 = np.linalg.norm(
    linear_a[:50] - linear_b
)
print(f"Difference between speed 1 and 2: {diff_01:.6f}")
```
