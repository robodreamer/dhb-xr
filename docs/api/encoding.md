# DHB-DR Encoding

Encoding functions live in `dhb_xr.encoder.dhb_dr` and are also re-exported
from the top-level `dhb_xr` package.

## Main Functions

### encode_dhb_dr

```python
def encode_dhb_dr(
    positions: np.ndarray,
    quaternions: np.ndarray,
    init_pose: Optional[Dict[str, np.ndarray]] = None,
    method: EncodingMethod = EncodingMethod.POSITION,
    use_default_initial_frames: bool = True,
    dhb_method: DHBMethod = DHBMethod.DOUBLE_REFLECTION,
    robust_mode: bool = False,
    reversal_threshold: float = -0.9,
    zero_motion_threshold: float = 1e-6,
    validate_frames: bool = False,
    return_diagnostics: bool = False,
    initial_frame_method: str = "difference",
    initial_frame_window: int = 8,
    initial_linear_frame: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
```

Encode trajectory to DHB-DR (Double-Reflection) invariants.

**Parameters:**

- `positions`: Trajectory positions (N, 3) array
- `quaternions`: Trajectory quaternions (N, 4) array in wxyz format
- `init_pose`: Optional initial pose override
- `method`: Initial frame computation method
- `use_default_initial_frames`: Use default frame initialization
- `dhb_method`: DHB variant (DOUBLE_REFLECTION or ORIGINAL)
- `robust_mode`: Enable robustness features
- `reversal_threshold`: Threshold for reversal detection
- `zero_motion_threshold`: Threshold for zero-motion detection
- `validate_frames`: Validate frame orthonormality
- `return_diagnostics`: Return diagnostic information
- `initial_frame_method`: Roll gauge of the trajectory-relative initial linear
  frame. `"difference"` (default, unchanged) uses the cross product of the first
  two displacements; `"svd"` fits a line and plane to the first
  `initial_frame_window` samples (see below). Requires
  `use_default_initial_frames=False`.
- `initial_frame_window`: Samples in the first SVD window (default 8)
- `initial_linear_frame`: Optional (3, 3) or (4, 4) frame that sets the roll
  gauge. Requires `use_default_initial_frames=False` and cannot be combined
  with `initial_frame_method="svd"`.

**Returns:**

Dictionary containing:
- `linear_motion_invariants`: Linear motion invariants (M, 4) or (M, 3)
- `angular_motion_invariants`: Angular motion invariants (M, 4) or (M, 3)
- `initial_pose`: Initial pose used for encoding
- Optional diagnostics if `return_diagnostics=True`
- `initial_frame_info` when the gauge came from `"svd"` or
  `initial_linear_frame` (`method`, `frame_gauge`, and for SVD `window_used`,
  `singular_ratio` and `tangent_svd`)

### SVD initial frame

With `use_default_initial_frames=False` the first frame's x axis is the first
displacement, and the default `"difference"` gauge takes the y axis from the
cross product of the first two displacements. That cross product rests on
three raw samples, so it is noisy, and when the path starts exactly straight
it falls back to a world-axis guess that breaks rigid-transform invariance.

`initial_frame_method="svd"` instead uses
`dhb_xr.core.geometry.estimate_initial_frame_svd`: the plane normal of the
first `initial_frame_window` samples, signed by the turning direction, sets
the y axis. Over a straight start the window doubles until the plane is
defined; only a completely straight path falls back to a declared gauge
(reported as `frame_gauge="fallback"`), where the invariants do not depend on
it. The x axis still follows the first displacement, so the encoding decodes
exactly with the returned `linear_frame_initial`.

```python
enc = encode_dhb_dr(
    positions,
    quaternions,
    method=EncodingMethod.POSITION,
    use_default_initial_frames=False,
    initial_frame_method="svd",
)
print(enc["initial_frame_info"]["frame_gauge"])  # "svd" or "fallback"
```

## Usage Example

```python
import numpy as np
from dhb_xr.encoder.dhb_dr import encode_dhb_dr
from dhb_xr.core.types import DHBMethod, EncodingMethod

# Create trajectory data
positions = np.random.randn(100, 3) * 0.01
positions = np.cumsum(positions, axis=0)
quaternions = np.tile([1, 0, 0, 0], (100, 1))

# Encode to invariants
result = encode_dhb_dr(
    positions,
    quaternions,
    method=EncodingMethod.POSITION,
    dhb_method=DHBMethod.DOUBLE_REFLECTION,
    robust_mode=True
)

print(f"Linear invariants shape: {result['linear_motion_invariants'].shape}")
print(f"Angular invariants shape: {result['angular_motion_invariants'].shape}")
```
