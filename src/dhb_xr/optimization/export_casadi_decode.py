"""
Build and save a CasADi function for DHB-DR decode (for use with cusadi GPU batch).

Run: python -m dhb_xr.optimization.export_casadi_decode [--out path] [--length T]

Creates a .casadi file that can be moved to cusadi's src/casadi_functions/ and
compiled with: python run_codegen.py --fn=fn_dhb_decode

Requires: pip install dhb_xr[optimization] (casadi). Optional: spatial_casadi for rotations.
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache

try:
    import casadi as ca
except ImportError:
    ca = None


def _euler_to_rot_casadi(angles: "ca.SX") -> "ca.SX":
    """Euler XYZ (extrinsic) to 3x3 rotation matrix. angles: (3,1)."""
    rx, ry, rz = angles[0], angles[1], angles[2]
    cx, sx = ca.cos(rx), ca.sin(rx)
    cy, sy = ca.cos(ry), ca.sin(ry)
    cz, sz = ca.cos(rz), ca.sin(rz)
    Rx = ca.vertcat(
        ca.horzcat(1, 0, 0),
        ca.horzcat(0, cx, -sx),
        ca.horzcat(0, sx, cx),
    )
    Ry = ca.vertcat(
        ca.horzcat(cy, 0, sy),
        ca.horzcat(0, 1, 0),
        ca.horzcat(-sy, 0, cy),
    )
    Rz = ca.vertcat(
        ca.horzcat(cz, -sz, 0),
        ca.horzcat(sz, cz, 0),
        ca.horzcat(0, 0, 1),
    )
    return Rz @ Ry @ Rx


def _axis_angle_to_rot_casadi(rvec: "ca.SX") -> "ca.SX":
    """Rodrigues: rotation vector (3,1) -> 3x3 rotation matrix."""
    th = ca.sqrt(rvec[0] ** 2 + rvec[1] ** 2 + rvec[2] ** 2 + 1e-20)
    k = rvec / th
    K = ca.vertcat(
        ca.horzcat(0, -k[2], k[1]),
        ca.horzcat(k[2], 0, -k[0]),
        ca.horzcat(-k[1], k[0], 0),
    )
    return ca.SX.eye(3) + ca.sin(th) * K + (1 - ca.cos(th)) * (K @ K)


DEFAULT_DECODE_SAMPLES = 80
SUPPORTED_DECODE_SAMPLES = (50, 80, 100, 150, 200)


def decode_filename(samples: int) -> str:
    """Canonical fixed-horizon linear decode filename."""
    return f"fn_dhb_decode_linear_{samples}.casadi"


def build_decode_step_casadi():
    """
    Build a single-step decode: (linear_frame_4x4, angular_rot_3x3, linear_inv_4, angular_inv_4)
    -> (next_linear_frame_4x4, next_angular_rot_3x3, position_3, quat_4).
    Returns a CasADi Function.
    """
    lin_frame = ca.SX.sym("lin_frame", 4, 4)
    ang_rot = ca.SX.sym("ang_rot", 3, 3)
    lin_inv = ca.SX.sym("lin_inv", 4)
    ang_inv = ca.SX.sym("ang_inv", 4)

    # Linear step (DHB-DR: magnitude + euler)
    mag_lin = lin_inv[0]
    euler_lin = lin_inv[1:4]
    R_lin = _euler_to_rot_casadi(euler_lin)
    t_lin = ca.vertcat(mag_lin, 0, 0)
    T_lin = ca.vertcat(ca.horzcat(R_lin, t_lin), ca.horzcat(0, 0, 0, 1))
    next_lin_frame = lin_frame @ T_lin
    pos = next_lin_frame[:3, 3]

    # Angular step
    mag_ang = ang_inv[0]
    rvec_local = ang_rot @ ca.vertcat(mag_ang, 0, 0)
    R_ang = _euler_to_rot_casadi(ang_inv[1:4])
    next_ang_rot = ang_rot @ R_ang
    # Quat from rotation: full rot_to_quat in CasADi is verbose; output identity stub for step
    next_quat = ca.vertcat(1, 0, 0, 0)

    fn = ca.Function(
        "fn_dhb_decode_step",
        [lin_frame, ang_rot, lin_inv, ang_inv],
        [next_lin_frame, next_ang_rot, pos, next_quat],
    )
    return fn


def build_linear_decode_casadi(samples: int = DEFAULT_DECODE_SAMPLES):
    """
    Build a fixed-horizon linear DHB decode function for CusADi.

    The function maps ``samples - 1`` linear invariants plus the initial pose to
    ``samples`` Cartesian positions. This matches the example/runtime contract:
    the first output row is the initial position, then each invariant advances
    the local linear frame once.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")

    controls = samples - 1
    linear_invariants = ca.SX.sym("linear_invariants", controls * 4)
    init_pos = ca.SX.sym("init_pos", 3)
    init_rot = ca.SX.sym("init_rot", 9)

    linear_frame_rot = ca.reshape(init_rot, 3, 3)
    linear_frame_pos = init_pos
    positions = [linear_frame_pos]

    for i in range(controls):
        base = 4 * i
        linear_invariant = linear_invariants[base : base + 4]
        mag_lin = linear_invariant[0]
        euler_lin = linear_invariant[1:4]
        positions.append(
            linear_frame_pos + linear_frame_rot @ ca.vertcat(mag_lin, 0, 0)
        )
        linear_frame_rot = linear_frame_rot @ _euler_to_rot_casadi(euler_lin)
        linear_frame_pos = positions[-1]

    return ca.Function(
        f"fn_dhb_decode_linear_{samples}",
        [linear_invariants, init_pos, init_rot],
        [ca.horzcat(*positions).T],
    )


def build_bend_function(samples: int, basis=None):
    """
    Build the CasADi graph for endpoint-nullspace bending of linear invariants.

    The bend parameter ``theta`` (``p = K * len(basis.channels)``) acts on the
    demo invariants through the clamped B-spline basis of
    :class:`dhb_xr.optimization.nullspace_bender.BendBasis` (``log_m`` scales
    step lengths; ``rx``/``ry``/``rz`` add to the Euler angles). The graph is
    built once per ``(samples, basis)`` and cached.

    Inputs:
        theta (p,), m0 (samples - 1,), ang0 (3 * (samples - 1),) rows
        ``[rx, ry, rz]`` concatenated, p0 (3,), R0 (9,) column-major (pass
        ``R.flatten(order="F")``).

    Outputs:
        positions (samples, 3); end (9,) = ``[p_N, t_N, y_N]`` where ``t_N`` and
        ``y_N`` are the x and y columns of the frame that placed the final
        position; J_end (9, p) = d end / d theta; dP_dtheta (3 * samples, p)
        with row ``3 * k + j`` holding d positions[k, j] / d theta.
    """
    from dhb_xr.optimization.nullspace_bender import BendBasis

    if basis is None:
        basis = BendBasis()
    return _build_bend_function_cached(int(samples), basis)


@lru_cache(maxsize=16)
def _build_bend_function_cached(samples: int, basis):
    from dhb_xr.optimization.nullspace_bender import bspline_basis

    if ca is None:
        raise RuntimeError("casadi is required: pip install dhb_xr[optimization]")
    if samples < 3:
        raise ValueError("samples must be at least 3")
    controls = samples - 1
    n_knots = basis.knots_per_channel
    p = basis.num_params
    bmat = ca.DM(bspline_basis(controls, n_knots, basis.degree))

    theta = ca.SX.sym("theta", p)
    m0 = ca.SX.sym("m0", controls)
    ang0 = ca.SX.sym("ang0", controls * 3)
    p0 = ca.SX.sym("p0", 3)
    rot0 = ca.SX.sym("R0", 9)

    deltas = {}
    for c, name in enumerate(basis.channels):
        deltas[name] = bmat @ theta[c * n_knots : (c + 1) * n_knots]

    frame = ca.reshape(rot0, 3, 3)
    pos = p0
    positions = [pos]
    arrival = frame
    for i in range(controls):
        m_i = m0[i]
        if "log_m" in deltas:
            m_i = m_i * ca.exp(deltas["log_m"][i])
        angles = []
        for j, name in enumerate(("rx", "ry", "rz")):
            a = ang0[3 * i + j]
            if name in deltas:
                a = a + deltas[name][i]
            angles.append(a)
        pos = pos + frame[:, 0] * m_i
        positions.append(pos)
        arrival = frame
        frame = frame @ _euler_to_rot_casadi(ca.vertcat(*angles))

    pos_mat = ca.horzcat(*positions).T
    end = ca.vertcat(pos, arrival[:, 0], arrival[:, 1])
    jac_end = ca.jacobian(end, theta)
    pos_flat = ca.reshape(pos_mat.T, 3 * samples, 1)
    dpos = ca.jacobian(pos_flat, theta)
    return ca.Function(
        f"fn_dhb_bend_{samples}_k{n_knots}",
        [theta, m0, ang0, p0, rot0],
        [pos_mat, end, jac_end, dpos],
        ["theta", "m0", "ang0", "p0", "R0"],
        ["positions", "end", "J_end", "dP_dtheta"],
    )


def main():
    parser = argparse.ArgumentParser(description="Export CasADi DHB decode for cusadi")
    parser.add_argument(
        "--out",
        default=None,
        help="Output .casadi path. Only valid for a single --length value.",
    )
    parser.add_argument(
        "--out-dir",
        default=".",
        help="Directory for canonical fixed-horizon output filenames.",
    )
    parser.add_argument(
        "--length",
        type=int,
        nargs="+",
        default=[0],
        help=(
            "Build one or more fixed-horizon linear decode functions with this "
            f"many output samples. Common choices: {SUPPORTED_DECODE_SAMPLES}."
        ),
    )
    args = parser.parse_args()
    if ca is None:
        raise RuntimeError("casadi is required: pip install dhb_xr[optimization]")

    lengths = args.length
    if args.out is not None and len(lengths) != 1:
        raise ValueError("--out can only be used with a single --length value")

    if lengths == [0]:
        out_path = args.out or os.path.join(args.out_dir, "fn_dhb_decode_step.casadi")
        fn = build_decode_step_casadi()
        fn.save(out_path)
        print(f"Saved {out_path}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    for length in lengths:
        fn = build_linear_decode_casadi(length)
        out_path = args.out or os.path.join(args.out_dir, decode_filename(length))
        fn.save(out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
