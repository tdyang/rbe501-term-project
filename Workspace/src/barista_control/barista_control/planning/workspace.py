"""Workspace validation and IK candidate generation for UR5."""

import numpy as np

from barista_control.model import ur5_params as P
from barista_control.model.kinematics import (
    forward_kinematics,
    solve_ik,
)

# Conservative geometric upper bound on reach from base.
MAX_REACH = float(
    abs(P.D1) + abs(P.A2) + abs(P.A3)
    + abs(P.D4) + abs(P.D5) + abs(P.D6)
)


def validate_target(position):
    """Perform preliminary workspace validation."""
    p = np.asarray(position, dtype=float)

    if p.shape != (3,):
        return False, "Target must contain X, Y, Z."

    if not np.all(np.isfinite(p)):
        return False, "Target contains invalid values."

    if p[2] < 0.0:
        return False, "Target is below the table surface."

    if np.linalg.norm(p) > MAX_REACH:
        return False, "Target exceeds geometric reach."

    return True, "Preliminary workspace check passed."


def within_joint_limits(q, margin=0.1):
    """Check joint angles against software limits."""
    q = np.asarray(q, dtype=float)

    return bool(
        q.shape == (P.N_JOINTS,)
        and np.all(np.isfinite(q))
        and np.all(q >= P.Q_MIN + margin)
        and np.all(q <= P.Q_MAX - margin)
    )


def get_ik_candidates(position, q_current, rotation=None):
    """Return feasible IK candidates for a target pose.

    Preserve the current tool orientation by default.
    """
    valid, reason = validate_target(position)

    if not valid:
        return np.empty((0, P.N_JOINTS)), reason

    q_current = np.asarray(q_current, dtype=float)

    if not within_joint_limits(q_current):
        return np.empty((0, P.N_JOINTS)), (
            "Invalid current joint configuration."
        )

    T = forward_kinematics(q_current).copy()
    T[:3, 3] = np.asarray(position, dtype=float)

    if rotation is not None:
        R = np.asarray(rotation, dtype=float)

        if (
            R.shape != (3, 3)
            or not np.all(np.isfinite(R))
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
        ):
            return np.empty((0, P.N_JOINTS)), (
                "Invalid rotation matrix."
            )

        T[:3, :3] = R

    solutions = solve_ik(
        T,
        q6_if_singular=q_current[5],
    )

    candidates = []

    for q in solutions:
        # Select the nearest equivalent joint angles.
        q = q + 2 * np.pi * np.round(
            (q_current - q) / (2 * np.pi)
        )

        q = np.where(q > P.Q_MAX - 0.1, q - 2*np.pi, q)
        q = np.where(q < P.Q_MIN + 0.1, q + 2*np.pi, q)

        if not within_joint_limits(q):
            continue

        # Verify each IK solution using forward kinematics.
        actual = forward_kinematics(q)

        position_error = np.linalg.norm(
            actual[:3, 3] - T[:3, 3]
        )

        rotation_error = np.linalg.norm(
            actual[:3, :3] - T[:3, :3]
        )

        if position_error > 1e-5 or rotation_error > 1e-5:
            continue

        if any(np.allclose(q, c, atol=1e-6)
               for c in candidates):
            continue

        candidates.append(q)

    if not candidates:
        return np.empty((0, P.N_JOINTS)), (
            "No valid IK solution for the requested pose."
        )

    candidates.sort(
        key=lambda q: np.linalg.norm(q - q_current)
    )

    return np.array(candidates), "Valid IK candidates found."
