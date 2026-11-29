"""Time-optimized joint trajectory planning for Cartesian targets."""

from dataclasses import dataclass

import numpy as np

from barista_control.model import ur5_params as P
from barista_control.model.kinematics import (
    forward_kinematics,
    jacobian,
    _poe_chain,
)
from barista_control.planning.trajectory import Spline
from barista_control.planning.workspace import (
    get_ik_candidates,
    within_joint_limits,
)


@dataclass
class PlannedTrajectory:
    spline: Spline
    duration: float
    q_goal: np.ndarray
    target: np.ndarray
    path_length: float


def check_configuration(q):
    """Preliminary joint-limit and table-clearance screening."""

    if not within_joint_limits(q):
        return False

    frames = _poe_chain(q)

    # Check elbow and wrist axis points above the table.
    for i in range(2, 6):
        point = (
            frames[i][:3, :3] @ P.SCREW_Q[i]
            + frames[i][:3, 3]
        )

        if point[2] < 0.075:
            return False

    tool = forward_kinematics(q)[:3, 3]

    if tool[2] < 0.075:
        return False

    return True


def minimum_duration(
    q_start,
    q_goal,
    max_joint_speed,
    max_joint_acceleration,
):
    """Minimum duration within the rest-to-rest quintic family."""

    delta = np.abs(q_goal - q_start)

    velocity_time = np.max(
        1.875 * delta / max_joint_speed
    )

    acceleration_time = np.max(
        np.sqrt(
            5.773502692 * delta
            / max_joint_acceleration
        )
    )

    return float(max(
        velocity_time,
        acceleration_time,
        0.2,
    ))


def evaluate_candidate(
    q_start,
    q_goal,
    target,
    max_joint_speed,
    max_joint_acceleration,
    max_cartesian_speed,
):
    """Generate and screen one candidate trajectory."""

    duration = minimum_duration(
        q_start,
        q_goal,
        max_joint_speed,
        max_joint_acceleration,
    )

    # Unit-duration spline for geometric path evaluation.
    unit_spline = Spline(
        [0.0, 1.0],
        np.array([q_start, q_goal]),
    )

    positions = []
    peak_cartesian_speed = 0.0

    for s in np.linspace(0.0, 1.0, 201):
        q, qd, _ = unit_spline.sample(s)

        if not check_configuration(q):
            return None

        position = forward_kinematics(q)[:3, 3]
        positions.append(position)

        cartesian_velocity = jacobian(q)[:3, :] @ qd

        peak_cartesian_speed = max(
            peak_cartesian_speed,
            np.linalg.norm(cartesian_velocity),
        )

    # Time scaling for Cartesian speed constraint.
    duration = max(
        duration,
        peak_cartesian_speed / max_cartesian_speed,
    )

    # Small allowance for numerical sampling and tracking.
    duration *= 1.05

    positions = np.asarray(positions)

    path_length = float(np.sum(
        np.linalg.norm(
            np.diff(positions, axis=0),
            axis=1,
        )
    ))

    spline = Spline(
        [0.0, duration],
        np.array([q_start, q_goal]),
    )

    return PlannedTrajectory(
        spline=spline,
        duration=duration,
        q_goal=q_goal.copy(),
        target=np.asarray(target, dtype=float),
        path_length=path_length,
    )


def plan_cartesian(
    target,
    q_current,
    max_joint_speed=0.3,
    max_joint_acceleration=0.5,
    max_cartesian_speed=0.1,
    rotation=None,
):
    """Select the fastest feasible candidate trajectory."""

    limits = np.array([
        max_joint_speed,
        max_joint_acceleration,
        max_cartesian_speed,
    ], dtype=float)

    if (
        not np.all(np.isfinite(limits))
        or np.any(limits <= 0.0)
    ):
        return None, "Invalid motion limits."

    q_current = np.asarray(q_current, dtype=float)

    candidates, reason = get_ik_candidates(
        target,
        q_current,
        rotation=rotation,
    )

    if len(candidates) == 0:
        return None, reason

    feasible = []

    for q_goal in candidates:
        result = evaluate_candidate(
            q_current,
            q_goal,
            target,
            max_joint_speed,
            max_joint_acceleration,
            max_cartesian_speed,
        )

        if result is not None:
            feasible.append(result)

    if not feasible:
        return None, "No candidate passed path screening."

    best = min(
        feasible,
        key=lambda p: (p.duration, p.path_length),
    )

    return best, (
        f"Selected fastest of {len(feasible)} "
        f"feasible candidates from {len(candidates)} IK solutions."
    )
