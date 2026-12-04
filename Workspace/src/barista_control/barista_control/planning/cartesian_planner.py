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


class SegmentedSpline:
    """Sequential rest-to-rest trajectory segments."""

    def __init__(self, segments):
        self.segments = segments
        self.times = np.cumsum(
            [0.0] + [p.duration for p in segments]
        )

    def sample(self, t):
        t = float(np.clip(t, 0.0, self.times[-1]))

        i = min(
            np.searchsorted(
                self.times[1:], t, side="right"
            ),
            len(self.segments) - 1,
        )

        return self.segments[i].spline.sample(
            t - self.times[i]
        )


def plan_linear_approach(
    target,
    q_current,
    max_joint_speed=0.3,
    max_joint_acceleration=0.5,
    max_cartesian_speed=0.03,
    rotation=None,
    step=0.01,
):
    """Approximate a straight Cartesian approach."""

    target = np.asarray(target, dtype=float)
    q_current = np.asarray(q_current, dtype=float)

    T_start = forward_kinematics(q_current)
    start = T_start[:3, 3]

    if rotation is None:
        rotation = T_start[:3, :3]

    limits = np.array([
        max_joint_speed,
        max_joint_acceleration,
        max_cartesian_speed,
        step,
    ])

    if (
        not np.all(np.isfinite(limits))
        or np.any(limits <= 0.0)
        or not np.all(np.isfinite(target))
    ):
        return None, "Invalid linear approach parameters."

    distance = np.linalg.norm(target - start)

    steps = max(
        1, int(np.ceil(distance / step))
    )

    segments = []
    q_previous = q_current.copy()

    for i in range(1, steps + 1):

        waypoint = start + (
            target - start
        ) * i / steps

        candidates, reason = get_ik_candidates(
            waypoint,
            q_previous,
            rotation=rotation,
        )

        feasible = []

        for q_goal in candidates:

            # Reject discontinuous IK branch changes.
            if np.max(np.abs(
                q_goal - q_previous
            )) > 0.2:
                continue

            result = evaluate_candidate(
                q_previous,
                q_goal,
                waypoint,
                max_joint_speed,
                max_joint_acceleration,
                max_cartesian_speed,
            )

            if result is not None:
                feasible.append(result)

        if not feasible:
            return None, (
                f"Linear approach failed at "
                f"waypoint {i}/{steps}."
            )

        best = min(
            feasible,
            key=lambda p: (
                np.linalg.norm(
                    p.q_goal - q_previous
                ),
                p.duration,
            ),
        )

        segments.append(best)
        q_previous = best.q_goal.copy()

    spline = SegmentedSpline(segments)

    return PlannedTrajectory(
        spline=spline,
        duration=float(spline.times[-1]),
        q_goal=q_previous,
        target=target,
        path_length=sum(
            p.path_length for p in segments
        ),
    ), f"Linear approach: {steps} feasible segments."


def plan_grasp_approach(
    target,
    q_current,
    max_joint_speed=0.3,
    max_joint_acceleration=0.5,
    max_cartesian_speed=0.1,
    rotation=None,
    approach_distance=0.1,
    approach_speed=0.03,
):
    """Two-stage motion to a side-grasp target."""

    target = np.asarray(target, dtype=float)

    if rotation is None:
        return None, "Grasp orientation is required."

    rotation = np.asarray(rotation, dtype=float)

    # Tool Z axis points toward the object.
    direction = rotation[:, 2]

    before = target - approach_distance * direction

    # Stage 1: optimized motion to pre-grasp.
    plan1, reason1 = plan_cartesian(
        before,
        q_current,
        max_joint_speed=max_joint_speed,
        max_joint_acceleration=max_joint_acceleration,
        max_cartesian_speed=max_cartesian_speed,
        rotation=rotation,
    )

    if plan1 is None:
        return None, f"Stage 1 failed: {reason1}"

    # Stage 2: slow linear approach to touch.
    plan2, reason2 = plan_linear_approach(
        target,
        plan1.q_goal,
        max_joint_speed=max_joint_speed,
        max_joint_acceleration=max_joint_acceleration,
        max_cartesian_speed=min(
            approach_speed, max_cartesian_speed
        ),
        rotation=rotation,
    )

    if plan2 is None:
        return None, f"Stage 2 failed: {reason2}"

    spline = SegmentedSpline([plan1, plan2])

    return PlannedTrajectory(
        spline=spline,
        duration=plan1.duration + plan2.duration,
        q_goal=plan2.q_goal.copy(),
        target=target,
        path_length=(
            plan1.path_length + plan2.path_length
        ),
    ), (
        f"Stage 1: {reason1} "
        f"Duration: {plan1.duration:.4f} s | "
        f"Stage 2: {reason2} "
        f"Duration: {plan2.duration:.4f} s"
    )
