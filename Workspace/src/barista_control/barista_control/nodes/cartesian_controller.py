"""Planned Cartesian motion with joint-space trajectory tracking."""

import time

import numpy as np
from scipy.spatial.transform import Rotation
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray

from barista_control.model import ur5_params as P
from barista_control.model.kinematics import (
    forward_kinematics,
    jacobian,
)
from barista_control.planning.cartesian_planner import (
    plan_cartesian,
    plan_grasp_approach,
    check_configuration,
)


class CartesianController(Node):

    def __init__(self):
        super().__init__("cartesian_controller")

        defaults = {
            "kp": 2.0,
            "use_target_orientation": False,
            "grasp_approach_mode": False,
            "rate": 50.0,
            "max_joint_speed": 0.3,
            "max_joint_acceleration": 0.5,
            "max_cartesian_speed": 0.1,
            "position_tolerance": 0.002,
            "joint_tolerance": 0.005,
            "joint_state_timeout": 3.0,
            "target_timeout": 120.0,
            "trajectory_log_file": "trajectory_log.txt",
        }

        for name, value in defaults.items():
            self.declare_parameter(name, value)

        self.q = None
        self.qd = None
        self.state_time = None
        self.plan = None
        self.start_time = None
        self.last_control_time = None
        self.last_command = np.zeros(P.N_JOINTS)
        self.log_file = None

        self.command_pub = self.create_publisher(
            Float64MultiArray,
            "/forward_velocity_controller/commands",
            10,
        )

        self.create_subscription(
            JointState,
            "/joint_states",
            self.on_joint_state,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            PoseStamped,
            "/cartesian_target",
            self.on_target,
            10,
        )

        self.timer = self.create_timer(
            1.0 / self.param("rate"),
            self.control_loop,
        )

        self.get_logger().info(
            "Planned Cartesian Controller ready."
        )

    def param(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_joint_state(self, msg):
        try:
            indices = [
                msg.name.index(name)
                for name in P.JOINT_NAMES
            ]

            q = np.array([
                msg.position[i] for i in indices
            ], dtype=float)

            qd = np.array([
                msg.velocity[i] for i in indices
            ], dtype=float)

        except (ValueError, IndexError):
            return

        if not (
            np.all(np.isfinite(q))
            and np.all(np.isfinite(qd))
        ):
            return

        self.q = q
        self.qd = qd
        self.state_time = self.now()

    def state_is_fresh(self):
        if self.q is None or self.state_time is None:
            return False

        age = self.now() - self.state_time

        return (
            0.0 <= age
            <= self.param("joint_state_timeout")
        )

    def publish_velocity(self, velocity):
        msg = Float64MultiArray()
        msg.data = np.asarray(
            velocity, dtype=float
        ).tolist()

        self.command_pub.publish(msg)

    def stop(self):
        self.last_command = np.zeros(P.N_JOINTS)
        self.publish_velocity(self.last_command)

    def close_log(self):
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None

    def finish(self, message):
        self.stop()
        self.plan = None
        self.close_log()
        self.get_logger().info(message)

    def on_target(self, msg):

        if msg.header.frame_id != "base":
            self.get_logger().warning(
                "Target frame must be base."
            )
            return

        if not self.state_is_fresh():
            self.get_logger().warning(
                "No fresh joint state. Target rejected."
            )
            return

        if self.plan is not None:
            self.get_logger().warning(
                "Motion in progress. New target rejected."
            )
            return

        if np.max(np.abs(self.qd)) > 0.02:
            self.get_logger().warning(
                "Robot is not stationary. Target rejected."
            )
            return

        target = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ], dtype=float)

        rotation = None

        if self.param("use_target_orientation"):
            quaternion = np.array([
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ], dtype=float)

            if (
                not np.all(np.isfinite(quaternion))
                or np.linalg.norm(quaternion) < 1e-8
            ):
                self.get_logger().warning(
                    "Invalid target orientation."
                )
                return

            rotation = Rotation.from_quat(
                quaternion
            ).as_matrix()

        self.stop()

        start = time.perf_counter()

        planner = (
            plan_grasp_approach
            if self.param("grasp_approach_mode")
            else plan_cartesian
        )

        plan, reason = planner(
            target,
            self.q.copy(),
            max_joint_speed=self.param(
                "max_joint_speed"
            ),
            max_joint_acceleration=self.param(
                "max_joint_acceleration"
            ),
            max_cartesian_speed=self.param(
                "max_cartesian_speed"
            ),
            rotation=rotation,
        )

        planning_time = time.perf_counter() - start

        if plan is None:
            self.get_logger().warning(
                f"Target rejected: {reason}"
            )
            return

        if plan.duration >= self.param("target_timeout"):
            self.get_logger().warning(
                "Planned duration exceeds target timeout."
            )
            return

        try:
            self.close_log()

            self.log_file = open(
                self.param("trajectory_log_file"),
                "w",
                buffering=1,
            )

            self.log_file.write(
                "time_s,x_m,y_m,z_m\n"
            )

        except OSError as exc:
            self.get_logger().error(
                f"Cannot open trajectory log: {exc}"
            )
            return

        self.plan = plan
        self.start_time = self.now()
        self.last_control_time = self.start_time
        self.last_command = np.zeros(P.N_JOINTS)

        self.get_logger().info(reason)

        self.get_logger().info(
            f"Planning time: {planning_time:.6f} s | "
            f"Planned duration: {plan.duration:.4f} s | "
            f"Path length: {plan.path_length:.4f} m"
        )

    def control_loop(self):

        if self.plan is None:
            self.stop()
            return

        if not self.state_is_fresh():
            self.finish(
                "Motion aborted: stale joint states."
            )
            return

        now = self.now()
        elapsed = now - self.start_time

        if elapsed < 0.0:
            self.finish(
                "Motion aborted: simulation clock reset."
            )
            return

        if elapsed > self.param("target_timeout"):
            self.finish(
                "Motion aborted: target timeout."
            )
            return

        if not check_configuration(self.q):
            self.finish(
                "Motion aborted: configuration check failed."
            )
            return

        dt = now - self.last_control_time

        if dt <= 0.0:
            return

        self.last_control_time = now

        position = forward_kinematics(self.q)[:3, 3]

        if self.log_file is not None:
            self.log_file.write(
                f"{elapsed:.6f},"
                f"{position[0]:.9f},"
                f"{position[1]:.9f},"
                f"{position[2]:.9f}\n"
            )

        q_ref, qd_ref, _ = self.plan.spline.sample(
            min(elapsed, self.plan.duration)
        )

        position_error = np.linalg.norm(
            self.plan.target - position
        )

        joint_error = np.max(np.abs(
            self.plan.q_goal - self.q
        ))

        if (
            elapsed >= self.plan.duration
            and position_error
                <= self.param("position_tolerance")
            and joint_error
                <= self.param("joint_tolerance")
            and np.max(np.abs(self.qd)) <= 0.02
        ):
            R_actual = forward_kinematics(
                self.q
            )[:3, :3]

            R_goal = forward_kinematics(
                self.plan.q_goal
            )[:3, :3]

            orientation_error = np.degrees(
                Rotation.from_matrix(
                    R_goal.T @ R_actual
                ).magnitude()
            )

            self.finish(
                f"Orientation error: "
                f"{orientation_error:.4f} deg | "
                f"Target reached | "
                f"Position error: {position_error:.6f} m | "
                f"Execution time: {elapsed:.4f} s"
            )
            return

        # Feedforward + proportional tracking.
        command = (
            qd_ref
            + self.param("kp") * (q_ref - self.q)
        )

        # Joint velocity constraint.
        max_speed = self.param("max_joint_speed")

        command = np.clip(
            command, -max_speed, max_speed
        )

        # Command acceleration constraint.
        max_delta = (
            self.param("max_joint_acceleration")
            * min(dt, 1.0 / self.param("rate"))
        )

        command = self.last_command + np.clip(
            command - self.last_command,
            -max_delta,
            max_delta,
        )

        # Estimated instantaneous Cartesian speed.
        cartesian_speed = np.linalg.norm(
            jacobian(self.q)[:3, :] @ command
        )

        max_cartesian = self.param(
            "max_cartesian_speed"
        )

        if cartesian_speed > max_cartesian:
            command *= max_cartesian / cartesian_speed

        # Screen a short predicted configuration.
        predicted_q = self.q + command * max(
            0.1, dt
        )

        if not check_configuration(predicted_q):
            self.finish(
                "Motion aborted: predicted configuration "
                "failed screening."
            )
            return

        if not np.all(np.isfinite(command)):
            self.finish(
                "Motion aborted: invalid velocity command."
            )
            return

        self.last_command = command.copy()
        self.publish_velocity(command)


def main(args=None):
    rclpy.init(args=args)
    node = CartesianController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.stop()

        node.close_log()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
