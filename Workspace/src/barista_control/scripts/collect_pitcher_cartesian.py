#!/usr/bin/env python3
"""Record home -> pitcher hover -> home using the Cartesian controller.

With the workspace sourced, start these in separate terminals:
    ros2 launch barista_gazebo barista_sim.launch.xml dynamic:=false
    ros2 run barista_control cartesian_controller --ros-args -p use_sim_time:=true \
        -p use_target_orientation:=true

From the barista_control package directory:
    python3 scripts/collect_pitcher_cartesian.py --out-dir bags

The controller plans each leg from its configured motion limits.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage

from barista_control.model import ur5_params as P
from barista_control.model.kinematics import forward_kinematics
from collect_pitcher import TOOL_DOWN, start_bag, stop_bag, world_to_base


TARGET_TOPIC = "/cartesian_target"
COMMAND_TOPIC = "/forward_velocity_controller/commands"
PITCHER_TOPIC = "/model/pitcher/pose"
TOPICS = ["/clock", "/joint_states", TARGET_TOPIC, COMMAND_TOPIC, PITCHER_TOPIC]


class CartesianCollector(Node):
    def __init__(self):
        super().__init__("cartesian_pitcher_collector", parameter_overrides=[
            Parameter("use_sim_time", value=True),
        ])
        self.target_pub = self.create_publisher(PoseStamped, TARGET_TOPIC, 10)
        self.create_subscription(JointState, "/joint_states", self.on_joint_state,
                                 qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, COMMAND_TOPIC, self.on_command, 10)
        self.create_subscription(TFMessage, PITCHER_TOPIC, self.on_pitcher,
                                 qos_profile_sensor_data)
        self.joints = None
        self.command = None
        self.pitcher = None

    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_joint_state(self, msg):
        try:
            indices = [msg.name.index(name) for name in P.JOINT_NAMES]
            q = np.array([msg.position[i] for i in indices])
            qd = np.array([msg.velocity[i] for i in indices])
        except (ValueError, IndexError):
            return
        if np.all(np.isfinite(q)) and np.all(np.isfinite(qd)):
            self.joints = q, qd, self.sim_now()

    def on_command(self, msg):
        if len(msg.data) == P.N_JOINTS:
            self.command = np.array(msg.data), self.sim_now()

    def on_pitcher(self, msg):
        if msg.transforms:
            transform = next((t for t in msg.transforms if "pitcher" in t.child_frame_id),
                             msg.transforms[0])
            p = transform.transform.translation
            self.pitcher = np.array([p.x, p.y, p.z])

    def wait_until(self, condition, timeout, failure):
        deadline = time.monotonic() + timeout
        while rclpy.ok():
            if condition():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(failure)
            rclpy.spin_once(self, timeout_sec=0.05)
        raise RuntimeError("ROS shut down while collecting the run")

    def ready(self):
        return (self.sim_now() > 0.0 and self.joints is not None
                and self.command is not None and self.pitcher is not None
                and any(info.node_name == "cartesian_controller"
                        for info in self.get_subscriptions_info_by_topic(TARGET_TOPIC)))

    def pose_error(self, target):
        actual = forward_kinematics(self.joints[0])
        distance = np.linalg.norm(actual[:3, 3] - target[:3, 3])
        angle = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()
        return distance, angle

    def at_rest_at(self, target):
        if self.joints is None or self.command is None:
            return False
        _, joint_velocity, joint_time = self.joints
        command, command_time = self.command
        now = self.sim_now()
        if (not 0.0 <= now - joint_time <= 0.5
                or not 0.0 <= now - command_time <= 0.5
                or np.max(np.abs(joint_velocity)) > 0.02
                or np.max(np.abs(command)) > 1e-6):
            return False
        distance, angle = self.pose_error(target)
        return distance <= 0.002 and angle <= np.deg2rad(2.0)

    def move(self, label, target, settle, timeout):
        msg = PoseStamped()
        msg.header.frame_id = "base"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = target[:3, 3].tolist()
        quat = Rotation.from_matrix(target[:3, :3]).as_quat().tolist()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, \
            msg.pose.orientation.w = quat
        started = self.sim_now()
        self.target_pub.publish(msg)
        resting_since = None

        def settled():
            nonlocal resting_since
            if not self.at_rest_at(target) or self.command[1] <= started:
                resting_since = None
                return False
            now = self.sim_now()
            if resting_since is None:
                resting_since = now
            return now - resting_since >= max(settle, 0.2)

        try:
            self.wait_until(settled, timeout, f"Timed out waiting for {label} to settle")
        except RuntimeError as exc:
            distance, angle = self.pose_error(target)
            raise RuntimeError(f"{exc} (position error {distance:.3f} m, "
                               f"orientation error {np.rad2deg(angle):.1f} deg). "
                               "Check the Cartesian controller log.") from exc
        distance, angle = self.pose_error(target)
        print(f"{label}: {resting_since - started:.2f} s to settle, "
              f"{distance * 1000:.2f} mm and {np.rad2deg(angle):.2f} deg error", flush=True)

    def recorder_ready(self):
        return all(any(info.node_name == "rosbag2_recorder"
                       for info in self.get_subscriptions_info_by_topic(topic))
                   for topic in TOPICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hover", type=float, default=0.20,
                        help="tool0 height above the pitcher origin [m]")
    parser.add_argument("--settle", type=float, default=2.0,
                        help="recorded hold after each move [simulation s]")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="wall-clock timeout per move [s]")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("bags"))
    args = parser.parse_args()
    if (not np.all(np.isfinite([args.hover, args.settle, args.timeout]))
            or args.hover <= 0.0 or args.settle < 0.0 or args.timeout <= 0.0):
        parser.error("hover and timeout must be positive and settle must be nonnegative")

    rclpy.init(args=[])
    node = CartesianCollector()
    bag = None
    try:
        node.wait_until(node.ready, 20.0, "Waiting for Gazebo and the Cartesian controller timed out")
        home = forward_kinematics(P.Q_HOME)
        if not node.at_rest_at(home):
            node.move("initial home", home, args.settle, args.timeout)

        hover = np.eye(4)
        hover[:3, :3] = TOOL_DOWN
        hover[:3, 3] = world_to_base(node.pitcher) + [0.0, 0.0, args.hover]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / time.strftime("cartesian_pitcher_%Y%m%d_%H%M%S")
        bag = start_bag(str(path), TOPICS)
        node.wait_until(node.recorder_ready, 10.0, "Rosbag did not subscribe to all trial topics")
        start = node.sim_now()
        node.wait_until(lambda: node.sim_now() - start >= 1.0, 15.0,
                        "Timed out recording the initial home hold")

        node.move("pitcher hover", hover, args.settle, args.timeout)
        node.move("return home", home, args.settle, args.timeout)
    except (OSError, RuntimeError, KeyboardInterrupt) as exc:
        print(f"aborted: {exc}", file=sys.stderr)
        return 1
    finally:
        if bag is not None:
            stop_bag(bag)
        node.destroy_node()
        rclpy.try_shutdown()

    if not (path / "metadata.yaml").is_file():
        print(f"aborted: rosbag metadata is missing in {path}", file=sys.stderr)
        return 1
    print(f"Recorded home -> pitcher -> home in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
