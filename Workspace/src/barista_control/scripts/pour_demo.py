#!/usr/bin/env python3
"""Move the mug onto the scale, then pour the pitcher into it (dynamic_controller).

Localizes both objects with /vision/{pitcher,cup}/pose (--truth: Gazebo poses),
activates forward_effort_controller through the controller_manager service, refills
the pitcher (/liquid_sim/reset; --no-refill keeps the liquid as it is), then
    mug -> scale:  approach, attach, lift, lower onto the scale, detach, retreat
    tare the scale (/liquid_estimator/tare)
    pour:          approach pitcher, attach, lift, over cup, tilt about the spout lip,
                   hold, untilt, put the pitcher back, detach, retreat, home
Motions come from planning/planner.py and planning/pour.py. While an object is held,
its model (pitcher: shell + the liquid left, from the scale) is sent to the controller
on /dynamic_controller/payload at 20 Hz; without it the light wrist joints sag badly.
The scale's reading is drawn in the Gazebo GUI above the scale, and on /liquid/estimate[2].

Run with barista_liquid.launch.xml dynamic:=true up and the workspace sourced:
    python3 src/barista_control/scripts/pour_demo.py [--angle 110] [--pour-time 6] [--truth]
"""
import argparse
import sys
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import ListControllers, SwitchController
from geometry_msgs.msg import Inertia, PoseStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64MultiArray
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from barista_control.model import ur5_params as P
from barista_control.model.kinematics import forward_kinematics
from barista_control.model.liquid import CUP, PITCHER
from barista_control.model.payload import Body, Pitcher
from barista_control.nodes.liquid_sim import pose_from_tf
from barista_control.planning.planner import home, pick_motion, place_motion
from barista_control.planning.pour import over_cup, pour, rot

TABLE_HEIGHT = 0.75
TO_BASE = np.eye(4)                   # world -> UR base (on the table, yawed 180 deg)
TO_BASE[:3, :3], TO_BASE[:3, 3] = rot(np.array([0, 0, 1.0]), np.pi), [0, 0, -TABLE_HEIGHT]
# grasp stand-off: stop 8 mm short of the surface (DetachableJoint locks at any gap;
# touching shoves the object and keeps pushing on it after the attach)
RADIUS = {'pitcher': 0.045 + 0.008, 'cup': 0.040 + 0.008}
SCALE_TOP = np.array([-0.4, 0.0, 0.78])   # models/scale plate top, world
INITIAL_LIQUID = 0.3                       # liquid_sim default [kg]
# rigid bodies as Gazebo computes them (`gz model -m <name> -l`), model frame
SHELL = {'pitcher': Body(0.402, np.array([0.0038, 0.0009, 0.0579]),
                         np.array([[9.44, -0.14, -0.57], [-0.14, 9.89, 0.03], [-0.57, 0.03, 7.20]]) * 1e-4),
         'cup': Body(0.349, np.array([-0.0042, 0.0, 0.0448]),
                     np.array([[5.69, 0.0, 0.15], [0.0, 6.60, -0.01], [0.15, -0.01, 4.92]]) * 1e-4)}
FULL_PITCHER = Pitcher(SHELL['pitcher'], bottom=np.array([0, 0, PITCHER['floor']]),
                       axis=np.array([0, 0, 1.0]), radius=PITCHER['radius'])


def in_tool(body, T_tool_obj):
    """Body given in the object frame -> tool0 frame."""
    R, p = T_tool_obj[:3, :3], T_tool_obj[:3, 3]
    return Body(body.m, R @ body.c + p, R @ body.I @ R.T)
SETTLE = 0.5


def reverse(path, start, speedup=1.0):
    """The same path driven backwards (speedup x faster), ending at `start`."""
    times, angles = path
    return times / speedup, np.vstack([angles[-2::-1], start])


class PourDemo(Node):
    def __init__(self):
        super().__init__('pour_demo', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.traj = self.create_publisher(JointTrajectory, '/dynamic_controller/joint_trajectory', 10)
        self.grip = {(o, a): self.create_publisher(Empty, f'/{o}/{a}', 10)
                     for o in ('pitcher', 'cup') for a in ('attach', 'detach')}
        self.held, self.T_tool_obj, self.liquid = None, np.eye(4), INITIAL_LIQUID
        self.payload_pub = self.create_publisher(Inertia, '/dynamic_controller/payload', 10)
        self.create_subscription(Float64MultiArray, '/liquid/estimate', self.on_estimate, 10)
        self.create_timer(0.05, self.publish_payload)

    def on_estimate(self, msg):
        if len(msg.data) == 3 and np.isfinite(msg.data[2]):     # scale-based estimate
            self.liquid = max(msg.data[2], 0.0)

    def publish_payload(self):
        if self.held is None:
            b = Body()
        else:
            body = FULL_PITCHER(self.liquid) if self.held == 'pitcher' else SHELL['cup']
            b = in_tool(body, self.T_tool_obj)
        msg = Inertia(m=float(b.m))
        msg.com.x, msg.com.y, msg.com.z = map(float, b.c)
        msg.ixx, msg.ixy, msg.ixz, msg.iyy, msg.iyz, msg.izz = map(
            float, b.I[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]])
        self.payload_pub.publish(msg)

    # ---- ROS helpers ---------------------------------------------------------
    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep_sim(self, seconds):
        end = self.sim_now() + seconds
        while self.sim_now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for(self, msg_type, topic, timeout=10.0):
        box = []
        sub = self.create_subscription(msg_type, topic, box.append, 10)
        end = time.time() + timeout
        while not box and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        self.destroy_subscription(sub)
        if not box:
            raise RuntimeError(f'nothing on {topic}')
        return box[0]

    def call(self, srv_type, name, request, timeout=10.0):
        client = self.create_client(srv_type, name)
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'service {name} not available')
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if future.result() is None:
            raise RuntimeError(f'{name} did not answer')
        return future.result()

    def joints(self):
        msg = self.wait_for(JointState, '/joint_states')
        return np.array([msg.position[list(msg.name).index(n)] for n in P.JOINT_NAMES])

    # ---- steps ---------------------------------------------------------------
    def effort_mode(self):
        """Activate forward_effort_controller (works without the ros2 control CLI)."""
        states = {c.name: c.state for c in self.call(
            ListControllers, '/controller_manager/list_controllers', ListControllers.Request()).controller}
        if states.get('forward_effort_controller') == 'active':
            return
        if 'forward_effort_controller' not in states:
            raise RuntimeError('forward_effort_controller not loaded: launch with dynamic:=true')
        self.wait_for(JointState, '/dynamic_controller/reference')    # controller is holding
        req = SwitchController.Request(
            activate_controllers=['forward_effort_controller'],
            deactivate_controllers=[n for n, s in states.items()
                                    if s == 'active' and n.startswith('forward_')],
            strictness=SwitchController.Request.BEST_EFFORT)
        if not self.call(SwitchController, '/controller_manager/switch_controller', req).ok:
            raise RuntimeError('switching to forward_effort_controller failed')
        print('forward_effort_controller active')
        self.sleep_sim(SETTLE)

    def locate(self, name, truth):
        """Object pose (base frame, origin at its base) from vision or Gazebo."""
        if truth:
            T = pose_from_tf(self.wait_for(TFMessage, f'/model/{name}/pose'), name)
        else:
            p = self.wait_for(PoseStamped, f'/vision/{name}/pose').pose
            T = np.eye(4)
            T[:3, :3] = rot(np.array([0, 0, 1.0]), 2 * np.arctan2(p.orientation.z, p.orientation.w))
            T[:3, 3] = [p.position.x, p.position.y, p.position.z]
        T_base = TO_BASE @ T
        print(f'{name}: world {np.round(T[:3, 3], 3).tolist()}')
        return T_base

    def run(self, label, path, start):
        """Send a planned (times, angles) path and wait it out in sim time."""
        times, angles = path
        msg = JointTrajectory(joint_names=list(P.JOINT_NAMES), points=[
            JointTrajectoryPoint(positions=[float(x) for x in q],
                                 time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9)))
            for t, q in zip(times, angles)])
        while self.traj.get_subscription_count() == 0:
            rclpy.spin_once(self, timeout_sec=0.1)
        print(f'{label} ({times[-1]:.1f} s sim)')
        self.traj.publish(msg)
        self.sleep_sim(times[-1] + SETTLE)
        return angles[-1]

    def gripper(self, obj, action, T_obj=None, q=None):
        """Attach/detach `obj`; on attach, T_obj (base) and q give the grasp transform."""
        for _ in range(3):
            self.grip[obj, action].publish(Empty())
            self.sleep_sim(0.2)
        if action == 'attach':
            self.T_tool_obj = np.linalg.inv(forward_kinematics(q)) @ T_obj
        self.held = obj if action == 'attach' else None

    def pick_place(self, name, T_obj, target, q):
        """Carry object `name` from T_obj (base) to `target` (base position)."""
        approach, lift = pick_motion(T_obj[:3, 3], RADIUS[name], q)
        q = self.run(f'approach {name}', approach, q)
        self.gripper(name, 'attach', T_obj, q)
        q = self.run('lift', lift, q)
        lower, retreat = place_motion(target, RADIUS[name], q)
        q = self.run(f'lower {name}', lower, q)
        self.gripper(name, 'detach')
        return self.run('retreat', retreat, q)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--angle', type=float, default=110.0, help='pour tilt [deg]')
    ap.add_argument('--pour-time', type=float, default=6.0, help='time to reach the tilt [s]')
    ap.add_argument('--hold', type=float, default=2.0, help='time held tilted [s]')
    ap.add_argument('--truth', action='store_true', help='use Gazebo poses instead of vision')
    ap.add_argument('--no-refill', action='store_true',
                    help='keep the liquid as it is (default: refill the pitcher, empty the mug)')
    args = ap.parse_args()

    rclpy.init()
    node = PourDemo()
    try:
        while node.sim_now() == 0.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        node.effort_mode()
        if not args.no_refill:
            print(node.call(Trigger, '/liquid_sim/reset', Trigger.Request()).message)
        T_p, T_c = node.locate('pitcher', args.truth), node.locate('cup', args.truth)
        lip = np.array(PITCHER['lip'])
        scale = (TO_BASE @ np.r_[SCALE_TOP, 1])[:3]

        q = node.run('home', home(node.joints()), node.joints())
        if np.hypot(*(T_c[:2, 3] - scale[:2])) > 0.03:
            q = node.pick_place('cup', T_c, scale, q)
            node.sleep_sim(1.0)                      # let the scale settle
            T_c = node.locate('cup', args.truth)
            q = node.run('home', home(q), q)         # clear of the mug before the next move
        print(node.call(Trigger, '/liquid_estimator/tare', Trigger.Request()).message)

        approach, lift = pick_motion(T_p[:3, 3], RADIUS['pitcher'], q)
        q = node.run('approach pitcher', approach, q)
        node.gripper('pitcher', 'attach', T_p, q)
        T_tool_pitcher = node.T_tool_obj
        q = node.run('lift', lift, q)
        q = node.run('over cup', over_cup(T_c[:3, 3], CUP['rim'], 0.03, T_tool_pitcher, lip, q), q)
        upright = q
        tip = pour(np.radians(args.angle), args.pour_time, T_tool_pitcher, lip, q)
        q = node.run('pour', tip, q)
        node.sleep_sim(args.hold)
        q = node.run('untilt', reverse(tip, upright, 1.5), q)
        lower, retreat = place_motion(T_p[:3, 3], RADIUS['pitcher'], q)
        q = node.run('put pitcher back', lower, q)
        node.gripper('pitcher', 'detach')
        q = node.run('retreat', retreat, q)
        node.run('home', home(q), q)
        print('done')
    except (RuntimeError, ValueError, KeyboardInterrupt) as exc:
        print(f'aborted: {exc}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
