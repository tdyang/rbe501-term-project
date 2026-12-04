"""ROS 2 node: how much liquid is left in the pitcher, three independent ways.

    arm     joint torques minus the arm's own gravity/Coriolis torques, regressed onto
            the payload [M, M c] (model/load_estimation.py); liquid = M - shell_mass
    wrist   wrist F/T force (payload.MassEstimator); liquid = M - wrist_3 - shell_mass
    scale   initial_liquid - (scale load - tare): what the cup has received

Subscribes
    /robot_description  std_msgs/String           arm model (transient local)
    /joint_states       sensor_msgs/JointState    q, qd (and effort if effort_topic is it)
    effort_topic        sensor_msgs/JointState    joint torques; default the dynamic
                                                  controller's commanded torques
    /wrist_ft           geometry_msgs/WrenchStamped
    /scale/wrench       geometry_msgs/WrenchStamped
Publishes
    /liquid/estimate    std_msgs/Float64MultiArray  [arm, wrist, scale] kg (nan = no data)
    /liquid/held_mass   std_msgs/Float64            wrist F/T mass below wrist_3: whatever
                                                    is held, shell included (nan = no data)
    /dynamic_controller/payload  geometry_msgs/Inertia  arm estimate [M, c] as a point
                                                        mass in tool0, if publish_payload
Services
    ~/tare   std_srvs/Trigger   zero the scale (call with the empty cup on it)
Parameters
    effort_topic ('/dynamic_controller/reference'), initial_liquid (0.3 kg),
    shell_mass (0.402 kg, from `gz model -m pitcher -l`; auto-inertia fills the
    convex hulls, so it is heavier than the hollow mesh), forgetting (0.995),
    ft_cutoff_hz (1.0), publish_payload (false)

The arm estimate assumes slow motion (quasi-static) and an effort-controlled arm:
under computed torque the commanded torque settles to the true gravity load.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import Inertia, WrenchStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, MultiArrayDimension, String
from std_srvs.srv import Trigger

from barista_control.model import ur5_params as P
from barista_control.model.dynamics import UR5Dynamics
from barista_control.model.kinematics import forward_kinematics
from barista_control.model.load_estimation import RLS, payload_regressor
from barista_control.model.payload import GRAVITY, MassEstimator

WRIST_3_MASS = 0.1879     # included in the wrist F/T reading (barista_sensors.xacro)
PLATE_MASS = 0.2          # scale plate above the load cell (models/scale)


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class LiquidEstimator(Node):
    def __init__(self):
        super().__init__('liquid_estimator')
        for name, default in [('effort_topic', '/dynamic_controller/reference'),
                              ('initial_liquid', 0.3), ('shell_mass', 0.402),
                              ('forgetting', 0.995), ('ft_cutoff_hz', 1.0),
                              ('publish_payload', False)]:
            self.declare_parameter(name, default)
        prm = self.param
        self.dyn = self.q = self.qd = None
        self.rls = RLS(4, prm('forgetting'))
        self.ft = MassEstimator(prm('ft_cutoff_hz'))
        self.est = np.full(3, np.nan)       # arm, wrist, scale
        self.held = np.nan                  # wrist mass below wrist_3
        self.scale_load = self.tare = None
        self.last_ft = None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/robot_description', self.on_description, latched)
        self.create_subscription(JointState, '/joint_states', self.on_joint_state, 10)
        if prm('effort_topic') != '/joint_states':
            self.create_subscription(JointState, prm('effort_topic'), self.on_effort, 10)
        self.create_subscription(WrenchStamped, '/wrist_ft', self.on_wrist, 50)
        self.create_subscription(WrenchStamped, '/scale/wrench', self.on_scale, 50)
        self.create_service(Trigger, '~/tare', self.on_tare)
        self.est_pub = self.create_publisher(Float64MultiArray, '/liquid/estimate', 10)
        self.held_pub = self.create_publisher(Float64, '/liquid/held_mass', 10)
        self.payload_pub = self.create_publisher(Inertia, '/dynamic_controller/payload', 10)
        self.create_timer(0.05, self.publish)

    def param(self, name):
        return self.get_parameter(name).value

    @staticmethod
    def joints(msg, field):
        idx = {n: i for i, n in enumerate(msg.name)}
        vals = getattr(msg, field)
        if not all(n in idx for n in P.JOINT_NAMES) or len(vals) < len(msg.name):
            return None
        return np.array([vals[idx[n]] for n in P.JOINT_NAMES])

    def on_description(self, msg):
        if self.dyn is None:
            self.dyn = UR5Dynamics.from_urdf_string(msg.data)    # arm only, no payload

    def on_joint_state(self, msg):
        self.q, self.qd = self.joints(msg, 'position'), self.joints(msg, 'velocity')
        if self.param('effort_topic') == '/joint_states':
            self.on_effort(msg)

    def on_effort(self, msg):
        tau = self.joints(msg, 'effort')
        if tau is None or self.dyn is None or self.q is None or self.qd is None:
            return
        resid = tau - self.dyn.gravity(self.q) - self.dyn.coriolis(self.q, self.qd)
        self.est[0] = self.rls.update(payload_regressor(self.q), resid)[0] \
            - self.param('shell_mass')

    def on_wrist(self, msg):
        if self.q is None:
            return
        t, f = _stamp(msg), msg.wrench.force
        dt = t - self.last_ft if self.last_ft is not None else 0.0
        self.last_ft = t
        if not 0 < dt < 0.5:
            return
        R = forward_kinematics(self.q)[:3, :3]       # robot base is upright in world
        self.held = self.ft.update(np.array([f.x, f.y, f.z]), R, dt) - WRIST_3_MASS
        self.est[1] = self.held - self.param('shell_mass')

    def on_scale(self, msg):
        self.scale_load = msg.wrench.force.z / -GRAVITY[2] - PLATE_MASS
        if self.tare is not None:
            self.est[2] = self.param('initial_liquid') - (self.scale_load - self.tare)

    def on_tare(self, _req, res):
        res.success = self.scale_load is not None
        if res.success:
            self.tare = self.scale_load
        res.message = f'scale tared at {self.tare} kg' if res.success else 'no scale data yet'
        return res

    def publish(self):
        out = Float64MultiArray(data=[float(v) for v in self.est])
        out.layout.dim = [MultiArrayDimension(label='arm,wrist,scale', size=3, stride=3)]
        self.est_pub.publish(out)
        self.held_pub.publish(Float64(data=float(self.held)))
        M, h = self.rls.x[0], self.rls.x[1:]
        if self.param('publish_payload') and M > 0.05:
            msg = Inertia(m=float(M))
            msg.com.x, msg.com.y, msg.com.z = map(float, h / M)
            self.payload_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LiquidEstimator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
