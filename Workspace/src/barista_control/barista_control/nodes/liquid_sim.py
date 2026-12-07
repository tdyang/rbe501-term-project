"""ROS 2 node: ground-truth liquid for the pour (see model/liquid.py).

Reads the pitcher/cup poses from Gazebo, tilts and sloshes the liquid, pours it over
the spout into the cup (or spills it), and pushes the liquid weight back into
Gazebo, where it loads the wrist F/T, the joint torques and (via the cup) the scale.
With `inertial`, the load is the d'Alembert force m (g - a) at the liquid COM, a being
the COM's world acceleration (pitcher motion, swing about the wrist, slosh).

Subscribes
    /model/pitcher/pose, /model/cup/pose   tf2_msgs/TFMessage   Gazebo model poses
Publishes
    /liquid/wrench   ros_gz_interfaces/EntityWrench   liquid load at its COM as a world
                     frame wrench about the link origin, per vessel link (applied by
                     barista_liquid_gz LiquidSystem)
    /liquid/visual   ros_gz_interfaces/Float32Array   cylinders drawn in the Gazebo GUI
    /liquid/truth    std_msgs/Float64MultiArray       [pitcher, cup, spilled, flow] kg, kg/s
Services
    ~/reset          std_srvs/Trigger   refill the pitcher (initial_liquid), empty the cup
Parameters
    initial_liquid (0.3 kg; the mug holds ~0.37 kg), density (1000.0), slosh_damping (0.05),
    spout_width (0.028 m), table_z (0.75 m, where spilled liquid lands), inertial (true),
    accel_cutoff_hz (5.0, low-pass on the finite-difference accelerations; poses are 30 Hz)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.msg import EntityWrench, Float32Array
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64MultiArray, MultiArrayDimension
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage

from barista_control.model.liquid import (CUP, PITCHER, Accel, LiquidSim, Vessel,
                                          liquid_wrench, visuals)

FIELDS = ['pitcher', 'cup', 'spilled', 'flow']


def pose_from_tf(msg, name):
    """4x4 world pose of model `name` from a PosePublisher TFMessage (or None)."""
    for t in msg.transforms:
        if t.child_frame_id.split('::')[-1] == name or len(msg.transforms) == 1:
            T = np.eye(4)
            r, p = t.transform.rotation, t.transform.translation
            T[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
            T[:3, 3] = [p.x, p.y, p.z]
            return T
    return None


def wrench_msg(entity, f, tau, now):
    w = EntityWrench()
    w.header.stamp, w.entity.name = now, entity
    w.wrench.force.x, w.wrench.force.y, w.wrench.force.z = map(float, f)
    w.wrench.torque.x, w.wrench.torque.y, w.wrench.torque.z = map(float, tau)
    return w


class LiquidSimNode(Node):
    def __init__(self):
        super().__init__('liquid_sim')
        for name, default in [('initial_liquid', 0.3), ('density', 1000.0),
                              ('slosh_damping', 0.05), ('spout_width', 0.028),
                              ('table_z', 0.75), ('inertial', True),
                              ('accel_cutoff_hz', 5.0)]:
            self.declare_parameter(name, default)
        prm = lambda n: self.get_parameter(n).value
        self.sim = LiquidSim(Vessel(**PITCHER), Vessel(**CUP), prm('initial_liquid'),
                             prm('density'), prm('spout_width'), prm('slosh_damping'))
        self.table_z, self.inertial = prm('table_z'), prm('inertial')
        self.T_c, self.t = None, None
        # world accelerations: pitcher origin (drives slosh), pitcher and cup liquid COMs
        self.acc = {k: Accel(prm('accel_cutoff_hz')) for k in ('pitcher', 'pitcher_com', 'cup_com')}
        self.create_subscription(TFMessage, '/model/pitcher/pose', self.on_pitcher, 10)
        self.create_subscription(TFMessage, '/model/cup/pose', self.on_cup, 10)
        self.wrench_pub = self.create_publisher(EntityWrench, '/liquid/wrench', 10)
        self.visual_pub = self.create_publisher(Float32Array, '/liquid/visual', 10)
        self.truth_pub = self.create_publisher(Float64MultiArray, '/liquid/truth', 10)
        self.create_service(Trigger, '~/reset', self.on_reset)

    def on_reset(self, _req, res):
        m0 = self.get_parameter('initial_liquid').value
        self.sim.reset(m0)
        res.success, res.message = True, f'pitcher refilled with {m0} kg, cup emptied'
        return res

    def on_cup(self, msg):
        self.T_c = pose_from_tf(msg, 'cup')

    def on_pitcher(self, msg):
        T_p = pose_from_tf(msg, 'pitcher')
        if T_p is None or self.T_c is None:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        dt, self.t = (t - self.t if self.t is not None else 0.0), t
        a = self.acc['pitcher'].update(t, T_p[:3, 3])
        if not 0 < dt < 0.5:          # first message, or sim paused/reset
            return
        sim, s = self.sim, self.sim.step(T_p, self.T_c, dt, a)
        now = self.get_clock().now().to_msg()
        for name, vessel, T, m, up in [
                ('pitcher', sim.pitcher, T_p, s.pitcher, T_p[:3, :3].T @ sim.n_world),
                ('cup', sim.cup, self.T_c, s.cup, self.T_c[2, :3])]:
            com = vessel.fill(m / sim.rho, up)[1]
            a_com = self.acc[f'{name}_com'].update(t, (T @ np.r_[com, 1])[:3]) \
                if com is not None else np.zeros(3)
            f, tau = liquid_wrench(m, com, T[:3, :3], a_com if self.inertial else np.zeros(3))
            self.wrench_pub.publish(wrench_msg(f'{name}::link', f, tau, now))
        self.visual_pub.publish(Float32Array(
            data=visuals(sim, T_p, self.T_c, self.table_z).astype(np.float32).ravel().tolist()))
        out = Float64MultiArray(data=[s.pitcher, s.cup, s.spilled, s.flow])
        out.layout.dim = [MultiArrayDimension(label=','.join(FIELDS), size=4, stride=4)]
        self.truth_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = LiquidSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
