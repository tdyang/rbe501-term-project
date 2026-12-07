"""ROS 2 node: localize the mug and pitcher with the overhead RGB-D camera
(perception/localize.py).

Subscribes
    /camera/image, /camera/depth_image, /camera/camera_info   overhead RGB-D
    /model/{cup,pitcher}/pose   tf2_msgs/TFMessage   Gazebo ground truth (error log only)
    tf world -> camera_optical_frame
Publishes
    /vision/{cup,pitcher}/pose   geometry_msgs/PoseStamped   base center + yaw, world frame
    /vision/debug_image          sensor_msgs/Image           detections drawn on the RGB
Parameters
    z_min (0.79 m, above the table and the scale plate), cup_radius (0.040), pitcher_radius (0.045),
    rate (2.0 Hz, frames processed per second; the camera publishes 15)
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener

from barista_control.model.liquid import CUP, PITCHER
from barista_control.nodes.liquid_sim import pose_from_tf
from barista_control.perception.localize import color_masks, localize, world_points

# object height (top of rim above its base) and yaw offset of the handle/spout,
# which points along model -x (mug handle) / +x (pitcher spout)
OBJECTS = {'cup': (CUP['rim'], np.pi), 'pitcher': (PITCHER['rim'], 0.0)}
COLORS = {'cup': (255, 255, 0), 'pitcher': (0, 255, 0)}


def image_array(msg):
    if msg.encoding == '32FC1':
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
    return rgb[..., ::-1].copy() if msg.encoding.startswith('bgr') else rgb.copy()


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        for name, default in [('z_min', 0.79), ('cup_radius', 0.040), ('pitcher_radius', 0.045),
                              ('rate', 2.0)]:
            self.declare_parameter(name, default)
        self.rgb = self.K = None
        self.last = -np.inf
        self.truth = {}
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(Image, '/camera/image', self.on_rgb, 2)
        self.create_subscription(Image, '/camera/depth_image', self.on_depth, 2)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info, 2)
        for name in OBJECTS:
            self.create_subscription(TFMessage, f'/model/{name}/pose',
                                     lambda m, n=name: self.truth.__setitem__(n, pose_from_tf(m, n)), 2)
        self.pubs = {n: self.create_publisher(PoseStamped, f'/vision/{n}/pose', 10) for n in OBJECTS}
        self.debug_pub = self.create_publisher(Image, '/vision/debug_image', 2)

    def on_rgb(self, msg):
        self.rgb = image_array(msg)

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def camera_pose(self):
        try:
            t = self.tf.lookup_transform('world', 'camera_optical_frame', Time()).transform
        except Exception:       # tf2 raises several lookup exception types
            return None
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        return T

    def on_depth(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last < 1.0 / self.get_parameter('rate').value:
            return
        self.last = now
        T_wc = self.camera_pose()
        if self.rgb is None or self.K is None or T_wc is None:
            return
        depth = image_array(msg)
        if depth.shape != self.rgb.shape[:2]:
            return
        pts = world_points(depth, self.K, T_wc)
        masks, debug, report = color_masks(self.rgb), self.rgb.copy(), []
        for name, (height, yaw_off) in OBJECTS.items():
            hit = localize(masks[name], pts, self.K, T_wc, self.get_parameter(f'{name}_radius').value,
                           self.get_parameter('z_min').value)
            if hit is None:
                report.append(f'{name}: not found')
                continue
            x, y, z_top, yaw, _ = hit
            yaw += yaw_off
            pose = PoseStamped()
            pose.header.stamp, pose.header.frame_id = msg.header.stamp, 'world'
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = x, y, z_top - height
            pose.pose.orientation.z, pose.pose.orientation.w = np.sin(yaw / 2), np.cos(yaw / 2)
            self.pubs[name].publish(pose)
            self.draw(debug, T_wc, np.array([x, y, z_top]), yaw - yaw_off, name)
            T = self.truth.get(name)
            if T is not None:
                err = np.hypot(x - T[0, 3], y - T[1, 3])
                yaw_true = np.arctan2(T[1, 0], T[0, 0])
                report.append(f'{name}: xy error {1000 * err:.1f} mm, yaw error '
                              f'{np.degrees(np.angle(np.exp(1j * (yaw - yaw_true)))):.1f} deg')
        self.get_logger().info(' | '.join(report), throttle_duration_sec=2.0)
        out = Image(height=debug.shape[0], width=debug.shape[1], encoding='rgb8',
                    step=3 * debug.shape[1], data=debug.tobytes())
        out.header = msg.header
        self.debug_pub.publish(out)

    def draw(self, img, T_wc, p, yaw, name):
        """Circle at the detected center and a line toward the handle/spout."""
        def px(pw):
            pc = T_wc[:3, :3].T @ (pw - T_wc[:3, 3])
            return tuple(int(v) for v in (self.K @ (pc / pc[2]))[:2])
        tip = p + 0.08 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        cv2.circle(img, px(p), 6, COLORS[name], 2)
        cv2.line(img, px(p), px(tip), COLORS[name], 2)
        cv2.putText(img, name, px(p), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 1)


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
