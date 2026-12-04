import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.duration import Duration
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription

# commanding the arm
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# reading the controller and the world
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped, WrenchStamped
from tf2_msgs.msg import TFMessage
from scipy.spatial.transform import Rotation

# attach detach and payload
from std_msgs.msg import Empty
from geometry_msgs.msg import Inertia, Vector3

# zeroing the scale
from std_srvs.srv import Trigger

# planner stuff
from barista_control.model import ur5_params as P
from barista_control.planning.planner import (GRASP_HEIGHT, WRIST_3, JointAngles, Path, Pose, Position,
                                              home, lift, lower, pick_motion, place_motion, tilt)

# pouring about the spout lip
from barista_control.model import liquid
from barista_control.model.kinematics import forward_kinematics
from barista_control.nodes.liquid_sim import pose_from_tf
from barista_control.planning.pour import over_cup, pour as pour_motion

# objects origin at bottom center, mass from mesh
@dataclass
class Item:
    name: str
    mass: float
    height: float
    radius: float

# m kg s (sim time)
TABLE_HEIGHT: float = 0.75 # base sits on table top
SCALE_TOP: Position = np.array([-0.4, 0.0, 0.78]) # world scale top

# pouring, only works for current scale and pitcher yaw, redo if moved
# pitcher 7 cm from cup 2 cm above rim
# TODO: Might change when pouring is added
CUP = Item('cup', mass=0.18, height=0.105, radius=0.048)
PITCHER = Item('pitcher', mass=0.16, height=0.123, radius=0.053)
POUR_POSITION: Position = np.array([-0.431, 0.063, 0.905]) # from world sdf
SERVE_POSITION: Position = np.array([-0.6, -0.3, 0.75])

POUR_DIRECTION: float = -1.0
POUR_ANGLE: float = 1.6
POUR_MASS: float = 0.2 
POUR_HOLD: float = 2.0
POUR_TIME: float = 6.0
POUR_CLEARANCE: float = 0.03
LIP: Position = np.array(liquid.PITCHER['lip']) # spout lip in the pitcher frame

# world to base pose
WORLD_TO_BASE: Pose = np.array([[-1.0, 0.0, 0.0, 0.0],
                                [0.0, -1.0, 0.0, 0.0],
                                [0.0, 0.0, 1.0, -TABLE_HEIGHT],
                                [0.0, 0.0, 0.0, 1.0]])


# ----------- helpers

# world to base frame
def world_to_base(point: Position) -> Position:
    x, y, z = point
    return np.array([-x, -y, z - TABLE_HEIGHT])


class BaristaTask(Node):
    def __init__(self) -> None:
        super().__init__('barista_task', parameter_overrides=[Parameter('use_sim_time', value=True)])

        # publishers
        self.trajectory_pub = self.create_publisher(
            JointTrajectory, 
            '/dynamic_controller/joint_trajectory', 
            10)
        
        self.payload_pub = self.create_publisher(
            Inertia, 
            '/dynamic_controller/payload', 
            10)

        # dict w/ all grasp topics
        self.attach_pubs: dict[str, Publisher] = {name: self.create_publisher(Empty, f'/{name}/attach', 10)
                            for name in (CUP.name, PITCHER.name)}
        self.detach_pubs: dict[str, Publisher] = {name: self.create_publisher(Empty, f'/{name}/detach', 10)
                            for name in (CUP.name, PITCHER.name)}

        # subscriptions
        self.scale_force: float | None = None
        self.arm: JointAngles | None = None
        self.held_object_pose: Pose = np.eye(4)
        self.create_subscription(WrenchStamped, '/scale/wrench', self.update_scale_force, 10)
        self.create_subscription(JointState, '/dynamic_controller/reference', self.update_arm, 10)

        # services
        self.tare_client = self.create_client(Trigger, '/liquid_estimator/tare')

    # --------- helpers
    def update_scale_force(self, msg: WrenchStamped):
        self.scale_force = msg.wrench.force.z

    def update_arm(self, msg: JointState):
        self.arm = np.array(msg.position)

    def clock_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_until(self, condition: Callable[[], bool], seconds: float) -> bool:
        end: float = self.clock_now() + seconds

        while self.clock_now() < end:
            rclpy.spin_once(self, timeout_sec = 0.05)
            if condition():
                return True
        return False

    def sleep(self, seconds: float):
        end: float = self.clock_now() + seconds
        while self.clock_now() < end:
            rclpy.spin_once(self, timeout_sec = 0.05)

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
    
    # in base frame
    def object_position(self, name: str) -> Position:
        return self.object_pose(name)[:3, 3]

    def object_pose(self, name: str) -> Pose:
        #convert tf to pose message
        pose = self.wait_for(PoseStamped, f'/vision/{name}/pose').pose
        world_pose: Pose = np.eye(4)
        world_pose[:3, :3] = Rotation.from_quat([pose.orientation.x, pose.orientation.y,
                                                 pose.orientation.z, pose.orientation.w]).as_matrix()
        world_pose[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
        return WORLD_TO_BASE @ world_pose

    # ----------- arm

    # send path to controller
    def pub_path(self, path: Path):
        times, angles = path
        trajectory = JointTrajectory(joint_names = P.JOINT_NAMES)
        for seconds, joint_angles in zip(times, angles):
            point = JointTrajectoryPoint(
                positions = joint_angles.tolist(), time_from_start = Duration(seconds = seconds).to_msg())
            trajectory.points.append(point)
        self.trajectory_pub.publish(trajectory)

    def move(self, path: Path):
        times, _ = path
        self.pub_path(path)
        # time.sleep(0.5)
        self.sleep(times[-1] + 0.5) # avoid hanging

    def attach(self, item: Item):
        self.attach_pubs[item.name].publish(Empty())
        com_pos = Vector3(x = item.height / 2 - GRASP_HEIGHT, 
                        y = 0.0, 
                        z = item.radius)
        self.payload_pub.publish(Inertia(m = item.mass, com = com_pos))

    def detach(self, item: Item):
        self.detach_pubs[item.name].publish(Empty())
        self.payload_pub.publish(Inertia(m = 0.0))

    # zero the scale with the empty cup on it, so /liquid/estimate[2] is the liquid left
    def tare_scale(self):
        if not self.tare_client.wait_for_service(timeout_sec = 5.0):
            raise RuntimeError('/liquid_estimator/tare not available: is liquid_estimator running?')
        future = self.tare_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec = 5.0)
        self.get_logger().info('scale tared')

    # ----------- steps

    # objects start welded so release and go home
    def release_and_home(self):
        self.arm = np.array(self.wait_for(JointState, '/dynamic_controller/reference').position)
        self.wait_for(WrenchStamped, '/scale/wrench')
        # time.sleep(0.5)
        #  self.sleep(times[-1] + 0.5)
        self.sleep(0.5)
        for item in (CUP, PITCHER):
            self.detach(item)
        self.move(home(self.arm))
    
    def pick(self, item: Item, position: Position):
        approach_path, lift_path = pick_motion(position, item.radius, self.arm)
        self.move(approach_path)

        self.held_object_pose = np.linalg.inv(forward_kinematics(self.arm)) @ self.object_pose(item.name)
        self.attach(item)
        # self.get_logger().info('attach')
        self.move(lift_path)

    def place(self, item: Item, target: Position):
        lower_path, retreat_path = place_motion(target, item.radius, self.arm)
        self.move(lower_path)
        self.detach(item)
        # self.get_logger().info('detach')
        self.move(retreat_path)

    # how far the held pitcher is tilted from upright
    def pitcher_tilt(self) -> float:
        pitcher_rotation = (forward_kinematics(self.arm) @ self.held_object_pose)[:3, :3]
        return float(np.arccos(np.clip(pitcher_rotation[2, 2], -1.0, 1.0)))

    # pitcher over cup, tilt until cup full, tip back
    def pour(self, cup: Position):
        self.move(over_cup(cup, liquid.CUP['rim'], POUR_CLEARANCE, self.held_object_pose, LIP, self.arm))
        force_before = self.scale_force

        tilt_path: Path = pour_motion(POUR_ANGLE, POUR_TIME, self.held_object_pose, LIP, self.arm)
        tilt_times, _ = tilt_path
        tilt_duration: float = tilt_times[-1]
        self.pub_path(tilt_path)

        def cup_full() -> bool:
            return (self.scale_force - force_before) / 9.81 >= POUR_MASS # gravity

        if not self.wait_until(cup_full, tilt_duration + POUR_HOLD):
            self.get_logger().warn(f'scale never reached {POUR_MASS} kg, tipping back')

        # tilt early?
        # tip back about the lip by however far it got
        tilted: float = self.pitcher_tilt()
        self.move(pour_motion(angle=-tilted, seconds = max(tilted / POUR_ANGLE * POUR_TIME, 1.0),
                              T_tool_pitcher = self.held_object_pose, lip= LIP, start= self.arm))

    def run(self):
        self.get_logger().info('release objects, go home')
        self.release_and_home()
        scale_top: Position = world_to_base(SCALE_TOP)

        self.get_logger().info('cup onto the scale')
        cup_start: Position = self.object_position(CUP.name)
        self.pick(CUP, cup_start)
        self.place(CUP, scale_top)
        cup: Position = self.object_position(CUP.name)
        self.tare_scale()

        self.get_logger().info('pour')
        pitcher_start: Position = self.object_position(PITCHER.name)
        self.pick(PITCHER, pitcher_start)
        self.pour(cup)

        self.get_logger().info('pitcher back, home')
        self.move(lift(self.arm))
        self.place(PITCHER, pitcher_start)

        self.get_logger().info('serve the cup')
        full_cup: Position = self.object_position(CUP.name)
        self.pick(CUP, full_cup)
        self.place(CUP, world_to_base(SERVE_POSITION))
        self.move(home(self.arm))
        
        self.get_logger().info('done')



def main(args: list[str] | None = None):
    rclpy.init(args=args)
    node = BaristaTask()
    try:
        node.run()
    except (ValueError, RuntimeError) as error:       # ValueError means plan failed
        node.get_logger().error(f'stopped: {error}')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
