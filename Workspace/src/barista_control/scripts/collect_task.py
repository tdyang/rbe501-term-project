#!/usr/bin/env python3
"""Record the full barista task (cup to scale, pour, serve) into a rosbag.

Start a fresh sim first (objects at their start poses, pitcher full):
    ros2 launch barista_liquid_gz barista_liquid.launch.xml dynamic:=true
then, with the workspace sourced:
    python3 scripts/collect_task.py [-o bags/task] [--payload gazebo]       # then scripts/analyze_task.py <bag>
"""
import argparse
import os
import sys
import time

import rclpy

from barista_control.model.liquid import CUP_SHELL, PITCHER_SHELL
from barista_control.nodes import barista_task
from barista_control.nodes.barista_task import BaristaTask
from collect_pitcher import start_bag, stop_bag

TOPICS = ['/joint_states', '/dynamic_controller/reference', '/dynamic_controller/tracking_error',
          '/dynamic_controller/payload', '/wrist_ft', '/scale/wrench',
          '/liquid/held_mass', '/liquid/estimate', '/liquid/truth',
          '/cup/attach', '/cup/detach', '/pitcher/attach', '/pitcher/detach']


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('-o', '--out', default=f'bags/task_{time.strftime("%Y%m%d_%H%M%S")}')
    ap.add_argument('--payload', choices=['task', 'gazebo'], default='task',
                    help="payload masses sent to the controller: barista_task's, or Gazebo's "
                         '(cup shell; pitcher shell + initial liquid)')
    ap.add_argument('--initial-liquid', type=float, default=0.3)
    args = ap.parse_args()
    if args.payload == 'gazebo':
        barista_task.CUP.mass = CUP_SHELL.m
        barista_task.PITCHER.mass = PITCHER_SHELL.m + args.initial_liquid

    rclpy.init()
    node = BaristaTask()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    bag = start_bag(args.out, TOPICS)
    try:
        node.sleep(1.0)                     # sensors at rest before the first move
        node.run()
        node.sleep(2.0)                     # let the served cup settle
        print(f'recorded {args.out}\n  python3 scripts/analyze_task.py {args.out}')
        return 0
    except (ValueError, RuntimeError, KeyboardInterrupt) as exc:
        print(f'aborted: {exc!r}', file=sys.stderr)
        return 1
    finally:
        stop_bag(bag)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
