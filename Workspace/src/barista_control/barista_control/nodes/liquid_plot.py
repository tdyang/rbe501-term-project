"""ROS 2 node: live plot of the liquid in the pitcher, truth vs. the three estimates.

Subscribes /liquid/truth ([pitcher, cup, spilled, flow]) and /liquid/estimate
([arm, wrist, scale]); x axis is sim time, cleared when the sim restarts.
Parameter: window (60.0 s shown).
"""
import threading
import time

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from matplotlib.animation import FuncAnimation
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray

LINES = {  # label: (topic, index, style)
    'pitcher (truth)': ('truth', 0, 'k-'),
    'mug (truth)': ('truth', 1, 'k--'),
    'spilled (truth)': ('truth', 2, 'k:'),
    'arm torques': ('estimate', 0, 'C0-'),
    'wrist F/T': ('estimate', 1, 'C1-'),
    'scale': ('estimate', 2, 'C2-'),
}


class LiquidPlot(Node):
    def __init__(self):
        super().__init__('liquid_plot', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.declare_parameter('window', 60.0)
        self.data = {k: [] for k in ('truth', 'estimate')}     # (t, values)
        self.lock = threading.Lock()
        self.wall = None            # wall time of the last message
        for k in self.data:
            self.create_subscription(Float64MultiArray, f'/liquid/{k}',
                                     lambda m, k=k: self.on_msg(k, m), 10)

    def on_msg(self, key, msg):
        t = self.get_clock().now().nanoseconds * 1e-9
        with self.lock:
            if self.data[key] and t < self.data[key][-1][0] - 1.0:   # sim restarted
                for v in self.data.values():
                    v.clear()
            self.data[key].append((t, list(msg.data)))
            self.wall = time.time()

    def series(self, key, i):
        with self.lock:
            pts = [(t, v[i]) for t, v in self.data[key] if len(v) > i]
        return np.array(pts).reshape(-1, 2)


def spin(node):
    try:
        rclpy.spin(node)
    except Exception:               # ExternalShutdownException when the window closes
        pass


def main(args=None):
    rclpy.init(args=args)
    node = LiquidPlot()
    spinner = threading.Thread(target=spin, args=(node,))
    spinner.start()
    fig, ax = plt.subplots(figsize=(10, 5))
    lines = {k: ax.plot([], [], style, label=k)[0] for k, (_, _, style) in LINES.items()}
    ax.set(xlabel='sim time [s]', ylabel='liquid [kg]', title='Liquid in the pitcher')
    ax.legend(loc='upper right')
    ax.grid(True)

    def update(_):
        t_max, window = 0.0, node.get_parameter('window').value
        for k, (key, i, _) in LINES.items():
            s = node.series(key, i)
            s[s[:, 1] < -0.1, 1] = np.nan       # arm/wrist read -shell_mass when not holding
            lines[k].set_data(s[:, 0], s[:, 1])
            if len(s):
                t_max = max(t_max, s[-1, 0])
        ax.set_xlim(max(0.0, t_max - window), max(t_max, 1.0))
        stale = node.wall is None or time.time() - node.wall > 3.0
        ax.set_title('Liquid in the pitcher' + ('  (waiting for /liquid/truth: is the sim running?)'
                                                 if stale else ''))
        ax.set_ylim(-0.05, 0.45)
        return list(lines.values())

    anim = FuncAnimation(fig, update, interval=200, cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        rclpy.try_shutdown()        # stops spin(), then the thread can be joined
        spinner.join()
        node.destroy_node()


if __name__ == '__main__':
    main()
