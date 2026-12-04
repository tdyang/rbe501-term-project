#!/usr/bin/env python3
"""Wrist F/T vs. scale on a recorded barista task (scripts/collect_task.py).

Prints the hand-off table (model/weighing.py), writes <bag>/weighing.csv and
<bag>/weighing.png (held mass vs. scale load over the whole sequence, with truth).
    python3 scripts/analyze_task.py bags/task_<stamp> [--show]
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from barista_control.model.payload import GRAVITY
from barista_control.model.weighing import compare, still_segments, truth_loads

PLATE_MASS = 0.2                                      # scale plate above the load cell
WRIST, SCALE, TRUTH = '#257de0', '#f47230', '#555555'  # categorical slots 1, 2; neutral


def read_bag(path):
    """{topic: [(t_sim, msg)]}"""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    out = {k: [] for k in types}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        out[topic].append((stamp * 1e-9, deserialize_message(data, types[topic])))
    return out


def series(msgs, f):
    t = np.array([t for t, _ in msgs])
    return t, np.array([f(m) for _, m in msgs])


def load(path):
    b = read_bag(path)
    missing = [k for k in ('/liquid/held_mass', '/scale/wrench', '/liquid/truth',
                           '/dynamic_controller/reference') if not b.get(k)]
    if missing:
        raise SystemExit(f'{path}: no messages on {missing}')
    events = [(t, topic.split('/')[1], topic.split('/')[2]) for topic in b
              if topic.endswith(('/attach', '/detach')) for t, _ in b[topic]]
    held = series(b['/liquid/held_mass'], lambda m: m.data)
    scale = series(b['/scale/wrench'], lambda m: m.wrench.force.z / -GRAVITY[2] - PLATE_MASS)
    truth = series(b['/liquid/truth'], lambda m: list(m.data))
    t_ref, qd_ref = series(b['/dynamic_controller/reference'], lambda m: list(m.velocity))
    return held, scale, truth, still_segments(t_ref, qd_ref), events


def report(rows, path):
    fmt = lambda v: '' if np.isnan(v) else f'{v:.4f}'
    print(f'{"kg":20s}{"wrist":>9s}{"scale":>9s}{"truth":>9s}{"wrist err":>11s}{"scale err":>11s}')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['quantity', 'wrist', 'scale', 'truth', 'wrist_err', 'scale_err'])
        for label, wr, sc, tr in rows:
            vals = [wr, sc, tr, wr - tr, sc - tr]
            print(f'{label:20s}' + ''.join(f'{fmt(v):>{n}s}' for v, n in zip(vals, [9, 9, 9, 11, 11])))
            w.writerow([label.strip()] + [fmt(v) for v in vals])


def plot(held, scale, truth, segs, events, path):
    t0 = min(held[0][0], scale[0][0])
    held_true, scale_true = truth_loads(held[0], truth, events), truth_loads(scale[0], truth, events)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, (t, y), (tt, yt), color, name in [
            (axes[0], held, (held[0], held_true[0]), WRIST, 'wrist F/T: held mass'),
            (axes[1], scale, (scale[0], scale_true[1]), SCALE, 'scale: load')]:
        for a, b in segs:
            ax.axvspan(a - t0, b - t0, color='#000000', alpha=0.05, lw=0)
        for t_e, item, kind in events:
            ax.axvline(t_e - t0, color='#999999', lw=0.8, ls='-' if kind == 'attach' else ':')
        ax.plot(tt - t0, yt, color=TRUTH, lw=1.5, ls='--', label='truth')
        ax.plot(t - t0, y, color=color, lw=1.5, label='measured')
        ax.set_title(name, loc='left', fontsize=11)
        ax.set_ylabel('mass [kg]')
        ax.grid(True, color='#e5e5e5', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='upper left', frameon=False)
    axes[0].set_ylim(-0.1, 1.0)
    axes[1].set_xlabel('sim time [s]   (grey bands: arm still; solid / dotted lines: attach / detach)')
    fig.suptitle('Barista task: wrist F/T vs. scale', x=0.06, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('bag')
    ap.add_argument('--show', action='store_true', help='also open the plot window')
    args = ap.parse_args()
    held, scale, truth, segs, events = load(args.bag)
    report(compare(held, scale, truth, segs, events), os.path.join(args.bag, 'weighing.csv'))
    plot(held, scale, truth, segs, events, os.path.join(args.bag, 'weighing.png'))
    print(f'wrote {args.bag}/weighing.csv, weighing.png')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
