#!/usr/bin/env python3
"""Report figure: wrist F/T vs. scale over one or more recorded barista tasks.

Top row, per trial: each sensor's error at each hand-off (arm still), against what that
sensor physically measures (wrist: what left the pitcher; scale: what reached the mug).
Bottom row, per trial: the pour: liquid that left the pitcher (wrist) and reached the
mug (scale) vs. truth, with the spill between the two truths shaded.
    python3 scripts/plot_trials.py bags/task_run1 bags/task_run2_gzpayload \
        -t 'Trial 1' 'Trial 2' -o fig.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from analyze_task import SCALE, TRUTH, WRIST, load, read_bag, series
from barista_control.model.weighing import airborne, compare, holds, level

ROWS = ['empty cup', 'pitcher + liquid', 'poured', 'full cup']    # compare() labels
LABELS = ['empty mug', 'pitcher + liquid', 'poured', 'full mug']


def errors(held, scale, truth, segs, events):
    """{row: (wrist err, scale err)} [g]; the poured wrist error is against what
    left the pitcher, so a spill does not count as wrist error."""
    rows = {r[0].strip(): r[1:] for r in compare(held, scale, truth, segs, events)}
    left = rows['poured'][2] + rows['of which spilled'][2]
    return {k: ((rows[k][0] - (left if k == 'poured' else rows[k][2])) * 1e3,
                (rows[k][1] - rows[k][2]) * 1e3) for k in ROWS}


def pour(bag, held, scale, truth, segs, events):
    """(t, wrist left, scale gained, truth left, truth reached, t_tilt) [s, g],
    t = 0 at the pause after the pitcher is lifted."""
    p = holds(events)[1]
    pause = airborne(segs, p)
    t0, t1 = pause[0][1], pause[-1][0]
    tr, q = series(read_bag(bag)['/dynamic_controller/reference'], lambda m: m.position[5])
    after = (tr > t0) & (np.abs(q - level((tr, q), t0, 0.1)) > 0.01)
    t_tilt = tr[after][0] - t0 if after.any() else np.nan
    w0, s0 = level(held, t0, 0.3), level(scale, p[1])
    tt, T = truth
    k = (tt >= t0) & (tt <= t1)
    m = lambda s: (s[0] >= t0) & (s[0] <= t1)
    return ((held[0][m(held)] - t0, (w0 - held[1][m(held)]) * 1e3),
            (scale[0][m(scale)] - t0, (scale[1][m(scale)] - s0) * 1e3),
            (tt[k] - t0, (T[k, 0][0] - T[k, 0]) * 1e3, T[k, 1] * 1e3), t_tilt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('bags', nargs='+')
    ap.add_argument('-t', '--titles', nargs='+')
    ap.add_argument('--target', type=float, default=200.0, help='pour target [g]')
    ap.add_argument('-o', '--out', default='weighing_trials.png')
    args = ap.parse_args()
    titles = args.titles or args.bags
    n = len(args.bags)
    fig, ax = plt.subplots(2, n, figsize=(5.2 * n, 6.4), squeeze=False,
                           gridspec_kw=dict(height_ratios=[1, 1.5]))
    for j, (bag, title) in enumerate(zip(args.bags, titles)):
        data = load(bag)
        err = errors(*data)
        a = ax[0, j]
        y = np.arange(len(ROWS))[::-1]
        a.axvline(0, color=TRUTH, lw=1)
        a.axvspan(-2, 2, color='#000000', alpha=0.05, lw=0)
        for i, (name, color, mk) in enumerate([('wrist F/T', WRIST, 'o'), ('scale', SCALE, 's')]):
            v = np.array([err[r][i] for r in ROWS])
            ok = ~np.isnan(v)
            a.plot(v[ok], y[ok] + (0.12 if i == 0 else -0.12), mk, color=color, ms=8, ls='none',
                   mec='white', mew=1.5, label=name)
        a.set(yticks=y, xlim=(-4, 4))
        a.set_title(f'{title}: error at each hand-off, arm still', loc='left', fontsize=10)
        a.set_yticklabels(LABELS if j == 0 else [])
        a.set_xlabel('sensor − truth [g]   (shaded: ±2 g)')

        (tw, w), (ts, s), (tt, left, reached), t_tilt = pour(bag, *data)
        b = ax[1, j]
        b.fill_between(tt, reached, left, color='#000000', alpha=0.12, lw=0, label='spilled (truth)')
        b.plot(tt, left, color=TRUTH, ls='--', lw=1.5, label='left pitcher (truth)')
        b.plot(tt, reached, color=TRUTH, ls=':', lw=1.5, label='reached mug (truth)')
        b.plot(tw, w, color=WRIST, lw=1.5, label='left pitcher: wrist F/T')
        b.plot(ts, s, color=SCALE, lw=1.5, label='reached mug: scale')
        b.axhline(args.target, color=TRUTH, lw=0.8)
        b.text(0.3, args.target + 6, 'target', ha='left', fontsize=8, color=TRUTH)
        if np.isfinite(t_tilt):
            b.axvline(t_tilt, color=TRUTH, lw=0.8)
            b.text(t_tilt + 0.3, 330, 'tilt\ncommanded', fontsize=8, color=TRUTH, va='top')
        b.set(ylim=(-20, 340), xlabel='time since pitcher lifted [s]')
        b.set_title(f'{title}: pour', loc='left', fontsize=10)
        b.set_ylabel('liquid [g]' if j == 0 else '')
    for b in ax[1]:
        b.set_xlim(0, max(b2.get_lines()[0].get_xdata()[-1] for b2 in ax[1]))
    for a in ax.flat:
        a.grid(True, color='#e5e5e5', lw=0.6)
        a.spines[['top', 'right']].set_visible(False)
    ax[0, -1].legend(loc='lower right', frameon=False, fontsize=8)
    ax[1, -1].legend(loc='lower right', frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
