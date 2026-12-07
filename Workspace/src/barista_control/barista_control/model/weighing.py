"""Wrist F/T vs. scale: what each sensor says the barista task moved.

A series is (t, y) on sim time. Neither sensor needs an absolute zero; each is read
as a step change at a hand-off, with the arm still (reference velocity zero):

    wrist   held mass in the air (a still pause strictly inside the hold, so the
            object touches neither table nor scale) minus the empty hand just
            before the grasp
    scale   settled load before vs. after the object arrives or leaves

The task's holds, in order: empty cup -> scale, pitcher (pour), full cup off the scale.
"""
import numpy as np

from barista_control.model.liquid import CUP_SHELL, PITCHER_SHELL

TRUTH = dict(pitcher=0, cup=1, spilled=2)       # /liquid/truth columns


def level(s, t_end, span=1.0):
    """Median of series s over [t_end - span, t_end] (nan if empty)."""
    t, y = s
    m = (t >= t_end - span) & (t <= t_end)
    return float(np.median(y[m])) if m.any() else np.nan


def still_segments(t, qd, tol=1e-3, min_len=0.2):
    """[(t0, t1)] where the commanded joint speeds max|qd| < tol for >= min_len s."""
    still = np.r_[0, np.max(np.abs(qd), axis=1) < tol, 0].astype(int)
    edges = np.flatnonzero(np.diff(still))
    return [(t[a], t[b - 1]) for a, b in zip(edges[::2], edges[1::2])
            if t[b - 1] - t[a] >= min_len]


def holds(events):
    """[(item, t_attach, t_detach)] from [(t, item, 'attach' | 'detach')], by attach
    time; detaches without an attach (the task's initial release) are dropped."""
    out, open_ = [], {}
    for t, item, kind in sorted(events):
        if kind == 'attach':
            open_[item] = t
        elif item in open_:
            out.append((item, open_.pop(item), t))
    return sorted(out, key=lambda h: h[1])


def airborne(segs, hold):
    """Still segments strictly inside the hold (grasp and place poses excluded)."""
    _, t0, t1 = hold
    inside = [s for s in segs if t0 < s[0] and s[1] < t1]
    if not inside:
        raise ValueError(f'no still pause while holding the {hold[0]}')
    return inside


def compare(held, scale, truth, segs, events):
    """Rows (label, wrist, scale, truth) [kg]; nan where a sensor can't see it.
    held, scale: series [kg]; truth: (t, [pitcher, cup, spilled, ...]) [kg]."""
    hs = holds(events)
    if [h[0] for h in hs] != ['cup', 'pitcher', 'cup']:
        raise ValueError(f'expected holds cup, pitcher, cup; got {[h[0] for h in hs]}')
    cup1, pitcher, cup2 = hs
    tr = lambda key, t: level((truth[0], truth[1][:, TRUTH[key]]), t, 0.2)

    def wrist(hold, i=0):           # median over the second half of a still pause
        t0, t1 = airborne(segs, hold)[i]
        return level(held, t1, (t1 - t0) / 2)

    def lifted(hold):               # held mass, relative to the empty hand
        return wrist(hold) - level(held, hold[1], 0.3)

    pre, post = airborne(segs, pitcher)[0][1], airborne(segs, pitcher)[-1][1]
    return [
        ('empty cup', lifted(cup1),
         level(scale, pitcher[1]) - level(scale, cup1[1]), CUP_SHELL.m),
        ('pitcher + liquid', lifted(pitcher), np.nan, PITCHER_SHELL.m + tr('pitcher', pre)),
        ('poured', wrist(pitcher) - wrist(pitcher, -1),
         level(scale, cup2[1]) - level(scale, pitcher[1]), tr('cup', cup2[1])),
        ('  of which spilled', np.nan, np.nan, tr('spilled', post) - tr('spilled', pre)),
        ('full cup', lifted(cup2),
         level(scale, cup2[1]) - level(scale, airborne(segs, cup2)[0][1]),
         CUP_SHELL.m + tr('cup', cup2[1])),
    ]


def truth_loads(t, truth, events):
    """Ground-truth (held, on-scale) mass [kg] at times t, for plotting."""
    col = lambda key: np.interp(t, truth[0], truth[1][:, TRUTH[key]])
    held, on_scale = np.zeros_like(t), np.zeros_like(t)
    hs = holds(events)
    for item, t0, t1 in hs:
        m = (t >= t0) & (t < t1)
        held[m] = (CUP_SHELL.m + col('cup') if item == 'cup'
                   else PITCHER_SHELL.m + col('pitcher'))[m]
    cups = [h for h in hs if h[0] == 'cup']
    if len(cups) >= 2:              # cup on the scale between its two holds
        m = (t >= cups[0][2]) & (t < cups[1][1])
        on_scale[m] = (CUP_SHELL.m + col('cup'))[m]
    return held, on_scale
