"""Tests for model/weighing.py on a synthetic barista task.
Run:  python3 -m pytest test/ -v"""
import numpy as np
import pytest

from barista_control.model.liquid import CUP_SHELL, PITCHER_SHELL
from barista_control.model.weighing import compare, holds, still_segments, truth_loads

T = np.arange(0.0, 45.0, 0.01)
STILL = [(0, 2), (4, 6), (8, 9), (11, 12), (14, 16), (18, 19), (22, 23), (27, 28),
         (30, 32), (34, 36), (38, 39), (41, 43)]
EVENTS = [(1.0, 'cup', 'detach'), (1.0, 'pitcher', 'detach'),     # initial release
          (5.0, 'cup', 'attach'), (11.5, 'cup', 'detach'),
          (15.0, 'pitcher', 'attach'), (31.0, 'pitcher', 'detach'),
          (35.0, 'cup', 'attach'), (42.0, 'cup', 'detach')]
M0, POURED, SPILLED, OFFSET = 0.3, 0.2, 0.02, 0.013     # wrist reads OFFSET with an empty hand


def step(t, pts):
    """Piecewise-linear through [(t, y)], flat outside."""
    return np.interp(t, *zip(*pts))


def scenario():
    out = step(T, [(20, 0), (26, POURED)])                     # left the pitcher
    spill = step(T, [(20, 0), (21, SPILLED), (26, SPILLED)])
    cup_liq = out - spill
    truth = (T, np.c_[M0 - out, cup_liq, spill, np.zeros_like(T)])
    held = np.full_like(T, OFFSET)
    for t0, t1, m in [(5, 11.5, CUP_SHELL.m + 0 * T), (15, 31, PITCHER_SHELL.m + M0 - out),
                      (35, 42, CUP_SHELL.m + cup_liq)]:
        k = (T >= t0 + 0.5) & (T < t1 - 0.5)       # grasp/place poses rest on the table
        held[k] += m[k]
    on = (T >= 11) & (T < 37)
    scale = np.where(on, CUP_SHELL.m + cup_liq, 0.0) + 0.001 * np.sin(7 * T)
    qd = np.full((len(T), 6), 0.5)
    for a, b in STILL:
        qd[(T >= a) & (T <= b)] = 0.0
    return (T, held), (T, scale), truth, still_segments(T, qd), EVENTS


def test_segments_and_holds():
    assert len(still_segments(T, np.zeros((len(T), 6)))) == 1
    _, _, _, segs, events = scenario()
    assert np.allclose(segs, STILL, atol=0.011)
    assert [(h[0], h[1]) for h in holds(events)] == [('cup', 5), ('pitcher', 15), ('cup', 35)]


def test_compare():
    rows = {r[0].strip(): r[1:] for r in compare(*scenario())}
    cup_full = CUP_SHELL.m + POURED - SPILLED
    expect = {'empty cup': (CUP_SHELL.m, CUP_SHELL.m, CUP_SHELL.m),
              'pitcher + liquid': (PITCHER_SHELL.m + M0, np.nan, PITCHER_SHELL.m + M0),
              'poured': (POURED, POURED - SPILLED, POURED - SPILLED),   # wrist counts the spill
              'of which spilled': (np.nan, np.nan, SPILLED),
              'full cup': (cup_full, cup_full, cup_full)}
    for k, v in expect.items():
        assert rows[k] == pytest.approx(v, abs=2e-3, nan_ok=True), k


def test_compare_rejects_wrong_sequence():
    held, scale, truth, segs, events = scenario()
    with pytest.raises(ValueError):
        compare(held, scale, truth, segs, events[:-2])


def test_truth_loads():
    _, _, truth, _, events = scenario()
    held, on_scale = truth_loads(np.array([3.0, 8.5, 18.5, 33.0, 38.5]), truth, events)
    assert held == pytest.approx([0, CUP_SHELL.m, PITCHER_SHELL.m + M0, 0,
                                  CUP_SHELL.m + POURED - SPILLED])
    assert on_scale == pytest.approx([0, 0, CUP_SHELL.m, CUP_SHELL.m + POURED - SPILLED, 0])
