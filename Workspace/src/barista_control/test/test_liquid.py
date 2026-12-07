"""Tests for liquid.py, load_estimation.py and perception/localize.py.
Run:  python3 -m pytest test/ -v"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from barista_control.model.dynamics import UR5Dynamics
from barista_control.model.liquid import (CUP, PITCHER, Accel, LiquidSim, Slosh, Vessel,
                                          liquid_wrench, visuals)
from barista_control.model.load_estimation import RLS, payload_regressor
from barista_control.model.payload import Body
from barista_control.perception.localize import localize, world_points

from test_dynamics import URDF

UP = np.array([0.0, 0.0, 1.0])
P = Vessel(**PITCHER)


def pose(tilt=0.0, p=(0, 0, 0)):
    """Pitcher tilted about world -y, i.e. spout (+x) going down."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_euler('y', tilt).as_matrix(), p
    return T


def test_capacity_matches_cylinder_to_spout_lip():
    held = P.retained(UP)          # upright: limited by the lip at 0.118, not the rim
    assert held == pytest.approx(np.pi * 0.042 ** 2 * (0.118 - 0.004), rel=0.03)
    assert P.capacity == pytest.approx(np.pi * 0.042 ** 2 * (0.123 - 0.004), rel=0.03)


def test_tilting_toward_spout_holds_less():
    held = [P.retained(Rotation.from_euler('y', t).as_matrix().T @ UP)
            for t in np.radians([0, 30, 60, 90, 120])]
    assert all(a > b for a, b in zip(held[:4], held[1:4]))
    assert held[3] == held[4] == 0


def test_fill_level_and_com_upright():
    V = 2e-4
    level, com = P.fill(V, UP)
    h = V / (np.pi * 0.042 ** 2)
    assert level == pytest.approx(0.004 + h, abs=0.003)
    assert com == pytest.approx([0, 0, 0.004 + h / 2], abs=0.002)
    assert P.fill(0.0, UP) == (None, None)


def test_slosh_settles_to_effective_gravity():
    s = Slosh(0.042)
    s.step(np.array([3.0, 0, 0]), 0.07, 0.5)             # kick sideways
    assert abs(s.phi[0]) > 0.05
    for _ in range(300):
        s.step(np.zeros(3), 0.07, 0.033)
    assert s.normal == pytest.approx(UP, abs=1e-3)


def test_pour_conserves_mass_and_fills_cup():
    sim = LiquidSim(P, Vessel(**CUP), 0.4)
    T_c = np.eye(4)
    T_c[:3, 3] = [0.10, 0, 0]                            # cup under the spout lip
    for k in range(400):
        tilt = min(k / 100, 1.0) * np.radians(110)
        T_p = pose(tilt, p=(0.10 - 0.065 * np.cos(tilt) - 0.118 * np.sin(tilt), 0, 0.15))
        s = sim.step(T_p, T_c, 1 / 30)
    assert s.pitcher + s.cup + s.spilled == pytest.approx(0.4)
    assert s.pitcher < 0.05 and s.cup > 0.2
    assert visuals(sim, T_p, T_c).shape == (4, 10)


def test_pour_misses_cup_spills():
    sim = LiquidSim(P, Vessel(**CUP), 0.4)
    T_c = np.eye(4)
    T_c[:3, 3] = [1.0, 1.0, 0]
    for _ in range(200):
        s = sim.step(pose(np.radians(100)), T_c, 1 / 30)
    assert s.cup == 0 and s.spilled > 0.3


def test_accel_tracks_constant_acceleration():
    acc, a_true = Accel(cutoff_hz=5.0), np.array([1.0, -2.0, 0.5])
    for k in range(60):
        t = k / 30
        a = acc.update(t, 0.5 * a_true * t ** 2 + [0.1, 0, 0.8])
    assert a == pytest.approx(a_true, abs=1e-3)
    assert np.linalg.norm(acc.update(2.1, [5.0, 0, 0])) <= 20.0          # jump is clamped


def test_liquid_wrench_weight_and_inertia():
    R, com = Rotation.from_euler('z', 0.3).as_matrix(), np.array([0.01, 0, 0.05])
    f, tau = liquid_wrench(0.4, com, R)
    assert f == pytest.approx([0, 0, -0.4 * 9.81])
    assert tau == pytest.approx(np.cross(R @ com, f))
    f_up, _ = liquid_wrench(0.4, com, R, np.array([0, 0, 2.0]))         # lifting: heavier
    assert f_up[2] == pytest.approx(-0.4 * (9.81 + 2.0))
    assert liquid_wrench(0.0, None, R)[1] == pytest.approx(np.zeros(3))


def test_rls_windup_capped_at_fixed_pose():
    q = np.array([0.5, -1.2, 1.0, -1.4, -1.57, 0.0])
    Y, rls = payload_regressor(q), RLS(4)
    for _ in range(20000):                        # rank-3 regressor: used to blow up
        rls.update(Y, Y @ np.r_[0.8, 0, 0, 0.05])
    assert np.trace(rls.P) <= 1e3 + 1e-6 and rls.x[0] == pytest.approx(0.8, abs=1e-3)


def test_rls_recovers_payload_from_torques():
    dyn = UR5Dynamics.from_urdf(URDF)
    g0 = dyn.gravity
    true = Body(0.55, np.array([0.03, 0.0, 0.09]), np.zeros((3, 3)))
    arm = UR5Dynamics.from_urdf(URDF)
    arm.set_payload(true)
    rls, rng = RLS(4), np.random.default_rng(0)
    for _ in range(200):
        q = rng.uniform(-2, 2, 6)
        rls.update(payload_regressor(q), arm.gravity(q) - g0(q) + rng.normal(0, 0.01, 6))
    assert rls.x[0] == pytest.approx(0.55, abs=0.01)
    assert rls.x[1:] / rls.x[0] == pytest.approx(true.c, abs=0.01)


def test_localize_synthetic_overhead_frame():
    """Disc of radius 0.045 (top at z 0.873) with a spout bump, camera 2 m up looking down."""
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    T_wc = np.eye(4)
    T_wc[:3, :3] = Rotation.from_quat([0.70710678, -0.70710678, 0, 0]).as_matrix()
    T_wc[:3, 3] = [-0.6, 0, 2.0]
    top = world_points(np.full((480, 640), 2.0 - 0.873, np.float32), K, T_wc)
    depth = np.full((480, 640), 2.0 - 0.75, np.float32)  # table
    centre = np.array([-0.55, 0.25])
    d = top[..., :2] - centre
    spout = np.hypot(d[..., 0], d[..., 1] + 0.055) < 0.012      # spout toward -y
    mask = (np.hypot(d[..., 0], d[..., 1]) < 0.045) | spout
    depth[mask] = 2.0 - 0.873
    pts = world_points(depth, K, T_wc)
    x, y, z, yaw, r = localize(mask, pts, K, T_wc, 0.045)
    assert np.hypot(x - centre[0], y - centre[1]) < 0.01
    assert z == pytest.approx(0.873, abs=0.005)
    assert yaw == pytest.approx(-np.pi / 2, abs=0.2)
    assert localize(mask, pts, K, T_wc, 0.10) is None             # wrong size rejected


def test_reset_refills_pitcher_and_empties_cup():
    sim = LiquidSim(P, Vessel(**CUP), 0.3)
    sim.state.pitcher, sim.state.cup, sim.state.spilled = 0.01, 0.28, 0.01
    sim.slosh.phi[:] = 0.2
    sim.reset(0.3)
    s = sim.state
    assert (s.pitcher, s.cup, s.spilled, s.flow) == (0.3, 0.0, 0.0, 0.0)
    assert sim.slosh.normal == pytest.approx(UP)
