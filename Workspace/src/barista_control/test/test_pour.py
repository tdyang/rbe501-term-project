"""Pour plan for the barista_cafe scene, checked with the liquid model.
Run:  python3 -m pytest test/ -v"""
import numpy as np
import pytest

from barista_control.model import ur5_params as P
from barista_control.model.kinematics import forward_kinematics
from barista_control.model.liquid import CUP, PITCHER, LiquidSim, Vessel
from barista_control.planning.planner import pick_motion
from barista_control.planning.pour import over_cup, pour, rot, spout_frame
from barista_control.planning.trajectory import Spline

BASE_IN_WORLD = np.eye(4)
BASE_IN_WORLD[:3, :3], BASE_IN_WORLD[:3, 3] = rot(np.array([0, 0, 1.0]), np.pi), [0, 0, 0.75]


def pose(p, yaw):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot(np.array([0, 0, 1.0]), yaw), p
    return T


# world spawn poses: pitcher on the table, cup moved onto the scale
PITCHER_W = pose([-0.6, 0.3, 0.751], -np.pi / 2)
CUP_W = pose([-0.4, 0.0, 0.781], np.pi / 2)
TO_BASE = np.linalg.inv(BASE_IN_WORLD)


def sample(path, start, n=300):
    times, angles = path
    s = Spline(np.r_[0.0, times], np.vstack([start, angles]))
    return [(t, s.sample(t)[0]) for t in np.linspace(0, times[-1], n)]


@pytest.fixture(scope='module')
def scene():
    T_p = TO_BASE @ PITCHER_W
    approach, lift = pick_motion(T_p[:3, 3], 0.045, P.Q_HOME)
    q_grasp = approach[1][-1]
    T_tool_pitcher = np.linalg.inv(forward_kinematics(q_grasp)) @ T_p
    lip = np.array(PITCHER['lip'])
    carry = over_cup((TO_BASE @ CUP_W)[:3, 3], CUP['rim'], 0.03, T_tool_pitcher, lip,
                     lift[1][-1])
    tip = pour(np.radians(110), 8.0, T_tool_pitcher, lip, carry[1][-1])
    return T_tool_pitcher, lip, carry, tip


def test_lip_stays_put_while_tilting(scene):
    T_tool_pitcher, lip, carry, tip = scene
    start = carry[1][-1]
    p0, _ = spout_frame(forward_kinematics(start), T_tool_pitcher, lip)
    for _, q in sample(tip, start, 50):
        p = (forward_kinematics(q) @ T_tool_pitcher @ np.r_[lip, 1])[:3]
        assert np.linalg.norm(p - p0) < 0.01


def test_planned_pour_fills_the_cup(scene):
    T_tool_pitcher, lip, carry, tip = scene
    sim = LiquidSim(Vessel(**PITCHER), Vessel(**CUP), 0.3)    # the mug holds ~0.37 kg
    T_c = CUP_W.copy()
    T_c[2, 3] = 0.781
    last = 0.0
    for t, q in sample(tip, carry[1][-1]):
        T_p = BASE_IN_WORLD @ forward_kinematics(q) @ T_tool_pitcher
        s = sim.step(T_p, T_c, t - last)
        last = t
    for _ in range(90):                      # hold tilted 3 s
        s = sim.step(T_p, T_c, 1 / 30)
    assert s.cup > 0.28 and s.spilled < 0.005 and s.pitcher < 0.02


def test_pitcher_clears_the_cup_before_tilting(scene):
    """Over the cup, the upright pitcher's bottom is above the rim."""
    T_tool_pitcher, lip, carry, tip = scene
    T_p = forward_kinematics(carry[1][-1]) @ T_tool_pitcher
    cup_top = (TO_BASE @ CUP_W)[2, 3] + CUP['rim']
    assert T_p[2, 3] > cup_top + 0.02


def test_tip_back_past_90_deg_returns_upright(scene):
    T_tool_pitcher, lip, carry, tip = scene         # tip tilts 110 deg
    q_tilted = tip[1][-1]
    back = pour(-np.radians(110), 8.0, T_tool_pitcher, lip, q_tilted)
    R = (forward_kinematics(back[1][-1]) @ T_tool_pitcher)[:3, :3]
    assert R[2, 2] > np.cos(np.radians(2))          # pitcher axis vertical again
