"""Liquid in a tilting pitcher: fill geometry, slosh, pour, and the scene visuals.

    Vessel       open cylinder sampled as points; settled liquid level/COM for any
                 surface normal, and how much it can hold before spilling over the rim
    Slosh        first lateral slosh mode: the free-surface normal lags the effective
                 gravity direction as a damped oscillator
    LiquidSim    pitcher -> (cup | spill) transfer, weir outflow over the spout lip
    visuals      cylinders (liquid column, tilted surface, stream, cup fill) for drawing

Vessel frame: origin at the outside bottom center, +z up the axis (= the Gazebo
model frame of models/pitcher and models/cup). Masses in kg, lengths in m.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from barista_control.model.payload import GRAVITY, Body, Pitcher

G = -GRAVITY[2]
UP = np.array([0.0, 0.0, 1.0])


class Vessel:
    """Open cylinder (inner radius, inner floor height, rim height) with an optional
    spout lip point below/outside the rim; `spout` is where poured liquid leaves."""

    def __init__(self, radius, floor, rim, lip=None, n=12):   # n=12: 7 mm voxels, ~3% volume
        self.radius, self.floor, self.rim = radius, floor, rim
        d = 2 * radius / n
        x = np.arange(-radius + d / 2, radius, d)
        z = np.arange(floor + d / 2, rim, d)
        X, Y, Z = np.meshgrid(x, x, z, indexing='ij')
        keep = X ** 2 + Y ** 2 <= radius ** 2
        self.pts, self.dV = np.c_[X[keep], Y[keep], Z[keep]], d ** 3
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        self.edge = np.c_[radius * np.cos(a), radius * np.sin(a), np.full_like(a, rim)]
        self.spout = np.array(lip if lip is not None else (radius, 0.0, rim), float)
        self.edge = np.vstack([self.edge, self.spout])

    @property
    def capacity(self):
        return len(self.pts) * self.dV

    def retained(self, n):
        """Volume held with free-surface normal n (vessel frame) before liquid
        flows over the lowest edge point."""
        return np.count_nonzero(self.pts @ n <= np.min(self.edge @ n)) * self.dV

    def fill(self, volume, n):
        """(level, com) of `volume` settled under normal n: the surface is
        {p : n.p = level}. Returns (None, None) when (nearly) empty."""
        k = min(int(round(volume / self.dV)), len(self.pts))
        if k <= 0:
            return None, None
        s = self.pts @ n
        idx = np.argpartition(s, k - 1)[:k]
        return s[idx].max(), self.pts[idx].mean(axis=0)


class Slosh:
    """Free-surface normal (world frame), horizontal part phi, driven toward the
    effective-gravity normal (a - g)/|a - g| with the cylinder's first-mode
    frequency w^2 = g k/R tanh(k h/R), k = 1.841."""

    def __init__(self, radius, zeta=0.05):
        self.radius, self.zeta = radius, zeta
        self.phi, self.dphi = np.zeros(2), np.zeros(2)

    def omega(self, depth):
        k = 1.841 / self.radius
        return np.sqrt(G * k * np.tanh(k * max(depth, 1e-3)))

    @property
    def normal(self):
        return np.r_[self.phi, np.sqrt(max(1.0 - self.phi @ self.phi, 0.0))]

    def step(self, a_world, depth, dt, substeps=10):
        target = (a_world - GRAVITY) / np.linalg.norm(a_world - GRAVITY)
        w, h = self.omega(depth), dt / substeps
        for _ in range(substeps):        # semi-implicit Euler
            self.dphi += h * (-w * w * (self.phi - target[:2]) - 2 * self.zeta * w * self.dphi)
            self.phi += h * self.dphi
        r = np.linalg.norm(self.phi)
        if r > 0.95:
            self.phi *= 0.95 / r
        return self.normal


class Accel:
    """Low-passed acceleration of a point from timed positions (second difference,
    first-order filter at cutoff_hz, magnitude clamped to a_max against jumps such
    as a DetachableJoint snapping on)."""

    def __init__(self, cutoff_hz=5.0, a_max=20.0):
        self.tau, self.a_max = 1 / (2 * np.pi * cutoff_hz), a_max
        self.hist, self.a = [], np.zeros(3)

    def update(self, t, p):
        self.hist = (self.hist + [(t, np.asarray(p, float))])[-3:]
        if len(self.hist) < 3:
            return self.a
        (t0, p0), (t1, p1), (t2, p2) = self.hist
        if min(t1 - t0, t2 - t1) <= 0:
            return self.a
        raw = ((p2 - p1) / (t2 - t1) - (p1 - p0) / (t1 - t0)) / (0.5 * (t2 - t0))
        raw *= min(1.0, self.a_max / max(np.linalg.norm(raw), 1e-12))
        self.a = self.a + (t2 - t1) / (t2 - t1 + self.tau) * (raw - self.a)
        return self.a


def liquid_wrench(mass, com, R, a_com=np.zeros(3)):
    """Load of liquid `mass` with COM `com` (vessel frame, orientation R) accelerating
    at a_com (world): d'Alembert force m (g - a) and its moment about the vessel origin,
    both in world frame. The liquid's own rotational inertia is neglected (< 1 mNm)."""
    f = mass * (GRAVITY - a_com)
    return f, (np.cross(R @ com, f) if com is not None else np.zeros(3))


def weir_flow(excess, width, area, cd=0.6):
    """Volume rate [m^3/s] over a sharp-crested weir of `width`, head = excess / area."""
    h = max(excess, 0.0) / area
    return cd * (2 / 3) * np.sqrt(2 * G) * width * h ** 1.5


@dataclass
class LiquidState:
    pitcher: float          # liquid mass in the pitcher [kg]
    cup: float = 0.0        # liquid mass in the cup [kg]
    spilled: float = 0.0    # liquid that missed the cup [kg]
    flow: float = 0.0       # current outflow [kg/s]
    into_cup: bool = False  # whether the current stream lands in the cup


class LiquidSim:
    """Ground truth for the pour. Call step() with the pitcher and cup world poses."""

    def __init__(self, pitcher, cup, m0, rho=1000.0, spout_width=0.028, zeta=0.05):
        self.pitcher, self.cup, self.rho, self.width = pitcher, cup, rho, spout_width
        self.slosh = Slosh(pitcher.radius, zeta)
        self.reset(m0)

    def reset(self, m0):
        """Pitcher refilled with m0, cup emptied, liquid at rest."""
        self.state = LiquidState(m0)
        self.slosh.phi, self.slosh.dphi = np.zeros(2), np.zeros(2)
        self.n_world = UP.copy()

    def depth(self, vessel, mass):
        return mass / (self.rho * np.pi * vessel.radius ** 2)

    def step(self, T_p, T_c, dt, a_world=np.zeros(3)):
        s, p = self.state, self.pitcher
        self.n_world = self.slosh.step(a_world, self.depth(p, s.pitcher), dt)
        n_p = T_p[:3, :3].T @ self.n_world
        V = s.pitcher / self.rho
        excess = V - p.retained(n_p)
        out = min(weir_flow(excess, self.width, np.pi * p.radius ** 2) * dt, max(excess, 0.0))
        m_out = self.rho * out
        s.pitcher -= m_out
        s.flow = m_out / dt if dt > 0 else 0.0
        lip = _inv(T_c) @ T_p @ np.r_[p.spout, 1]
        s.into_cup = bool(np.hypot(*lip[:2]) < self.cup.radius and lip[2] > self.cup.floor)
        if s.into_cup:
            kept = min(m_out, self.rho * self.cup.capacity - s.cup)
            s.cup += kept
            s.spilled += m_out - kept
        else:
            s.spilled += m_out
        return s


def _inv(T):
    Ti = np.eye(4)
    Ti[:3, :3], Ti[:3, 3] = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    return Ti


def _cyl(center, R, scale):
    """[x y z qw qx qy qz sx sy sz] for a unit cylinder (diameter 1, length 1, along z)."""
    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
    return np.r_[center, qw, qx, qy, qz, scale]


HIDDEN = np.r_[np.zeros(3), 1.0, np.zeros(3), np.zeros(3)]


def visuals(sim, T_p, T_c, floor_z=0.75):
    """(4, 10) world-frame cylinders: pitcher liquid column, tilted free surface,
    pour stream, cup fill. A zero scale means hidden."""
    p, c, s = sim.pitcher, sim.cup, sim.state
    out = np.tile(HIDDEN, (4, 1))
    R_p = T_p[:3, :3]
    n_p = R_p.T @ sim.n_world
    level, com = p.fill(s.pitcher / sim.rho, n_p)
    if level is not None and n_p[2] > 0.2:
        z_top = np.clip(level / n_p[2], p.floor, p.rim)          # surface height on the axis
        mid = (T_p @ np.r_[0, 0, (p.floor + z_top) / 2, 1])[:3]
        out[0] = _cyl(mid, R_p, [2 * p.radius, 2 * p.radius, z_top - p.floor])
        # surface ellipse: major axis along the pitcher axis projected into the surface
        a = R_p @ UP
        x = a - (a @ sim.n_world) * sim.n_world
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.cross(sim.n_world, [0, 1, 0])
        cos_t = min(max(a @ sim.n_world, 1 / 3), 1.0)
        R_s = np.c_[x, np.cross(sim.n_world, x), sim.n_world]
        centre = (T_p @ np.r_[0, 0, z_top, 1])[:3]
        out[1] = _cyl(centre, R_s, [2 * p.radius / cos_t, 2 * p.radius, 0.002])
    m_c = s.cup / sim.rho
    if m_c > 0:
        h = m_c / (np.pi * c.radius ** 2)
        mid = (T_c @ np.r_[0, 0, c.floor + h / 2, 1])[:3]
        out[3] = _cyl(mid, T_c[:3, :3], [2 * c.radius, 2 * c.radius, h])
    if s.flow > 0:
        lip = (T_p @ np.r_[p.spout, 1])[:3]
        bottom = (T_c @ np.r_[0, 0, c.floor + m_c / (np.pi * c.radius ** 2), 1])[2] \
            if s.into_cup else floor_z
        L = max(lip[2] - bottom, 0.0)
        d = 0.002 + 1.5 * np.sqrt(s.flow / sim.rho)
        out[2] = _cyl(lip - [0, 0, L / 2], np.eye(3), [d, d, L])
    return out


# models/pitcher and models/cup, measured from their STL meshes
PITCHER = dict(radius=0.042, floor=0.004, rim=0.123, lip=(0.065, 0.0, 0.118))
CUP = dict(radius=0.035, floor=0.008, rim=0.105)

# rigid shells as Gazebo computes them (`gz model -m <name> -l`; auto-inertia fills the
# convex hulls, so heavier than the hollow mesh), model frame
PITCHER_SHELL = Body(0.402, np.array([0.0038, 0.0009, 0.0579]),
                     np.array([[9.44, -0.14, -0.57], [-0.14, 9.89, 0.03], [-0.57, 0.03, 7.20]]) * 1e-4)
CUP_SHELL = Body(0.349, np.array([-0.0042, 0.0, 0.0448]),
                 np.array([[5.69, 0.0, 0.15], [0.0, 6.60, -0.01], [0.15, -0.01, 4.92]]) * 1e-4)
# shell + liquid column; call with the liquid mass [kg]
FULL_PITCHER = Pitcher(PITCHER_SHELL, bottom=np.array([0, 0, PITCHER['floor']]), axis=UP,
                       radius=PITCHER['radius'])
FULL_CUP = Pitcher(CUP_SHELL, bottom=np.array([0, 0, CUP['floor']]), axis=UP, radius=CUP['radius'])
