"""Payload mass from the joint torques the arm spends holding it.

Quasi-static, the payload adds  tau_p = J(q)^T [f; m]  to the arm's own torques,
with f = -M g and m = (R h) x (-g) = [g]x R h the force/moment the arm applies at
tool0 (M payload mass, h = M c its first moment in tool0). That is linear in
theta = [M, h]:

    tau - tau_arm(q, qd) = Y(q) theta,      Y = J^T [[-g, 0], [0, [g]x R]]

and theta is tracked with recursive least squares (forgetting factor lam).
"""
import numpy as np

from barista_control.model.kinematics import forward_kinematics, jacobian, skew
from barista_control.model.payload import GRAVITY


def payload_regressor(q, g=GRAVITY):
    """Y(q) (6x4): joint torques per unit [M, h] of a payload fixed to tool0."""
    R = forward_kinematics(q)[:3, :3]
    W = np.zeros((6, 4))
    W[:3, 0], W[3:, 1:] = -g, skew(g) @ R
    return jacobian(q).T @ W


class RLS:
    """Vector-output recursive least squares with exponential forgetting.

    At a fixed pose Y has rank 3 (the COM offset along gravity makes no torque),
    so forgetting would inflate P in that direction until it overflows; the
    trace of P is capped at p_max (anti-windup)."""

    def __init__(self, n, lam=0.995, p0=10.0, p_max=1e3):
        self.x, self.P, self.lam, self.p_max = np.zeros(n), p0 * np.eye(n), lam, p_max

    def update(self, Y, y):
        S = self.lam * np.eye(len(y)) + Y @ self.P @ Y.T
        K = np.linalg.solve(S, Y @ self.P).T
        self.x = self.x + K @ (y - Y @ self.x)
        P = (self.P - K @ Y @ self.P) / self.lam
        P = 0.5 * (P + P.T)
        self.P = P * min(1.0, self.p_max / np.trace(P))
        return self.x
