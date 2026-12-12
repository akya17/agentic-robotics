"""T5 - Trajectory generation and joint-space control."""
from __future__ import annotations

import numpy as np

from pickplace.interfaces import A_MAX, V_MAX

CORNER_DT = 0.01   # a velocity change at a waypoint must be reachable within one control period


class JointTrajectory:
    """Time-optimal-ish trapezoidal profile along a piecewise-linear joint-space path."""

    def __init__(self, waypoints, v_max=V_MAX, a_max=A_MAX):
        v_max = np.broadcast_to(np.asarray(v_max, float), (7,))
        a_max = np.broadcast_to(np.asarray(a_max, float), (7,))

        # 1) waypoints, without repeated points (zero-length segments)
        pts = [np.asarray(waypoints[0], float)]
        for w in waypoints[1:]:
            w = np.asarray(w, float)
            if np.linalg.norm(w - pts[-1]) > 1e-9:
                pts.append(w)
        self.pts = pts
        n = len(pts) - 1                       # number of segments
        
        if n == 0:                             # start == goal: nothing to move
            self.L = np.array([])
            self.u = []
            self.vlim = np.array([])
            self.alim = np.array([])
            self.vj = np.zeros(1)
            self.seg = []
            self.t_start = np.array([0.0])
            self.duration = 0.0
            return

        # 2) per segment: length L (path parameter s = joint-space distance), unit direction u,
        #    and the speed / acceleration along s allowed by the per-joint limits
        self.L = np.array([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(n)])
        self.u = [(pts[i + 1] - pts[i]) / self.L[i] for i in range(n)]
        with np.errstate(divide="ignore"):
            self.vlim = np.array([np.min(v_max / np.abs(u)) for u in self.u])
            self.alim = np.array([np.min(a_max / np.abs(u)) for u in self.u])

        # 3) speed at each waypoint: 0 at both ends; at an inner waypoint limited by both segments and
        #    by the change of direction (velocity jump must fit into one control period of A_MAX)
        vj = np.zeros(n + 1)
        for k in range(1, n):
            du = np.abs(self.u[k] - self.u[k - 1])
            with np.errstate(divide="ignore"):
                jump_lim = np.min(a_max * CORNER_DT / du) if np.any(du > 0) else np.inf
            vj[k] = min(self.vlim[k - 1], self.vlim[k], jump_lim)
        # forward pass (must be able to accelerate) and backward pass (must be able to brake)
        for k in range(1, n + 1):
            vj[k] = min(vj[k], np.sqrt(vj[k - 1] ** 2 + 2 * self.alim[k - 1] * self.L[k - 1]))
        for k in range(n - 1, -1, -1):
            vj[k] = min(vj[k], np.sqrt(vj[k + 1] ** 2 + 2 * self.alim[k] * self.L[k]))
        self.vj = vj

        # 4) trapezoid (or triangle) per segment between the waypoint speeds
        self.seg = []                          # (t_acc, t_cruise, t_dec, v_peak) per segment
        for i in range(n):
            v0, v1, vm, a, L = vj[i], vj[i + 1], self.vlim[i], self.alim[i], self.L[i]
            vp_tri = np.sqrt(max((2 * a * L + v0 ** 2 + v1 ** 2) / 2.0, 0.0))   # peak of a triangle profile
            vp = min(vm, max(vp_tri, v0, v1))
            ta = max((vp - v0) / a, 0.0)
            td = max((vp - v1) / a, 0.0)
            da = (vp ** 2 - v0 ** 2) / (2.0 * a)
            dd = (vp ** 2 - v1 ** 2) / (2.0 * a)
            tc = max(L - da - dd, 0.0) / vp if vp > 1e-9 else 0.0
            self.seg.append((ta, tc, td, vp))
        self.t_start = np.concatenate([[0.0], np.cumsum([sum(s[:3]) for s in self.seg])])
        self.duration = float(self.t_start[-1])

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (q, dq) at time t seconds (clamped to [0, duration])."""
        if not self.seg:                             # start == goal
            return self.pts[0].copy(), np.zeros_like(self.pts[0])
        t = float(np.clip(t, 0.0, self.duration))
        i = int(np.searchsorted(self.t_start, t, side="right") - 1)
        i = min(i, len(self.seg) - 1)                # which segment
        tau = t - self.t_start[i]                    # time inside segment i
        ta, tc, td, vp = self.seg[i]
        v0, a = self.vj[i], self.alim[i]
        if tau < ta:                                 # accelerating
            s, v = v0 * tau + 0.5 * a * tau ** 2, v0 + a * tau
        elif tau < ta + tc:                          # cruising
            s, v = (vp ** 2 - v0 ** 2) / (2 * a) + vp * (tau - ta), vp
        else:                                        # braking
            r = min(tau - ta - tc, td)
            s = (vp ** 2 - v0 ** 2) / (2 * a) + vp * tc + vp * r - 0.5 * a * r ** 2
            v = vp - a * r
        s = min(s, self.L[i])
        return self.pts[i] + self.u[i] * s, self.u[i] * max(v, 0.0)


def execute_trajectory(robot, traj: JointTrajectory, monitor=None) -> bool:
    """
    TODO(T5.2): execute the trajectory by updating the robot's joint targets over time and
    advancing the simulation. Monitor execution for any failure condition, stopping immediately if
    one occurs. Return `True` if the trajectory completes successfully; otherwise, return `False`.
    """
    dt = robot.control_dt
    if traj.duration <= 0.0:                 # start == goal: just hold it
        q, _ = traj.sample(0.0)
        robot.set_joint_targets(q)
        robot.step()
        return True
    t = 0.0
    while t < traj.duration:
        t = min(t + dt, traj.duration)
        q, _ = traj.sample(t)
        robot.set_joint_targets(q)
        robot.step()
        if monitor is not None and not monitor():
            return False
    return True


def settle(robot, q_goal, tol: float = 0.003, timeout: float = 2.0, dq_tol: float = 0.02) -> bool:
    """
    TODO(T5.3): hold the robot at the target joint configuration until it settles within the
    specified position and velocity tolerances or the timeout is reached. Return `True` if the robot
    settles successfully; otherwise, return False.
    """
    q_goal = np.asarray(q_goal, float)
    t_end = robot.time + timeout
    while robot.time < t_end:
        robot.set_joint_targets(q_goal)
        robot.step()
        q, dq, _ = robot.get_joint_state()
        if np.max(np.abs(q - q_goal)) < tol and np.max(np.abs(dq)) < dq_tol:
            return True
    return False