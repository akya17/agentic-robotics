"""T4 - Task planning, inverse kinematics, cartesian and joint-space motion planning."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pickplace.interfaces import Q_MAX, Q_MIN, TaskInfo

from .localization import CubeEstimate, wrap_cube_yaw
from .transforms import fk_hand

BIN_GRID = [(sx * 0.06, sy * 0.06) for sy in (-1, 0, 1) for sx in (-1, 0, 1)]  # candidate cells, bin frame [m]


@dataclass
class PickPlaceGoal:
    cube: CubeEstimate
    place_xy: np.ndarray   # (2,) where the cube centre should end up, BASE frame [m]
    place_yaw: float       # hand/cube yaw to use while placing, in (-pi/4, pi/4]


def plan_task(estimates: list[CubeEstimate], task: TaskInfo, occupied_bin_xy=()) -> list[PickPlaceGoal]:
    """
    TODO(T4.1): implement task planning to select and prioritize cube-placement goals based on
    the requested colours, existing placements, and bin-slot assignments. Assign each eligible cube
    a valid, unoccupied destination while respecting required clearances and colour-specific slots,
    align placements with the bin walls, and return the goals in a sensible execution order.
    """
    min_gap = 1.4 * task.cube_size           # two cube centres in the bin must be at least this far apart
    edge_margin = 0.6 * task.cube_size       # keep the cube centre away from the inner walls

    # 1) occupied places: cubes we placed + cubes we can see lying in the bin
    occupied = [np.asarray(p, float)[:2] for p in occupied_bin_xy]
    occupied += [e.position[:2] for e in estimates if task.in_bin_xy(e.position)]

    def is_free(xy_base):
        return all(np.linalg.norm(xy_base - o) >= min_gap for o in occupied)

    # 2) only cubes of a requested colour that are still on the table
    todo = [e for e in estimates if e.color in task.pick_colors and not task.in_bin_xy(e.position)]
    # 3) closest cubes first
    todo.sort(key=lambda e: float(np.linalg.norm(e.position[:2])))

    # 5) cube faces parallel to the bin walls
    place_yaw = wrap_cube_yaw(task.bin.yaw)

    goals = []
    for est in todo:
        # 4) target place
        slot = task.bin.slots.get(est.color)
        if slot is not None:                                   # the scene requests a fixed slot
            xy = task.bin_to_base([slot[0], slot[1], 0.0])[:2]
        else:                                                  # first free grid cell
            xy = None
            for cell in BIN_GRID:
                cand = task.bin_to_base([cell[0], cell[1], 0.0])[:2]
                if task.in_bin_xy(cand, margin=edge_margin) and is_free(cand):
                    xy = cand
                    break
            if xy is None:
                continue                                       # bin full, skip this cube
        occupied.append(xy)                                    # reserve the place for the next cube
        goals.append(PickPlaceGoal(cube=est, place_xy=np.asarray(xy, float), place_yaw=place_yaw))
    return goals






_IK_DATA: dict = {}


def _pose_error(T_target: np.ndarray, T: np.ndarray) -> np.ndarray:
    """6D error [position; rotation vector] that moves T towards T_target (both in the base frame)."""
    e_pos = T_target[:3, 3] - T[:3, 3]
    R_err = T_target[:3, :3] @ T[:3, :3].T          # rotation still missing from T to T_target
    e_rot = Rotation.from_matrix(R_err).as_rotvec()  # as axis * angle (3 values)
    return np.concatenate([e_pos, e_rot])


def solve_ik(model: mujoco.MjModel, T_target: np.ndarray, q_init: np.ndarray, max_iter: int = 300,
             pos_tol: float = 1e-4, rot_tol: float = 1e-3) -> np.ndarray | None:
    """
        TODO(T4.2): implement numerical inverse kinematics for the robot's hand using the geometric
        Jacobian to iteratively minimize the 6D pose error while respecting joint limits. Return a valid
        7-joint configuration if the target pose meets the specified position and rotation tolerances;
        otherwise, return `None`. Use a separate MjData instance to avoid modifying the robot model.
    """
    # own MjData per model, so the robot model itself is never modified
    data = _IK_DATA.get(id(model))
    if data is None:
        data = _IK_DATA[id(model)] = mujoco.MjData(model)
    hand = model.body("hand").id
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    lam2 = 1e-4                                   # damping^2: keeps steps small near singularities

    q = np.clip(np.asarray(q_init, float).copy(), Q_MIN, Q_MAX)
    for _ in range(max_iter):
        # 1) current hand pose
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)             # needed by mj_jacBody
        T = np.eye(4)
        T[:3, :3] = data.xmat[hand].reshape(3, 3)
        T[:3, 3] = data.xpos[hand]

        # 2) error, stop if small enough
        e = _pose_error(T_target, T)
        if np.linalg.norm(e[:3]) < pos_tol and np.linalg.norm(e[3:]) < rot_tol:
            return q

        # 3) Jacobian (6x7) and damped least-squares step
        mujoco.mj_jacBody(model, data, jp, jr, hand)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > 0.5:                               # limit the step size
            dq *= 0.5 / n

        # 4) update and respect joint limits
        q = np.clip(q + dq, Q_MIN, Q_MAX)
    return None






def cartesian_path(model: mujoco.MjModel, q_start: np.ndarray, T_target: np.ndarray, step: float = 0.01) -> list[np.ndarray] | None:
    """
    TODO(T4.3): implement straight-line Cartesian motion planning for the robot's hand by
    interpolating position and orientation between the start and target poses. Solve IK sequentially
    using the previous solution as the initial estimate, returning the complete joint trajectory if
    all samples are valid and continuous, or `None` if IK fails or a joint discontinuity is detected.
    """
    q_start = np.asarray(q_start, float)
    T_start = fk_hand(q_start)                     # where the hand is now
    p0, p1 = T_start[:3, 3], T_target[:3, 3]

    # rotation interpolation (Slerp) between start and target orientation
    rots = Rotation.from_matrix(np.stack([T_start[:3, :3], T_target[:3, :3]]))
    angle = float((rots[1] * rots[0].inv()).magnitude())   # total rotation angle [rad]
    slerp = Slerp([0.0, 1.0], rots)

    # number of samples: 1 cm per step for position, ~3 deg per step for rotation
    n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / step, angle / 0.05))))

    path = [q_start]
    q = q_start
    for s in np.linspace(0.0, 1.0, n + 1)[1:]:     # s goes from 1/n to 1
        T = np.eye(4)
        T[:3, :3] = slerp([s]).as_matrix()[0]
        T[:3, 3] = (1 - s) * p0 + s * p1           # point on the straight line
        q_new = solve_ik(model, T, q)              # start from the previous solution
        if q_new is None or np.max(np.abs(q_new - q)) > 0.25:   # IK failed or the arm would jump
            return None
        path.append(q_new)
        q = q_new
    return path




def _shortcut(path, checker, rng, gripper_width, iters=60):
    """Remove detours: if waypoints i and j can be connected directly, drop everything in between."""
    path = list(path)
    for _ in range(iters):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), size=2, replace=False))
        if j - i < 2:
            continue
        if checker.segment_free(path[i], path[j], gripper_width=gripper_width):
            path = path[:i + 1] + path[j:]
    return path


def plan_path(q_start: np.ndarray, q_goal: np.ndarray, checker, rng: np.random.Generator | None = None,
              max_iter: int = 3000, step: float = 0.3, gripper_width: float = 0.08) -> list[np.ndarray] | None:
    """
    TODO(T4.4): implement collision-free joint-space path planning between the start and goal
    configurations. Prioritize a direct path when possible, otherwise use a sampling-based planner
    to find a valid route, then simplify it while ensuring all waypoints respect joint limits and
    every segment is collision-free. Return the resulting waypoint sequence or `None` if no valid path
    is found within the iteration limit.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    q_start = np.asarray(q_start, float)
    q_goal = np.asarray(q_goal, float)

    # goal must be inside the joint limits and collision-free
    if np.any(q_goal < Q_MIN) or np.any(q_goal > Q_MAX) or checker.in_collision(q_goal, gripper_width):
        return None
    # 1) direct segment
    if checker.segment_free(q_start, q_goal, gripper_width=gripper_width):
        return [q_start, q_goal]

    # 2) RRT-Connect. A tree = (list of nodes, list of parent indices); the root has parent -1.
    trees = [([q_start], [-1]), ([q_goal], [-1])]

    def nearest(tree, q):
        return int(np.argmin([np.linalg.norm(n - q) for n in tree[0]]))

    def steer(q_from, q_to):
        """At most `step` rad from q_from towards q_to."""
        d = q_to - q_from
        dist = np.linalg.norm(d)
        return q_to.copy() if dist <= step else q_from + d * (step / dist)

    def extend(tree, q_target):
        """One step from the nearest node towards q_target. Returns the new node index or None."""
        i = nearest(tree, q_target)
        q_new = steer(tree[0][i], q_target)
        if checker.segment_free(tree[0][i], q_new, gripper_width=gripper_width):
            tree[0].append(q_new)
            tree[1].append(i)
            return len(tree[0]) - 1
        return None

    def connect(tree, q_target):
        """Keep extending towards q_target until it is reached (index) or blocked (None)."""
        while True:
            k = extend(tree, q_target)
            if k is None:
                return None
            if np.linalg.norm(tree[0][k] - q_target) < 1e-9:
                return k

    def trace(tree, k):
        """Path from node k back to the root of its tree."""
        out = []
        while k != -1:
            out.append(tree[0][k])
            k = tree[1][k]
        return out

    for it in range(max_iter):
        a, b = trees[it % 2], trees[(it + 1) % 2]      # swap roles every iteration
        q_rand = rng.uniform(Q_MIN, Q_MAX)
        k_a = extend(a, q_rand)
        if k_a is None:
            continue
        k_b = connect(b, a[0][k_a])
        if k_b is not None:                            # the trees touch
            pa, pb = trace(a, k_a), trace(b, k_b)
            # put the pieces together so that the path runs start -> goal
            path = pa[::-1] + pb[1:] if a is trees[0] else pb[::-1] + pa[1:]
            # 3) shortcutting
            return _shortcut(path, checker, rng, gripper_width)
    return None