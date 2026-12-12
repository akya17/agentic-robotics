"""Reproducible procedural navigation scenarios (static obstacles, coloured goals).

A :class:`Scenario` fully specifies one episode: the rectangular arena, the static
obstacles, one or more coloured goal markers (one of them is the *target*), the
robot's start pose and the target.  :class:`ScenarioGenerator` maps
``(split, index, variant)`` to a scenario deterministically:

* ``(split, index)`` selects the **layout** (arena, obstacles, goal candidates).
  Every split has its own seed stream (``SplitSpec.split_id``), so training and
  test layouts never overlap, and the stream of one index does not depend on any
  other index;
* ``variant`` selects the **start pose and the target** inside that layout from an
  independent stream, so the same layout can be driven from many start poses and,
  with several goals, towards different targets (``variant=0`` is the default);
* an optional ``salt`` selects further, independent streams.

Guarantees (checked on an inflated occupancy grid):

* the target is reachable from the start through free space whose clearance is
  at least ``ScenarioDistribution.inflation``, and all goal candidates of a
  layout are mutually reachable;
* the target is **in line of sight** from a point of the shortest path that is
  at least ``goal_visible_distance`` (path length) before the target, so a robot
  following the path can see it in time; it is often *not* visible from the
  start (random heading, ``blocked_line_of_sight_prob``).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import replace, dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Sequence

import numpy as np

from ..config import ConfigError, EnvConfig, ScenarioDistribution

OBSTACLE_KINDS = ("box", "cylinder", "wall")

#: muted obstacle colours, so that the saturated goal colours are unambiguous in camera images
_PALETTE = {
    "box": [(0.55, 0.47, 0.38), (0.62, 0.56, 0.47), (0.48, 0.42, 0.36), (0.66, 0.60, 0.52)],
    "cylinder": [(0.45, 0.47, 0.50), (0.55, 0.57, 0.60), (0.38, 0.40, 0.43), (0.50, 0.50, 0.47)],
    "wall": [(0.60, 0.58, 0.55), (0.52, 0.50, 0.48)],
}
LOS_MARGIN = 0.05  # m, a sight line must keep this distance from every obstacle footprint
START_TO_OTHER_GOAL = 1.0  # m, the robot never starts this close to a goal candidate


@dataclass(frozen=True)
class Obstacle:
    """A static obstacle resting on the floor.

    ``size`` is ``(half_x, half_y, half_z)`` for boxes/walls and
    ``(radius, half_z)`` for cylinders.
    """

    kind: str
    x: float
    y: float
    yaw: float
    size: tuple[float, ...]
    rgba: tuple[float, float, float, float] = (0.6, 0.55, 0.5, 1.0)

    @property
    def is_cylinder(self) -> bool:
        return self.kind == "cylinder"

    @property
    def height(self) -> float:
        return 2.0 * self.size[-1]

    def signed_distance(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """2-D signed distance (m) from points to the obstacle footprint."""
        dx, dy = px - self.x, py - self.y
        if self.is_cylinder:
            return np.hypot(dx, dy) - self.size[0]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        qx, qy = np.abs(lx) - self.size[0], np.abs(ly) - self.size[1]
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        return outside + inside

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "x": self.x, "y": self.y, "yaw": self.yaw,
                "size": list(self.size), "rgba": list(self.rgba)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Obstacle":
        return cls(d["kind"], float(d["x"]), float(d["y"]), float(d["yaw"]),
                   tuple(float(v) for v in d["size"]), tuple(float(v) for v in d["rgba"]))


@dataclass(frozen=True)
class GoalMarker:
    """A goal candidate: a coloured flag on a pole above a disc on the floor."""

    x: float
    y: float
    color: str
    rgba: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "color": self.color, "rgba": list(self.rgba)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GoalMarker":
        return cls(float(d["x"]), float(d["y"]), str(d["color"]), tuple(float(v) for v in d["rgba"]))


@dataclass(frozen=True)
class Layout:
    """Arena, obstacles and goal candidates of ``(split, index)`` - shared by all variants."""

    split: str
    index: int
    distribution: str
    salt: int
    arena_half: tuple[float, float]
    obstacles: tuple[Obstacle, ...]
    goals: tuple[GoalMarker, ...]

    def clearance(self, px: np.ndarray | float, py: np.ndarray | float) -> np.ndarray:
        """Distance (m) from points to the nearest obstacle or arena wall."""
        px, py = np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64)
        hx, hy = self.arena_half
        c = np.minimum(hx - np.abs(px), hy - np.abs(py))
        for ob in self.obstacles:
            c = np.minimum(c, ob.signed_distance(px, py))
        return c


@dataclass(frozen=True)
class Scenario:
    """Complete, serialisable description of one navigation episode."""

    split: str
    index: int
    distribution: str
    salt: int
    arena_half: tuple[float, float]
    obstacles: tuple[Obstacle, ...]
    goals: tuple[GoalMarker, ...]
    target: int  # index into ``goals``
    start: tuple[float, float, float]  # x, y, yaw
    geodesic_distance: float  # start -> target, shortest collision-free path (m)
    time_limit: float
    variant: int = 0
    los_blocked: bool = False  # straight line start -> target crosses an obstacle
    goal_visible_from: float = 0.0  # largest path distance-to-go from which the target is in sight
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def goal(self) -> tuple[float, float]:
        """Position of the target goal."""
        g = self.goals[self.target]
        return (g.x, g.y)

    @property
    def target_color(self) -> str:
        return self.goals[self.target].color

    @property
    def num_goals(self) -> int:
        return len(self.goals)

    @property
    def layout_id(self) -> str:
        tag = f"{self.split}/{self.index:05d}"
        return tag if self.salt == 0 else f"{tag}#salted"

    @property
    def scenario_id(self) -> str:
        return self.layout_id if self.variant == 0 else f"{self.layout_id}~v{self.variant}"

    @property
    def euclidean_distance(self) -> float:
        return math.hypot(self.goal[0] - self.start[0], self.goal[1] - self.start[1])

    def clearance(self, px: np.ndarray | float, py: np.ndarray | float) -> np.ndarray:
        """Distance (m) from points to the nearest obstacle or arena wall."""
        return Layout.clearance(self, px, py)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "index": self.index,
            "variant": self.variant,
            "distribution": self.distribution,
            "arena_half": list(self.arena_half),
            "obstacles": [o.to_dict() for o in self.obstacles],
            "goals": [g.to_dict() for g in self.goals],
            "target": self.target,
            "target_color": self.target_color,
            "start": list(self.start),
            "geodesic_distance": self.geodesic_distance,
            "time_limit": self.time_limit,
            "los_blocked": self.los_blocked,
            "goal_visible_from": self.goal_visible_from,
            "salted": self.salt != 0,  # the salt value itself is never stored
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Scenario":
        return cls(
            split=d["split"], index=int(d["index"]), distribution=d["distribution"],
            salt=1 if d.get("salted") else 0, arena_half=tuple(d["arena_half"]),
            obstacles=tuple(Obstacle.from_dict(o) for o in d["obstacles"]),
            goals=tuple(GoalMarker.from_dict(g) for g in d["goals"]), target=int(d["target"]),
            start=tuple(d["start"]), geodesic_distance=float(d["geodesic_distance"]),
            time_limit=float(d["time_limit"]), variant=int(d.get("variant", 0)),
            los_blocked=bool(d.get("los_blocked", False)),
            goal_visible_from=float(d.get("goal_visible_from", 0.0)),
        )


class ScenarioGenerationError(RuntimeError):
    pass


class ScenarioGenerator:
    """Deterministic ``(split, index, variant) -> Scenario`` mapping."""

    def __init__(self, env_cfg: EnvConfig, salt: int = 0) -> None:
        self.cfg = env_cfg
        self.salt = int(salt)
        self._layout_cached = lru_cache(maxsize=128)(self._layout_uncached)
        self._cached = lru_cache(maxsize=512)(self._generate_uncached)

    # ----------------------------------------------------------------- API
    @property
    def splits(self) -> list[str]:
        return list(self.cfg.splits)

    def generate(self, split: str, index: int, variant: int = 0) -> Scenario:
        if split not in self.cfg.splits:
            raise ConfigError(f"unknown split '{split}'; available: {self.splits}")
        if index < 0 or variant < 0:
            raise ValueError("scenario index and variant must be non-negative")
        return self._cached(split, int(index), int(variant))

    def generate_many(self, split: str, indices: Iterable[int], variant: int = 0) -> list[Scenario]:
        return [self.generate(split, i, variant) for i in indices]

    def retarget(self, scenario: Scenario, target: int) -> Scenario:
        """The same scene and start pose, with goal ``target`` as the target.

        Used by the language tests (Task 4): "go to the other flag" is scored
        against the flag that was named.  Path length, time limit and visibility
        are recomputed for the new target.
        """
        if not 0 <= target < len(scenario.goals):
            raise ValueError(f"target must be in [0, {len(scenario.goals)})")
        if target == scenario.target:
            return scenario
        layout, grid = self._layout_cached(scenario.split, scenario.index)
        dist = self._dist(scenario.split)[1]
        goal = (scenario.goals[target].x, scenario.goals[target].y)
        start = (scenario.start[0], scenario.start[1])
        path = grid.path(start, goal, dist.inflation)
        if path is None:
            raise ScenarioGenerationError(f"{scenario.scenario_id}: goal {target} is not reachable from the start")
        geo, points, to_go = path
        limit = self.cfg.episode.time_limit_base + self.cfg.episode.time_limit_factor * geo / self.cfg.control.v_max
        return replace(scenario, target=int(target), geodesic_distance=float(geo), time_limit=float(round(limit, 2)),
                       los_blocked=bool(grid.segment_blocked(start, goal, dist.inflation)),
                       goal_visible_from=float(round(grid.visible_from(points, to_go, goal), 3)),
                       meta={**scenario.meta, "retargeted_from": scenario.target})

    def layout(self, split: str, index: int) -> Layout:
        return self._layout_cached(split, int(index))[0]

    def rng_for(self, split: str, index: int, stream: int = 0, variant: int = 0) -> np.random.Generator:
        """Independent RNG for (split, index, variant); ``stream`` separates uses."""
        spec = self.cfg.splits[split]
        ss = np.random.SeedSequence(entropy=[self.cfg.base_entropy, self.salt],
                                    spawn_key=(spec.split_id, index, stream, variant))
        return np.random.default_rng(ss)

    # -------------------------------------------------------------- layout
    def _dist(self, split: str) -> tuple[str, ScenarioDistribution]:
        name = self.cfg.splits[split].distribution
        return name, self.cfg.distributions[name]

    def _layout_uncached(self, split: str, index: int) -> tuple[Layout, "_ClearanceGrid"]:
        dist_name, dist = self._dist(split)
        rng = self.rng_for(split, index, stream=0)
        for _ in range(dist.max_attempts):
            hx = float(rng.uniform(*dist.arena_size)) / 2.0
            hy = float(rng.uniform(*dist.arena_size)) / 2.0
            obstacles = tuple(self._sample_obstacles(rng, dist, hx, hy))
            layout = Layout(split, index, dist_name, self.salt, (hx, hy), obstacles, ())
            goals = self._sample_goals(rng, dist, layout)
            if goals is None:
                continue
            layout = Layout(split, index, dist_name, self.salt, (hx, hy), obstacles, goals)
            grid = _ClearanceGrid(layout, dist.grid_resolution)
            g0 = (goals[0].x, goals[0].y)
            if not all(grid.geodesic(g0, (g.x, g.y), dist.inflation) is not None for g in goals[1:]):
                continue
            # every goal must be a usable target: at least one valid start pose exists for it
            if all(self._sample_start(rng, dist, layout, grid, k, tries=150) is not None
                   for k in range(len(goals))):
                return layout, grid
        raise ScenarioGenerationError(f"could not generate a feasible layout for {split}/{index}")

    def _sample_obstacles(self, rng: np.random.Generator, dist: ScenarioDistribution,
                          hx: float, hy: float) -> list[Obstacle]:
        kinds = [k for k in OBSTACLE_KINDS if dist.kind_weights.get(k, 0.0) > 0]
        weights = np.array([dist.kind_weights[k] for k in kinds], dtype=np.float64)
        weights /= weights.sum()
        n = int(rng.integers(dist.num_obstacles[0], dist.num_obstacles[1] + 1))
        obstacles: list[Obstacle] = []
        n_box = n_cyl = 0
        for _ in range(n):
            kind = str(rng.choice(kinds, p=weights))
            x = float(rng.uniform(-hx + 0.2, hx - 0.2))
            y = float(rng.uniform(-hy + 0.2, hy - 0.2))
            hz = float(rng.uniform(*dist.obstacle_height)) / 2.0
            rgba = (*_PALETTE[kind][int(rng.integers(len(_PALETTE[kind])))], 1.0)
            if kind == "cylinder":
                if n_cyl >= self.cfg.max_cylinders:
                    continue
                r = float(rng.uniform(*dist.cylinder_radius))
                obstacles.append(Obstacle(kind, x, y, 0.0, (r, hz), rgba))
                n_cyl += 1
                continue
            if n_box >= self.cfg.max_boxes - 4:  # four pool boxes are reserved for the arena
                continue
            if kind == "box":
                sx, sy = rng.uniform(*dist.box_half_size, size=2)
                yaw = float(rng.uniform(-math.pi, math.pi))
            else:  # wall segment
                sx = float(rng.uniform(*dist.wall_length)) / 2.0
                sy = float(rng.uniform(*dist.wall_thickness)) / 2.0
                yaw = float(rng.choice([0.0, math.pi / 2])) if rng.random() < 0.6 else float(
                    rng.uniform(-math.pi, math.pi))
            obstacles.append(Obstacle(kind, x, y, yaw, (float(sx), float(sy), hz), rgba))
            n_box += 1
        return obstacles

    def _sample_goals(self, rng: np.random.Generator, dist: ScenarioDistribution,
                      layout: Layout) -> tuple[GoalMarker, ...] | None:
        names = list(self.cfg.goals.colors)  # insertion order of env.yaml: deterministic
        n = int(rng.integers(dist.num_goals[0], dist.num_goals[1] + 1))
        colors = [names[i] for i in rng.choice(len(names), size=n, replace=False)]
        clear = max(dist.goal_clearance, dist.inflation)
        hx, hy = layout.arena_half
        goals: list[GoalMarker] = []
        for color in colors:
            for _ in range(200):
                x, y = float(rng.uniform(-hx, hx)), float(rng.uniform(-hy, hy))
                if float(layout.clearance(x, y)) < clear:
                    continue
                if any(math.hypot(x - g.x, y - g.y) < dist.goal_separation for g in goals):
                    continue
                goals.append(GoalMarker(x, y, color, (*self.cfg.goals.colors[color], 1.0)))
                break
            else:
                return None
        return tuple(goals)

    # -------------------------------------------------------------- variant
    def _sample_start(self, rng: np.random.Generator, dist: ScenarioDistribution, layout: Layout,
                      grid: "_ClearanceGrid", target: int, tries: int = 60, want_blocked: bool = False):
        """A valid start (x, y) for ``target`` plus its path data, or None after ``tries`` candidates."""
        goal = (layout.goals[target].x, layout.goals[target].y)
        start_clear = max(dist.start_clearance, dist.inflation)
        hx, hy = layout.arena_half
        for _ in range(tries):
            r = rng.uniform(*dist.start_goal_distance)
            a = rng.uniform(-math.pi, math.pi)
            x, y = goal[0] + r * math.cos(a), goal[1] + r * math.sin(a)
            if abs(x) >= hx or abs(y) >= hy or float(layout.clearance(x, y)) < start_clear:
                continue
            if any(math.hypot(x - g.x, y - g.y) < START_TO_OTHER_GOAL for g in layout.goals):
                continue
            blocked = grid.segment_blocked((x, y), goal, dist.inflation)
            if want_blocked and not blocked:
                continue
            path = grid.path((x, y), goal, dist.inflation)
            if path is None:
                continue
            geo, points, to_go = path
            visible_from = grid.visible_from(points, to_go, goal)
            if visible_from < min(dist.goal_visible_distance, 0.95 * geo):
                continue
            return (float(x), float(y)), geo, blocked, visible_from
        return None

    def _generate_uncached(self, split: str, index: int, variant: int) -> Scenario:
        layout, grid = self._layout_cached(split, index)
        dist_name, dist = self._dist(split)
        rng = self.rng_for(split, index, stream=2, variant=variant)
        want_blocked = bool(rng.random() < dist.blocked_line_of_sight_prob)
        for attempt in range(dist.max_attempts):
            if attempt == dist.max_attempts // 2:
                want_blocked = False  # relax the optional requirement
            target = int(rng.integers(len(layout.goals)))
            found = self._sample_start(rng, dist, layout, grid, target, tries=20, want_blocked=want_blocked)
            if found is None:
                continue
            start, geo, blocked, visible_from = found
            yaw = float(rng.uniform(-math.pi, math.pi))
            v_ref = self.cfg.control.v_max
            limit = self.cfg.episode.time_limit_base + self.cfg.episode.time_limit_factor * geo / v_ref
            return Scenario(split, index, dist_name, self.salt, layout.arena_half, layout.obstacles,
                            layout.goals, target, (start[0], start[1], yaw), float(geo),
                            float(round(limit, 2)), variant=variant, los_blocked=blocked,
                            goal_visible_from=float(round(visible_from, 3)),
                            meta={"attempts": attempt + 1})
        raise ScenarioGenerationError(f"could not place a start for {split}/{index} variant {variant}")


class _ClearanceGrid:
    """Occupancy/clearance grid used only for *feasibility checks* of scenarios."""

    def __init__(self, layout: Layout, resolution: float) -> None:
        self.res = resolution
        hx, hy = layout.arena_half
        self.xs = np.arange(-hx + resolution / 2, hx, resolution)
        self.ys = np.arange(-hy + resolution / 2, hy, resolution)
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.clear = layout.clearance(gx, gy)
        self._layout = layout

    def _cell(self, p: Sequence[float]) -> tuple[int, int]:
        i = int(np.clip(np.searchsorted(self.xs, p[0]) - 1, 0, len(self.xs) - 1))
        j = int(np.clip(np.searchsorted(self.ys, p[1]) - 1, 0, len(self.ys) - 1))
        cand = [(a, b) for a in (i, min(i + 1, len(self.xs) - 1)) for b in (j, min(j + 1, len(self.ys) - 1))]
        return min(cand, key=lambda c: (self.xs[c[0]] - p[0]) ** 2 + (self.ys[c[1]] - p[1]) ** 2)

    def segment_blocked(self, a: Sequence[float], b: Sequence[float], inflation: float) -> bool:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.res / 2)))
        t = np.linspace(0.0, 1.0, n)
        px, py = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        return bool(np.any(self._layout.clearance(px, py) < inflation))

    def line_of_sight(self, a: Sequence[float], b: Sequence[float], margin: float = LOS_MARGIN) -> bool:
        """True if the straight segment a-b keeps ``margin`` from every obstacle (2-D)."""
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.025))
        t = np.linspace(0.0, 1.0, n)
        px, py = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        return bool(np.all(self._layout.clearance(px, py) >= margin))

    def visible_from(self, points: np.ndarray, to_go: np.ndarray, goal: Sequence[float]) -> float:
        """Largest distance-to-go of a path point that has a line of sight to ``goal``."""
        best = 0.0
        for p, d in zip(points, to_go):
            if d > best and self.line_of_sight(p, goal):
                best = float(d)
        return best

    def _search(self, a: Sequence[float], b: Sequence[float], inflation: float):
        free = self.clear >= inflation
        s, g = self._cell(a), self._cell(b)
        if not (free[s] and free[g]):
            return None
        nx, ny = free.shape
        dist = np.full(free.shape, np.inf)
        parent = -np.ones(free.shape + (2,), dtype=np.int32)
        dist[s] = 0.0
        heap = [(0.0, s)]
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
        while heap:
            d, (i, j) = heapq.heappop(heap)
            if (i, j) == g:
                return s, g, dist, parent
            if d > dist[i, j]:
                continue
            for di, dj, c in steps:
                u, v = i + di, j + dj
                if 0 <= u < nx and 0 <= v < ny and free[u, v]:
                    if di and dj and not (free[i + di, j] and free[i, j + dj]):
                        continue  # no corner cutting
                    nd = d + c
                    if nd < dist[u, v]:
                        dist[u, v] = nd
                        parent[u, v] = (i, j)
                        heapq.heappush(heap, (nd, (u, v)))
        return None

    def geodesic(self, a: Sequence[float], b: Sequence[float], inflation: float) -> float | None:
        """8-connected Dijkstra length through cells with clearance >= inflation."""
        res = self._search(a, b, inflation)
        if res is None:
            return None
        s, g, dist, _ = res
        extra = math.hypot(self.xs[s[0]] - a[0], self.ys[s[1]] - a[1]) + math.hypot(
            self.xs[g[0]] - b[0], self.ys[g[1]] - b[1])
        return float(dist[g] * self.res + extra)

    def path(self, a: Sequence[float], b: Sequence[float], inflation: float
             ) -> tuple[float, np.ndarray, np.ndarray] | None:
        """(length, points (n, 2) from a to b, distance-to-go of every point) or None."""
        res = self._search(a, b, inflation)
        if res is None:
            return None
        s, g, dist, parent = res
        cells = [g]
        while cells[-1] != s:
            pi, pj = parent[cells[-1]]
            cells.append((int(pi), int(pj)))
        cells.reverse()
        pts = np.array([[self.xs[i], self.ys[j]] for i, j in cells])
        pts = np.vstack([np.asarray(a, dtype=np.float64)[None], pts, np.asarray(b, dtype=np.float64)[None]])
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        to_go = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
        return float(to_go[0]), pts, to_go
