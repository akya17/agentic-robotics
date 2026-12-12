"""Aggregate metrics of closed-loop episodes (provided).

For ``N`` episodes:

``success_rate``            successes / N (``success_ci95``: Wilson score interval)
``collision_rate``          collisions / N
``timeout_rate``            timeouts / N  (the three rates sum to 1)
``time_to_goal``            mean episode time of the successful episodes (s)
``spl``                     Success weighted by Path Length (Anderson et al., 2018):
                            (1/N) sum_i S_i * l_i / max(p_i, l_i) with l_i the shortest path
                            length and p_i the driven path length
``smoothness``              mean |a_t - a_{t-1}| per step (lower = smoother commands)
``policy_ms``               mean policy compute time per control step (ms)
``policy_ms_max``           largest compute time of one step (ms)
``image_queries_per_step``  camera images used per control step (1 = a prediction on every step)
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from .results import EpisodeResult

NAN = math.nan


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval of a binomial proportion; ``(nan, nan)`` if ``n == 0``."""
    if n <= 0:
        return (NAN, NAN)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _mean(values: Sequence[float]) -> float:
    values = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return sum(values) / len(values) if values else NAN


def compute_metrics(results: Sequence[EpisodeResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"num_episodes": 0}
    succ = [r for r in results if r.success]
    steps = sum(r.num_steps for r in results)
    return {
        "num_episodes": n,
        "success_rate": len(succ) / n,
        "success_ci95": wilson_interval(len(succ), n),
        "collision_rate": sum(r.collision for r in results) / n,
        "timeout_rate": sum(r.timeout for r in results) / n,
        "time_to_goal": _mean([r.time for r in succ]),
        "spl": sum(r.geodesic_distance / max(r.path_length, r.geodesic_distance) for r in succ) / n,
        "smoothness": _mean([r.action_smoothness for r in results]),
        "policy_ms": sum(r.policy_ms_mean * r.num_steps for r in results) / max(steps, 1),
        "policy_ms_max": max(r.policy_ms_max for r in results),
        "image_queries_per_step": sum(r.image_queries for r in results) / max(steps, 1),
    }


def format_metrics(name: str, m: dict[str, Any]) -> str:
    """One line per group of episodes for the terminal."""
    if not m.get("num_episodes"):
        return f"{name:<11s} no episodes"

    def pct(x: float) -> str:
        return "  n/a" if x is None or math.isnan(x) else f"{100 * x:5.1f}%"

    lo, hi = m["success_ci95"]
    return (f"{name:<11s} N={m['num_episodes']:<3d} success {pct(m['success_rate'])} [{pct(lo)}, {pct(hi)}]  "
            f"collision {pct(m['collision_rate'])}  timeout {pct(m['timeout_rate'])}  SPL {m['spl']:.2f}  "
            f"time {m['time_to_goal']:5.1f} s  smooth {m['smoothness']:.3f}  {m['policy_ms']:.1f} ms/step")
