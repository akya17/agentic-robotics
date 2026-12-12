"""Matplotlib helpers (headless-safe: uses the Agg backend)."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

from ..sim.scenario import Scenario  # noqa: E402

OUTCOME_COLORS = {"success": "#2a9d4b", "collision": "#d62828", "timeout": "#e09f1f", "stopped": "#6c757d"}


def draw_scenario(ax, scenario: Scenario, *, show_start: bool = True, goal_tolerance: float = 0.3) -> None:
    """Top-down map: arena, obstacles, goal candidates (target ringed in black), start pose."""
    hx, hy = scenario.arena_half
    ax.add_patch(Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, lw=2.0, ec="#555"))
    for o in scenario.obstacles:
        col = o.rgba[:3]
        if o.is_cylinder:
            ax.add_patch(Circle((o.x, o.y), o.size[0], fc=col, ec="k", lw=0.6))
        else:
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            corners = [(sx * o.size[0], sy * o.size[1]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            pts = [(o.x + c * px - s * py, o.y + s * px + c * py) for px, py in corners]
            ax.add_patch(Polygon(pts, closed=True, fc=col, ec="k", lw=0.6))
    for k, g in enumerate(scenario.goals):
        target = k == scenario.target
        ax.add_patch(Circle((g.x, g.y), goal_tolerance, fc=g.rgba[:3], alpha=0.45,
                            ec="k" if target else g.rgba[:3], lw=2.0 if target else 0.8))
        ax.plot([g.x], [g.y], marker="*" if target else "o", ms=11 if target else 5, color=g.rgba[:3],
                mec="k", mew=0.6)
    if show_start:
        x, y, yaw = scenario.start
        ax.arrow(x, y, 0.35 * math.cos(yaw), 0.35 * math.sin(yaw), width=0.04, color="#1f5fbf")
    ax.set_xlim(-hx - 0.3, hx + 0.3)
    ax.set_ylim(-hy - 0.3, hy + 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_scenarios(scenarios: Sequence[Scenario], out: str | Path, cols: int = 4) -> Path:
    rows = math.ceil(len(scenarios) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax, sc in zip(axes.flat, scenarios):
        draw_scenario(ax, sc)
        ax.set_title(f"{sc.scenario_id}: {sc.target_color} ({sc.geodesic_distance:.1f} m, "
                     f"seen {sc.goal_visible_from:.1f} m)", fontsize=7)
    for ax in list(axes.flat)[len(scenarios):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return Path(out)


def plot_episode_trajectories(records: Sequence[dict[str, Any]], out: str | Path, cols: int = 4,
                              max_plots: int = 16) -> Path:
    """One map per layout with every recorded trajectory on it (from sidecar records)."""
    by_layout: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_layout.setdefault(r["layout_id"], []).append(r)
    layouts = list(by_layout)[:max_plots]
    rows = max(1, math.ceil(len(layouts) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax, lid in zip(axes.flat, layouts):
        recs = by_layout[lid]
        draw_scenario(ax, Scenario.from_dict(recs[0]["scenario"]), show_start=False)
        for r in recs:
            pose = np.asarray(r["pose"])
            ax.plot(pose[:, 0], pose[:, 1], lw=1.4, color=OUTCOME_COLORS.get(r["outcome"], "k"))
            ax.plot(pose[0, 0], pose[0, 1], "o", ms=3, color="#1f5fbf")
        ax.set_title(f"{lid} ({len(recs)} ep.)", fontsize=8)
    for ax in list(axes.flat)[len(layouts):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return Path(out)


def plot_dataset_overview(lengths: Sequence[int], outcomes: Sequence[str], tasks: Sequence[str],
                          actions: np.ndarray, fps: float, out: str | Path) -> Path:
    """Episode durations, outcomes, instructions and the joint action distribution."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    axes[0].hist(np.asarray(lengths) / fps, bins=20, color="#4a7bb7")
    axes[0].set_xlabel("episode duration (s)")
    axes[0].set_ylabel("episodes")
    oc = Counter(outcomes)
    axes[1].bar(list(oc), list(oc.values()), color=[OUTCOME_COLORS.get(k, "k") for k in oc])
    axes[1].set_title("outcomes")
    tc = Counter(tasks).most_common(10)
    axes[2].barh([t for t, _ in tc][::-1], [n for _, n in tc][::-1], color="#7a6fb0")
    axes[2].tick_params(axis="y", labelsize=7)
    axes[2].set_title("instructions (top 10)")
    if len(actions):
        h = axes[3].hist2d(actions[:, 0], actions[:, 1], bins=[25, 25], cmin=1, cmap="viridis")
        fig.colorbar(h[3], ax=axes[3], label="frames")
    axes[3].set_xlabel("v (m/s)")
    axes[3].set_ylabel("w (rad/s)")
    axes[3].set_title("actions")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return Path(out)


def plot_samples(images: np.ndarray, lidars: np.ndarray, angles: np.ndarray, titles: Sequence[str],
                 out: str | Path) -> Path:
    """Camera image (top) and LiDAR scan (bottom, polar, 0 deg = ahead) of a few samples."""
    n = len(images)
    fig = plt.figure(figsize=(3.2 * n, 6.2))
    for i in range(n):
        ax = fig.add_subplot(2, n, i + 1)
        ax.imshow(images[i])
        ax.set_title(titles[i], fontsize=7)
        ax.axis("off")
        pax = fig.add_subplot(2, n, n + i + 1, projection="polar")
        pax.set_theta_zero_location("N")
        pax.scatter(angles, lidars[i], s=2, c=lidars[i], cmap="RdYlGn")
        pax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return Path(out)


def plot_training_history(history: Sequence[dict[str, Any]], out: str | Path) -> Path:
    """Training loss terms, validation L1 and closed-loop success over the optimiser steps."""
    def series(key: str) -> tuple[list[int], list[float]]:
        pts = [(h["step"], h[key]) for h in history if key in h and h[key] is not None]
        return [p[0] for p in pts], [p[1] for p in pts]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for key, style in (("l1", "-"), ("val_l1", "o-")):
        x, y = series(key)
        if x:
            axes[0].plot(x, y, style, ms=3, label={"l1": "train L1 (posterior z)", "val_l1": "val L1 (z = 0)"}[key])
    axes[0].set_title("action L1 (normalised)")
    axes[0].legend(fontsize=8)
    x, y = series("kl")
    axes[1].plot(x, y)
    axes[1].set_yscale("log")
    axes[1].set_title("KL divergence")
    for key, label in (("cl_success_rate", "success"), ("cl_collision_rate", "collision")):
        x, y = series(key)
        if x:
            axes[2].plot(x, y, "o-", ms=4, label=label)
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_title("closed-loop validation")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return Path(out)


def plot_eval_trajectories(results: Sequence[Any], out: str | Path, cols: int = 4, max_plots: int = 16) -> Path:
    """Driven paths of evaluation episodes recorded with ``record=True`` (one map each)."""
    results = [r for r in results if getattr(r, "trajectory", None)][:max_plots]
    rows = max(1, math.ceil(len(results) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax, r in zip(axes.flat, results):
        tr = r.trajectory
        draw_scenario(ax, Scenario.from_dict(tr["scenario"]))
        pose = np.asarray(tr["pose"])
        ax.plot(pose[:, 0], pose[:, 1], lw=1.4, color=OUTCOME_COLORS.get(r.outcome, "k"))
        ax.set_title(f"{r.scenario_id}: {r.outcome}", fontsize=8)
    for ax in list(axes.flat)[len(results):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return Path(out)
