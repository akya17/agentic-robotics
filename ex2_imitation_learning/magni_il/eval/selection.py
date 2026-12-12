"""Which episodes a command-line run uses (provided).

``scripts/eval_policy.py`` and ``scripts/visualize_policy.py`` both call
:func:`plan_episodes`, so a video shows exactly an episode of the validation run
with the same options: same scenario, same instruction, and for SmolVLA the same
random noise. Every episode keeps its place in the run order (``position``),
because SmolVLA seeds its noise per episode in that order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..sim.scenario import Scenario
from .runner import Evaluator, validation_scenarios


@dataclass
class ScenarioGroup:
    """A named list of scenarios (``"val"``: the validation layouts)."""

    name: str
    scenarios: list[Scenario]
    options: dict[str, Any] = field(default_factory=dict)  # passed on to every planned episode


@dataclass
class PlannedEpisode:
    """One episode, ready to run."""

    group: str
    scenario: Scenario
    instruction: str | None  # None = the evaluator's own instruction
    repeat: int  # SmolVLA: which repeat's noise
    position: int  # place in the run order within its repeat
    options: dict[str, Any] = field(default_factory=dict)


def validation_group(loaded: Any, *, episodes: int | None = None, root: str | Path | None = None,
                     extra_variants: int = 0) -> ScenarioGroup:
    """The validation layouts of the policy's dataset (or ``root``) as one group
    (``loaded`` is a :class:`~magni_il.policies.loading.LoadedPolicy`), with
    ``extra_variants`` new start poses per layout; ``episodes`` caps the count.
    Raises ``ValueError`` with a readable message when that is not possible.
    """
    root = Path(root) if root else loaded.val_root
    if root is None or loaded.val_episodes is None:
        raise ValueError("cannot find the validation episodes of this policy: pass --root <dataset>")
    scenarios = validation_scenarios(root, loaded.val_episodes, splits=loaded.val_splits,
                                     extra_variants=extra_variants, env_cfg=loaded.env_cfg)
    if episodes:
        scenarios = scenarios[:episodes]
    if not scenarios:
        raise ValueError(f"no validation scenarios in {root}")
    return ScenarioGroup("val", scenarios)


def plan_episodes(groups: Sequence[ScenarioGroup], *, repeats: Sequence[int] = (0,)) -> list[PlannedEpisode]:
    """All episodes of ``groups`` in run order, for each repeat in ``repeats``."""
    out = []
    for rep in repeats:
        position = 0
        for g in groups:
            for sc in g.scenarios:
                out.append(PlannedEpisode(g.name, sc, None, int(rep), position, dict(g.options)))
                position += 1
    return out


def failed_episodes(report: dict, evaluator: Evaluator) -> list[tuple[PlannedEpisode, str]]:
    """The episodes of an ``eval_policy.py`` results file that did not succeed, with their outcome.

    Each keeps its place in the run order and its repeat, so it can be run again
    exactly as before.
    """
    out = []
    repeats = max(1, int(report.get("repeats", 1)))
    offset = 0
    for name, group in report["splits"].items():
        episodes = group["episodes"]
        per_repeat = max(1, len(episodes) // repeats)
        for j, e in enumerate(episodes):
            if e["success"]:
                continue
            sc = evaluator.generator.generate(e["split"], int(e["index"]), int(e["variant"]))
            out.append((PlannedEpisode(name, sc, e["instruction"], int(e.get("repeat", j // per_repeat)),
                                       offset + j % per_repeat), e["outcome"]))
        offset += per_repeat
    return out
