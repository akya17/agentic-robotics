"""Closed-loop runs of a policy (provided, shared by Tasks 3 and 4).

Every policy is run by the same loop::

    policy.reset()
    while the episode runs:
        action = policy.act(PolicyObservation(...))   # camera, LiDAR, velocity, instruction
        raw = env.step(action).raw

Only the evaluator uses privileged data (pose, goal distance), to decide the
outcome and for statistics. Each scenario gets one instruction, drawn
deterministically from ``configs/instructions.yaml``.

``policy_ms`` is the time spent inside ``policy.act`` minus the time spent
rendering camera images (on the robot the image comes from the camera driver).

**Validation scenarios** (:func:`validation_scenarios`) are the held-out layouts
of your own recordings: use them to choose checkpoints and settings.

**Watching** (``on_step``): an optional callback receives an :class:`EpisodeStep`
at the start and after every control step (``scripts/visualize_policy.py`` draws
it); it cannot change the episode.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from ..config import EnvConfig, InstructionConfig
from ..data.schema import read_sidecar
from ..policies.base import Policy, PolicyObservation
from ..sim.env import MagniNavEnv, Outcome, PrivilegedState, RawObservation
from ..sim.scenario import Scenario, ScenarioGenerator
from .results import EpisodeResult

INSTRUCTION_STREAM = 6  # RNG stream of the instruction (0-2 belong to the scenario generator)
EXTRA_VARIANT_BASE = 1000  # start variants of validation layouts that no demonstration used


@dataclass
class EpisodeStep:
    """One moment of an episode, as reported to ``on_step``."""

    event: str  # "start", "step" (after a control step) or "update" (the simulation was changed between steps)
    scenario: Scenario
    instruction: str
    raw: RawObservation  # what the sensors read now (the policy acts on this next)
    privileged: PrivilegedState  # ground truth now (pose, target distance)
    command: np.ndarray | None  # the command just executed ("step" only)
    outcome: str  # "running" until the episode ends

    @property
    def done(self) -> bool:
        return self.outcome != Outcome.RUNNING.value


def eval_instruction(generator: ScenarioGenerator, scenario: Scenario, templates: Sequence[str]) -> str:
    """The instruction of ``scenario`` (deterministic, independent of the policy)."""
    rng = generator.rng_for(scenario.split, scenario.index, stream=INSTRUCTION_STREAM, variant=scenario.variant)
    return templates[int(rng.integers(len(templates)))].format(color=scenario.target_color)


def validation_scenarios(root: str | Path, episodes: Iterable[int], *, splits: Sequence[str] | None = None,
                         extra_variants: int = 0, env_cfg: EnvConfig | None = None) -> list[Scenario]:
    """Closed-loop validation scenarios from the **validation episodes** of your dataset.

    For every episode in ``episodes`` (e.g. ``splits.json["val"]``) whose recording
    split is in ``splits`` (``None`` = all): the recorded scenario (same layout,
    start and target as the demonstration), each scenario once, in episode order.
    ``extra_variants > 0`` adds that many new start poses per layout.  These
    layouts were never trained on, so they are fair for choosing checkpoints and
    settings.
    """
    wanted = {int(e) for e in episodes}
    recs = sorted((r for r in read_sidecar(root) if int(r["episode_index"]) in wanted
                   and (splits is None or r["split"] in splits)), key=lambda r: int(r["episode_index"]))
    out: list[Scenario] = []
    seen_ids: set[str] = set()
    layouts: list[tuple[str, int]] = []
    for r in recs:
        sc = Scenario.from_dict(r["scenario"])
        if sc.scenario_id not in seen_ids:
            seen_ids.add(sc.scenario_id)
            out.append(sc)
        if (sc.split, sc.index) not in layouts:
            layouts.append((sc.split, sc.index))
    if extra_variants:
        gen = ScenarioGenerator(env_cfg or EnvConfig.from_yaml())
        for split, index in layouts:
            out += [gen.generate(split, index, EXTRA_VARIANT_BASE + v) for v in range(extra_variants)]
    return out


class Evaluator:
    """Runs a :class:`~magni_il.policies.base.Policy` on scenarios and records :class:`EpisodeResult` s.

    ``env_cfg`` must describe the sensors the policy was trained with (use
    ``env_config_for_dataset`` or the sensor settings stored in a checkpoint).
    """

    def __init__(self, env_cfg: EnvConfig | None = None, *, salt: int = 0,
                 instructions: InstructionConfig | None = None, sensor_noise: bool = True) -> None:
        self.env_cfg = env_cfg or EnvConfig.from_yaml()
        self.generator = ScenarioGenerator(self.env_cfg, salt=salt)
        self.env = MagniNavEnv(self.env_cfg, generator=self.generator, sensor_noise=sensor_noise)
        self.instructions = instructions or InstructionConfig.from_yaml()

    def close(self) -> None:
        self.env.close()

    def instruction_for(self, scenario: Scenario) -> str:
        return eval_instruction(self.generator, scenario, self.instructions.seen)

    def run_episode(self, policy: Policy, scenario: Scenario, *, instruction: str | None = None,
                    record: bool = False, on_step: Callable[[EpisodeStep], None] | None = None,
                    before_step: Callable[[MagniNavEnv], bool] | None = None) -> EpisodeResult:
        """One episode of ``policy`` on ``scenario``.

        ``instruction`` replaces the scenario's own instruction; ``record`` keeps the
        driven path in the result; ``before_step(env)``, if given, runs before every
        control step and returns ``True`` if it changed the simulation.
        """
        env = self.env
        if instruction is None:
            instruction = self.instruction_for(scenario)
        raw, priv = env.reset(scenario)
        policy.reset()
        render = {"s": 0.0, "n": 0}
        compute_ms: list[float] = []
        actions: list[np.ndarray] = []
        poses: list[list[float]] = [priv.pose.tolist()]

        def report(event: str, command: np.ndarray | None = None) -> None:
            if on_step is not None:
                on_step(EpisodeStep(event, scenario, instruction, raw, priv, command, env.outcome.value))

        report("start")
        while not env.done:
            if before_step is not None and before_step(env):
                raw, priv = env.last_observation, env.privileged()
                poses.append(priv.pose.tolist())
                report("update")

            def image(raw=raw) -> np.ndarray:
                t0 = time.perf_counter()
                img = raw.image
                render["s"] += time.perf_counter() - t0
                render["n"] += 1
                return img

            obs = PolicyObservation(lidar=raw.lidar, velocity=raw.velocity, instruction=instruction,
                                    image_fn=image if raw.has_image else None, t=raw.t, step=raw.step)
            r0, t0 = render["s"], time.perf_counter()
            action = np.asarray(policy.act(obs), dtype=np.float64).reshape(-1)
            compute_ms.append(1e3 * (time.perf_counter() - t0 - (render["s"] - r0)))
            if action.shape != (2,):
                raise ValueError(f"policy.act must return shape (2,), got {action.shape}")
            if not np.all(np.isfinite(action)):
                action = np.zeros(2)  # a non-finite command stops the robot
            actions.append(action)
            res = env.step(action)
            raw, priv = res.raw, res.privileged
            poses.append(priv.pose.tolist())
            report("step", action)
        s = env.episode_summary()
        a = np.asarray(actions)
        smooth = float(np.abs(np.diff(a, axis=0)).sum(axis=1).mean()) if len(a) > 1 else 0.0
        out = env.outcome
        return EpisodeResult(
            scenario_id=scenario.scenario_id, split=scenario.split, index=scenario.index, variant=scenario.variant,
            instruction=instruction, num_goals=scenario.num_goals,
            outcome=out.value, success=out == Outcome.SUCCESS, collision=out == Outcome.COLLISION,
            timeout=out == Outcome.TIMEOUT, time=float(s["time"]),
            time_limit=float(scenario.time_limit), path_length=float(s["path_length"]),
            geodesic_distance=float(scenario.geodesic_distance), final_distance=float(s["final_distance"]),
            min_clearance=float(s["min_clearance"]), num_steps=int(s["steps"]), action_smoothness=smooth,
            policy_ms_mean=float(np.mean(compute_ms)) if compute_ms else 0.0,
            policy_ms_max=float(np.max(compute_ms)) if compute_ms else 0.0, image_queries=int(render["n"]),
            trajectory={"pose": poses, "action": a.tolist(), "scenario": scenario.to_dict()} if record else None,
        )

    def evaluate(self, policy: Policy, scenarios: Sequence[Scenario], *, record: bool = False,
                 progress: Callable[[EpisodeResult], None] | None = None, repeat: int = 0,
                 on_step: Callable[[EpisodeStep], None] | None = None) -> list[EpisodeResult]:
        """:meth:`run_episode` for every scenario, in order; ``repeat`` is stored in the results."""
        results = []
        for sc in scenarios:
            r = self.run_episode(policy, sc, record=record, on_step=on_step)
            r.repeat = int(repeat)
            results.append(r)
            if progress is not None:
                progress(r)
        return results
