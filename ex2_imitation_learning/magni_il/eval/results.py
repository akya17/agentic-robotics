"""One closed-loop episode (provided)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EpisodeResult:
    scenario_id: str
    split: str
    index: int
    variant: int
    instruction: str
    num_goals: int
    outcome: str  # success | collision | timeout
    success: bool
    collision: bool
    timeout: bool
    time: float  # s, episode duration
    time_limit: float
    path_length: float  # m, driven
    geodesic_distance: float  # m, shortest collision-free path start -> target
    final_distance: float  # m, to the target at the end
    min_clearance: float  # m, smallest LiDAR range seen
    num_steps: int
    action_smoothness: float  # mean |a_t - a_{t-1}| of the commanded [v, w] (m/s, rad/s summed)
    policy_ms_mean: float  # mean policy compute time per control step (camera rendering excluded)
    policy_ms_max: float
    image_queries: int  # camera images the policy looked at (= model predictions for ACT)
    repeat: int = 0  # repetition of the same scenario (policies with random sampling are run several times)
    extra: dict[str, Any] = field(default_factory=dict)  # further per-episode information of other tools
    trajectory: dict[str, Any] | None = field(default=None, repr=False)  # pose and action lists if recorded

    def to_dict(self, with_trajectory: bool = False) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if not with_trajectory:
            d.pop("trajectory")
        return d
