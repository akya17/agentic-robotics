"""Task 4 - running a fine-tuned SmolVLA on the robot.

:class:`SmolVLAPolicyWrapper` drives the robot with a SmolVLA checkpoint, exactly like ACT: ``reset()``
    at the start of an episode, then ``act(observation)`` 20 times per second. It prepares the
    inputs as in the derived dataset, asks SmolVLA for a chunk of actions when it has none left, and
    returns them one by one.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...actions import ActionSpec
from ...data.schema import STATE_KEY, TASK_KEY
from ..base import PolicyObservation
from .features import vla_observation
from .settings import VLASettings, find_settings


class SmolVLAPolicyWrapper:
    """A fine-tuned SmolVLA behind the common policy interface.

    Parameters
        policy: The trained LeRobot SmolVLAPolicy.
        preprocessor, postprocessor: The input and output processors associated with the policy, used to prepare observations and convert predicted actions into robot commands.
        settings: Configuration of the training data, represented by VLASettings.
        n_action_steps: Number of predicted actions to execute before requesting a new prediction. If None, use the value specified during training.
        seed: Random seed used to make predictions reproducible across runs.
        device: Device on which the model is executed.

    Implementation guidelines:
        Ensure that generated commands respect the robot's operating limits.
        Provide a reseed mechanism to ensure reproducible predictions across episodes, using the episode number together with the given seed.
        Keep track of the number of predictions made since the last reset through self.queries.
    """

    def __init__(self, policy: Any, preprocessor: Any, postprocessor: Any, settings: VLASettings, *,
                 n_action_steps: int | None = None, seed: int = 0, device: str | torch.device = "cpu") -> None:
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.settings = settings
        self.device = torch.device(device)
        self.env_cfg = settings.env_config()
        self.spec = ActionSpec.from_control(self.env_cfg.control)
        if n_action_steps is None:
            n_action_steps = policy.config.n_action_steps
        if n_action_steps < 1:
            raise ValueError("n_action_steps must be positive")
        self.n_action_steps = n_action_steps
        self._queue: deque[np.ndarray] = deque()
        self.queries = 0
        self.reseed(seed)

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, *, n_action_steps: int | None = None, seed: int = 0,
                        device: str | torch.device = "cpu") -> "SmolVLAPolicyWrapper":
        """Load a checkpoint folder written by ``lerobot-train`` (the ``pretrained_model``
        folder) with its saved processors and its settings (``find_settings``)."""
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        settings = find_settings(checkpoint)
        config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
        policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config)
        # Keep the saved camera renaming, tokenizer and normalization statistics.
        pre, post = make_pre_post_processors(
            config, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        return cls(policy, pre, post, settings, n_action_steps=n_action_steps, seed=seed, device=device)

    def reseed(self, seed: int) -> None:
        """Start a new series of episodes with base seed ``seed`` (episode counter back to 0)."""
        self._seed = int(seed)
        self._episode = 0

    def reset(self) -> None:
        """New episode: forget queued actions, reset the model, seed the random noise."""
        self._queue.clear()
        self.queries = 0
        self.policy.reset()
        torch.manual_seed(self._seed + self._episode)
        self._episode += 1

    def batch(self, obs: PolicyObservation) -> dict[str, Any]:
        """The model input for one observation, before the input processor.

        The entries of :func:`~magni_il.policies.vla.features.vla_observation`
        (images as ``float32`` tensors of shape ``(3, H, W)`` with values in ``[0, 1]``,
        the state as a ``float32`` tensor) plus the instruction under ``TASK_KEY``.
        """
        features = vla_observation(obs.image, obs.lidar, obs.velocity, self.settings.inputs, self.env_cfg.lidar)
        batch: dict[str, Any] = {TASK_KEY: obs.instruction}
        for key, array in features.items():
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            if key != STATE_KEY:
                tensor = tensor.permute(2, 0, 1).float().div_(255)
            batch[key] = tensor
        return batch

    @torch.no_grad()
    def predict_chunk(self, obs: PolicyObservation) -> np.ndarray:
        """One prediction: ``(K, 2)`` actions in m/s and rad/s (``float64``), invalid
        values replaced by 0 (stop) and kept within the robot's limits."""
        batch = self.preprocessor(self.batch(obs))
        prediction = self.policy.predict_action_chunk(batch)
        actions = self.postprocessor(prediction).detach().to(device="cpu", dtype=torch.float64)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions.squeeze(0)
        if actions.ndim != 2 or actions.shape[1] != 2 or actions.shape[0] == 0:
            raise ValueError(f"expected a nonempty chunk of [v, w] actions, got {tuple(actions.shape)}")
        chunk = actions.numpy()
        chunk = np.where(np.isfinite(chunk), chunk, 0.0)
        self.queries += 1
        return np.clip(chunk, self.spec.low, self.spec.high)

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """The command for this step: the next queued action; when the queue is empty,
        predict a chunk and queue its first ``n_action_steps`` actions.  Only
        prediction steps look at the camera."""
        if not self._queue:
            chunk = self.predict_chunk(obs)
            self._queue.extend(chunk[:self.n_action_steps])
        return self._queue.popleft()
