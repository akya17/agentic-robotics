"""Task 3 - running a trained ACT on the robot.

:class:`ACTPolicy` implements the :class:`~magni_il.policies.base.Policy`
interface: one :class:`~magni_il.policies.base.PolicyObservation` in, one
``[v, w]`` out.  It applies **the same preprocessing as training** (the
:class:`~magni_il.dataset.normalization.Preprocessor` stored in the
checkpoint), runs the model with ``z = 0``, converts the normalised chunk back
to physical units and executes it with a :class:`~magni_il.policies.act.executor.ChunkExecutor`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ...config import ExecutionConfig
from ...dataset.normalization import Preprocessor
from ..base import PolicyObservation
from .checkpoint import load_act_checkpoint
from .executor import ChunkExecutor
from .model import ACTModel


class ACTPolicy:
    """Deployment wrapper around an :class:`ACTModel`.

    Parameters: the model, the preprocessor it was trained with, the action
    limits ``action_low`` / ``action_high`` (``[v, w]``), the execution settings
    and the torch device. The constructor moves the model to ``device`` and
    puts it in evaluation mode, and creates ``self.executor`` - a
    :class:`ChunkExecutor` with ``model.chunk_size`` and ``execution``'s mode,
    ``n_exec`` and ``m``. ``self.model``, ``self.preprocessor`` and
    ``self.execution`` keep the arguments.
    """

    def __init__(self, model: ACTModel, preprocessor: Preprocessor, action_low: Sequence[float],
                 action_high: Sequence[float], execution: ExecutionConfig | None = None,
                 device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.preprocessor = preprocessor
        self.action_low = np.array(action_low, dtype=np.float64, copy=True)
        self.action_high = np.array(action_high, dtype=np.float64, copy=True)
        self.execution = execution if execution is not None else ExecutionConfig()
        self.executor = ChunkExecutor(model.chunk_size, mode=self.execution.mode,
                                      n_exec=self.execution.n_exec, m=self.execution.m)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, execution: ExecutionConfig | None = None,
                        device: str | torch.device = "cpu") -> "ACTPolicy":
        """Load a checkpoint written by :func:`~magni_il.policies.act.checkpoint.save_act_checkpoint`.

        ``execution=None`` uses the execution settings stored in the checkpoint.
        """
        checkpoint = load_act_checkpoint(path, device=device)
        if execution is None:
            execution = checkpoint.execution
        return cls(checkpoint.model, checkpoint.preprocessor, checkpoint.action_low,
                   checkpoint.action_high, execution=execution, device=device)

    def preprocess(self, obs: PolicyObservation) -> dict[str, torch.Tensor]:
        """A batch of one, exactly as the ``"act"`` loader prepares a sample.

        ``image`` ``(1, 3, h, w)`` from the ``uint8 (H, W, 3)`` camera image,
        ``lidar`` ``(1, n)`` from the ranges in metres, ``state`` ``(1, 2)`` the
        normalised measured velocity - all ``float32`` on ``self.device``.
        """
        image = obs.image
        if image is None:
            raise ValueError("ACT prediction requires a front camera image")

        # Match the training loader, then add a batch dimension for this observation.
        inputs = {
            "image": self.preprocessor.image(torch.as_tensor(image)),
            "lidar": self.preprocessor.lidar(torch.as_tensor(obs.lidar, dtype=torch.float32)),
            "state": self.preprocessor.state.normalize(torch.as_tensor(obs.velocity, dtype=torch.float32)),
        }
        return {name: tensor.unsqueeze(0).to(self.device) for name, tensor in inputs.items()}

    @torch.no_grad()
    def predict_chunk(self, obs: PolicyObservation) -> np.ndarray:
        """The model's chunk for ``obs`` in physical units: ``(K, 2)`` ``float64``.

        ``z = 0``; normalised actions are converted back with
        ``preprocessor.action.denormalize``, non-finite values become ``0`` (stop)
        and the result is clipped to ``[action_low, action_high]``.
        """
        inputs = self.preprocess(obs)
        prediction = self.model(**inputs)
        velocities = self.preprocessor.action.denormalize(prediction.actions[0])
        chunk = velocities.cpu().numpy().astype(np.float64)
        chunk = np.where(np.isfinite(chunk), chunk, 0.0)
        return np.clip(chunk, self.action_low, self.action_high)

    def reset(self) -> None:
        """New episode: reset the executor."""
        self.executor.reset()

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """One control step: ``self.executor.step`` with a ``predict`` that calls
        :meth:`predict_chunk` on ``obs`` (so the camera image is only rendered when
        a prediction is needed); returns ``(2,)`` ``float64`` within the action limits."""
        action = self.executor.step(lambda: self.predict_chunk(obs))
        # Ensembling at a limit can introduce a tiny floating-point overshoot.
        return np.clip(action, self.action_low, self.action_high)
