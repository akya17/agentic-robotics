"""Task 3 - executing action chunks.

The model predicts ``K`` future actions at once; the :class:`ChunkExecutor`
decides how many of them are executed and how predictions are combined.
Steps are counted from :meth:`ChunkExecutor.reset` (``t = 0, 1, 2, ...``), one
per call of :meth:`ChunkExecutor.step`.

``open_loop``
    Predict a chunk, execute all ``K`` actions, predict again (one prediction
    every ``K`` steps).
``receding``
    Predict a chunk, execute its first ``n_exec`` actions, predict again
    (receding horizon). ``open_loop`` is ``receding`` with ``n_exec = K``.
``temporal_ensemble``
    Predict a chunk on **every** step. The action at step ``t`` is the
    weighted average of what all chunks that cover ``t`` predicted for ``t``::

        a_t = sum_i w_i * c_i[t - s_i] / sum_i w_i,     w_i = exp(-m * i)

    over the chunks ``c_i`` predicted at steps ``s_i`` with ``s_i <= t < s_i + K``,
    numbered ``i = 0, 1, ...`` from the **oldest** to the newest. Chunks that can no longer
    contribute are dropped.
"""
from __future__ import annotations

from collections import deque
from math import exp, isfinite
from numbers import Integral, Real
from typing import Callable

import numpy as np

MODES = ("open_loop", "receding", "temporal_ensemble")


class ChunkExecutor:
    """Turns chunk predictions into one action per control step.

    Parameters: ``chunk_size`` ``K >= 1``; ``mode`` one of :data:`MODES`;
    ``n_exec`` (``receding`` only) in ``[1, K]``; ``m >= 0`` (``temporal_ensemble``
    only).  Invalid values raise ``ValueError``; arguments a mode does not use
    are not checked.

    :meth:`step` receives a zero-argument callable ``predict`` returning a chunk
    ``(K, A)`` and calls it **only on steps that need a new prediction**
    (rendering the camera image and running the network are the expensive
    parts).  It returns the action of the current step as a ``float64`` array of
    shape ``(A,)``.  A chunk of another shape raises ``ValueError``.
    :attr:`queries` counts the calls of ``predict`` since the last :meth:`reset`.
    """

    def __init__(self, chunk_size: int, mode: str = "temporal_ensemble", n_exec: int = 10,
                 m: float = 0.01) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if mode not in MODES:
            raise ValueError(f"unknown execution mode: {mode!r}")
        if mode == "receding":
            if isinstance(n_exec, bool) or not isinstance(n_exec, Integral) or not 1 <= n_exec <= chunk_size:
                raise ValueError("n_exec must be an integer between 1 and chunk_size")
        if mode == "temporal_ensemble":
            if not isinstance(m, Real) or not isfinite(m) or m < 0:
                raise ValueError("m must be a finite, non-negative number")

        self.chunk_size = int(chunk_size)
        self.mode = mode
        self.n_exec = n_exec
        self.m = m
        self.reset()

    def reset(self) -> None:
        """Start a new episode: forget every stored prediction; ``t = 0``, ``queries = 0``."""
        self.t = 0
        self._queries = 0
        capacity = self.chunk_size if self.mode == "temporal_ensemble" else 1
        self._chunks: deque[tuple[int, np.ndarray]] = deque(maxlen=capacity)

    @property
    def queries(self) -> int:
        return self._queries

    def step(self, predict: Callable[[], np.ndarray]) -> np.ndarray:
        """The action for the current step (then advance to the next step)."""
        interval = self.n_exec if self.mode == "receding" else self.chunk_size
        if self.mode == "temporal_ensemble" or self.t % interval == 0:
            self._queries += 1
            prediction = predict()
            try:
                chunk = np.array(prediction, dtype=np.float64, copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("prediction must be a numeric action chunk") from exc
            if chunk.ndim != 2 or chunk.shape[0] != self.chunk_size or chunk.shape[1] == 0:
                raise ValueError(f"expected a chunk shaped ({self.chunk_size}, A), got {chunk.shape}")
            if self._chunks and chunk.shape != self._chunks[-1][1].shape:
                raise ValueError("action dimension changed within the episode")
            self._chunks.append((self.t, chunk))

        if self.mode == "temporal_ensemble":
            # Align each plan to the current step before averaging, oldest first.
            actions = []
            weights = []
            for rank, (start, chunk) in enumerate(self._chunks):
                actions.append(chunk[self.t - start])
                weights.append(exp(-self.m * rank))
            action = np.average(actions, axis=0, weights=weights)
        else:
            start, chunk = self._chunks[-1]
            action = chunk[self.t - start].copy()

        self.t += 1
        return action
