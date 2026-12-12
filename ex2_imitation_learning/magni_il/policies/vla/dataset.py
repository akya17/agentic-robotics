"""Task 4 - a SmolVLA version of your dataset.

SmolVLA is fine-tuned with LeRobot's own training script, which reads a
LeRobotDataset directly. Its inputs differ from ACT's (see ``features.py``),
so you write a **derived dataset**: the same episodes, frame by frame, with the
inputs of the chosen variant. Your original recordings stay untouched.
"""
from __future__ import annotations

import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ...config import EnvConfig, VLAInputsConfig
from ...data.schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, ROBOT_TYPE, SIDECAR_FILE, STATE_KEY, TASK_KEY
from ...dataset.episodes import env_config_for_dataset, open_dataset
from ...paths import DEFAULT_REPO_ID
from .features import vla_observation
from .settings import LIDAR_IMAGE_KEY, SETTINGS_FILE, VLASettings, write_settings

SPLITS_FILE = "splits.json"


def vla_features(inputs: VLAInputsConfig, image_shape: tuple[int, int, int], use_videos: bool = True
                 ) -> dict[str, dict[str, Any]]:
    """LeRobot feature description of the derived dataset.

    * ``IMAGE_KEY``: the camera, ``image_shape`` (height, width, 3);
    * ``LIDAR_IMAGE_KEY`` (variant B): the LiDAR image, square;
    * ``STATE_KEY``: ``float32``, ``inputs.state_dim`` values; the first two named
      ``v``, ``w``, the others as you like (distinct names);
    * ``ACTION_KEY``: ``float32``, 2 values named ``v``, ``w``.

    Images are stored as ``"video"`` if ``use_videos``, otherwise ``"image"``,
    with names ``["height", "width", "channels"]``.
    """
    inputs.validate()
    state_names = ["v", "w"]
    if inputs.uses_lidar_state:
        state_names.extend(f"sector_{i:02d}" for i in range(inputs.lidar_state_size))
    storage = "video" if use_videos else "image"
    axes = ["height", "width", "channels"]
    features = {
        IMAGE_KEY: {"dtype": storage, "shape": image_shape, "names": axes},
        STATE_KEY: {"dtype": "float32", "shape": (inputs.state_dim,), "names": state_names},
        ACTION_KEY: {"dtype": "float32", "shape": (2,), "names": ["v", "w"]},
    }
    if inputs.uses_lidar_image:
        side = inputs.lidar_image_size
        features[LIDAR_IMAGE_KEY] = {"dtype": storage, "shape": (side, side, 3), "names": axes.copy()}
    return features


def build_vla_dataset(src_root: str | Path, dst_root: str | Path, inputs: VLAInputsConfig, *,
                      src_repo_id: str = DEFAULT_REPO_ID, dst_repo_id: str = "local/magni_vla",
                      log: Callable[[str], None] = print) -> Path:
    """Write the derived dataset for ``inputs`` to ``dst_root`` (which must not exist yet).

    Implementation guidelines:
      Create a derived dataset at dst_root. The destination directory must not already exist.
      Process all source episodes in their original order, preserving their episode numbers.
      Preserve each frame's action and instruction (TASK_KEY), and generate its inputs using vla_observation with the source dataset's sensor settings.
      Preserve the source dataset's frame rate and image storage format, as well as its robot type (ROBOT_TYPE).
      Copy the episode notes (SIDECAR_FILE) and splits.json, if available.
      Save the dataset settings in the destination using write_settings.
      
    Returns:
      The destination path dst_root.

    Raises:
      FileExistsError if the destination directory already exists.
    """
    from lerobot.datasets import LeRobotDataset

    src = Path(src_root)
    dst = Path(dst_root)
    if dst.exists():
        raise FileExistsError(dst)
    source = open_dataset(src, src_repo_id)
    if (src / SIDECAR_FILE).is_file():
        env = env_config_for_dataset(src)
    else:
        env = EnvConfig.from_yaml()
        log("No recording sidecar; using the project's configured sensor settings.")
    camera = source.meta.features[IMAGE_KEY]
    use_videos = camera["dtype"] == "video"
    features = vla_features(inputs, tuple(camera["shape"]), use_videos)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Publish only a complete dataset, so an interrupted conversion can be retried.
    with TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}-") as work:
        staging = Path(work) / "dataset"
        writer = LeRobotDataset.create(
            repo_id=dst_repo_id, root=staging, fps=source.fps, features=features,
            use_videos=use_videos, robot_type=source.meta.robot_type or ROBOT_TYPE,
        )
        try:
            for index, episode in enumerate(source.meta.episodes):
                if int(episode["episode_index"]) != index:
                    raise ValueError(f"source episode numbering is discontinuous at {index}")
                for row_index in range(episode["dataset_from_index"], episode["dataset_to_index"]):
                    row = source[row_index]
                    # LeRobot decodes either image storage format to CHW floats in [0, 1].
                    rgb = np.asarray(row[IMAGE_KEY]).transpose(1, 2, 0)
                    image = np.rint(rgb * 255).astype(np.uint8)
                    frame = vla_observation(image, row[LIDAR_KEY], row[STATE_KEY], inputs, env.lidar)
                    frame[ACTION_KEY] = np.asarray(row[ACTION_KEY], dtype=np.float32)
                    frame[TASK_KEY] = row[TASK_KEY]
                    writer.add_frame(frame)
                writer.save_episode()
                log(f"Converted episode {index + 1}/{source.num_episodes}")
        finally:
            writer.finalize()
        for filename in (SIDECAR_FILE, SPLITS_FILE):
            if (src / filename).is_file():
                shutil.copyfile(src / filename, staging / filename)
        settings = VLASettings(inputs, env.sensor_settings(), source_root=str(src.resolve()))
        write_settings(staging / SETTINGS_FILE, settings)
        if dst.exists():
            raise FileExistsError(dst)
        staging.rename(dst)
    return dst
