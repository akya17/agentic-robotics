# Exercise 2: Imitation Learning for Mobile-Robot Navigation

## Submission Deadline: December 9th, 2026 23:59

**Software:** Python >= 3.12, MuJoCo 3.17, LeRobot 0.7.0, PyTorch

---

## Overview

You will teach a differential-drive robot, the Magni, to drive to a coloured goal flag through
static clutter purely from human demonstrations, using only what the robot senses: a front RGB
camera, a planar LiDAR and its own wheel speeds, plus a natural-language instruction such as "go to
the red flag". The robot is never told where the goal is; it has to find it in the camera image.

| Task | What you build |
|---|---|
| 1 | teleoperation, synchronised sensor capture and recording into a **LeRobotDataset** |
| 2 | dataset loading, validation, normalisation, splits and data loaders |
| 3 | an **Action Chunking Transformer (ACT)**, implemented from scratch and trained on your data |
| 4 | adapting a pretrained **Vision-Language-Action model** (SmolVLA) |

Everything in Tasks 3 and 4 is trained on the data you record in Task 1 and loaded with the pipeline
you build in Task 2, so record carefully and keep your recordings.

## Setup

```bash
python -m venv .venv                       # Python 3.12 or newer
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements.txt            # MuJoCo 3.17, LeRobot 0.7.0 with SmolVLA (+ PyTorch), NumPy, PyYAML, Matplotlib
python scripts/check_install.py            # versions, physics, camera, LeRobot datasets, viewer
```

* All commands are run from the project root.
* **macOS:** run `record_demos.py` (and `visualize_policy.py --live`) with
  `mjpython` instead of `python` (`mjpython` is installed with the `mujoco` package).
* **Gamepad (optional):** `pip install pygame` if you want to drive with a
  gamepad.
* **Linux, CPU-only PyTorch (optional, smaller download):**
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
  before installing `requirements.txt`.
* **Headless Linux** (SSH, cluster, Docker) for everything except the interactive tool: install the
  software renderer and select it before Python starts:
  ```bash
  sudo apt install libosmesa6
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  ```
* **Task 3:** PyTorch uses an NVIDIA GPU (CUDA build) or Apple-silicon GPU (MPS)
  automatically (`device: auto`); `python -c "import torch; print(torch.cuda.is_available())"`
  tells you whether it found one.
* **Task 4:** the first fine-tuning run downloads SmolVLA and its language
  model from Hugging Face (internet needed once).
* **Windows:** keep `num_workers: 0` in `configs/dataset.yaml` unless your
  loaders work with more. If `check_install.py` reports that MP4 video storage
  fails, set `use_videos: false` in `configs/teleop.yaml` *before* recording
  (PNG frames, about six times larger, otherwise identical). For Task 4, turning
  on Developer Mode (Settings → System → For developers) lets the Hugging Face
  cache and LeRobot create symbolic links; without it everything still works,
  with two harmless messages.

## The task

### Robot and episode

The Magni starts at a random pose in a walled arena with static boxes and cylinders and must reach
the **target** goal without touching anything.

| | |
|---|---|
| physics | MuJoCo, 500 Hz, wheel velocity servos of `magni.xml` |
| control rate | 20 Hz (25 physics steps per control step) = recording rate |
| action | desired body velocity `[v, w]`: `v ∈ [-0.2, 0.6]` m/s, `w ∈ [-1.5, 1.5]` rad/s (counter-clockwise = left) |
| low-level control (provided) | clip → acceleration ramp (1 m/s², 4 rad/s²) → differential-drive inverse kinematics → wheel servos |
| success | robot axle centre within 0.30 m of the **target** goal |
| failure | any contact between robot and obstacle or wall (*collision*), or the time limit (*timeout*) |
| time limit | `15 s + 3 · geodesic_distance / 0.6 m/s` |

### Goals, instructions and scenarios

A goal is a disc on the floor with a white pole and a **coloured flag** (red, green, blue or
yellow). Every episode has one target, named by its instruction, e.g. *"navigate to the blue flag"*.

Scenarios are generated from seeds (`configs/env.yaml`): `(split, index)` selects a **layout**
(arena, obstacles, goal candidates), and a **variant** number selects a start pose and target inside
that layout. The layout index is the *environment seed*.

| split | layouts |
|---|---|
| `train` | 5–7 m arenas, 4–7 obstacles, **one** goal |
| `train_multi` | 5.5–7.5 m arenas, 4–7 obstacles, **2–3 goals** of different colours: the instruction decides which one |

The target is often **not visible from the start pose** (random heading,
obstacles in between), but it comes into sight along the shortest path at
least 1.5 m before the goal. Turning to look for it is part of the task.
`python scripts/preview_scenarios.py --split train_multi --count 12 --out maps.png`
draws layouts; `--index 3 --variants 8` shows the start variants of one layout.

### Sensors

| sensor | data (per control step) | settings in `configs/sensors.yaml` |
|---|---|---|
| front RGB camera, 12 cm ahead of the base centre, 30 cm high, tilted 10° down | `uint8 (H, W, 3)` | `width`, `height`, `fovy_deg` |
| planar LiDAR on the top plate, Gaussian noise 5 mm | `float32 (N,)` ranges in metres; no return = `max_range` | `num_beams`, `fov_deg`, `max_range` |
| wheel encoders + gyro | measured `[v, w]` | – |

Beam angles: a 360° LiDAR spaces its beams `360/N` degrees apart starting at -180° (beam `N/2`
points straight ahead); a smaller field of view spreads them from `-fov/2` to `+fov/2` inclusive
(`magni_il.sim.beam_angles`). The LiDAR sees obstacles and walls, not the goal markers.

**Choose your sensor settings before you record.** They are stored with every episode, all episodes
of a dataset must share them, and Tasks 3 and 4 recreate the sensors from your dataset. Changing
them later means recording again.

### Observations and privileged data

`MagniNavEnv.step(action)` returns a `StepResult` with

* `raw` - a `RawObservation`: `t`, `step`, `lidar`, `velocity` and `image` (rendered on first
  access), **all from the same simulation instant**. These are the only legal policy inputs.
* `privileged` - a `PrivilegedState`: pose, goal position and goal-relative position, distance,
  target index. Use it for metadata and plots, never as an input.
* `info["executed_action"]` - the command after the hardware clip.

## What is provided

```
README.md            this document
requirements.txt     dependencies
assets/magni/        magni.xml and meshes (MIT licence, see PROVENANCE.md)
configs/             env.yaml, instructions.yaml (fixed) ·
                     sensors.yaml, teleop.yaml, dataset.yaml, act.yaml, vla.yaml (yours) ·
                     gamepad.yaml (optional gamepad buttons)
magni_il/
  sim/               scene builder, low-level control, LiDAR, camera, scenario generator, environment
  teleop/            viewer.py (MuJoCo viewer shell), keys.py, overlay.py, session_api.py,
                     gamepad.py (optional gamepad input); controller.py and session.py are YOURS
  data/              schema.py (names and file layout), windows_fixes.py (saving on Windows);
                     frames.py, instructions.py, recorder.py are YOURS
  dataset/           Task 2 - all YOURS (episodes, validate, splits, normalization, transforms, loaders)
  policies/          base.py: the policy interface (PolicyObservation, Policy)
    act/             Task 3: layers.py (position encodings and helpers; the backbone is yours), checkpoint.py (file format);
                     model.py, executor.py, policy.py, train.py are YOURS
    vla/             Task 4: settings.py (input settings), launch.py (training command);
                     features.py, dataset.py, policy.py are YOURS
    loading.py       loads an ACT or SmolVLA checkpoint
  eval/              closed-loop runs on your validation layouts, metrics, videos (Tasks 3 and 4)
  config.py, actions.py, paths.py, utils/
scripts/             command-line tools (below)
```

| script | purpose |
|---|---|
| `check_install.py` | verify the installation |
| `preview_scenarios.py` | draw layouts, goals and start variants of a split |
| `record_demos.py` | drive the robot and record demonstrations (Task 1); `--gamepad` adds a gamepad |
| `check_gamepad.py` | check a gamepad before recording with it |
| `validate_dataset.py` | check a dataset with your validator (Task 2) |
| `inspect_dataset.py` | statistics, trajectory maps and example frames of a dataset |
| `make_splits.py` | training / validation split by layout (Task 2) |
| `preview_batch.py` | one batch from your loaders, with shapes, ranges and a picture |
| `train_act.py` | train ACT (Task 3) |
| `make_vla_dataset.py` | the SmolVLA version of your dataset for one input variant (Task 4) |
| `train_smolvla.py` | fine-tune SmolVLA with LeRobot's `lerobot-train` (Task 4) |
| `eval_policy.py` | closed-loop run of an ACT or SmolVLA checkpoint on your validation layouts |
| `visualize_policy.py` | watch a checkpoint drive: a video of each episode, or live in a window |
| `export_submission.py` | check everything and build `submission.zip` |

Most tools print their options with `--help`.

## What you implement

Every function and method below raises `NotImplementedError("TODO(student): ...")` until you
implement it, and its **docstring is the specification**: inputs, outputs, shapes, edge cases and
error behaviour. Your code is checked against these specifications, so read them carefully and meet
them exactly. You may add helper functions and methods inside these files, but do not change the
existing signatures and do not rely on other files you create.

| # | file | what |
|---|---|---|
| **Task 1** | | |
| 1 | `magni_il/teleop/controller.py` | `TeleopController`: key presses → latched `[v, w]` set-point within limits |
| 2 | `magni_il/teleop/session.py` | `TeleopSession`: episode state machine, control loop, synchronised capture, recording decisions |
| 3 | `magni_il/data/frames.py` | `dataset_features` (LeRobot feature schema) and `make_frame` |
| 4 | `magni_il/data/instructions.py` | `InstructionSampler`: deterministic instruction per scenario |
| 5 | `magni_il/data/recorder.py` | `DemoRecorder`: LeRobotDataset create / resume, episodes, metadata sidecar |
| **Task 2** | | |
| 6 | `magni_il/dataset/episodes.py` | `load_episode_table`: LeRobot metadata joined with the sidecar |
| 7 | `magni_il/dataset/validate.py` | `assert_no_goal_information`, `validate_dataset` |
| 8 | `magni_il/dataset/splits.py` | `split_by_layout`, `check_no_leakage` |
| 9 | `magni_il/dataset/normalization.py` | bounds / mean-std normalisers, LiDAR and image preprocessing, `compute_stats`, `build_preprocessor` |
| 10 | `magni_il/dataset/transforms.py` | `Augmenter` (training-time augmentation) |
| 11 | `magni_il/dataset/loaders.py` | `NavChunkDataset` (ACT and VLA formats), `collate_batch`, `make_dataloaders` |
| **Task 3** | | |
| 12 | `magni_il/policies/act/layers.py` | `build_image_backbone`: your own image backbone |
| 13 | `magni_il/policies/act/model.py` | `LidarEncoder`, `ImageEncoder`, `ACTModel` (CVAE + transformer), `kl_divergence`, `act_loss` |
| 14 | `magni_il/policies/act/executor.py` | `ChunkExecutor`: open-loop, receding-horizon and temporally ensembled execution |
| 15 | `magni_il/policies/act/policy.py` | `ACTPolicy`: preprocessing, inference and execution on the robot |
| 16 | `magni_il/policies/act/train.py` | `select_episodes`, `build_model`, `make_optimizer`, `lr_factor`, `train_step`, `validate`, `train_act` |
| **Task 4** | | |
| 17 | `magni_il/policies/vla/features.py` | your LiDAR state and LiDAR image, SmolVLA's inputs for one step |
| 18 | `magni_il/policies/vla/dataset.py` | `vla_features`, `build_vla_dataset`: the derived dataset |
| 19 | `magni_il/policies/vla/policy.py` | `SmolVLAPolicyWrapper`: a fine-tuned SmolVLA behind the policy interface |

Your settings are part of the work: `configs/sensors.yaml`, `teleop.yaml` and
`dataset.yaml` (Tasks 1–2), `act.yaml` (Task 3) and `vla.yaml` (Task 4).

Order that works well: 1 → 3 → 4 → 5 → 2 → record a few episodes → 6 → 7 →
record the rest → 8 → 9 → 10 → 11; for Task 3: 12 → 13 → 14 → 15 → 16, then a
short training run (`--steps 200`) before the real ones; for Task 4: 17 → 18, a
derived dataset and a short fine-tuning run, then 19.

## Task 1 — Teleoperation and dataset recording

### How the pieces fit together

```
keyboard / gamepad ──► TeleopViewer (provided) ──Command──► TeleopSession (yours) ──[v, w]──► MagniNavEnv (provided)
                             ▲          │                     │      ▲                              │
                             │        tick()                  │      └──── RawObservation (image, LiDAR, velocity)
                         status()  ◄────┘                     ├──► TeleopController (yours): key → set-point
                                                              ├──► make_frame (yours): one synchronised row
                                                              └──► DemoRecorder (yours) ──► LeRobotDataset + sidecar
```

The viewer shell owns the window, the keyboard, the drawing and the real-time
pacing and calls four methods of your session (`magni_il/teleop/session_api.py`):
`start()`, `on_command(command)` for every key (or gamepad button), `tick()`
once per control period and `status()` for the display. Because your session
never touches the viewer, you can run and check it without a window.

* **Operator input → `[v, w]`.** The MuJoCo viewer reports key *presses* only,
  so the robot is driven with **latched set-points**: every arrow press changes
  the desired `[v, w]` by one step, which stays until changed.
* **Synchronised capture.** One dataset row pairs the observation of instant
  `t` with the action applied right after it.
* **Episodes.** Recording starts only on the operator's key, and ends on a
  key, when the goal is reached, or after a collision or timeout. Every saved
  episode carries its environment seed, variant, instruction, outcome, timing
  and operator.

### Recording

```bash
python scripts/record_demos.py --operator alice                       # single-goal layouts
python scripts/record_demos.py --operator bob --split train_multi     # multi-goal layouts
python scripts/record_demos.py --operator alice --start-index 40      # continue with layout 40
```

Click into the viewer window so that it has keyboard focus.

| key | action |
|---|---|
| ↑ / ↓ | forward speed set-point ± `v_step` |
| ← / → | turn-rate set-point ± `w_step` (left / right) |
| Space | stop (`v = w = 0`) |
| **6** | **start recording** |
| **7** | **stop recording and save** (outcome `stopped`; the episode goes on) |
| **8** | discard the current recording |
| 9 | same layout, new start pose (and, in `train_multi`, possibly a new target) |
| Backspace | restart the episode (same layout, same start) |
| Enter | next layout |

* Letters and the digits 0–5 are MuJoCo viewer shortcuts (e.g. `W` = wireframe);
  press a letter again to undo it.
* The top-right panel shows the scenario and the **instruction**; the image in
  the bottom-right corner is what the robot's camera records. Drive from what the
  robot sees: if you steer by information the robot never gets (e.g. a goal you
  see in the overview behind a wall), your demonstrations contain actions no
  policy can learn.
* `--speed 0.5` slows the simulation down, `--camera topdown` changes the view.
* Running the tool again with the same `--root` (default `data/magni_demos`)
  appends to the dataset; closing the window finalises it.

**With a gamepad (optional).** Xbox, PlayStation, Switch Pro and most other
gamepads work. Install pygame once (`pip install pygame`), check the pad, then
record with `--gamepad`:

```bash
python scripts/check_gamepad.py                                       # shows what the pad does
python scripts/record_demos.py --operator alice --gamepad
```

| gamepad | action |
|---|---|
| left stick | drive: how far you push sets the speed and turn rate; let go and the robot stops |
| D-pad | like the arrow keys |
| **A** (Cross) / **B** (Circle) / X (Square) | **start recording** / **stop and save** / discard |
| Y (Triangle) / Start / Back | new start / next layout / restart the episode |
| RB (R1) | stop the robot |

The pad sends the same commands as the keys to your session, so your controller
and session are used unchanged and the recordings are the same as with the
keyboard. Buttons, stick and dead zone are set in `configs/gamepad.yaml`.

### What to record

* At least **120 successful episodes on `train`** over at least 60 different layouts, and at least
  **80 successful episodes on `train_multi`** over at least 40 layouts.
* Include **recoveries**: some episodes in which you start badly (facing a wall, close to an
  obstacle) and correct.
* Run `python scripts/validate_dataset.py` after every session and `python
  scripts/inspect_dataset.py` now and then (trajectory maps, action distribution, example frames).

## Task 2 — Dataset preparation and preprocessing

### Loading, inspection and validation

`load_episode_table` joins LeRobot's episode metadata with your sidecar. `validate_dataset` checks
schema, goal leaks, sensor consistency, splits, outcomes, timing (no dropped or duplicated frames),
value ranges and camera frames. Run it after every recording session:

```bash
python scripts/validate_dataset.py
python scripts/inspect_dataset.py          # writes data/magni_demos/plots/*.png
```

### Splits without leakage

Training and validation data both come from your recordings. Consecutive
frames are nearly identical and all start poses of a layout show the same
scene, so the split is made **per layout** (`layout_id`), stratified over
`train` and `train_multi`.

```bash
python scripts/make_splits.py              # writes data/magni_demos/splits.json
```

### Preprocessing, normalisation and loading

`configs/dataset.yaml` selects the image size and normalisation, LiDAR
down-sampling and normalisation, how actions and velocities are normalised,
the action chunk length, augmentation and batching. Statistics for
`mean_std` normalisation must come from the **training episodes only**. The
`Preprocessor` stores everything that defines it, so Task 3 applies the
identical transform when the policy drives.

Your loaders provide two formats (see `magni_il/dataset/loaders.py`):
`"act"` (normalised tensors, `K` future actions with a padding mask) for your own models, and
`"vla"` (LeRobot key names, physical units, instruction strings) for pretrained
vision-language-action policies.

```bash
python scripts/preview_batch.py            # one ACT batch: shapes, ranges, batch.png
python scripts/preview_batch.py --fmt vla
```

## Task 3 — Action Chunking Transformer

You implement **ACT** (Zhao et al., 2023) and train it on your single-goal
demonstrations. The policy drives from the camera image, the LiDAR scan and the
measured velocity alone - it must find the flag in the image, avoid obstacles
with the LiDAR and stop at the goal.

### ACT in brief

A policy that predicts one action per step compounds small errors: every
slightly wrong command takes the robot to a state the demonstrations never
showed. ACT predicts a **chunk** of the next `K` actions at once (`K = 20` is one
second at 20 Hz), which commits the robot to a short, coherent manoeuvre.

Human demonstrations are **multimodal**: in front of the same obstacle you
sometimes passed left, sometimes right. A regression model averages the two and
drives into the obstacle. ACT is therefore a **conditional VAE**: during training
an encoder summarises "which way this demonstration went" in a latent `z`; the
decoder predicts the chunk from the observation *and* `z`.

### The model (`layers.py`, `model.py`)

The docstrings specify the interface of `build_image_backbone`, `LidarEncoder`,
`ImageEncoder`, `ACTModel`, `kl_divergence` and `act_loss`. Everything works in
the **normalised** units of your Task 2 preprocessor.

**The image backbone is your design.** `build_image_backbone` in `layers.py`
turns the preprocessed camera image into a feature map; every cell of it
becomes one token of the transformer. Choose the architecture and implement
it: your own network, or a pretrained or library image model that you wrap
here. Its settings go into the `backbone:` section of `configs/act.yaml` (your
own keys; an empty section must give your default), and it is trained with the
rest of the model at `lr_backbone` (you may freeze it). Keep the whole policy
within 50 ms per control step.

### Training (`train.py`)

```bash
python scripts/train_act.py --name smoke --steps 200 --device cpu   # does it run? does the loss fall?
python scripts/train_act.py --name k20                              # the default: K = dataset.chunk_size = 20
python scripts/train_act.py --name k1 --chunk-size 1                # the same without chunking
```

`train_act` uses your Task 2 loaders (`fmt="act"`) on the **single-goal**
episodes (ACT does not read the instruction) and writes to `outputs/act/<name>/`:

| file | content |
|---|---|
| `best.pt`, `last.pt` | checkpoints: weights, architecture, **your preprocessor**, sensors, action limits, execution settings |
| `history.jsonl`, `training.png` | training loss terms, validation L1, closed-loop validation |
| `config.json` | the settings of the run |

* **Offline validation** (`val_every`): the L1 error on the validation
  episodes with `z = 0`. A lower offline error does not always mean a better driver.
* **Closed-loop validation** (`closed_loop_every`): the policy drives in the
  held-out layouts of your recordings; `best.pt` is the checkpoint with the
  highest closed-loop success rate (ties: lower validation L1).
* **Sanity check first:** a few hundred steps should reduce the training L1
  clearly. `closed_loop_every: 0` switches closed-loop validation off while you debug.

### Running the policy (`policy.py`, `executor.py`)

`ACTPolicy` implements the policy interface of `magni_il/policies/base.py`:
`reset()` at the start of an episode, then `act(observation) -> [v, w]` at
20 Hz. It must preprocess an observation **exactly as your loader does for
training**, predict a chunk with `z = 0` and hand it to a `ChunkExecutor`:

| mode | predicts | executes |
|---|---|---|
| `open_loop` | every `K` steps | the whole chunk |
| `receding` | every `n_exec` steps | the first `n_exec` actions of the newest chunk |
| `temporal_ensemble` | every step | a weighted average of all chunks covering this step |

### Validation and watching

`eval_policy.py` runs a checkpoint in closed loop on the held-out layouts of
your recordings (`splits.json`):

```bash
python scripts/eval_policy.py --checkpoint outputs/act/k20/best.pt --extra-variants 2
python scripts/eval_policy.py --checkpoint outputs/act/k20/best.pt --extra-variants 2 --execution receding:10
python scripts/eval_policy.py --checkpoint outputs/act/k20/best.pt --extra-variants 2 --execution open_loop
```

`--extra-variants N` adds `N` new start poses per layout; `--execution` is
`open_loop`, `receding:N` or `temporal_ensemble[:m]` (no retraining needed).
Results go to `eval_val_<checkpoint>_<execution>.json` next to the checkpoint.
It reports the success rate (with a 95 % interval), collision and timeout
rates, SPL (success weighted by shortest path / driven path), time to goal,
smoothness (mean change of the command per step) and the policy's compute time
per step. Validation sets are small: do not read much into differences inside
the intervals.

`visualize_policy.py` shows the same episodes - the driven path, the model's
latest prediction as the path it would drive, the camera image and the
commands:

```bash
python scripts/visualize_policy.py --checkpoint outputs/act/k20/best.pt          # videos of 3 episodes
python scripts/visualize_policy.py --checkpoint outputs/act/k20/best.pt --live   # in a window
python scripts/visualize_policy.py --checkpoint outputs/act/k20/best.pt --failures outputs/act/k20/eval_val_best_receding10.json
```

Use the same options as for `eval_policy.py` to see exactly those episodes;
`--scenario` picks single ones by the id it printed. Videos go to a `videos`
folder next to the checkpoint (`--show N`, `--every 2`, `--view chase`,
`--beams`). Live keys: Space pause, Right one step, Enter / Left next /
previous episode, Backspace restart, Up / Down faster / slower.

### Compute

A model of the default size (`d_model` 256, a small image backbone) takes
roughly a second per optimiser step (batch 32) on a two-core CPU, so 20,000 steps
take several hours there; a larger backbone takes longer. On a GPU data loading
becomes the limit - expect around an hour per run, less with `num_workers` > 0.

* develop and debug on a CPU with `--steps 200`, then train on a GPU.
* on Linux and macOS, `num_workers: 2`-`4` in `configs/dataset.yaml` loads
  batches in parallel with training.
* a smaller model (a lighter backbone, `d_model: 128`, fewer layers) trains several
  times faster.
* closed-loop runs render the camera on every prediction; with software rendering
  (`MUJOCO_GL=osmesa`) this costs around 0.1 s per image.

## Task 4 — Fine-tuning SmolVLA

ACT ignores the instruction, so in a scene with several flags it can only
guess which one is meant. In Task 4 you adapt **SmolVLA**, a pretrained
Vision-Language-Action model, so that the robot drives to the flag the
instruction names.

### SmolVLA in brief

SmolVLA (Shukor et al., 2025) is a model of about 450 million parameters,
pretrained on robot-arm data. It reads up to three **camera images**, a short
list of numbers called the **state** (at most 32) and the **instruction**, and
outputs a **chunk** of actions. You start from the published
`lerobot/smolvla_base` and fine-tune it on your demonstrations with LeRobot's
`lerobot-train`. Two things do not match the Magni out of the box:

* **No LiDAR input.** The scan has to come in through a camera or the state.
* **Different robot.** The model was pretrained on arm joint positions; the
  Magni is driven with `[v, w]`. Fine-tuning has to teach it what the actions mean.

### The LiDAR input: three variants, your design

| variant | cameras | state |
|---|---|---|
| **A** | front camera | `[v, w]` |
| **B** | front camera + **your LiDAR image** | `[v, w]` |
| **C** | front camera | `[v, w]` + **your LiDAR values** |

**All three variants are required.** How the scan becomes an image (B) or a
list of numbers (C) is yours to design and to choose on your validation
layouts. Constraints:

* the LiDAR image is a square `uint8` RGB picture of `lidar_image_size` pixels;
* the LiDAR values are `lidar_state_size` finite numbers, at most 30 (with
  `[v, w]` that is SmolVLA's limit of 32 values);
* both are computed from the current scan and the scanner settings only, and
  the same scan always gives the same input.

`configs/vla.yaml` sets the variant and both sizes.

### What you write

| file | what |
|---|---|
| `features.py` | your LiDAR values and LiDAR image, and SmolVLA's inputs for one step |
| `dataset.py` | a copy of your dataset with the inputs of one variant (the "derived dataset") |
| `policy.py` | `SmolVLAPolicyWrapper`: runs a fine-tuned checkpoint like any other policy |

The same input functions build the training data and run the trained policy,
so both always see the same thing.

### Workflow

```bash
# 1. a derived dataset per variant (your recordings stay unchanged)
python scripts/make_vla_dataset.py --variant C                 # -> data/magni_vla_C
# 2. fine-tune: check the command first, then a short test, then the real run
python scripts/train_smolvla.py --dataset data/magni_vla_C --name C --dry-run
python scripts/train_smolvla.py --dataset data/magni_vla_C --name smoke_C --steps 50
python scripts/train_smolvla.py --dataset data/magni_vla_C --name C
# 3. validate and watch
python scripts/eval_policy.py --checkpoint outputs/smolvla/C --n-action-steps 10
python scripts/eval_policy.py --checkpoint outputs/smolvla/C --n-action-steps 25
python scripts/visualize_policy.py --checkpoint outputs/smolvla/C
```

* Training uses the **training episodes** of your `splits.json` from both
  `train` and `train_multi`: unlike ACT, SmolVLA reads the instruction, so it
  learns from the multi-goal scenes.
* Settings are in `configs/vla.yaml`: the variant and input sizes, the number of
  training steps, the batch size and how many actions are executed per
  prediction.
* A run goes to `outputs/smolvla/<name>/`, with a checkpoint every `save_freq`
  steps. `--checkpoint` accepts the run folder (newest checkpoint) or one
  `checkpoints/<step>/pretrained_model` folder.
* `lerobot-train` reads the derived dataset itself and normalises it with
  LeRobot's own statistics; your Task 2 preprocessor is not used here.
* `--n-action-steps` sets how many of the 50 predicted actions are executed
  before the next prediction (10 = 0.5 s). It needs no retraining.
* SmolVLA starts every prediction from random noise. Each episode gets a fixed
  seed, so results repeat exactly; `--repeats 3` runs every scenario three times
  with different seeds (`visualize_policy.py --repeat 2` shows the second).

### Required runs

1. **Variants:** fine-tune A, B and C and validate each.
2. **Re-planning:** for your best variant, validate at least three values of
   `--n-action-steps` (for example 5, 10 and 25).
3. **Final policy:** pick the variant, checkpoint and `n_action_steps`; set them
   in `configs/vla.yaml` and keep the run directory.

The results files of these runs (`eval_val_*.json`) are part of the submission.

### Compute and downloads

* **Training needs a GPU.** LeRobot's documentation estimates about 4 hours for
  20 000 steps on an A100. On a consumer RTX 3050, 15,000 steps at
  `batch_size: 32` took about 11 hours (2.4 s per step) and used about 5.4 GB of
  GPU memory, so plan overnight runs and compare variants with fewer steps first. Lower `batch_size` if the GPU runs out of memory.
* **First run.** the base model and its language model are downloaded from
  Hugging Face, which needs internet once.

## Dataset format

A **LeRobotDataset v3** (`LeRobotDataset.create` / `resume`, then `add_frame`,
`save_episode`, `finalize`) plus one sidecar file. Full description:
`magni_il/data/schema.py`.

| key | dtype / shape | meaning |
|---|---|---|
| `observation.images.front` | uint8 (H, W, 3), video or image | front camera |
| `observation.lidar` | float32 (N,) | LiDAR ranges (m) |
| `observation.state` | float32 (2,) | measured `[v, w]` |
| `action` | float32 (2,) | commanded `[v, w]`, applied after the observation |
| `task` | str | instruction |

LeRobot adds `timestamp` (= `frame_index / fps`), `frame_index`, `episode_index`, `index` and
`task_index`. The sidecar `meta/magni_episodes.jsonl` holds one JSON object per episode with the
keys of `SIDECAR_REQUIRED_KEYS`: environment seed (`scenario_index`), variant, `layout_id`, the full
scenario, outcome, instruction, simulated time and (privileged) pose of every frame, sensor
settings, operator and versions.

## Constraints

* **The human is the expert.** Every demonstration must come from a group
  member using the keyboard (or gamepad).
* Record **only on the recordable splits** `train` and `train_multi`.
* **No goal information in observations.** The policy inputs are the camera image, the LiDAR scan,
  the measured velocity and the instruction. Goal coordinates, the relative goal position, the
  distance or direction to the goal and the robot pose must never become an observation, a feature,
  an input or a training target. They are available as *privileged* data for bookkeeping and plots
  only.
* **Choose every setting on your validation layouts** (checkpoints, chunk
  sizes, execution modes, input variants, ...), with `scripts/eval_policy.py`.
* **ACT is implemented by you** with `torch.nn` building blocks. Do not use
  LeRobot's (or any other) ACT implementation. The image backbone is your
  choice: your own network, or a library image model.
* **SmolVLA is used as published.** Fine-tune `lerobot/smolvla_base` with
  LeRobot's `lerobot-train`; do NOT change the model itself.
* Do not modify the provided infrastructure: `magni_il/sim/`,
  `magni_il/teleop/viewer.py`, `keys.py`, `overlay.py`, `session_api.py`, `gamepad.py`,
  `magni_il/data/schema.py`, `magni_il/data/windows_fixes.py`, `magni_il/config.py`, `magni_il/actions.py`,
  `magni_il/paths.py`, `magni_il/utils/`, `magni_il/policies/base.py`,
  the provided parts of `magni_il/policies/act/layers.py`, `magni_il/policies/act/checkpoint.py`,
  `magni_il/policies/loading.py`, `magni_il/policies/vla/settings.py`,
  `magni_il/policies/vla/launch.py`, `magni_il/eval/`, the provided scripts,
  `configs/env.yaml` and `configs/instructions.yaml`.

## Troubleshooting

| symptom | fix |
|---|---|
| `requires-python` / LeRobot will not install | use Python 3.12 or newer |
| macOS: `launch_passive requires mjpython` | run `record_demos.py` with `mjpython` |
| keys do nothing | click into the viewer window; use the arrow keys |
| a letter key changed the rendering | press it again - letters are viewer shortcuts |
| Linux: `No display found` | the recording tool needs a desktop session; everything else runs headless |
| camera: `gladLoadGL error`, black images on a headless machine | `libosmesa6` + `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` |
| `Segmentation fault` with `MUJOCO_GL=osmesa` in your own script | import `magni_il` before `mujoco` |
| `DatasetMismatchError` when recording | the dataset was recorded with other sensor settings; restore them or use a new `--root` |
| `Feature mismatch in frame dictionary` from LeRobot | your frame keys or shapes differ from `dataset_features` |
| video decoding errors / slow loading on Windows | `num_workers: 0`; or record with `use_videos: false` |
| Windows: `WinError 32 ... being used by another process` when an episode is saved | another program (virus scanner, an Explorer window on the dataset folder) may held a new file; the recording tools wait and retry, so update to the latest project files. Delete the half-written dataset folder and record again; if it persists, record with `use_videos: false` |
| simulation slower than real time while recording | close other programs; `--speed 0.5`; a smaller camera image |
