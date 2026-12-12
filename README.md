# Agentic Robotics — Kinematics, Perception & VLA Imitation Learning

Graduate robotics projects developed during the M.Sc. in Electrical Engineering (Smart Systems) at the **University of Stuttgart**, covering physics-based manipulation simulation in **MuJoCo** and Vision-Language-Action (**SmolVLA**) policy training with **LeRobot** and **PyTorch**.

---

## Projects

### 1. [`ex2_imitation_learning`](./ex2_imitation_learning) — Vision-Language-Action (SmolVLA) Imitation Learning
- Fine-tuned and evaluated a flow-matching **SmolVLA** policy on CUDA GPUs using **PyTorch** and **Hugging Face LeRobot** on multi-camera robotic manipulation demonstrations (`magni_demos`).
- Investigated observation compositions, action-chunking horizons, and checkpoint convergence across rollouts.

### 2. [`ex1_pick_and_place`](./ex1_pick_and_place) — MuJoCo Manipulation Simulation & Eye-in-Hand Kinematics
- Implemented homogeneous transformations, Modified Denavit-Hartenberg (MDH) forward kinematics, and eye-in-hand camera projection/back-projection pipelines in **MuJoCo** for vision-guided pick-and-place tasks.

---

## Tech Stack
- **Robot Learning:** PyTorch, Hugging Face LeRobot, SmolVLA (Flow-Matching Policies)
- **Simulation & Kinematics:** MuJoCo, NumPy, SciPy, OpenCV
- **Environment:** Python 3.10+, CUDA GPU
