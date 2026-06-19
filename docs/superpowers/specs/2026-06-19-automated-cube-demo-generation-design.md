# Automated Cube Pick-and-Place Demonstration Generation — Design

- Date: 2026-06-19
- Status: Approved design, pending implementation plan
- Repository: `simulation-training-so-101` (NVIDIA Isaac Lab + LeRobot + GR00T sim-to-real workshop codebase)
- Author: Haikal (with Claude)

## 1. Problem and Motivation

The project trains an NVIDIA Isaac GR00T Vision-Language-Action (VLA) model to perform a manipulation task with an SO-101 arm. Training data is currently collected by **manual human teleoperation**: a person physically moves a real SO-101 leader arm, the simulated follower mirrors it, and the operator presses a key to start and stop recording into a LeRobot dataset.

This manual process has two problems the user has experienced directly:

- It does not scale. Recording thousands of episodes by hand is impractical; a prior attempt produced roughly 50 episodes.
- It does not cover enough variation. The small, on-rails manual dataset failed at test time whenever the robot encountered a state that did not appear in training (for example, the cube being bumped or the arm drifting). This is the classic **covariate-shift** failure mode of behavioural cloning.

The goal is to replace manual teleoperation with an automated pipeline that generates large, diverse, robustness-oriented demonstration datasets on the user's server, scaling with compute rather than human time.

A second constraint: the target task is **cube pick-and-place into a target zone on the table**, not the repository's existing "vials to rack" task.

A third constraint: the development machine has **no Isaac Sim or Isaac Lab installed**. All work is code-only; the user will run and test on a separate server.

## 2. Goals and Non-Goals

### Goals

- Generate LeRobot demonstration datasets for cube pick-and-place automatically, with no human in the loop and no physical leader arm.
- Produce datasets that are schema-compatible with the existing GR00T training and real-arm evaluation paths.
- Make the dataset broadly varied, and specifically include recovery-from-perturbation behaviour, to directly address the covariate-shift failure.
- Automatically filter generated episodes by a programmatic success criterion so only good demonstrations are kept.
- Run single-environment first, structured so parallel (vectorized) generation can be enabled later with minimal change.
- Follow the repository's existing patterns and contracts so the code integrates cleanly and can be validated stage by stage on the server.

### Non-Goals

- Training a reinforcement-learning policy to generate data. (Rejected; see Section 4.)
- Reusing the `so101-rl-poc` policy. (It is a different simulator, task, scene, and action space and does not transfer.)
- Implementing the GR00T fine-tuning step itself (already external to this repository).
- Enabling parallel environments in the first deliverable (designed for, but deferred).

## 3. Background — Current State of the Repository

- **Environment**: Isaac Lab `ManagerBasedRLEnv`. The action interface is a 6-dimensional **absolute joint-position** target for joints `[Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw]` (`JointPositionActionCfg`, `scale=1`, `use_default_offset=False`). Control runs at 60 Hz (`sim.dt = 1/120`, `decimation = 2`); the recorder and dataset run at 30 fps.
- **Robot home pose (radians)**: `Rotation=-0.2736, Pitch=-0.6109, Elbow=-0.0745, Wrist_Pitch=1.5148, Wrist_Roll=-1.6034, Jaw=-0.1465`. Base at `pos=(-0.05, 0, 0)`, yaw 90 degrees. The arm is 5 actuated arm joints plus a single gripper joint (`Jaw`).
- **Observations** (three non-concatenated groups): `policy` (`joint_pos_obs`, `joint_pos_rel`, `ee_frame_state` = 7-D end-effector pose in base frame); `visual` (gripper "ego" camera and external D455 camera, each RGB 480x640 plus depth plus instance-id segmentation); `subtask_terms` (boolean grasp/place flags).
- **Domain randomization** (in the `-DR` configs): 24 HDRI environment maps, light exposure and colour temperature, camera focal length and pose, table-mat texture and rotation, robot colour, and object-pose randomization at reset.
- **No reward function exists** (`rewards=None`). Only the `-Eval` configs define terminations (`time_out` plus a programmatic `success`).
- **Programmatic success detection exists** for vials (`vial_placed_on_rack_termination`): contact-sensor based, requiring the full grasp, place, and release sequence, re-verified for 25 consecutive steps.
- **Recording pipeline** (`scripts/lerobot_agent.py` plus `utils/lerobot_recorder.py`, `utils/lerobot_interface.py`, `utils/keyboard.py`): the demonstration action source is `robot_iface.robot.get_action()` (a physical leader arm read); recording is gated by the keyboard "S" key via Omniverse carb events; frames are written to a `LeRobotDataset`.
- **Evaluation pipeline** (`scripts/lerobot_eval.py`): a no-human, auto-resetting, success-scoring closed-loop rollout driven by a remote GR00T policy over ZeroMQ. This is the structural template for an automated generator.
- **Constraints found**: `num_envs` is hard-pinned to 1; the grasp/place detectors cache state as function attributes sized for a single environment; the recorder has no success gating; several recorder bugs would affect multi-episode runs (see Section 6.6).

## 4. Approach and Rationale

The arm is driven by writing a 6-vector of joint targets to `env.step()`. Any controller that produces that vector is interchangeable at this seam. Three controller strategies were considered:

- **A. Closed-loop scripted oracle (chosen).** A finite-state machine with privileged access to ground-truth cube and target poses, using inverse kinematics to produce joint targets. It places by construction (releasing is a commanded action, not a learned one), so the "fails to release" failure of the RL policy cannot occur. It is fast to working data, requires no reward engineering, and — because it is closed-loop and replans every step — naturally demonstrates recovery when perturbed.
- **B. Reinforcement-learning policy in this environment (rejected).** Requires adding a reward function, relaxing the single-environment constraint, and solving training stability; does not reuse the existing policy; and is currently unproven (the `so101-rl-poc` SAC policy is stuck on exactly the release skill this task needs). RL trajectories also tend to be less demonstration-like.
- **C. Demonstration multiplication (deferred complement).** Record a few human demos and replicate across randomized poses (the idea behind Isaac Lab Mimic / MimicGen). Held in reserve if the pure oracle struggles with fine grasping.

### Why the oracle solves the user's variation problem

The manual dataset failed due to covariate shift: it only contained the smooth success path, so off-path states at test time were unseen. A fixed open-loop replay would reproduce this failure. The chosen design avoids it because the **strategy** is fixed but the **states and observations are varied deliberately** through four mechanisms:

1. Randomized world state every episode (cube and target pose), so the oracle computes a different trajectory each time.
2. Visual domain randomization (lighting, backgrounds, camera, textures, robot colour), so the VLA learns appearance invariance.
3. **Closed-loop recovery from deliberate perturbations** (the core mechanism): injected disturbances (cube nudges, post-grasp displacement, action noise, perturbed start poses) put the arm into off-path states, and the oracle's recomputed action is the correct recovery, which is recorded as a (perturbed-state, recovery-action) pair. This is the principled fix for covariate shift (the DAgger idea: an oracle can label the correct action from any state, which a human cannot do at scale).
4. Trajectory noise (approach height, angle, grasp offset, speed) so even identical cube poses yield varied motion.

### Honest caveats

- Perturbation injection is a **core, configurable component**, not optional flair. Without it the dataset would still be only "perfect path" trajectories, merely with diverse starts.
- The oracle decides using ground-truth pose, but the VLA only sees images and proprioception. Perturbations and the cube must remain **observable in the camera views**, so the correct recovery is inferable from what the model actually sees.
- A residual sim-to-real gap may remain for unmodelled physical phenomena; the workshop already blends simulator and real data (`..._sim_and_real` checkpoint), so this pipeline is the scalable engine for the simulator portion and complements, rather than wholly replaces, real data.

## 5. Data Flow

1. Reset the environment with randomized cube pose, target-zone pose, and domain randomization.
2. Each control step: the oracle reads current state (cube pose, target pose, end-effector pose, joint positions), advances its state machine, computes a desired end-effector pose, solves IK for the five arm joints, sets the gripper command, and writes the 6-vector to `env.step()`.
3. Optionally, the perturbation module applies a disturbance on this step.
4. The recorder captures the simulated follower observation (joint state and camera images), converts joint radians to the real-robot degree space, and buffers a frame containing state, action, images, and the language task string.
5. The success detector is evaluated each step. On task success the episode is saved; on timeout or failure it is discarded.
6. After N episodes, the dataset is finalized on disk and (separately) pushed to the Hugging Face Hub.

## 6. Detailed Design

### 6.1 Cube Pick-and-Place Task Configuration

New config module (for example `tasks/cube_to_zone_env_cfg.py`), adapted from `vials_to_rack_env_cfg.py`:

- Reuse the SO-101 robot (contact-sensing variant), the table mat, the lightbox, and both cameras unchanged.
- Replace the three vials and the rack with:
  - One **cube** as a primitive rigid cuboid (`RigidObjectCfg` with a cuboid spawn; no USD file required), with mass and rigid-body properties and a distinct colour.
  - One **target-zone marker**: a thin, non-colliding disc on the mat (visual only), analogous to the green disc in `so101-rl-poc`.
- A contact sensor on the gripper jaw filtered against the cube.
- A reset event that randomizes the cube pose (and optionally the target-zone position), reusing the existing lighting, camera, mat, and robot-colour randomization for the `-DR` variant.
- Observation groups unchanged in structure; the `subtask_terms` group exposes `cube_grasped` and `cube_placed`.
- Register new Gym task ids: a base generation config, a `-DR` variant, and an `-Eval` variant carrying the `time_out` and `success` terminations.
- Geometry defaults (to finalize against the actual scene coordinates during implementation): an approximately 3 cm cube; cube start randomized within a small reachable region in front of the arm (consistent with the existing reachable workspace, where the vials sat near x ≈ 0.23); target zone radius approximately 3.5 cm, offset from the start. These mirror the user's first repository and are tunable.

### 6.2 Cube MDP Terms

New or adapted terms in `mdp/terms.py` (modelled on `any_vial_grasped` and `vial_placed_on_rack`):

- `cube_grasped`: jaw contact force above a threshold while the cube is above a minimum height, with hysteresis and a warmup window.
- `cube_placed_in_zone`: the cube is within the target-zone radius in the table plane, resting on the table (height near the table surface), and released (not in contact), re-verified for several consecutive steps. This serves both as a `subtask_terms` observation and as the `-Eval` success termination, and as the automatic dataset quality filter.

Note: the cube success criterion is simpler than the vial criterion (no verticality or rack-bounding-box checks), since "in a target zone on the table" is a position-and-release condition.

### 6.3 Scripted Oracle Controller

New module (for example `utils/cube_pick_place_oracle.py`):

- A finite-state machine: HOME, APPROACH_ABOVE_CUBE, DESCEND_TO_CUBE, CLOSE_GRIPPER (wait for contact), LIFT, MOVE_ABOVE_TARGET, DESCEND_TO_PLACE, OPEN_GRIPPER (release), RETRACT, DONE.
- Privileged inputs each step: cube pose and target pose from the scene, plus end-effector pose and joint positions from the observation.
- Inverse kinematics: target the end-effector **position** (3-DOF task) using a damped-least-squares solver, with a null-space bias toward a grasp-friendly posture. This matches the proven approach in `so101-rl-poc/scripts/test_ik.py` and respects the arm's 5 actuated arm degrees of freedom (full arbitrary 6-DOF orientation is not achievable). Isaac Lab's `DifferentialIKController` (DLS) is the primary candidate; a ported damped-least-squares solver is the fallback. The gripper (`Jaw`) is commanded directly (open or close).
- Output contract: the same `get_action(joint_positions, obs) -> action` signature used by the evaluation policy, returning the 6-vector the env expects, so it is a drop-in replacement for `policy.get_action` in the rollout loop.
- Closed-loop by design: it re-reads the cube pose every step, so a displaced cube changes the computed target immediately.

### 6.4 Automated Generation and Recording Script

New script (for example `scripts/auto_generate_dataset.py`), combining `lerobot_eval.py`'s auto-reset/scoring loop with `lerobot_agent.py`'s recorder:

- Sim-only and headless: no physical leader arm and no keyboard. The follower interface is constructed with no serial port (as `lerobot_eval.py` does with `port=None`) purely for the coordinate conversions.
- Programmatic episode lifecycle: reset, run the oracle until the success detector fires or a timeout, then save on success and discard on failure. Episode start/stop is driven in code (emitting the recorder's start/stop events or calling its save/cancel directly), not by key presses.
- Records the existing dataset schema: `observation.state` (6 joints, real-robot degree space), `action` (6 joints, degree space, derived from sim radians via `get_raw_actions_from_radians`), `observation.images.<camera>` (RGB video), and the per-frame `task` language string, at 30 fps.
- Integrates the perturbation module (Section 6.5).
- CLI arguments: `--task`, `--num_episodes`, `--repo_id`, `--repo_root`, `--task_name`, `--lang_instruction`, `--dr` (on/off), `--perturb` (mode and magnitude), `--seed`, and a `--diagnostic` mode (Section 7).

Pushing to the Hub reuses `scripts/lerobot_push_dataset.py` unchanged.

### 6.5 Variation and Perturbation Strategy (core component)

- Per-episode randomization: cube pose, target-zone pose, and the full visual domain randomization.
- Per-episode trajectory noise: randomized approach height, lateral approach offset, grasp offset, and motion speed.
- Mid-episode perturbations, applied probabilistically and configurably:
  - Displace the cube during approach or after grasp (within camera view).
  - Add bounded noise to the commanded joint targets.
  - Start the arm from a perturbed initial pose.
- All perturbations are bounded and logged so coverage is measurable, and constrained to remain observable from the cameras so the recovery is learnable by the VLA.

### 6.6 Required Bug Fixes

These existing defects would corrupt or destabilize multi-episode automated runs and must be fixed:

- The recorder resets `self.rgb_buffer_tensor` on save, but the per-camera buffer attribute is `self.rgb_buffer_tensors` (plural). The image buffers are therefore not cleared between episodes, risking stale-frame contamination. Fix the reset to clear the correct buffers.
- The destructor is misspelled `_del__` instead of `__del__`, so the background writer thread is never cleanly joined. Fix so episodes flush reliably on shutdown.
- Make the physical-leader-arm connection conditional so the pipeline runs without hardware.
- Confirm the cube task always provides the `visual` observation group (the recorder silently disables recording without it).
- The episode buffer capacity is approximately 120 seconds of frames; cube episodes are short, so this is sufficient, but it will be asserted/validated.

### 6.7 Dataset Schema Compatibility

The generated dataset must match what GR00T training and the real-arm evaluation expect: per-camera RGB views, 6-DOF joint state split as 5 arm joints plus 1 gripper, the language task annotation, and joint-space actions in the same joint order and units as the human-recorded data. Keeping the action and state in real-robot degree space (via the existing interface conversions) preserves distribution compatibility with both any existing human data and the real-arm deployment.

## 7. Verification Strategy (given no local Isaac install)

Because the development machine cannot run Isaac, the code will follow the repository's patterns exactly and be validated on the server in ordered stages, mirroring the "gate" scripts of `so101-rl-poc`. A `--diagnostic` mode and clear per-stage logging will support:

1. IK gate: drive the end-effector through fixed waypoints and confirm it tracks them within a small tolerance.
2. Grasp gate: confirm the contact-based `cube_grasped` term fires when the gripper closes on the cube.
3. Place/success gate: confirm `cube_placed_in_zone` fires when the cube is released in the zone and not before.
4. Single-episode recording gate: confirm one full episode records to a valid LeRobot dataset with all expected keys.
5. Filtering gate: confirm failed episodes are discarded and only successes are saved.
6. Scale-up: run a small batch (for example 20 episodes), inspect, then scale to the target count.

## 8. Parallelization (deferred)

Once single-environment generation is verified, enabling parallel (vectorized) environments requires: removing the `num_envs = 1` clamp; making the grasp/place detectors batch-safe (they currently cache state sized to one environment); and vectorizing the oracle and IK to operate on a batch of environments. The single-environment design will isolate the per-step controller and detector logic so this change is mechanical.

## 9. Risks and Mitigations

- **Privileged-information gap** (oracle sees ground truth, VLA does not): keep perturbations and the cube observable in the camera views; rely on volume and visual randomization.
- **IK on a 5-DOF arm**: target position with null-space posture control (proven in `so101-rl-poc`); avoid demanding arbitrary 6-DOF orientations.
- **No local testing**: stage-gated verification on the server; small separable modules; conservative adherence to existing contracts.
- **Recorder bugs under automation**: fixed explicitly in Section 6.6 before scale-up.
- **Sim-to-real gap**: complement with the existing real-data blend; visual domain randomization for appearance robustness.

## 10. File-Level Change Summary (indicative)

New files:

- `tasks/cube_to_zone_env_cfg.py` — cube pick-and-place env configs and Gym registration.
- `utils/cube_pick_place_oracle.py` — the scripted oracle and IK.
- `scripts/auto_generate_dataset.py` — the automated generation and recording driver.
- Optionally a small perturbation helper module.

Modified files:

- `tasks/__init__.py` — register the new Gym task ids.
- `mdp/terms.py` — add `cube_grasped` and `cube_placed_in_zone` (plus the `-Eval` termination wrapper).
- `mdp/resets.py` — add a cube/target reset-randomization function.
- `utils/lerobot_recorder.py` — fix the buffer-reset and destructor bugs; expose a programmatic save/cancel path if needed.

Reused unchanged:

- `scripts/lerobot_push_dataset.py`, the camera and observation configuration, and the LeRobot interface conversions.

## 11. Open Decisions to Finalize During Implementation

- Exact cube dimensions, colour, start region, and target-zone position and radius (against real scene coordinates).
- Default perturbation modes and magnitudes for the first batch.
- Whether to use Isaac Lab's `DifferentialIKController` or a ported damped-least-squares solver.
- The default language instruction string (for example, "Pick up the cube and place it in the target zone").
