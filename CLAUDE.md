# CLAUDE.md — Project Guide for Claude Code

This file orients an AI coding session working in this repository. Read it fully before acting.

## What this repository is

NVIDIA's "Train an SO-101 Robot From Sim-to-Real With NVIDIA Isaac" workshop codebase (Apache-2.0). The end-to-end workflow is: record teleoperated demonstrations in an **Isaac Lab** simulation → fine-tune an **NVIDIA Isaac GR00T** Vision-Language-Action (VLA) model via **LeRobot** → deploy/evaluate closed-loop on a real SO-101 follower arm through a GR00T policy server.

- Stack: Isaac Lab 2.3.2 / Isaac Sim, LeRobot (pinned), Isaac GR00T (N1.6 checkpoint), gymnasium, PyTorch.
- Python package lives in `source/sim_to_real_so101/`. Heavy deps come from the Docker images (`docker/sim`, `docker/real`), not from `setup.py`.
- The original task is "vials to rack." See `README.md` for the stock commands.

## What was added on branch `feature/automated-cube-demo-generation`

Goal: replace **manual human teleoperation** (a person moving a physical SO-101 leader arm, pressing "S" to record) with an **automated, closed-loop scripted oracle** that generates large, varied, success-filtered LeRobot datasets for **cube pick-and-place** (not vials), scaling on compute. This produces the thousands of robust demonstrations needed to train the VLA, including recovery-from-perturbation data that manual recording could not cover.

Design rationale and full step-by-step are committed:
- Spec: `docs/superpowers/specs/2026-06-19-automated-cube-demo-generation-design.md`
- Plan: `docs/superpowers/plans/2026-06-19-automated-cube-demo-generation.md`

Why a scripted oracle (not RL): a learned policy must *discover* releasing and tends to get stuck (the sibling `so101-rl-poc` repo's RL policy can pick/lift but will not release). A scripted oracle places by construction. Variation/robustness comes from randomized object poses + the repo's visual domain randomization + deliberate perturbation-and-recovery (the DAgger idea), not from a fixed replay.

### New / changed files

- `source/sim_to_real_so101/tasks/cube_to_zone_env_cfg.py` — cube scene, events, observations, success termination, env-cfg classes. **Calibration constants live at the top of this file.**
- `source/sim_to_real_so101/tasks/__init__.py` — registers Gym ids: `Lerobot-So101-Cube-To-Zone`, `-DR`, `-Eval`, `-DR-Eval`.
- `source/sim_to_real_so101/mdp/terms.py` — added `cube_grasped`, `cube_placed_in_zone`, `cube_placed_in_zone_termination` (contact-sensor based; the success filter).
- `source/sim_to_real_so101/mdp/resets.py` — added `reset_cube` (cube pose randomization).
- `source/sim_to_real_so101/utils/ik_controller.py` — `ArmIK`, position-only differential IK for the 5 arm joints.
- `source/sim_to_real_so101/utils/cube_oracle.py` — `CubePickPlaceOracle`, pure-logic state machine. **Gripper open/closed angles are calibration constants here.**
- `source/sim_to_real_so101/utils/perturbations.py` — `PerturbationSampler` (bounded cube nudges + action noise).
- `source/sim_to_real_so101/utils/lerobot_recorder.py` — bug fixes (`rgb_buffer_tensors` reset, `__del__`) + programmatic `save_episode_now` / `cancel_episode_now` / `close`.
- `source/sim_to_real_so101/scripts/run_oracle.py` — diagnostic driver (Gates 1–3), no recording.
- `source/sim_to_real_so101/scripts/auto_generate_dataset.py` — the generator: oracle + recorder + success gating + perturbation, sim-only (no leader arm).
- `source/sim_to_real_so101/unit_tests/` — pure-logic unit tests (oracle, perturbations) that run without Isaac.

## Current status (IMPORTANT)

- All code is committed on `feature/automated-cube-demo-generation`. `main` is untouched.
- The development machine where this was written had **no Isaac Sim/Isaac Lab**, so only what could be verified without Isaac was verified: every file parses, and the 6 pure-logic unit tests pass (`pytest source/sim_to_real_so101/unit_tests/`).
- **The Isaac integration gates have NOT been run yet.** They must be run here (on a machine with Isaac) before trusting the pipeline. This is the next step.

## How to resume — run the gates in order

Run inside the sim Docker container, from the repo root. Do not skip a failing gate.

```bash
# Gate A: env builds; cube + green target disc visible; cube rests on the mat
python source/sim_to_real_so101/scripts/list_envs.py            # cube ids appear
python source/sim_to_real_so101/scripts/random_agent.py --task Lerobot-So101-Cube-To-Zone

# Gate 1: IK tracks waypoints (every printed err < 0.03 m)
python source/sim_to_real_so101/scripts/run_oracle.py --task Lerobot-So101-Cube-To-Zone-Eval --ik_waypoints

# Gates 2-3: oracle grasps ([GRASP]) and places ([ZONE]); success=True (aim >=4/5)
python source/sim_to_real_so101/scripts/run_oracle.py --task Lerobot-So101-Cube-To-Zone-Eval --num_episodes 5

# Gate 4: generate a small clean batch
python source/sim_to_real_so101/scripts/auto_generate_dataset.py \
  --task Lerobot-So101-Cube-To-Zone-Eval --num_episodes 5 --max_attempts 15 \
  --repo_id local/cube_smoke --repo_root /tmp/cube_smoke

# Gate 5: generate with domain randomization + perturbation
python source/sim_to_real_so101/scripts/auto_generate_dataset.py \
  --task Lerobot-So101-Cube-To-Zone-DR-Eval --num_episodes 20 --perturb \
  --repo_id local/cube_dr --repo_root /tmp/cube_dr
```

Then scale up `--num_episodes` and push with `scripts/lerobot_push_dataset.py`.

## Calibration knobs (tune at the gates)

These physical values are first guesses that mirror the vials scene; expect to tune them once on real sim output:
- Geometry & thresholds: top of `tasks/cube_to_zone_env_cfg.py` (`CUBE_SPAWN_POS`, `TARGET_ZONE_POS`, `TARGET_ZONE_RADIUS`, `TABLE_PLACE_Z_MAX`, `GRASP_MIN_HEIGHT`).
- Gripper open/closed angles, approach/lift/place heights, settle steps: top of `utils/cube_oracle.py` (`JAW_OPEN`, `JAW_CLOSED`, `APPROACH_HEIGHT`, `LIFT_HEIGHT`, `PLACE_HEIGHT`, `GRASP_Z_OFFSET`).

## Known risk points to check first if a gate fails

- **Gate 1 fails / IK diverges:** the fixed-base Jacobian index in `utils/ik_controller.py` (`self.ee_jacobi_idx = self.ee_body_idx - 1`) or `preserve_order` on `find_joints`/`find_bodies`.
- **Gate A: target disc missing:** the marker is an `AssetBaseCfg` spawning a `CylinderCfg`; if Isaac will not spawn a primitive that way, switch it to a small USD or a kinematic `RigidObjectCfg`.
- **Gate 2: no `[GRASP]`:** flip/adjust `JAW_OPEN`/`JAW_CLOSED`, lower `GRASP_MIN_HEIGHT`.
- **Recorder `save_episode_now`/`cancel_episode_now`:** they pass a tiny `_FakeEvent`; handlers only read `.event_name`, so no real carb `Event` is needed.

## Conventions

- Tests go in `source/sim_to_real_so101/unit_tests/` — the repo's `.gitignore` ignores `tests/`.
- Action interface is a 6-D absolute joint-position vector `[Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw]` in sim radians; the dataset stores 6-D state/action in real-robot degree space via `utils/lerobot_interface.py` conversions. Keep that contract.
- The generator is sim-only and parallelizes to one env only for now (`num_envs` is hard-pinned to 1 in `so101_env_cfg.py`); vectorizing is a deferred, separate effort described at the end of the plan.
- Commit style: `feat(scope): ...`, `fix(scope): ...`, `docs: ...`.
