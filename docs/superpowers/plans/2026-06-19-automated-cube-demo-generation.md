# Automated Cube Pick-and-Place Demonstration Generation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace manual human teleoperation with a closed-loop scripted oracle that automatically generates large, varied, success-filtered LeRobot demonstration datasets for SO-101 cube pick-and-place in Isaac Lab, for training a GR00T VLA model.

**Architecture:** A new Isaac Lab cube task (adapted from the existing `vials_to_rack` task) provides the scene, a contact-based grasp/place success detector, and reset randomization. A differential-IK controller plus a finite-state-machine oracle produce absolute joint-position actions from privileged ground-truth poses. A generation script combines the existing auto-reset rollout loop (`lerobot_eval.py`) with the existing dataset recorder (`lerobot_agent.py` + `LeRobotRecorder`), gating each saved episode on the env success termination and injecting perturbations for recovery data.

**Tech Stack:** Python 3.11, NVIDIA Isaac Lab 2.3.2 / Isaac Sim, PyTorch 2.7, LeRobot (pinned), `gymnasium`, `isaaclab.controllers.DifferentialIKController`.

---

## Testing Approach (read first — this differs from standard TDD)

The development machine has **no Isaac Sim / Isaac Lab**. Anything that imports `isaaclab` cannot run locally; it runs on the user's server. Therefore:

- **Pure-logic modules** (the oracle finite-state machine and the perturbation sampler) import only `torch`/`numpy`/stdlib. They have **real pytest unit tests** that run anywhere (server or laptop with `pip install torch pytest`). The tests import the module **by file path** with `importlib`, so they do not trigger any Isaac-dependent package import.
- **Isaac-dependent code** (env config, MDP terms, IK wrapper, generation script) is verified by **gate scripts** run inside the Isaac container, with exact commands and expected console output. Each phase ends at a gate. Do not proceed past a failing gate.
- "Run the test" steps below are either `pytest ...` (pure logic) or "run on server: `<isaac command>`; expected: `<output>`" (Isaac gates).

All commands assume the working directory is the repo root `simulation-training-so-101/` and that the sim Docker container (`docker/sim/Dockerfile`) is running with the package installed (the repo's normal way of running `random_agent`, `lerobot_agent`, etc.). The Isaac launcher entrypoint used by the existing scripts is the standard `python <script>.py` inside that container.

---

## File Structure

New files:

- `source/sim_to_real_so101/tasks/cube_to_zone_env_cfg.py` — cube scene, events, observations, termination, and env-cfg classes (base / DR / Eval / DR-Eval).
- `source/sim_to_real_so101/utils/ik_controller.py` — thin wrapper around `DifferentialIKController` that resolves the arm Jacobian and returns absolute arm-joint targets for a base-frame position goal.
- `source/sim_to_real_so101/utils/cube_oracle.py` — pure-logic finite-state-machine oracle (no Isaac imports).
- `source/sim_to_real_so101/utils/perturbations.py` — pure-logic perturbation sampler (no Isaac imports).
- `source/sim_to_real_so101/scripts/run_oracle.py` — diagnostic driver: runs IK + oracle in the env, no recording (Gates 1–3).
- `source/sim_to_real_so101/scripts/auto_generate_dataset.py` — full generation + recording + success-gating + perturbation driver (Gates 4–5).
- `tests/test_cube_oracle.py`, `tests/test_perturbations.py` — pure-logic unit tests.

Modified files:

- `source/sim_to_real_so101/mdp/terms.py` — add `cube_grasped`, `cube_placed_in_zone`, `cube_placed_in_zone_termination`.
- `source/sim_to_real_so101/mdp/resets.py` — add `reset_cube`.
- `source/sim_to_real_so101/tasks/__init__.py` — register cube Gym ids.
- `source/sim_to_real_so101/utils/lerobot_recorder.py` — fix two bugs; add programmatic `save_episode_now`/`cancel_episode_now`/`close`.

Reused unchanged: `scripts/lerobot_push_dataset.py`, `utils/lerobot_interface.py`, `tasks/task_env_cfg.py`, `tasks/so101_env_cfg.py`, `assets/so101.py`.

---

## Calibration Constants (single source of truth)

These physical values cannot be verified without the running sim. They are defined once in `cube_to_zone_env_cfg.py` and imported elsewhere. Gate A and Gate 3 confirm/tune them. Initial values are chosen to mirror the existing vials scene (mat at z≈0.032, objects spawned at z=0.05, target where the rack was).

```python
CUBE_SIZE = 0.03                       # m, primitive cube edge length
CUBE_SPAWN_POS = (0.23, -0.08, 0.05)   # m, world; matches former vial_1 location
CUBE_SPAWN_RANGE = {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "yaw": (-0.5, 0.5)}
TARGET_ZONE_POS = (0.18, 0.08, 0.033)  # m, world; on the mat where the rack was
TARGET_ZONE_RADIUS = 0.035             # m
TABLE_PLACE_Z_MAX = 0.06               # m, world; cube center "resting on table" ceiling
GRASP_MIN_HEIGHT = 0.06                # m, world; cube center lifted above this counts as a lift
GRASP_FORCE_THRESHOLD = 2.0            # N
```

---

# Phase A — Cube Task Environment

## Task A1: Add `reset_cube` to the resets module

**Files:**
- Modify: `source/sim_to_real_so101/mdp/resets.py` (append a new function; reuse existing `random_asset_pose`)

- [ ] **Step 1: Append `reset_cube` to `resets.py`**

Add at the end of the file (it reuses `random_asset_pose`, `torch`, and `RigidObject` already imported there):

```python
def reset_cube(
    env,
    env_ids: torch.Tensor,
    cube_name: str,
    pose_range: dict[str, tuple[float, float]],
    fixed_cube_z: float,
):
    """Randomize the cube's XY position and yaw at reset, keeping it resting on the table.

    Mirrors the loose-vial branch of ``reset_vials_rack``: the cube is dropped at a
    fixed Z (table height) with sampled XY and yaw offsets relative to its default pose.
    """
    cube: RigidObject = env.scene[cube_name]
    pose_range_z_fixed = {**pose_range, "z": (0.0, 0.0)}
    default_z = cube.data.default_root_state[env_ids[0], 2].item()
    pos_offset = {"z": fixed_cube_z - default_z}
    random_asset_pose(env, env_ids, cube, pose_range_z_fixed, pos_offset)
    zero_velocity = torch.zeros((len(env_ids), 6), device=cube.device)
    cube.write_root_velocity_to_sim(zero_velocity, env_ids=env_ids)
```

- [ ] **Step 2: Syntax check (no Isaac needed for parse)**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/mdp/resets.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add source/sim_to_real_so101/mdp/resets.py
git commit -m "feat(mdp): add reset_cube randomization for cube pick-and-place"
```

## Task A2: Add cube grasp/place detectors and success termination

**Files:**
- Modify: `source/sim_to_real_so101/mdp/terms.py` (append three functions; reuse existing imports `torch`, `math_utils`, `RigidObject`, `ContactSensor`, `ManagerBasedRLEnv`, `SceneEntityCfg`)

These adapt `any_vial_grasped` / `vial_placed_on_rack` / `vial_placed_on_rack_termination` to a single cube and a flat target zone (no verticality or rack-box checks). The target world position is `env.scene.env_origins[:, :2] + target_xy` so it is correct for any `num_envs`.

- [ ] **Step 1: Append `cube_grasped` to `terms.py`**

```python
def cube_grasped(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    cube_name: str = "cube",
    min_height: float = 0.06,
    warmup_steps: int = 30,
    force_threshold: float = 2.0,
) -> torch.Tensor:
    """Return per-env grasp flag (num_envs, 1) for a single cube.

    Grasped if the gripper jaw has contact force above ``force_threshold`` and the
    cube center is above ``min_height``; stays grasped while contact is maintained
    (hysteresis); released when contact is lost. Ignores the first ``warmup_steps``.
    """
    num_envs = env.num_envs
    device = env.device

    if not hasattr(cube_grasped, "_prev_grasped"):
        cube_grasped._prev_grasped = torch.zeros(num_envs, dtype=torch.bool, device=device)
    if not hasattr(cube_grasped, "_is_holding"):
        cube_grasped._is_holding = torch.zeros(num_envs, dtype=torch.bool, device=device)

    current_step = env.episode_length_buf
    in_warmup = current_step < warmup_steps
    just_reset = current_step <= 1
    cube_grasped._is_holding[just_reset] = False
    cube_grasped._prev_grasped[just_reset] = False

    contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
    contact_forces = contact_sensor.data.force_matrix_w
    contact_force_norm = torch.linalg.vector_norm(contact_forces, dim=-1)
    contact_per_filter = contact_force_norm.sum(dim=1)  # (num_envs, num_filters)

    cube: RigidObject = env.scene[cube_name]
    cube_z = cube.data.root_pos_w[:, 2]

    has_contact = contact_per_filter[:, 0] > force_threshold
    is_lifted = cube_z > min_height
    new_grasp = has_contact & is_lifted & (~cube_grasped._is_holding)

    was_holding = cube_grasped._is_holding.clone()
    cube_grasped._is_holding = (was_holding & has_contact) | new_grasp
    is_grasped = cube_grasped._is_holding & (~in_warmup)

    prev = cube_grasped._prev_grasped
    if (is_grasped & (~prev)).any():
        print(f"[GRASP] cube grasped in env(s): {torch.where(is_grasped & (~prev))[0].tolist()}")
    if ((~is_grasped) & prev).any():
        print(f"[RELEASE] cube released in env(s): {torch.where((~is_grasped) & prev)[0].tolist()}")
    cube_grasped._prev_grasped = is_grasped.clone()

    return is_grasped.float().unsqueeze(-1)
```

- [ ] **Step 2: Append `cube_placed_in_zone` to `terms.py`**

```python
def cube_placed_in_zone(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    cube_name: str = "cube",
    target_xy: tuple[float, float] = (0.18, 0.08),
    target_radius: float = 0.035,
    place_z_max: float = 0.06,
    warmup_steps: int = 30,
    grasp_history_window: int = 20,
    force_threshold: float = 2.0,
) -> torch.Tensor:
    """Return per-env placement flag (num_envs, 1).

    The cube counts as placed when: past warmup; its XY is within ``target_radius`` of
    the target zone; its Z is at/below ``place_z_max`` (resting on the table); it was
    grasped within the last ``grasp_history_window`` steps; and it is no longer grasped
    (released). The flag latches once set per episode.
    """
    num_envs = env.num_envs
    device = env.device

    if not hasattr(cube_placed_in_zone, "_grasp_history"):
        cube_placed_in_zone._grasp_history = torch.zeros(
            num_envs, grasp_history_window, dtype=torch.bool, device=device
        )
        cube_placed_in_zone._history_idx = 0
        cube_placed_in_zone._placed_flags = torch.zeros(num_envs, dtype=torch.bool, device=device)

    current_step = env.episode_length_buf
    in_warmup = current_step < warmup_steps
    just_reset = current_step <= 1
    if just_reset.any():
        cube_placed_in_zone._grasp_history[just_reset] = False
        cube_placed_in_zone._placed_flags[just_reset] = False

    contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
    contact_forces = contact_sensor.data.force_matrix_w
    contact_force_norm = torch.linalg.vector_norm(contact_forces, dim=-1)
    contact_per_filter = contact_force_norm.sum(dim=1)
    grasped_now = contact_per_filter[:, 0] > force_threshold

    cube_placed_in_zone._grasp_history[:, cube_placed_in_zone._history_idx] = grasped_now
    grasped_recently = cube_placed_in_zone._grasp_history.any(dim=1)
    cube_placed_in_zone._history_idx = (
        cube_placed_in_zone._history_idx + 1
    ) % grasp_history_window

    cube: RigidObject = env.scene[cube_name]
    cube_pos_w = cube.data.root_pos_w  # (num_envs, 3)
    target_w = env.scene.env_origins[:, :2] + torch.tensor(
        target_xy, device=device, dtype=cube_pos_w.dtype
    )
    xy_dist = torch.linalg.vector_norm(cube_pos_w[:, :2] - target_w, dim=-1)

    in_zone = xy_dist < target_radius
    on_table = cube_pos_w[:, 2] < place_z_max
    released = ~grasped_now

    newly_placed = (
        in_zone & on_table & released & grasped_recently & (~in_warmup)
        & (~cube_placed_in_zone._placed_flags)
    )
    if newly_placed.any():
        print(f"[ZONE] cube placed in env(s): {torch.where(newly_placed)[0].tolist()}")
    cube_placed_in_zone._placed_flags = cube_placed_in_zone._placed_flags | newly_placed

    placed = cube_placed_in_zone._placed_flags & (~in_warmup)
    return placed.float().unsqueeze(-1)
```

- [ ] **Step 3: Append `cube_placed_in_zone_termination` to `terms.py`**

```python
def cube_placed_in_zone_termination(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    cube_name: str = "cube",
    target_xy: tuple[float, float] = (0.18, 0.08),
    target_radius: float = 0.035,
    place_z_max: float = 0.06,
    warmup_steps: int = 30,
    grasp_history_window: int = 20,
    force_threshold: float = 2.0,
    confirm_steps: int = 25,
) -> torch.Tensor:
    """Authoritative success signal (num_envs,).

    Detects the placement event via ``cube_placed_in_zone`` then re-verifies the cube
    stays in-zone, on-table, and released for ``confirm_steps`` consecutive steps.
    """
    num_envs = env.num_envs
    device = env.device

    placed = cube_placed_in_zone(
        env=env,
        contact_sensor_cfg=contact_sensor_cfg,
        cube_name=cube_name,
        target_xy=target_xy,
        target_radius=target_radius,
        place_z_max=place_z_max,
        warmup_steps=warmup_steps,
        grasp_history_window=grasp_history_window,
        force_threshold=force_threshold,
    ).squeeze(-1).bool()

    if not hasattr(env, "_cube_success_counter"):
        env._cube_success_counter = torch.zeros(num_envs, dtype=torch.long, device=device)
        env._cube_confirm_active = torch.zeros(num_envs, dtype=torch.bool, device=device)

    reset_mask = env.episode_length_buf <= 1
    env._cube_success_counter[reset_mask] = 0
    env._cube_confirm_active[reset_mask] = False

    newly = placed & (~env._cube_confirm_active)
    env._cube_confirm_active[newly] = True
    env._cube_success_counter[newly] = 0

    # Re-verify live physics conditions.
    contact_sensor: ContactSensor = env.scene[contact_sensor_cfg.name]
    contact_forces = contact_sensor.data.force_matrix_w
    contact_per_filter = torch.linalg.vector_norm(contact_forces, dim=-1).sum(dim=1)
    grasped_now = contact_per_filter[:, 0] > force_threshold

    cube: RigidObject = env.scene[cube_name]
    cube_pos_w = cube.data.root_pos_w
    target_w = env.scene.env_origins[:, :2] + torch.tensor(
        target_xy, device=device, dtype=cube_pos_w.dtype
    )
    xy_dist = torch.linalg.vector_norm(cube_pos_w[:, :2] - target_w, dim=-1)
    still_valid = (xy_dist < target_radius) & (cube_pos_w[:, 2] < place_z_max) & (~grasped_now)

    env._cube_success_counter = torch.where(
        env._cube_confirm_active & still_valid,
        env._cube_success_counter + 1,
        torch.zeros_like(env._cube_success_counter),
    )
    env._cube_confirm_active[env._cube_success_counter == 0] = False
    return env._cube_success_counter >= confirm_steps
```

- [ ] **Step 4: Syntax check**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/mdp/terms.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add source/sim_to_real_so101/mdp/terms.py
git commit -m "feat(mdp): add cube grasp/place detectors and success termination"
```

Note: `mdp/__init__.py` does `from .terms import *` and `from .resets import *`, so the new functions are automatically importable as `sim_to_real_so101.mdp.cube_grasped`, etc. No `__init__` edit needed.

## Task A3: Create the cube env config and register Gym ids

**Files:**
- Create: `source/sim_to_real_so101/tasks/cube_to_zone_env_cfg.py`
- Modify: `source/sim_to_real_so101/tasks/__init__.py`

- [ ] **Step 1: Create `cube_to_zone_env_cfg.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg, ArticulationCfg, AssetBaseCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm

from sim_to_real_so101 import assets
from sim_to_real_so101.assets.so101 import S0101_CONTACT_GRASP_CFG
from sim_to_real_so101.mdp import (
    reset_cube,
    randomize_sky_light,
    ROBOT_COLORS,
    randomize_mat_rotation,
    randomize_robot_color,
    cube_grasped,
    cube_placed_in_zone,
    cube_placed_in_zone_termination,
    time_out,
)

from .task_env_cfg import (
    SO101TaskSceneCfg,
    SO101TaskEnvCfg,
    TaskEventCfg,
    TaskObservationsCfg,
)

assets_path = os.path.dirname(os.path.abspath(assets.__file__))

# --- Calibration constants (single source of truth; tune at Gate A / Gate 3) ---
CUBE_SIZE = 0.03
CUBE_SPAWN_POS = (0.23, -0.08, 0.05)
CUBE_SPAWN_RANGE = {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "yaw": (-0.5, 0.5)}
TARGET_ZONE_POS = (0.18, 0.08, 0.033)
TARGET_ZONE_RADIUS = 0.035
TABLE_PLACE_Z_MAX = 0.06
GRASP_MIN_HEIGHT = 0.06
GRASP_FORCE_THRESHOLD = 2.0
TARGET_XY = (TARGET_ZONE_POS[0], TARGET_ZONE_POS[1])

cube_object = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=sim_utils.CuboidCfg(
        size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.2), metallic=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_SPAWN_POS),
)

target_zone_marker = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/TargetZone",
    spawn=sim_utils.CylinderCfg(
        radius=TARGET_ZONE_RADIUS,
        height=0.002,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1)),
    ),
    init_state=AssetBaseCfg.InitialStateCfg(pos=TARGET_ZONE_POS),
)


@configclass
class CubeToZoneSceneCfg(SO101TaskSceneCfg):
    robot: ArticulationCfg = S0101_CONTACT_GRASP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cube = cube_object.replace()
    target_zone = target_zone_marker.replace()

    contact_grasp = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/jaw",
        update_period=0.0,
        history_length=1,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Cube"],
    )


@configclass
class CubeToZoneDRSceneCfg(CubeToZoneSceneCfg):
    sky_light = AssetBaseCfg(
        prim_path="/World/sky_light",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            texture_file=f"{assets_path}/hdri/moon_lab_1k.exr",
            visible_in_primary_ray=False,
            enable_color_temperature=True,
            color_temperature=6500.0,
        ),
    )


@configclass
class CubeToZoneEventCfg(TaskEventCfg):
    reset_cube_setup = EventTerm(
        func=reset_cube,
        mode="reset",
        params={
            "cube_name": "cube",
            "pose_range": CUBE_SPAWN_RANGE,
            "fixed_cube_z": CUBE_SPAWN_POS[2],
        },
    )


@configclass
class CubeToZoneEventDRCfg(CubeToZoneEventCfg):
    reset_set_robot_visual_material = EventTerm(
        func=randomize_robot_color,
        mode="reset",
        params={"color_names": list(ROBOT_COLORS.keys())},
    )
    reset_sky_light = EventTerm(
        func=randomize_sky_light,
        mode="reset",
        params={
            "exposure_range": (-4.0, 3.0),
            "temperature_range": (2500.0, 9500.0),
            "textures_root": f"{assets_path}/hdri",
            "asset_cfg": SceneEntityCfg("sky_light"),
        },
    )
    reset_mat_rotation = EventTerm(
        func=randomize_mat_rotation,
        mode="reset",
        params={"yaw_range": (-0.3, 0.3), "asset_cfg": SceneEntityCfg("mat")},
    )


@configclass
class CubeToZoneObservationsCfg(TaskObservationsCfg):
    @configclass
    class SubtaskCfg(ObsGroup):
        cube_grasped_obs = ObsTerm(
            func=cube_grasped,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "cube_name": "cube",
                "min_height": GRASP_MIN_HEIGHT,
                "warmup_steps": 30,
                "force_threshold": GRASP_FORCE_THRESHOLD,
            },
        )
        cube_placed_obs = ObsTerm(
            func=cube_placed_in_zone,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "cube_name": "cube",
                "target_xy": TARGET_XY,
                "target_radius": TARGET_ZONE_RADIUS,
                "place_z_max": TABLE_PLACE_Z_MAX,
                "warmup_steps": 30,
                "grasp_history_window": 20,
                "force_threshold": GRASP_FORCE_THRESHOLD,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class CubeToZoneTerminationsCfg:
    time_out = DoneTerm(func=time_out, time_out=True)
    success = DoneTerm(
        func=cube_placed_in_zone_termination,
        time_out=False,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
            "cube_name": "cube",
            "target_xy": TARGET_XY,
            "target_radius": TARGET_ZONE_RADIUS,
            "place_z_max": TABLE_PLACE_Z_MAX,
            "warmup_steps": 30,
            "grasp_history_window": 20,
            "force_threshold": GRASP_FORCE_THRESHOLD,
            "confirm_steps": 25,
        },
    )


@configclass
class CubeToZoneEnvCfg(SO101TaskEnvCfg):
    scene: CubeToZoneSceneCfg = CubeToZoneSceneCfg()
    events: CubeToZoneEventCfg = CubeToZoneEventCfg()
    observations: CubeToZoneObservationsCfg = CubeToZoneObservationsCfg()


@configclass
class CubeToZoneDREnvCfg(CubeToZoneEnvCfg):
    scene: CubeToZoneDRSceneCfg = CubeToZoneDRSceneCfg()
    events: CubeToZoneEventDRCfg = CubeToZoneEventDRCfg()


@configclass
class CubeToZoneEvalEnvCfg(CubeToZoneEnvCfg):
    terminations: CubeToZoneTerminationsCfg = CubeToZoneTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 600 / 60.0  # 10 s; ample for one pick-and-place + confirm


@configclass
class CubeToZoneEvalDREnvCfg(CubeToZoneDREnvCfg):
    terminations: CubeToZoneTerminationsCfg = CubeToZoneTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 600 / 60.0
```

- [ ] **Step 2: Register Gym ids — append to `tasks/__init__.py`** (after the last existing `gym.register(...)` block, before EOF)

```python
gym.register(
    id="Lerobot-So101-Cube-To-Zone",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cube_to_zone_env_cfg:CubeToZoneEnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Cube-To-Zone-DR",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cube_to_zone_env_cfg:CubeToZoneDREnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Cube-To-Zone-Eval",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cube_to_zone_env_cfg:CubeToZoneEvalEnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Cube-To-Zone-DR-Eval",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cube_to_zone_env_cfg:CubeToZoneEvalDREnvCfg",
    },
)
```

- [ ] **Step 3: Syntax check both files**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/tasks/cube_to_zone_env_cfg.py').read()); ast.parse(open('source/sim_to_real_so101/tasks/__init__.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 4: GATE A (server, Isaac) — env builds, cube + target visible, ids registered**

Run on server:
```bash
python source/sim_to_real_so101/scripts/list_envs.py
```
Expected: the output list includes `Lerobot-So101-Cube-To-Zone`, `-DR`, `-Eval`, `-DR-Eval`.

Then:
```bash
python source/sim_to_real_so101/scripts/random_agent.py --task Lerobot-So101-Cube-To-Zone
```
Expected: the env loads without error; the viewer shows the SO-101 arm, a red cube near (0.23, -0.08), and a green target disc near (0.18, 0.08) on the mat. Visually confirm the cube rests ON the mat (not floating or sunk). If it floats/sinks, adjust `CUBE_SPAWN_POS[2]` and `fixed_cube_z`, then re-run.

- [ ] **Step 5: Commit**

```bash
git add source/sim_to_real_so101/tasks/cube_to_zone_env_cfg.py source/sim_to_real_so101/tasks/__init__.py
git commit -m "feat(tasks): add cube-to-zone env configs and register Gym ids"
```

---

# Phase B — Inverse Kinematics and the Scripted Oracle

## Task B1: Differential-IK wrapper

**Files:**
- Create: `source/sim_to_real_so101/utils/ik_controller.py`

This wraps Isaac Lab's `DifferentialIKController` in position-only mode (3-DOF task, appropriate for the 5-DOF arm). It resolves the arm Jacobian and returns absolute target angles for the 5 arm joints, in the action-vector order `[Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll]`.

> **Verification risk (read):** the one line that cannot be confirmed without the running sim is the fixed-base Jacobian index `ee_jacobi_idx = body_idx - 1`. Gate 1 validates it directly; if waypoint tracking diverges, that index (or `preserve_order`) is the first thing to check.

- [ ] **Step 1: Create `ik_controller.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Position-only differential-IK helper for the SO-101 arm (5 arm joints).

Returns absolute target joint angles (radians) for the arm joints, in the env
action order [Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll]. The gripper (Jaw)
is commanded separately by the oracle.
"""
import torch

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms

ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
EE_BODY_NAME = "gripper"


class ArmIK:
    def __init__(self, env):
        self.env = env.unwrapped
        self.device = self.env.device
        self.robot = self.env.scene["robot"]

        # Resolve joint/body ids, preserving the action-vector order.
        self.arm_joint_ids, _ = self.robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
        body_ids, _ = self.robot.find_bodies([EE_BODY_NAME], preserve_order=True)
        self.ee_body_idx = body_ids[0]
        # Fixed base: the Jacobian omits the (fixed) root body, so shift by 1.
        self.ee_jacobi_idx = self.ee_body_idx - 1

        cfg = DifferentialIKControllerCfg(
            command_type="position", use_relative_mode=False, ik_method="dls"
        )
        self.controller = DifferentialIKController(
            cfg, num_envs=self.env.num_envs, device=self.device
        )

    def ee_pos_b(self) -> torch.Tensor:
        """Current end-effector position in the robot base frame, shape (num_envs, 3)."""
        ee_pose_w = self.robot.data.body_state_w[:, self.ee_body_idx, 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        pos_b, _ = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        return pos_b

    def solve(self, target_pos_b: torch.Tensor) -> torch.Tensor:
        """Return absolute arm-joint targets (num_envs, 5) for a base-frame position goal.

        Args:
            target_pos_b: desired EE position in the robot base frame, shape (num_envs, 3).
        """
        ee_pose_w = self.robot.data.body_state_w[:, self.ee_body_idx, 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        jacobian = self.robot.root_physx_view.get_jacobians()[
            :, self.ee_jacobi_idx, :, self.arm_joint_ids
        ]
        joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]

        self.controller.set_command(target_pos_b)
        return self.controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
```

- [ ] **Step 2: Syntax check**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/utils/ik_controller.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add source/sim_to_real_so101/utils/ik_controller.py
git commit -m "feat(utils): add position-only differential-IK helper for SO-101 arm"
```

(Gate 1 runs in Task B3 once the diagnostic driver exists.)

## Task B2: Pure-logic oracle finite-state machine (unit-tested)

**Files:**
- Create: `source/sim_to_real_so101/utils/cube_oracle.py`
- Create: `tests/test_cube_oracle.py`

The oracle operates on plain `torch` tensors for a **single** environment (the first deliverable is single-env). It is deliberately free of Isaac imports so it unit-tests anywhere.

- [ ] **Step 1: Write the failing unit test `tests/test_cube_oracle.py`**

```python
import importlib.util
import os

import torch

# Import the module by file path so no Isaac-dependent package __init__ runs.
_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD = os.path.join(
    _HERE, "..", "source", "sim_to_real_so101", "utils", "cube_oracle.py"
)
_spec = importlib.util.spec_from_file_location("cube_oracle", _MOD)
cube_oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cube_oracle)
CubePickPlaceOracle = cube_oracle.CubePickPlaceOracle


def _t(x):
    return torch.tensor(x, dtype=torch.float32)


def test_starts_in_approach_and_opens_gripper():
    o = CubePickPlaceOracle(device="cpu")
    cube = _t([0.23, -0.08, 0.05])
    target = _t([0.18, 0.08, 0.05])
    ee = _t([0.0, 0.0, 0.20])
    tgt_pos, jaw, done = o.compute(ee, cube, target, is_grasped=False)
    assert o.state == "APPROACH"
    assert jaw == o.JAW_OPEN
    # Approach target is above the cube.
    assert tgt_pos[2] > cube[2]
    assert not done


def test_progresses_to_grasp_when_above_then_at_cube():
    o = CubePickPlaceOracle(device="cpu")
    cube = _t([0.23, -0.08, 0.05])
    target = _t([0.18, 0.08, 0.05])
    # Place EE exactly at the approach point -> should advance to DESCEND.
    approach = cube.clone()
    approach[2] = cube[2] + o.APPROACH_HEIGHT
    o.compute(approach, cube, target, is_grasped=False)
    assert o.state == "DESCEND"
    # Now place EE at the cube grasp point -> should advance to GRASP.
    o.compute(cube, cube, target, is_grasped=False)
    assert o.state == "GRASP"


def test_full_sequence_reaches_done_and_releases():
    o = CubePickPlaceOracle(device="cpu")
    cube = _t([0.23, -0.08, 0.05])
    target = _t([0.18, 0.08, 0.05])

    # Drive the oracle by always teleporting the EE to whatever it asks for, and
    # report grasped once the gripper has closed.
    grasped = False
    ee = _t([0.0, 0.0, 0.2])
    for _ in range(2000):
        tgt, jaw, done = o.compute(ee, cube, target, is_grasped=grasped)
        ee = tgt.clone()
        grasped = jaw == o.JAW_CLOSED  # closing the gripper grasps the (co-located) cube
        if o.state in ("LIFT", "MOVE", "PLACE"):
            cube = ee.clone()  # cube follows the gripper while carried
        if done:
            break
    assert done
    assert o.state == "DONE"
    assert jaw == o.JAW_OPEN  # released at the end
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_cube_oracle.py -v`
Expected: FAIL — `No module named ...` / `FileNotFoundError` for `cube_oracle.py` (the module does not exist yet).

- [ ] **Step 3: Create `cube_oracle.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-logic finite-state-machine oracle for SO-101 cube pick-and-place.

Single-environment. Operates on plain torch tensors and has no Isaac dependency,
so it is unit-testable in isolation. Given the current end-effector position and
the ground-truth cube and target positions (all in the robot base frame, metres),
it returns the next desired EE position, a jaw command, and a done flag.

Jaw commands are absolute Jaw-joint angles in SIM RADIANS. JAW_OPEN / JAW_CLOSED
are CALIBRATION constants — confirm/tune them at Gate 3 (the grasp gate).
"""
import torch


class CubePickPlaceOracle:
    # --- Calibration constants (tune at Gate 3) ---
    APPROACH_HEIGHT = 0.10   # m above the cube before descending
    LIFT_HEIGHT = 0.15       # m above the table while transporting
    PLACE_HEIGHT = 0.055     # m: EE height when releasing over the target
    GRASP_Z_OFFSET = 0.0     # m added to cube z for the grasp point
    POS_TOL = 0.015          # m: "reached" tolerance
    JAW_OPEN = 0.6           # rad (Jaw joint), gripper open  <-- CALIBRATE
    JAW_CLOSED = -0.15       # rad (Jaw joint), gripper closed <-- CALIBRATE
    GRASP_SETTLE_STEPS = 20  # steps to hold closed before lifting
    RELEASE_SETTLE_STEPS = 15

    STATES = (
        "APPROACH", "DESCEND", "GRASP", "LIFT", "MOVE", "PLACE", "RELEASE", "RETRACT", "DONE"
    )

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.reset()

    def reset(self):
        self.state = "APPROACH"
        self._counter = 0

    def _reached(self, ee, goal) -> bool:
        return torch.linalg.vector_norm(ee - goal).item() < self.POS_TOL

    def _xy_reached(self, ee, goal) -> bool:
        return torch.linalg.vector_norm(ee[:2] - goal[:2]).item() < self.POS_TOL

    def compute(self, ee_pos, cube_pos, target_pos, is_grasped: bool):
        """Return (target_ee_pos (3,), jaw_cmd (float), done (bool)) for this step."""
        cube_pos = cube_pos.to(ee_pos.dtype)
        target_pos = target_pos.to(ee_pos.dtype)

        above_cube = cube_pos.clone()
        above_cube[2] = cube_pos[2] + self.APPROACH_HEIGHT
        grasp_pt = cube_pos.clone()
        grasp_pt[2] = cube_pos[2] + self.GRASP_Z_OFFSET
        lift_pt = cube_pos.clone()
        lift_pt[2] = self.LIFT_HEIGHT
        above_target = target_pos.clone()
        above_target[2] = self.LIFT_HEIGHT
        place_pt = target_pos.clone()
        place_pt[2] = self.PLACE_HEIGHT

        s = self.state
        if s == "APPROACH":
            goal, jaw = above_cube, self.JAW_OPEN
            if self._reached(ee_pos, above_cube):
                self.state = "DESCEND"
        elif s == "DESCEND":
            goal, jaw = grasp_pt, self.JAW_OPEN
            if self._reached(ee_pos, grasp_pt):
                self.state = "GRASP"
                self._counter = 0
        elif s == "GRASP":
            goal, jaw = grasp_pt, self.JAW_CLOSED
            self._counter += 1
            if is_grasped or self._counter >= self.GRASP_SETTLE_STEPS:
                self.state = "LIFT"
        elif s == "LIFT":
            goal, jaw = lift_pt, self.JAW_CLOSED
            if ee_pos[2].item() >= self.LIFT_HEIGHT - self.POS_TOL:
                self.state = "MOVE"
        elif s == "MOVE":
            goal, jaw = above_target, self.JAW_CLOSED
            if self._xy_reached(ee_pos, above_target):
                self.state = "PLACE"
        elif s == "PLACE":
            goal, jaw = place_pt, self.JAW_CLOSED
            if self._reached(ee_pos, place_pt):
                self.state = "RELEASE"
                self._counter = 0
        elif s == "RELEASE":
            goal, jaw = place_pt, self.JAW_OPEN
            self._counter += 1
            if self._counter >= self.RELEASE_SETTLE_STEPS:
                self.state = "RETRACT"
        elif s == "RETRACT":
            goal, jaw = above_target, self.JAW_OPEN
            if ee_pos[2].item() >= self.LIFT_HEIGHT - self.POS_TOL:
                self.state = "DONE"
        else:  # DONE
            goal, jaw = above_target, self.JAW_OPEN

        return goal, jaw, (self.state == "DONE")
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_cube_oracle.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add source/sim_to_real_so101/utils/cube_oracle.py tests/test_cube_oracle.py
git commit -m "feat(utils): add cube pick-and-place oracle FSM with unit tests"
```

## Task B3: Oracle diagnostic driver (Gates 1–3)

**Files:**
- Create: `source/sim_to_real_so101/scripts/run_oracle.py`

This drives the env with IK + oracle, no recording. It prints IK tracking error (Gate 1), grasp transitions (Gate 2), and placement/success (Gate 3). It mirrors the bootstrap of `lerobot_eval.py` exactly.

- [ ] **Step 1: Create `run_oracle.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: drive the cube env with the IK + scripted oracle (no recording).

Gate 1 (IK): pass --ik_waypoints to track 5 fixed base-frame waypoints and print error.
Gate 2/3 (oracle): default mode runs the full pick-place oracle and prints grasp/place.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SO-101 cube oracle diagnostic.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Lerobot-So101-Cube-To-Zone-Eval")
parser.add_argument("--num_episodes", type=int, default=5)
parser.add_argument("--seed", type=int, default=1984)
parser.add_argument("--ik_waypoints", action="store_true", default=False,
                    help="Gate 1: track fixed waypoints instead of running the oracle.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import subtract_frame_transforms

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.ik_controller import ArmIK
from sim_to_real_so101.utils.cube_oracle import CubePickPlaceOracle


def cube_pos_b(env, ik):
    """Cube position expressed in the robot base frame, shape (3,)."""
    robot = env.unwrapped.scene["robot"]
    root_pose_w = robot.data.root_state_w[:, 0:7]
    cube_w = env.unwrapped.scene["cube"].data.root_pos_w
    pos_b, _ = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], cube_w, root_pose_w[:, 3:7]
    )
    return pos_b[0]


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()

    ik = ArmIK(env)
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    from sim_to_real_so101.tasks.cube_to_zone_env_cfg import TARGET_ZONE_POS

    # --- Gate 1: waypoint tracking ---
    if args_cli.ik_waypoints:
        waypoints = [
            torch.tensor([0.15, -0.10, 0.18], device=env.unwrapped.device),
            torch.tensor([0.20, -0.05, 0.10], device=env.unwrapped.device),
            torch.tensor([0.20, -0.05, 0.06], device=env.unwrapped.device),
            torch.tensor([0.15, 0.05, 0.18], device=env.unwrapped.device),
            torch.tensor([0.10, 0.08, 0.10], device=env.unwrapped.device),
        ]
        jaw_home = obs["policy"]["joint_pos_obs"][0, 5].item()
        for wi, wp in enumerate(waypoints):
            for _ in range(60):
                q_arm = ik.solve(wp.unsqueeze(0))[0]
                actions[0, :5] = q_arm
                actions[0, 5] = jaw_home
                obs, _, _, _, _ = env.step(actions)
            err = torch.linalg.vector_norm(ik.ee_pos_b()[0] - wp).item()
            print(f"[GATE1] waypoint {wi}: target={wp.tolist()} err={err:.4f} m")
        print("[GATE1] DONE — every err should be < 0.03 m")
        env.close()
        return

    # --- Gates 2/3: full oracle ---
    oracle = CubePickPlaceOracle(device=str(env.unwrapped.device))
    target_b = None
    successes = 0
    episodes = 0
    step = 0
    while simulation_app.is_running() and episodes < args_cli.num_episodes:
        with torch.inference_mode():
            if target_b is None:
                # target zone in base frame (fixed marker; convert once per episode)
                robot = env.unwrapped.scene["robot"]
                root_pose_w = robot.data.root_state_w[:, 0:7]
                tz = torch.tensor([TARGET_ZONE_POS], device=env.unwrapped.device)
                tz_b, _ = subtract_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7], tz, root_pose_w[:, 3:7]
                )
                target_b = tz_b[0]

            ee = ik.ee_pos_b()[0]
            cb = cube_pos_b(env, ik)
            grasped = obs["subtask_terms"]["cube_grasped_obs"][0, 0].item() > 0.5
            goal, jaw, done = oracle.compute(ee, cb, target_b, grasped)
            q_arm = ik.solve(goal.unsqueeze(0))[0]
            actions[0, :5] = q_arm
            actions[0, 5] = jaw
            obs, _, terminated, truncated, _ = env.step(actions)
            step += 1

            is_term = terminated.any().item()
            is_trunc = truncated.any().item()
            if is_term or is_trunc:
                episodes += 1
                if is_term and not is_trunc:
                    successes += 1
                print(f"[GATE3] episode {episodes}: success={is_term and not is_trunc} "
                      f"(state={oracle.state}, steps={step})")
                obs, _ = env.reset()
                oracle.reset()
                target_b = None
                step = 0

    print(f"[GATE3] success rate: {successes}/{episodes}")
    env.close()


if __name__ == "__main__":
    main()
    while True:
        simulation_app.update()
```

- [ ] **Step 2: Syntax check**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/scripts/run_oracle.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: GATE 1 (server) — IK tracks waypoints**

Run on server:
```bash
python source/sim_to_real_so101/scripts/run_oracle.py --task Lerobot-So101-Cube-To-Zone-Eval --ik_waypoints
```
Expected: five `[GATE1] waypoint i: ... err=...` lines, every `err < 0.03 m`.
If errors are large or grow: the Jacobian index (`ee_jacobi_idx = body_idx - 1`) or `preserve_order` is wrong — fix in `ik_controller.py` and re-run before proceeding.

- [ ] **Step 4: GATE 2 + 3 (server) — oracle picks and places**

Run on server:
```bash
python source/sim_to_real_so101/scripts/run_oracle.py --task Lerobot-So101-Cube-To-Zone-Eval --num_episodes 5
```
Expected: `[GRASP]` prints appear (Gate 2: the gripper grasps the cube), then `[ZONE]` prints, then `[GATE3] episode N: success=True`. Aim for ≥4/5 successes.
Tuning if needed (in this order):
1. No `[GRASP]`: flip/adjust `JAW_OPEN`/`JAW_CLOSED` in `cube_oracle.py`; adjust `GRASP_Z_OFFSET`; lower `GRASP_MIN_HEIGHT` in the env cfg.
2. Grasps but drops: increase `GRASP_SETTLE_STEPS`; raise `JAW_CLOSED` grip.
3. No `[ZONE]`/success: adjust `PLACE_HEIGHT`, `TABLE_PLACE_Z_MAX`, `TARGET_ZONE_RADIUS`.

- [ ] **Step 5: Commit**

```bash
git add source/sim_to_real_so101/scripts/run_oracle.py
git commit -m "feat(scripts): add IK+oracle diagnostic driver (gates 1-3)"
```

---

# Phase C — Automated Recording, Perturbation, and Generation

## Task C1: Fix recorder bugs and add a programmatic API

**Files:**
- Modify: `source/sim_to_real_so101/utils/lerobot_recorder.py`

- [ ] **Step 1: Fix the buffer-reset bug in `save_episode`** (line ~317)

Replace:
```python
            self.rgb_buffer_tensor = {}
            self.depth_buffer_tensors = {}
            self.instance_id_seg_buffers_tensors = {}
```
with:
```python
            self.rgb_buffer_tensors = {}
            self.depth_buffer_tensors = {}
            self.instance_id_seg_buffers_tensors = {}
```

- [ ] **Step 2: Fix the same bug in `cancel_recording`** (line ~328)

Replace `self.rgb_buffer_tensor = {}` with `self.rgb_buffer_tensors = {}`.

- [ ] **Step 3: Add a programmatic save/cancel/close API** (insert just before `def save_episode` near line 272)

```python
    def save_episode_now(self):
        """Programmatically save the current episode (no carb event needed)."""
        self.save_episode(Event(event_name=self.STOP_RECORDING_EVENT, payload={}))

    def cancel_episode_now(self):
        """Programmatically discard the current episode."""
        self.cancel_recording(Event(event_name=self.CANCEL_RECORDING_EVENT, payload={}))

    def close(self):
        """Block until queued episodes are written, then stop the processor thread."""
        self.episode_queue.join()
        self.episode_processor_stop_event.set()
        if self.episode_processor_thread is not None:
            self.episode_processor_thread.join(timeout=5.0)
            self.episode_processor_thread = None
        print("[INFO]: Recorder closed; processor thread joined.")
```

> If constructing `Event(event_name=..., payload=...)` fails on the installed carb version, replace the two `save_episode_now`/`cancel_episode_now` bodies with the inline logic from `save_episode`/`cancel_recording` (they only read `event.event_name`). The generator (Task C3) calls only `save_episode_now`/`cancel_episode_now`/`close`, so this is the single compatibility point.

- [ ] **Step 4: Fix the destructor name** (line ~486)

Replace `def _del__(self):` with `def __del__(self):`.

- [ ] **Step 5: Syntax check**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/utils/lerobot_recorder.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add source/sim_to_real_so101/utils/lerobot_recorder.py
git commit -m "fix(recorder): correct rgb buffer reset + __del__; add programmatic save/cancel/close"
```

## Task C2: Perturbation sampler (unit-tested)

**Files:**
- Create: `source/sim_to_real_so101/utils/perturbations.py`
- Create: `tests/test_perturbations.py`

Pure logic, no Isaac. Produces (a) a bounded random cube XY displacement to apply mid-episode, and (b) bounded additive joint-action noise. The generation script applies these.

- [ ] **Step 1: Write the failing unit test `tests/test_perturbations.py`**

```python
import importlib.util
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD = os.path.join(_HERE, "..", "source", "sim_to_real_so101", "utils", "perturbations.py")
_spec = importlib.util.spec_from_file_location("perturbations", _MOD)
perturbations = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perturbations)
PerturbationSampler = perturbations.PerturbationSampler


def test_disabled_sampler_never_perturbs():
    s = PerturbationSampler(device="cpu", enabled=False, seed=0)
    for _ in range(50):
        assert s.sample_cube_shift(step=10) is None
        noise = s.sample_action_noise(num_joints=6)
        assert torch.count_nonzero(noise) == 0


def test_cube_shift_is_bounded_when_enabled():
    s = PerturbationSampler(device="cpu", enabled=True, seed=0,
                            cube_shift_prob=1.0, cube_shift_max=0.02)
    shifts = [s.sample_cube_shift(step=40) for _ in range(100)]
    shifts = [x for x in shifts if x is not None]
    assert len(shifts) > 0
    for sh in shifts:
        assert sh.shape == (3,)
        assert abs(sh[0].item()) <= 0.02 and abs(sh[1].item()) <= 0.02
        assert sh[2].item() == 0.0  # XY only


def test_action_noise_bounded():
    s = PerturbationSampler(device="cpu", enabled=True, seed=0, action_noise_std=0.01)
    n = s.sample_action_noise(num_joints=6)
    assert n.shape == (6,)
    assert torch.all(torch.abs(n) <= 0.05)  # clamped to 5*std
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_perturbations.py -v`
Expected: FAIL — module file does not exist.

- [ ] **Step 3: Create `perturbations.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-logic perturbation sampler for robustness-oriented demo generation.

No Isaac dependency. Produces bounded mid-episode cube XY displacements and bounded
additive joint-action noise. The generation script applies whatever this returns.
"""
import torch


class PerturbationSampler:
    def __init__(
        self,
        device: str = "cpu",
        enabled: bool = True,
        seed: int = 0,
        cube_shift_prob: float = 0.4,
        cube_shift_max: float = 0.02,
        cube_shift_window: tuple[int, int] = (30, 120),
        action_noise_std: float = 0.005,
    ):
        self.device = device
        self.enabled = enabled
        self.cube_shift_prob = cube_shift_prob
        self.cube_shift_max = cube_shift_max
        self.cube_shift_window = cube_shift_window
        self.action_noise_std = action_noise_std
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(seed)
        self._fired_this_episode = False

    def reset(self):
        self._fired_this_episode = False

    def sample_cube_shift(self, step: int):
        """Return a (3,) XY cube displacement to apply this step, or None.

        Fires at most once per episode, within the configured step window.
        """
        if not self.enabled or self._fired_this_episode:
            return None
        lo, hi = self.cube_shift_window
        if not (lo <= step <= hi):
            return None
        if torch.rand(1, generator=self._gen).item() > self.cube_shift_prob:
            return None
        self._fired_this_episode = True
        xy = (torch.rand(2, generator=self._gen) * 2 - 1) * self.cube_shift_max
        return torch.tensor([xy[0].item(), xy[1].item(), 0.0], device=self.device)

    def sample_action_noise(self, num_joints: int = 6):
        """Return bounded additive joint noise (num_joints,) in sim radians."""
        if not self.enabled or self.action_noise_std <= 0.0:
            return torch.zeros(num_joints, device=self.device)
        noise = torch.randn(num_joints, generator=self._gen) * self.action_noise_std
        noise = torch.clamp(noise, -5 * self.action_noise_std, 5 * self.action_noise_std)
        return noise.to(self.device)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_perturbations.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add source/sim_to_real_so101/utils/perturbations.py tests/test_perturbations.py
git commit -m "feat(utils): add bounded perturbation sampler with unit tests"
```

## Task C3: The automated generation + recording driver (Gates 4–5)

**Files:**
- Create: `source/sim_to_real_so101/scripts/auto_generate_dataset.py`

Combines: the IK + oracle (Phase B), the cube Eval env success termination (Phase A), the recorder with its new programmatic API (Task C1), and the perturbation sampler (Task C2). Records only on success.

- [ ] **Step 1: Create `auto_generate_dataset.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Automated cube pick-and-place demonstration generator.

Drives the SO-101 with a scripted oracle (IK + FSM), records every step into a
LeRobot dataset, and keeps only episodes the env marks as success. Sim-only: no
physical leader arm. Optional perturbation injection produces recovery demos.
"""
import argparse
import random

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Automated SO-101 cube demo generator.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Lerobot-So101-Cube-To-Zone-DR-Eval")
parser.add_argument("--num_episodes", type=int, default=50, help="Successful episodes to collect.")
parser.add_argument("--max_attempts", type=int, default=None, help="Cap on total attempts.")
parser.add_argument("--repo_id", type=str, required=True)
parser.add_argument("--repo_root", type=str, required=True)
parser.add_argument("--task_name", type=str, default="Pick up the cube and place it on the target")
parser.add_argument("--seed", type=int, default=1984)
parser.add_argument("--perturb", action="store_true", default=False)
parser.add_argument("--save_mp4", action="store_true", default=False)
parser.add_argument("--depth", action="store_true", default=False)
parser.add_argument("--instance_id_seg", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import subtract_frame_transforms

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.ik_controller import ArmIK
from sim_to_real_so101.utils.cube_oracle import CubePickPlaceOracle
from sim_to_real_so101.utils.perturbations import PerturbationSampler
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface
from sim_to_real_so101.utils.lerobot_recorder import LeRobotRecorder
from sim_to_real_so101.tasks.cube_to_zone_env_cfg import TARGET_ZONE_POS


def to_base_frame(robot, point_w):
    root_pose_w = robot.data.root_state_w[:, 0:7]
    pt = point_w if point_w.dim() == 2 else point_w.unsqueeze(0)
    pos_b, _ = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], pt, root_pose_w[:, 3:7]
    )
    return pos_b[0]


def main():
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    cube = env.unwrapped.scene["cube"]

    # cameras
    cameras = {}
    for obj in env.unwrapped.scene.keys():
        if obj.startswith("camera_"):
            ccfg = getattr(env.unwrapped.scene.cfg, obj)
            cameras[obj.replace("camera_", "")] = {"height": ccfg.height, "width": ccfg.width}
    if not cameras:
        raise RuntimeError("No cameras in scene; the VLA dataset needs camera views.")

    robot_iface = LeRobotSO101Interface(
        device=device, port=None, id="generator", cameras=cameras,
        fps=30, kind="follower",
    )
    robot_iface.init_device()

    recorder = LeRobotRecorder(
        task_name=args_cli.task_name, repo_id=args_cli.repo_id, dataset_root=args_cli.repo_root,
        fps=30, device=device, cameras=cameras,
        save_mp4=args_cli.save_mp4, depth=args_cli.depth, instance_id_seg=args_cli.instance_id_seg,
    )
    recorder.init_dataset()

    ik = ArmIK(env)
    oracle = CubePickPlaceOracle(device=str(device))
    perturb = PerturbationSampler(device=str(device), enabled=args_cli.perturb, seed=args_cli.seed)

    actions = torch.zeros(env.action_space.shape, device=device)
    target_b = None
    saved = 0
    attempts = 0
    step = 0

    while simulation_app.is_running() and saved < args_cli.num_episodes:
        with torch.inference_mode():
            if target_b is None:
                tz = torch.tensor([TARGET_ZONE_POS], device=device)
                target_b = to_base_frame(robot, tz)
                oracle.reset()
                perturb.reset()

            # Optional cube perturbation (within camera view; XY only).
            shift = perturb.sample_cube_shift(step)
            if shift is not None:
                new_pose = cube.data.root_state_w[:, 0:7].clone()
                new_pose[0, 0:2] += shift[0:2]
                cube.write_root_pose_to_sim(new_pose, env_ids=torch.tensor([0], device=device))

            ee = ik.ee_pos_b()[0]
            cb = to_base_frame(robot, cube.data.root_pos_w)
            grasped = obs["subtask_terms"]["cube_grasped_obs"][0, 0].item() > 0.5
            goal, jaw, _done = oracle.compute(ee, cb, target_b, grasped)

            q_arm = ik.solve(goal.unsqueeze(0))[0]
            sim_action = torch.empty(6, device=device)
            sim_action[:5] = q_arm
            sim_action[5] = jaw
            sim_action = sim_action + perturb.sample_action_noise(num_joints=6)
            actions[0] = sim_action

            obs, _, terminated, truncated, _ = env.step(actions)
            step += 1

            # Record this frame (mirrors lerobot_agent, action source = oracle).
            real_action = robot_iface.get_raw_actions_from_radians(sim_action)
            joint_pos_obs = obs["policy"]["joint_pos_obs"][0]
            real_obs, vbuf, dbuf, sbuf = robot_iface.sim_to_real_dataset_processor(
                joint_pos_obs, obs["visual"]
            )
            recorder.push_frame_to_buffer(real_action, real_obs, vbuf, dbuf, sbuf)

            is_term = terminated.any().item()
            is_trunc = truncated.any().item()
            if is_term or is_trunc:
                attempts += 1
                if is_term and not is_trunc:
                    recorder.save_episode_now()
                    saved += 1
                    print(f"[GEN] SAVED episode {saved}/{args_cli.num_episodes} "
                          f"(attempt {attempts}, steps {step})")
                else:
                    recorder.cancel_episode_now()
                    print(f"[GEN] discarded failed attempt {attempts} "
                          f"(state={oracle.state}, steps {step})")
                obs, _ = env.reset()
                target_b = None
                step = 0
                if args_cli.max_attempts is not None and attempts >= args_cli.max_attempts:
                    print(f"[GEN] reached max_attempts={args_cli.max_attempts}; stopping.")
                    break

    print(f"[GEN] done: saved {saved} successful episodes in {attempts} attempts.")
    recorder.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
```

- [ ] **Step 2: Syntax check**

Run: `python -c "import ast; ast.parse(open('source/sim_to_real_so101/scripts/auto_generate_dataset.py').read()); print('OK')"`
Expected: `OK`

- [ ] **Step 3: GATE 4 (server) — generate a small batch, no perturbation**

Run on server:
```bash
python source/sim_to_real_so101/scripts/auto_generate_dataset.py \
  --task Lerobot-So101-Cube-To-Zone-Eval \
  --num_episodes 5 --max_attempts 15 \
  --repo_id local/cube_smoke --repo_root /tmp/cube_smoke
```
Expected: `[GEN] SAVED episode k/5` lines until 5 saved; on completion `[GEN] done: saved 5 ...`; the dataset directory `/tmp/cube_smoke` contains LeRobot parquet + video files. Inspect one episode (e.g. with the LeRobot dataset viewer) and confirm the cube is picked and placed and the camera views look correct.

- [ ] **Step 4: GATE 5 (server) — generate with DR + perturbation**

Run on server:
```bash
python source/sim_to_real_so101/scripts/auto_generate_dataset.py \
  --task Lerobot-So101-Cube-To-Zone-DR-Eval \
  --num_episodes 20 --perturb \
  --repo_id local/cube_dr --repo_root /tmp/cube_dr
```
Expected: episodes vary visually (lighting/background/robot colour); some attempts are discarded; saved episodes include recoveries after the cube is nudged. Confirm the saved count reaches 20.

- [ ] **Step 5: Commit**

```bash
git add source/sim_to_real_so101/scripts/auto_generate_dataset.py
git commit -m "feat(scripts): add automated cube demo generator with success gating + perturbation"
```

## Task C4: Document usage

**Files:**
- Modify: `README.md` (append a "Automated dataset generation (cube)" section)

- [ ] **Step 1: Append usage docs to `README.md`**

```markdown
## Automated dataset generation (cube pick-and-place)

Generate LeRobot demonstrations automatically (no leader arm, no keyboard):

\`\`\`bash
# diagnostics first
python source/sim_to_real_so101/scripts/run_oracle.py --task Lerobot-So101-Cube-To-Zone-Eval --ik_waypoints
python source/sim_to_real_so101/scripts/run_oracle.py --task Lerobot-So101-Cube-To-Zone-Eval --num_episodes 5

# generate (domain randomization + perturbation-recovery)
python source/sim_to_real_so101/scripts/auto_generate_dataset.py \
  --task Lerobot-So101-Cube-To-Zone-DR-Eval \
  --num_episodes 1000 --perturb \
  --repo_id <you>/so101_cube_sim --repo_root datasets/so101_cube_sim

# push to the Hub
python source/sim_to_real_so101/scripts/lerobot_push_dataset.py \
  --repo-id <you>/so101_cube_sim --root datasets/so101_cube_sim
\`\`\`

Only episodes the env marks as success (cube released in the target zone and held)
are saved; failed attempts are discarded automatically.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: document automated cube demo generation pipeline"
```

---

## Parallelization (deferred — not in this plan)

Once Gates 4–5 pass reliably single-env, enabling `num_envs > 1` requires: removing the `self.scene.num_envs = 1` clamp in `so101_env_cfg.py:__post_init__` (override in the cube Eval cfg); making the detector module-attribute state (`cube_grasped._is_holding`, `cube_placed_in_zone._grasp_history`) robust to the chosen `num_envs`; and vectorizing `CubePickPlaceOracle` to hold per-env state and operate on `(num_envs, 3)` tensors (the IK wrapper is already batch-shaped). This is a separate plan.

---

## Self-Review

**Spec coverage:** every spec section maps to a task — cube task config (A3), cube MDP terms + success filter (A2), reset randomization (A1), IK (B1), oracle FSM (B2), oracle integration/gates (B3), recorder bug fixes (C1), perturbation core component (C2), generation + recording + success gating + sim-only (C3), dataset-schema compatibility (C3 via `get_raw_actions_from_radians` + `sim_to_real_dataset_processor`), docs (C4), staged verification gates (A/1/2/3/4/5), deferred parallelization (documented). No gaps.

**Placeholder scan:** no "TBD"/"add error handling"/"similar to". Calibration constants are concrete initial values with a named tuning gate, not placeholders. The one flagged risk (Jacobian index, carb `Event` construction) has an explicit fallback.

**Type consistency:** the action vector is `(1, 6)` everywhere; the oracle returns `(goal (3,), jaw float, done bool)`; `ArmIK.solve` returns `(num_envs, 5)` and `solve(goal.unsqueeze(0))[0]` yields `(5,)`; `sim_action` is `(6,)`; `get_raw_actions_from_radians` consumes a radians `(6,)` and returns degrees `(6,)`; `push_frame_to_buffer(real_action, real_obs, vbuf, dbuf, sbuf)` matches the recorder signature; detector/termination params match the env-cfg `params` dicts (names identical). Consistent.
