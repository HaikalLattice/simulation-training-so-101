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
