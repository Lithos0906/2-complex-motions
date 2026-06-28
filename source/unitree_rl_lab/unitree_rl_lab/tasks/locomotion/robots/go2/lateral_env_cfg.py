import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_GO2_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp

# Global constants.
# CYCLE_TIME = 1.0s: 10 keyframes x ~0.1s per frame (policy step = 0.02s).
# stance_threshold = 0.5 per side (used inline in reward params).
CYCLE_TIME = 1.0
CMD_NAME = "base_velocity"
FOOT_PATTERN = ".*_foot"
HIP_PATTERN = ".*_hip_joint"

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    # RSI: initialize joints to a random reference keyframe instead of default pose
    # [CHANGE] Added period=CYCLE_TIME so reset_robot_rsi can sync episode_length_buf
    # to the selected keyframe's phase. Without this, a robot reset to KF3 (airborne)
    # would have phase=0.0, breaking the phase-pose relationship RSI is meant to establish.
    reset_robot_joints = EventTerm(
        func=mdp.reset_robot_rsi,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_noise": 0.05,
            "velocity_noise": 0.1,
            "period": CYCLE_TIME,  # [CHANGE] new parameter for phase sync
            "flight_lift_height": 0.10,
            "flight_descent_vel": 0.0,
        },
    )
    # reset_robot_joints = EventTerm(
    #     func=mdp.reset_joints_by_scale,
    #     mode="reset",
    #     params={
    #         "position_range": (1.0, 1.0),
    #         "velocity_range": (-1.0, 1.0),
    #     },
    # )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.3), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-1, 1)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True, clip={".*": (-100.0, 100.0)}
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_pos_z = ObsTerm(func=mdp.base_pos_z, scale=2.0, clip=(-100, 100), noise=Unoise(n_min=-0.02, n_max=0.02))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        contact_state = ObsTerm(
            func=mdp.contact_state,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "threshold": 1.0
            },
            clip=(-100, 100),
            noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        gait_clock = ObsTerm(
            func=mdp.gait_phase,
            params={"period": CYCLE_TIME},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.history_length = 3
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_pos_z = ObsTerm(func=mdp.base_pos_z, scale=2.0, clip=(-100, 100))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100))
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        friction = ObsTerm(func=mdp.env_friction, clip=(-100, 100))
        body_mass = ObsTerm(func=mdp.body_mass_normalized, clip=(-100, 100))
        contact_state = ObsTerm(
            func=mdp.contact_state,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "threshold": 1.0
            },
            clip=(-100, 100)
        )
        gait_clock = ObsTerm(
            func=mdp.gait_phase,
            params={"period": CYCLE_TIME},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.history_length = 3
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- basic capabilities
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25)
        }
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25)
        }
    )
    orientation = RewTerm(
        func=mdp.bounded_orientation_l2,
        weight=-0.6,
        params={"roll_tolerance": 0.2}
    )
    base_angular_velocity = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.08
    )
    # lin_vel_z removed: lin_vel_z_exp rewards vel_z=0, actively opposed jumping
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-2.0,
        params={
            "command_name": CMD_NAME,
        }
    )
    feet_contact_without_cmd = RewTerm(
        func=mdp.feet_contact_without_cmd,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
        }
    )

    # -- jump
    base_height_squat = RewTerm(
        func=mdp.base_height_l2_cmd_gate,
        weight=-0.3,
        params={
            "target_height": 0.35,
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": None,
        }
    )
    feet_clearance = RewTerm(
        func=mdp.lateral_feet_clearance,
        weight=0.8,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_PATTERN),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "target_height": 0.05,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "command_name": CMD_NAME,
        }
    )
    joint_pos = RewTerm(
        func=mdp.joint_position_penalty,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.3,
        }
    )
    hip_pos = RewTerm(
        func=mdp.hip_position_reward,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[HIP_PATTERN]),
        }
    )
    feet_contact_forces = RewTerm(
        func=mdp.contact_forces,
        weight=-0.01,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "threshold": 100.0,
        }
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["Head_.*", ".*_hip", ".*_thigh", ".*_calf"],
            ),
        }
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.06)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-4)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-5e-7)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_PATTERN),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
        }
    )
    lateral_contact = RewTerm(
        func=mdp.lateral_alternating_contact,
        weight=3.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "flight_window": 0.12,  # [CHANGE] suppress reward near KF3/KF7 flight phases
        }
    )
    ipsilateral_sync = RewTerm(
        func=mdp.ipsilateral_sync_penalty,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
        }
    )
    diagonal_contact = RewTerm(
        func=mdp.diagonal_contact_penalty,
        weight=-4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
        }
    )
    lateral_com = RewTerm(
        func=mdp.lateral_com_shift,
        weight=0.0,
        params={
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
        }
    )
    phase_joint_tracking = RewTerm(
        func=mdp.phase_joint_tracking_reward,
        weight=0.8,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "tracking_scale": 1.5,
        }
    )
    same_side_joint_sync = RewTerm(
        func=mdp.same_side_joint_sync_penalty,
        weight=-0.8,
        params={
            "command_name": CMD_NAME,
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        }
    )
    all_feet_airborne = RewTerm(
        func=mdp.all_feet_airborne_reward,
        weight=3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
        }
    )
    partial_flight = RewTerm(
        func=mdp.partial_flight_reward,
        weight=1.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "flight_window": 0.12,
        }
    )
    support_release = RewTerm(
        func=mdp.support_release_reward,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "flight_window": 0.12,
            "min_contact_time": 0.04,
        }
    )
    flight_height = RewTerm(
        func=mdp.flight_height_reward,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "min_height": 0.34,
            "target_height": 0.46,
            "flight_window": 0.12,
            "asset_cfg": SceneEntityCfg("robot"),
        }
    )
    jump_impulse = RewTerm(
        func=mdp.jump_impulse_reward,
        weight=4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
        }
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


@configclass
class LateralEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the lateral alternating jump environment."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        self.decimation = 4
        self.episode_length_s = 24.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class LateralPlayEnvCfg(LateralEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 30
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
