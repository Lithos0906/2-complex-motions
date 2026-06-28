"""Lateral-AMP env for stage-1 expert data.

The recorded stage-1 policy has same-side rhythm but no true flight. Therefore
AMP is used only as a weak joint/velocity style prior; same-side contact and
flight are still driven by task rewards.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .lateral_env_cfg import (
    CMD_NAME,
    CYCLE_TIME,
    FOOT_PATTERN,
    LateralEnvCfg,
    LateralPlayEnvCfg,
    RewardsCfg,
)


# Explicit side-lean is disabled; it previously distorted the body posture.
_PHASE_REWARDS_TO_DISABLE = (
    "lateral_com",
)


@configclass
class LateralAmpRewardsCfg(RewardsCfg):
    """Task reward shape when AMP data is grounded stage-1 behavior."""

    # Continuous "go higher while truly airborne" term — primary flight driver.
    airborne_height_bonus = RewTerm(
        func=mdp.airborne_height_bonus,
        weight=4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "target_height": 0.55,
            "min_height": 0.38,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Anti-cheat: penalize "leg-tuck airborne" where contact=0 but body sunk.
    low_airborne_penalty = RewTerm(
        func=mdp.low_airborne_penalty,
        weight=-8.0,  # -8.0 -> 0.0
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "min_safe_z": 0.35,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    release_takeoff = RewTerm(
        func=mdp.release_takeoff_reward,
        weight=16.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "flight_window": 0.14,
            "min_contact_time": 0.04,
            "min_upward_vel": 0.0,
            "target_upward_vel": 0.22,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    support_contact_in_flight = RewTerm(
        func=mdp.support_contact_in_flight_penalty,
        weight=-8.0,  # -8.0 -> 0.0
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_PATTERN),
            "command_name": CMD_NAME,
            "period": CYCLE_TIME,
            "stance_threshold": 0.5,
            "flight_window": 0.14,
        },
    )

    def __post_init__(self):
        # Zero out phase-driven rewards (RewardManager skips weight==0 terms).
        for name in _PHASE_REWARDS_TO_DISABLE:
            term = getattr(self, name, None)
            if term is not None:
                term.weight = 0.0

        # Keep same-side structure as a task objective. AMP alone is not enough
        # because the discriminator no longer observes foot contact.
        self.lateral_contact.weight = 2.6
        self.ipsilateral_sync.weight = -3.0
        self.diagonal_contact.weight = -4.0
        self.same_side_joint_sync.weight = -0.15
        self.phase_joint_tracking.weight = 0.2
        self.phase_joint_tracking.params["tracking_scale"] = 1.5

        # Flight is task-reward driven. Use the intended KF3/KF7 windows instead
        # of rewarding random all-feet-airborne behavior at arbitrary phase.
        self.all_feet_airborne.weight = 14.0
        self.partial_flight.weight = 7.0
        self.support_release.weight = 16.0
        self.flight_height.weight = 7.0
        self.jump_impulse.weight = 0.5
        self.airborne_height_bonus.weight = 14.0
        for term in (self.all_feet_airborne, self.partial_flight, self.support_release, self.flight_height):
            if "flight_window" in term.params:
                term.params["flight_window"] = 0.14

        # Avoid foot-lift shortcuts and excessive smoothness penalties while
        # still keeping the policy deployable.
        self.feet_clearance.weight = 0.4
        self.joint_pos.weight = -0.18
        self.action_rate.weight = -0.025
        self.joint_torques.weight = -6e-5
        self.joint_acc.weight = -2e-7
        self.base_height_squat.weight = -0.2
        self.orientation.weight = -0.6
        self.base_angular_velocity.weight = -0.08


@configclass
class LateralAmpEnvCfg(LateralEnvCfg):
    """Lateral env wired for AMP-driven gait imitation."""

    rewards: LateralAmpRewardsCfg = LateralAmpRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Light air-init RSI: KF3/KF7 reset samples are lifted slightly above
        # default height. This seeds the state distribution without making the
        # policy rely on unrealistic high-air resets.
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_robot_rsi,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "position_noise": 0.05,
                "velocity_noise": 0.1,
                "period": CYCLE_TIME,
                "flight_lift_height": 0.12,  # 0.12 -> 0.0
                "flight_descent_vel": 0.0,
            },
        )


@configclass
class LateralAmpPlayEnvCfg(LateralAmpEnvCfg):
    """Play config: smaller scene + full command range."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
