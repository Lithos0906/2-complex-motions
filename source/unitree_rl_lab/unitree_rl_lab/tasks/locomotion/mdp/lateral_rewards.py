from __future__ import annotations

import torch
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.envs import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


"""
Orientation penalties.
"""


def pitch_orientation_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize pitch (fore-aft tilt) only; lateral roll is allowed for CoM shift."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b[:, 0])


def bounded_orientation_l2(
    env: ManagerBasedRLEnv,
    roll_tolerance: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize pitch fully; penalize roll only beyond tolerance (~11°)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    pitch_penalty = torch.square(asset.data.projected_gravity_b[:, 0])
    roll = asset.data.projected_gravity_b[:, 1]
    roll_excess = torch.clamp(torch.abs(roll) - roll_tolerance, min=0.0)
    roll_penalty = torch.square(roll_excess)
    return pitch_penalty + roll_penalty


"""
Joint penalties.
"""


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


"""
Robot.
"""


def lin_vel_z_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward small z-axis velocity using exp kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    vel_z = asset.data.root_lin_vel_b[:, 2]
    return torch.exp(-torch.abs(vel_z))


def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    reward = torch.linalg.norm((asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)


"""
Feet rewards.
"""


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """Reward for feet contact when the command is zero."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def hip_position_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward hip joint deviation close to zero position."""
    asset: Articulation = env.scene[asset_cfg.name]
    hip_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    joint_diff = torch.sum(torch.abs(hip_pos), dim=-1)
    return torch.exp(-joint_diff * 4)


"""
Height rewards.
"""


def base_height_l2_cmd_gate(
    env: ManagerBasedRLEnv,
    target_height: float,
    command_name: str,  # noqa: ARG001 — kept for cfg compatibility
    period: float,  # noqa: ARG001 — kept for cfg compatibility
    stance_threshold: float = 0.5,  # noqa: ARG001 — kept for cfg compatibility
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    # One-sided height penalty: only punish base sinking below target_height.
    # Symmetric base_height_l2 caps the policy at z=target and prevents the
    # airborne phase from emerging — going UP is the goal of the flight phase.
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
        adjusted_target = target_height + torch.mean(sensor.data.ray_hits_w[..., 2], dim=1)
    else:
        adjusted_target = target_height
    deficit = torch.clamp(adjusted_target - asset.data.root_pos_w[:, 2], min=0.0)
    return deficit.pow(2)


# ===========================================================================
# Lateral alternating jump specific rewards (new)
# ===========================================================================

# ---------------------------------------------------------------------------
# Foot index convention (alphabetical body_names order for ".*_foot"):
#   0: FL_foot
#   1: FR_foot
#   2: RL_foot
#   3: RR_foot
#
# Left side  = FL(0) + RL(2)
# Right side = FR(1) + RR(3)
#
# Phase convention (period = CYCLE_TIME):
#   phase 0.0 ~ 0.5 : Part1 — right side swing (FR/RR airborne, FL/RL stance)
#   phase 0.5 ~ 1.0 : Part2 — left side swing  (FL/RL airborne, FR/RR stance)
# ---------------------------------------------------------------------------


def lateral_alternating_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    flight_window: float = 0.12,
) -> torch.Tensor:
    """
    Core reward: enforce alternating left/right contact pattern driven by clock.

    Phase 0.0~0.5 (Part1): left side (FL+RL) stance, right side (FR+RR) swing.
    Phase 0.5~1.0 (Part2): right side (FR+RR) stance, left side (FL+RL) swing.

    Returns 1.0 when contact pattern matches clock, 0.0 otherwise.

    Flight window mask: reward is suppressed near KF3 (phase≈0.40) and KF7
    (phase≈0.90) where all-4-feet airborne is expected. This prevents
    lateral_contact from creating an opportunity-cost penalty that discourages
    the policy from fully leaving the ground during the intended flight phase.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 5.0

    # FL=0, FR=1, RL=2, RR=3
    left_contact  = contact[:, 0] & contact[:, 2]
    right_contact = contact[:, 1] & contact[:, 3]
    left_air      = (~contact[:, 0]) & (~contact[:, 2])
    right_air     = (~contact[:, 1]) & (~contact[:, 3])

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold   # FL/RL stance, FR/RR swing

    correct = (
        (part1  & left_contact & right_air) |
        (~part1 & right_contact & left_air)
    )

    # Suppress lateral_contact reward inside intended flight windows so it
    # does not compete with all_feet_airborne during KF3/KF7.
    # Without this mask, policy sees: stay grounded = +3.0, go airborne = +1.5
    # which locks it into stepping forever and prevents true jumping.
    # KF3 is now at phase=0.43, KF7 at phase=0.93 (symmetric distribution)
    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_flight_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return correct.float() * (~in_flight_window).float() * (cmd_norm > 0.1)


def lateral_com_shift(
    env: ManagerBasedRLEnv,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    Reward the robot for shifting its CoM toward the stance side.

    During Part1 (left stance): projected_gravity_b[:, 1] > 0 (lean left).
    During Part2 (right stance): projected_gravity_b[:, 1] < 0 (lean right).

    Only rewards correct direction; does not penalize the opposite.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity_y = asset.data.projected_gravity_b[:, 1]

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold

    expected_sign = torch.where(part1,
                                torch.ones_like(gravity_y),
                                -torch.ones_like(gravity_y))
    signed_gravity = gravity_y * expected_sign
    # Cap at sin(20°)≈0.34 to avoid rewarding extreme lateral tilt / falling over
    reward = torch.clamp(signed_gravity, min=0.0, max=0.35)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return reward * (cmd_norm > 0.1)


def ipsilateral_sync_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
) -> torch.Tensor:
    """
    Penalize ipsilateral front-rear leg desynchronization.

    FL and RL should always share the same contact state.
    FR and RR should always share the same contact state.

    Returns penalty in [0, 2].
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 5.0

    left_desync  = (contact[:, 0] != contact[:, 2]).float()  # FL != RL
    right_desync = (contact[:, 1] != contact[:, 3]).float()  # FR != RR

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return (left_desync + right_desync) * (cmd_norm > 0.1)


def diagonal_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
) -> torch.Tensor:
    """
    Penalize degenerate contact patterns:
    - Diagonal pairs only grounded (trot: FL+RR or FR+RL)

    Returns 1.0 when a degenerate pattern is detected, 0.0 otherwise.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 5.0

    # FL=0, FR=1, RL=2, RR=3
    diag_1 = contact[:, 0] & contact[:, 3] & (~contact[:, 1]) & (~contact[:, 2])
    diag_2 = contact[:, 1] & contact[:, 2] & (~contact[:, 0]) & (~contact[:, 3])
    penalty = (diag_1 | diag_2).float()
    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return penalty * (cmd_norm > 0.1)


def lateral_feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    target_height: float,
    period: float,
    stance_threshold: float = 0.5,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """
    Reward swing-side feet for clearing a target height.

    Applies separate left/right swing masks according to the lateral clock:
    Phase 0.0~0.5 (Part1): FR+RR are swing feet.
    Phase 0.5~1.0 (Part2): FL+RL are swing feet.

    foot index: FL=0, FR=1, RL=2, RR=3

    Only rewards feet that are actually airborne (net_force_z < 5 N) to prevent
    the robot from learning to tip over as a shortcut.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    feet_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - 0.02

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    foot_in_air = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] < 5.0  # (N, 4)

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = (phase < stance_threshold)  # FR/RR swing in Part1

    # Per-foot swing mask (num_envs, 4)
    swing_mask = torch.zeros(env.num_envs, 4, device=env.device)
    swing_mask[:, 1] = part1.float()         # FR swings in Part1
    swing_mask[:, 3] = part1.float()         # RR swings in Part1
    swing_mask[:, 0] = (~part1).float()      # FL swings in Part2
    swing_mask[:, 2] = (~part1).float()      # RL swings in Part2

    rew_pos = torch.clamp(feet_height, min=0.0, max=target_height)
    reward = torch.sum(rew_pos * swing_mask * foot_in_air.float(), dim=1)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return reward * (cmd_norm > 0.1)


def all_feet_airborne_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float = 1.0,
    flight_window: float = 0.12,
) -> torch.Tensor:
    """
    Reward all four feet being simultaneously airborne.

    By default gates on phase windows near KF3 (0.43) and KF7 (0.93) with
    half-width `flight_window`. Pass `flight_window >= 0.5` to disable the gate
    entirely (useful when AMP enforces the stride pattern and absolute phase
    is no longer pinned by phase-driven rewards).

    Contact threshold 1.0 N (synced with obs.contact_state).
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    all_airborne = (~contact[:, 0]) & (~contact[:, 1]) & (~contact[:, 2]) & (~contact[:, 3])

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    base = all_airborne.float() * (cmd_norm > 0.1).float()

    if flight_window >= 0.5:
        return base

    phase = (env.episode_length_buf * env.step_dt) % period / period
    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)
    return base * in_window.float()


def partial_flight_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    flight_window: float = 0.12,
) -> torch.Tensor:
    """Reward the current support-side pair releasing during the intended flight window."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0

    # FL=0, FR=1, RL=2, RR=3
    left_air = (~contact[:, 0]) & (~contact[:, 2])
    right_air = (~contact[:, 1]) & (~contact[:, 3])

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold
    expected_support_air = torch.where(part1, left_air, right_air)

    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return expected_support_air.float() * in_window.float() * (cmd_norm > 0.1)


def support_release_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    flight_window: float = 0.12,
    min_contact_time: float = 0.04,
) -> torch.Tensor:
    """Reward a support-side pair that was loaded and then releases in the flight window."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    last_contact = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]

    left_released = (~contact[:, 0]) & (~contact[:, 2])
    right_released = (~contact[:, 1]) & (~contact[:, 3])
    left_was_loaded = (last_contact[:, 0] > min_contact_time) & (last_contact[:, 2] > min_contact_time)
    right_was_loaded = (last_contact[:, 1] > min_contact_time) & (last_contact[:, 3] > min_contact_time)

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold
    release = torch.where(part1, left_released & left_was_loaded, right_released & right_was_loaded)

    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return release.float() * in_window.float() * (cmd_norm > 0.1)


def release_takeoff_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    flight_window: float = 0.14,
    min_contact_time: float = 0.04,
    min_upward_vel: float = 0.05,
    target_upward_vel: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward the expected support pair releasing while the body is moving up.

    This is stricter than `jump_impulse_reward`: impulse alone can be collected
    while the feet remain planted. Here the stance-side pair must have been
    loaded recently, must release during the intended flight window, and the
    base must have positive world-z velocity.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    last_contact = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]

    left_released = (~contact[:, 0]) & (~contact[:, 2])
    right_released = (~contact[:, 1]) & (~contact[:, 3])
    left_was_loaded = (last_contact[:, 0] > min_contact_time) & (last_contact[:, 2] > min_contact_time)
    right_was_loaded = (last_contact[:, 1] > min_contact_time) & (last_contact[:, 3] > min_contact_time)

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold
    expected_release = torch.where(part1, left_released & left_was_loaded, right_released & right_was_loaded)

    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)

    air_count = torch.sum(~contact, dim=1)
    enough_air = air_count >= 2
    vel_z = asset.data.root_lin_vel_w[:, 2]
    span = max(float(target_upward_vel - min_upward_vel), 1e-6)
    upward_reward = torch.clamp((vel_z - min_upward_vel) / span, min=0.0, max=1.0)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return (
        expected_release.float()
        * enough_air.float()
        * in_window.float()
        * upward_reward
        * (cmd_norm > 0.1).float()
    )


def support_contact_in_flight_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    flight_window: float = 0.14,
) -> torch.Tensor:
    """Penalize the expected support pair still touching during flight windows.

    This closes the main loophole seen in AMP fine-tuning: the policy collects
    upward impulse while the support feet remain planted, so no real flight
    appears. The penalty is phase-local and only applies near KF3/KF7.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0

    left_contact_count = contact[:, 0].float() + contact[:, 2].float()
    right_contact_count = contact[:, 1].float() + contact[:, 3].float()

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold
    expected_support_contact = torch.where(part1, left_contact_count, right_contact_count) / 2.0

    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return expected_support_contact * in_window.float() * (cmd_norm > 0.1).float()


def flight_height_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    min_height: float = 0.34,
    target_height: float = 0.46,
    flight_window: float = 0.12,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward base height above `min_height`, only when at least one side pair is airborne."""
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0

    air_count = torch.sum(~contact, dim=1)
    pair_or_more_air = air_count >= 2

    phase = (env.episode_length_buf * env.step_dt) % period / period
    dist_kf3 = torch.abs(phase - 0.43)
    dist_kf7 = torch.abs(phase - 0.93)
    in_window = (dist_kf3 < flight_window) | (dist_kf7 < flight_window)

    denom = max(target_height - min_height, 1e-6)
    height_reward = torch.clamp((asset.data.root_pos_w[:, 2] - min_height) / denom, min=0.0, max=1.0)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return height_reward * pair_or_more_air.float() * in_window.float() * (cmd_norm > 0.1)


def jump_impulse_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    stance_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """
    Reward upward body velocity as a proxy for jumping impulse.

    Phase-aware: checks the correct support side per phase.
      Part1 (phase < stance_threshold): FL+RL are support side.
      Part2 (phase >= stance_threshold): FR+RR are support side.

    Changes from original:
      1. Uses root_lin_vel_w[:, 2] (world frame) instead of root_lin_vel_b[:, 2]
         (body frame). During lateral lean, body-z drifts away from world-z,
         so body frame underestimates true upward velocity.
      2. Uses current_contact_time > 0 (recent contact) instead of
         instantaneous net_force > 5N for support detection. The peak push-off
         torque occurs just as the foot is leaving the ground; at that instant
         the contact force may already have dropped below threshold, causing
         the reward to miss the most important part of the impulse.

    Returns upward velocity (capped at 1.0 m/s) when the correct support side
    recently had contact and body is moving upward.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # [CHANGE 1] World-frame upward velocity — unaffected by body lean
    vel_z  = asset.data.root_lin_vel_w[:, 2]
    upward = torch.clamp(vel_z, min=0.0, max=1.0)

    # [CHANGE 2] Recent contact (current_contact_time > 0) instead of
    # instantaneous force threshold, so push-off at lift-off is captured.
    recent_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    # FL=0, FR=1, RL=2, RR=3
    left_recent  = recent_contact[:, 0] & recent_contact[:, 2]   # FL+RL support during Part1
    right_recent = recent_contact[:, 1] & recent_contact[:, 3]   # FR+RR support during Part2

    phase = (env.episode_length_buf * env.step_dt) % period / period
    part1 = phase < stance_threshold

    support_recent = torch.where(part1, left_recent, right_recent)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return upward * support_recent.float() * (cmd_norm > 0.1)


def same_side_joint_sync_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize same-side hip mismatch, with only a light calf-shape penalty."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos

    # Joint order: FL_calf=0, FL_hip=1, FL_thigh=2, FR_calf=3, FR_hip=4,
    # FR_thigh=5, RL_calf=6, RL_hip=7, RL_thigh=8, RR_calf=9, RR_hip=10, RR_thigh=11.
    # Do not force full-leg equality: front/rear thigh defaults differ on Go2.
    # The gait requirement is mainly same-side hip abduction phase coherence.
    left = (
        torch.abs(joint_pos[:, 1] - joint_pos[:, 7])
        + 0.15 * torch.abs(joint_pos[:, 0] - joint_pos[:, 6])
    )
    right = (
        torch.abs(joint_pos[:, 4] - joint_pos[:, 10])
        + 0.15 * torch.abs(joint_pos[:, 3] - joint_pos[:, 9])
    )

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return (left + right) * (cmd_norm > 0.1)


def phase_joint_tracking_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    tracking_scale: float = 4.0,
) -> torch.Tensor:
    """
    Reward joint positions for tracking phase-interpolated reference keyframes.

    Only tracks hip and calf joints (6 joints total):
      Hip  joints: FL_hip(1), FR_hip(4), RL_hip(7), RR_hip(10)
      Calf joints: FL_calf(0), FR_calf(3), RL_calf(6), RR_calf(9)

    Keyframes are linearly interpolated based on current phase.
    Reward = exp(-tracking_scale * mean_squared_error)

    This guides the policy to follow the compress->pushoff->flight sequence
    in the correct temporal order, addressing the limitation of RSI which
    only provides instantaneous pose references without temporal structure.

    Keyframe phases: [0.00, 0.17, 0.33, 0.43, 0.50, 0.67, 0.83, 0.93]
    Must match _KEYFRAME_PHASES in lateral_events.py exactly.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # ------------------------------------------------------------------
    # Reference keyframes: hip and calf values only
    # Layout per keyframe: [FL_hip, FR_hip, RL_hip, RR_hip,
    #                        FL_calf, FR_calf, RL_calf, RR_calf]
    # Hip defaults: FL=+0.1, FR=-0.1, RL=+0.1, RR=-0.1
    # Calf: DEFAULT=-1.5, COMPRESS=-2.0, PUSHOFF=-1.0
    # Hip raise: L_HIP=+0.4 (FL/RL), R_HIP=-0.4 (FR/RR)
    # ------------------------------------------------------------------
    KF_PHASES = torch.tensor(
        [0.00, 0.17, 0.33, 0.43, 0.50, 0.67, 0.83, 0.93],
        device=env.device, dtype=torch.float32,
    )

    # Reference values: shape (8, 8) — 8 keyframes x 8 tracked joints
    # columns: FL_hip, FR_hip, RL_hip, RR_hip, FL_calf, FR_calf, RL_calf, RR_calf
    KF_REFS = torch.tensor([
        # KF0: L support start — L hip raise, R default, calf all default
        [ 0.4, -0.1,  0.4, -0.1,  -1.5, -1.5, -1.5, -1.5],
        # KF1: L support compress — L hip raise, calf compress
        [ 0.4, -0.1,  0.4, -0.1,  -2.0, -1.5, -2.0, -1.5],
        # KF2: L support pushoff — L hip raise, calf extend
        [ 0.4, -0.1,  0.4, -0.1,  -1.0, -1.5, -1.0, -1.5],
        # KF3: flight 1 — all default
        [ 0.1, -0.1,  0.1, -0.1,  -1.5, -1.5, -1.5, -1.5],
        # KF4: R support start — R hip raise, L default, calf all default
        [ 0.1, -0.4,  0.1, -0.4,  -1.5, -1.5, -1.5, -1.5],
        # KF5: R support compress — R hip raise, calf compress
        [ 0.1, -0.4,  0.1, -0.4,  -1.5, -2.0, -1.5, -2.0],
        # KF6: R support pushoff — R hip raise, calf extend
        [ 0.1, -0.4,  0.1, -0.4,  -1.5, -1.0, -1.5, -1.0],
        # KF7: flight 2 — all default
        [ 0.1, -0.1,  0.1, -0.1,  -1.5, -1.5, -1.5, -1.5],
    ], device=env.device, dtype=torch.float32)  # shape (8, 8)

    # ------------------------------------------------------------------
    # Compute current phase and interpolate reference
    # ------------------------------------------------------------------
    phase = (env.episode_length_buf * env.step_dt) % period / period  # (N,)

    # Find surrounding keyframes for linear interpolation
    # Wrap-around: after KF7, next is KF0 (phase + 1.0)
    kf_phases_ext = torch.cat([KF_PHASES, KF_PHASES[:1] + 1.0])  # (9,)
    kf_refs_ext   = torch.cat([KF_REFS,   KF_REFS[:1]],    dim=0)  # (9, 8)

    # For each env, find which segment the current phase falls in
    phase_exp = phase.unsqueeze(1)  # (N, 1)
    # Find index of last keyframe whose phase <= current phase
    mask = (KF_PHASES.unsqueeze(0) <= phase_exp)  # (N, 8)
    idx_lo = mask.sum(dim=1) - 1  # (N,) index of lower keyframe
    idx_lo = idx_lo.clamp(0, 7)
    idx_hi = (idx_lo + 1) % 8

    phase_lo = KF_PHASES[idx_lo]  # (N,)
    phase_hi = torch.where(idx_hi == 0,
                           KF_PHASES[0] + 1.0,
                           KF_PHASES[idx_hi])  # (N,)

    # Linear interpolation weight
    denom = (phase_hi - phase_lo).clamp(min=1e-6)
    t = ((phase - phase_lo) / denom).clamp(0.0, 1.0)  # (N,)

    ref_lo = KF_REFS[idx_lo]  # (N, 8)
    ref_hi = KF_REFS[idx_hi]  # (N, 8)
    target = ref_lo + t.unsqueeze(1) * (ref_hi - ref_lo)  # (N, 8)

    # ------------------------------------------------------------------
    # Extract current joint positions for tracked joints
    # Joint indices (alphabetical): FL_calf=0, FL_hip=1, FR_calf=3, FR_hip=4,
    #                                RL_calf=6, RL_hip=7, RR_calf=9, RR_hip=10
    # Reorder to match KF_REFS columns:
    # [FL_hip(1), FR_hip(4), RL_hip(7), RR_hip(10), FL_calf(0), FR_calf(3), RL_calf(6), RR_calf(9)]
    # ------------------------------------------------------------------
    joint_pos = asset.data.joint_pos  # (N, 12)
    tracked = torch.stack([
        joint_pos[:, 1],   # FL_hip
        joint_pos[:, 4],   # FR_hip
        joint_pos[:, 7],   # RL_hip
        joint_pos[:, 10],  # RR_hip
        joint_pos[:, 0],   # FL_calf
        joint_pos[:, 3],   # FR_calf
        joint_pos[:, 6],   # RL_calf
        joint_pos[:, 9],   # RR_calf
    ], dim=1)  # (N, 8)

    # ------------------------------------------------------------------
    # Tracking reward: exp(-scale * MSE)
    # ------------------------------------------------------------------
    mse = torch.mean((tracked - target) ** 2, dim=1)  # (N,)
    reward = torch.exp(-tracking_scale * mse)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return reward * (cmd_norm > 0.1)


def airborne_height_bonus(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    target_height: float = 0.50,
    min_height: float = 0.40,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Continuous height bonus while ALL FOUR feet are simultaneously airborne.

    value = clamp((base_z - min_height) / (target_height - min_height), 0, 1)
            * I[all_feet_airborne] * I[cmd_norm > 0.1]

    Why a separate term: `all_feet_airborne_reward` is binary (0/1), giving a
    tiny gradient that PPO struggles to climb when starting from never-flying.
    This term turns "go higher while airborne" into a continuous signal so
    every micro-improvement in jump height yields proportionally more reward.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    all_airborne = (~contact[:, 0]) & (~contact[:, 1]) & (~contact[:, 2]) & (~contact[:, 3])

    asset: RigidObject = env.scene[asset_cfg.name]
    base_z = asset.data.root_pos_w[:, 2]
    span = max(float(target_height - min_height), 1e-6)
    height_bonus = torch.clamp((base_z - min_height) / span, 0.0, 1.0)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return all_airborne.float() * height_bonus * (cmd_norm > 0.1).float()


def low_airborne_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    min_safe_z: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalty for the "leg-tuck cheat": all 4 feet contactless while base is
    sunk below `min_safe_z` (i.e. the policy lifted its feet by retracting the
    legs upward rather than pushing the body up).

    Returns 1.0 per env in cheat state, 0 otherwise. Use a NEGATIVE weight in
    the RewardManager to penalize.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    all_airborne = (~contact[:, 0]) & (~contact[:, 1]) & (~contact[:, 2]) & (~contact[:, 3])
    asset: RigidObject = env.scene[asset_cfg.name]
    base_z = asset.data.root_pos_w[:, 2]
    return (all_airborne & (base_z < min_safe_z)).float()
