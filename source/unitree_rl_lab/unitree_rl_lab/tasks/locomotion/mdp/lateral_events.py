from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# ---------------------------------------------------------------------------
# Reference keyframes for lateral alternating jump (RSI)
#
# CYCLE_TIME = 1.0s, policy step_dt = 0.02s => 50 policy steps per cycle
#
# 8 keyframes, symmetric:
#
#   KF0 (phase=0.00): Part1 start    — L support, L hip raise, calf default
#   KF1 (phase=0.17): Part1 compress — L support, L hip raise, calf compress
#   KF2 (phase=0.33): Part1 push-off — L support, L hip raise, calf extend
#   KF3 (phase=0.43): Flight 1       — all joints default (airborne)
#   KF4 (phase=0.50): Part2 start    — R support, R hip raise, calf default
#   KF5 (phase=0.67): Part2 compress — R support, R hip raise, calf compress
#   KF6 (phase=0.83): Part2 push-off — R support, R hip raise, calf extend
#   KF7 (phase=0.93): Flight 2       — all joints default (airborne)
#
# Hip raise convention (verified from MuJoCo):
#   L side raise: FL_hip -> +0.4, RL_hip -> +0.4  (counter-clockwise)
#   R side raise: FR_hip -> -0.4, RR_hip -> -0.4  (clockwise)
#
# Key insight: it is the SUPPORT side hip that raises (not the swing side).
# This shifts body weight onto the support side for stable push-off.
#
# Calf convention:
#   CALF_DEFAULT  = -1.5  (normal standing)
#   CALF_COMPRESS = -2.0  (bend more for load/squat phase)
#   CALF_PUSHOFF  = -1.0  (extend for launch phase)
#
# Tensor index layout (alphabetical joint name sort for Go2):
#   0: FL_calf_joint
#   1: FL_hip_joint
#   2: FL_thigh_joint
#   3: FR_calf_joint
#   4: FR_hip_joint
#   5: FR_thigh_joint
#   6: RL_calf_joint
#   7: RL_hip_joint
#   8: RL_thigh_joint
#   9: RR_calf_joint
#  10: RR_hip_joint
#  11: RR_thigh_joint
# ---------------------------------------------------------------------------

# Keyframe phases — must match _build_keyframes order exactly
_KEYFRAME_PHASES = [0.00, 0.17, 0.33, 0.43, 0.50, 0.67, 0.83, 0.93]


def _build_keyframes(device: torch.device) -> torch.Tensor:
    """
    Build 8 reference keyframe tensors for the lateral alternating jump.
    Each keyframe is a (12,) tensor of joint positions.
    Returns a (8, 12) tensor.
    """
    # Default standing pose
    D = {
        "fl_calf": -1.5, "fl_hip":  0.1, "fl_thigh": 0.8,
        "fr_calf": -1.5, "fr_hip": -0.1, "fr_thigh": 0.8,
        "rl_calf": -1.5, "rl_hip":  0.1, "rl_thigh": 1.0,
        "rr_calf": -1.5, "rr_hip": -0.1, "rr_thigh": 1.0,
    }

    def make(fl_calf, fl_hip, fl_thigh,
             fr_calf, fr_hip, fr_thigh,
             rl_calf, rl_hip, rl_thigh,
             rr_calf, rr_hip, rr_thigh):
        return torch.tensor([
            fl_calf, fl_hip, fl_thigh,
            fr_calf, fr_hip, fr_thigh,
            rl_calf, rl_hip, rl_thigh,
            rr_calf, rr_hip, rr_thigh,
        ], dtype=torch.float32, device=device)

    # Hip raise values — SUPPORT side raises
    L_HIP_RAISE = +0.4   # FL/RL counter-clockwise raise (left support)
    R_HIP_RAISE = -0.4   # FR/RR clockwise raise (right support)

    # Calf values
    CALF_DEFAULT  = -1.5
    CALF_COMPRESS = -2.0   # squat/load phase
    CALF_PUSHOFF  = -1.0   # launch/extend phase

    def default():
        return make(
            fl_calf=CALF_DEFAULT, fl_hip=D["fl_hip"], fl_thigh=D["fl_thigh"],
            fr_calf=CALF_DEFAULT, fr_hip=D["fr_hip"], fr_thigh=D["fr_thigh"],
            rl_calf=CALF_DEFAULT, rl_hip=D["rl_hip"], rl_thigh=D["rl_thigh"],
            rr_calf=CALF_DEFAULT, rr_hip=D["rr_hip"], rr_thigh=D["rr_thigh"],
        )

    keyframes = torch.stack([

        # ---------------------------------------------------------------
        # Part1: LEFT side support
        # L hip raises to shift weight onto left side for push-off
        # ---------------------------------------------------------------

        # KF0 (phase=0.00): Part1 start
        # L support: hip raise, calf default
        # R swing:   all default
        make(
            fl_calf=CALF_DEFAULT, fl_hip=L_HIP_RAISE,   fl_thigh=D["fl_thigh"],
            fr_calf=CALF_DEFAULT, fr_hip=D["fr_hip"],    fr_thigh=D["fr_thigh"],
            rl_calf=CALF_DEFAULT, rl_hip=L_HIP_RAISE,   rl_thigh=D["rl_thigh"],
            rr_calf=CALF_DEFAULT, rr_hip=D["rr_hip"],   rr_thigh=D["rr_thigh"],
        ),

        # KF1 (phase=0.20): Part1 compress
        # L support: hip raise (same), calf compress
        # R swing:   all default
        make(
            fl_calf=CALF_COMPRESS, fl_hip=L_HIP_RAISE,  fl_thigh=D["fl_thigh"],
            fr_calf=CALF_DEFAULT,  fr_hip=D["fr_hip"],  fr_thigh=D["fr_thigh"],
            rl_calf=CALF_COMPRESS, rl_hip=L_HIP_RAISE,  rl_thigh=D["rl_thigh"],
            rr_calf=CALF_DEFAULT,  rr_hip=D["rr_hip"],  rr_thigh=D["rr_thigh"],
        ),

        # KF2 (phase=0.35): Part1 push-off
        # L support: hip raise (same), calf extend
        # R swing:   all default
        make(
            fl_calf=CALF_PUSHOFF, fl_hip=L_HIP_RAISE,   fl_thigh=D["fl_thigh"],
            fr_calf=CALF_DEFAULT, fr_hip=D["fr_hip"],   fr_thigh=D["fr_thigh"],
            rl_calf=CALF_PUSHOFF, rl_hip=L_HIP_RAISE,   rl_thigh=D["rl_thigh"],
            rr_calf=CALF_DEFAULT, rr_hip=D["rr_hip"],   rr_thigh=D["rr_thigh"],
        ),

        # KF3 (phase=0.50): Flight 1 — all 4 feet airborne
        # All joints return to default
        default(),

        # ---------------------------------------------------------------
        # Part2: RIGHT side support
        # R hip raises to shift weight onto right side for push-off
        # ---------------------------------------------------------------

        # KF4 (phase=0.57): Part2 start
        # R support: hip raise, calf default
        # L swing:   all default
        make(
            fl_calf=CALF_DEFAULT, fl_hip=D["fl_hip"],   fl_thigh=D["fl_thigh"],
            fr_calf=CALF_DEFAULT, fr_hip=R_HIP_RAISE,   fr_thigh=D["fr_thigh"],
            rl_calf=CALF_DEFAULT, rl_hip=D["rl_hip"],   rl_thigh=D["rl_thigh"],
            rr_calf=CALF_DEFAULT, rr_hip=R_HIP_RAISE,   rr_thigh=D["rr_thigh"],
        ),

        # KF5 (phase=0.71): Part2 compress
        # R support: hip raise (same), calf compress
        # L swing:   all default
        make(
            fl_calf=CALF_DEFAULT,  fl_hip=D["fl_hip"],  fl_thigh=D["fl_thigh"],
            fr_calf=CALF_COMPRESS, fr_hip=R_HIP_RAISE,  fr_thigh=D["fr_thigh"],
            rl_calf=CALF_DEFAULT,  rl_hip=D["rl_hip"],  rl_thigh=D["rl_thigh"],
            rr_calf=CALF_COMPRESS, rr_hip=R_HIP_RAISE,  rr_thigh=D["rr_thigh"],
        ),

        # KF6 (phase=0.86): Part2 push-off
        # R support: hip raise (same), calf extend
        # L swing:   all default
        make(
            fl_calf=CALF_DEFAULT, fl_hip=D["fl_hip"],   fl_thigh=D["fl_thigh"],
            fr_calf=CALF_PUSHOFF, fr_hip=R_HIP_RAISE,   fr_thigh=D["fr_thigh"],
            rl_calf=CALF_DEFAULT, rl_hip=D["rl_hip"],   rl_thigh=D["rl_thigh"],
            rr_calf=CALF_PUSHOFF, rr_hip=R_HIP_RAISE,   rr_thigh=D["rr_thigh"],
        ),

        # KF7 (phase=0.93): Flight 2 — all 4 feet airborne
        # All joints return to default
        default(),

    ], dim=0)  # shape: (8, 12)

    return keyframes


def reset_robot_rsi(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    position_noise: float = 0.05,
    velocity_noise: float = 0.1,
    period: float = 1.0,
    flight_lift_height: float = 0.40,
    flight_descent_vel: float = 0.0,
) -> None:
    """
    Reference State Initialization (RSI) for lateral alternating jump.

    On each episode reset, randomly selects one of the 8 reference keyframes
    and initializes the robot joint positions to that keyframe (plus small noise).
    episode_length_buf is synced to the selected keyframe's phase so that
    reward functions see a consistent phase-pose relationship from step 0.

    For KF3 (phase=0.43) and KF7 (phase=0.93) — the intended flight keyframes —
    the base is additionally lifted by `flight_lift_height` and given a downward
    `flight_descent_vel`. This places the robot physically in mid-air at the
    correct phase, providing the policy with positive samples of the
    "all 4 feet airborne" state that it would otherwise never explore.

    Args:
        env: The RL environment.
        env_ids: Indices of environments to reset.
        asset_cfg: Scene entity config for the robot.
        position_noise: Std dev of Gaussian noise added to joint positions (rad).
        velocity_noise: Std dev of Gaussian noise added to joint velocities (rad/s).
        period: Gait cycle time in seconds (must match CYCLE_TIME in env cfg).
        flight_lift_height: Extra z added on top of standing height for KF3/KF7 (m).
        flight_descent_vel: Vertical velocity for KF3/KF7 air init (m/s, negative=down).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    assert asset.num_joints == 12, f"Expected 12 joints for Go2, got {asset.num_joints}"

    if not hasattr(env, "_rsi_keyframes") or env._rsi_keyframes is None:
        env._rsi_keyframes = _build_keyframes(env.device)

    keyframes = env._rsi_keyframes
    num_reset = len(env_ids)

    kf_indices = torch.randint(0, 8, (num_reset,), device=env.device)
    selected_poses = keyframes[kf_indices]

    noise = torch.randn_like(selected_poses) * position_noise
    joint_pos = selected_poses + noise

    joint_pos = joint_pos.clamp(
        asset.data.soft_joint_pos_limits[env_ids, :, 0],
        asset.data.soft_joint_pos_limits[env_ids, :, 1],
    )

    joint_vel = torch.randn(num_reset, asset.num_joints, device=env.device) * velocity_noise

    asset.write_joint_position_to_sim(joint_pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim(joint_vel, env_ids=env_ids)

    # Air-init for the two flight keyframes (KF3 @ phase=0.43, KF7 @ phase=0.93).
    # Use default_root_state + env_origins directly (no dependency on whether
    # reset_base's writes have refreshed asset.data.root_pos_w).
    flight_mask = (kf_indices == 3) | (kf_indices == 7)
    if bool(flight_mask.any()):
        flight_local_ids = torch.nonzero(flight_mask, as_tuple=False).squeeze(-1)
        flight_env_ids = env_ids[flight_local_ids]

        default_state = asset.data.default_root_state[flight_env_ids].clone()
        default_state[:, :3] = default_state[:, :3] + env.scene.env_origins[flight_env_ids]
        default_state[:, 2] = default_state[:, 2] + flight_lift_height

        new_pose = default_state[:, :7]
        new_vel = torch.zeros(len(flight_env_ids), 6, device=env.device)
        new_vel[:, 2] = flight_descent_vel

        asset.write_root_pose_to_sim(new_pose, env_ids=flight_env_ids)
        asset.write_root_velocity_to_sim(new_vel, env_ids=flight_env_ids)

        # Diagnostic: log air-init count once at first reset (printed before training)
        if not hasattr(env, "_air_init_logged"):
            env._air_init_logged = True
            print(f"[RSI air-init] First reset: {len(flight_env_ids)} envs lifted "
                  f"(KF3/KF7 of {num_reset}); lift={flight_lift_height}m, "
                  f"vz={flight_descent_vel}m/s")

    # Sync episode_length_buf to selected keyframe phase
    keyframe_phases = torch.tensor(
        _KEYFRAME_PHASES,
        device=env.device,
        dtype=torch.float32,
    )

    phase_steps = torch.round(
        keyframe_phases[kf_indices] * period / env.step_dt
    ).long()

    env.episode_length_buf[env_ids] = phase_steps
