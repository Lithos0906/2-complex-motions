"""Compute the 30-dim AMP observation from an IsaacLab articulation + contact sensor.

Layout (matches expert JSON exported by `record_lateral_amp.py`):
    [joint_pos(12, leg-major), root_lin_vel_b(3), root_ang_vel_b(3),
     joint_vel(12, leg-major)]

The discriminator sees concat([s_t, s_{t+1}]), so input_dim = 2 * AMP_OBS_DIM.

Important: first-stage lateral data does not contain real flight. Therefore AMP
must not observe foot contact or base height, otherwise it learns "expert style"
as a grounded gait and pulls the policy away from task-reward-driven flight.
Flight is handled by explicit task rewards.

We use base-frame root velocities so the discriminator is yaw-invariant.
"""

from __future__ import annotations

import torch


# Leg-major joint order: [FL, FR, RL, RR] x [hip, thigh, calf]
AMP_JOINT_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)

AMP_OBS_DIM = 12 + 3 + 3 + 12  # = 30


class AmpObsExtractor:
    """Caches a joint permutation tensor.

    `target_device` is where the returned AMP obs should end up (discriminator
    device). The permutation tensor itself must live on the robot data's device,
    so we keep both and `.to()` only when they differ.
    """

    def __init__(self, robot, contact_sensor, target_device: str | torch.device):
        # Joint permutation.
        joint_names = list(robot.data.joint_names)
        missing = [n for n in AMP_JOINT_ORDER if n not in joint_names]
        if missing:
            raise RuntimeError(
                f"Robot is missing AMP joints {missing}; available: {joint_names}"
            )
        perm = [joint_names.index(n) for n in AMP_JOINT_ORDER]
        robot_device = robot.data.joint_pos.device
        self.perm = torch.tensor(perm, dtype=torch.long, device=robot_device)
        self.robot = robot

        self.target_device = torch.device(target_device)
        self._needs_move = self.target_device != robot_device

    def __call__(self) -> torch.Tensor:
        d = self.robot.data
        jp = d.joint_pos[:, self.perm]
        jv = d.joint_vel[:, self.perm]
        out = torch.cat([jp, d.root_lin_vel_b, d.root_ang_vel_b, jv], dim=-1)
        if self._needs_move:
            out = out.to(self.target_device)
        return out
