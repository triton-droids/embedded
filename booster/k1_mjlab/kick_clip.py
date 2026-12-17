"""One retargeted kick clip, ready for the gated env (kick.py).

A clip (.pt from ~/UCSD/droid/models, see motion.py for the format) holds the
K1's joints and bodies per frame, at 50 fps, in the clip's own world frame. It
has no ball: the retargeting only saw a person's body. So the clip itself
tells us where the ball must be: in front of the striking foot at the frame
where that foot moves fastest (the strike). ``ball_offset_b`` is that point
relative to the clip's first root pose, in its heading frame (yaw only); the
env puts the ball at the same offset from the robot when a kick starts.

Everything here is reordered by name into the running robot's joint and body
order, so a clip made from another model fails loudly.
"""

from __future__ import annotations

from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from k1_mjlab.ball import BALL_RADIUS

STRIKE_FOOT_BODY = {"R": "right_ankle_roll_link", "L": "left_ankle_roll_link"}
STRIKE_LEG_JOINTS = {
    side: tuple(f"{name}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll"))
    for side, name in (("R", "right"), ("L", "left"))
}
STRIKE_LEG_BODIES = {
    side: tuple(f"{name}_{b}_link" for b in ("hip_roll", "knee_pitch", "ankle_roll"))
    for side, name in (("R", "right"), ("L", "left"))
}
# From the ankle body origin to the toe, along the foot (robot.py: the sole
# box is centred 0.026 m ahead of the ankle and 0.09 m half-long).
ANKLE_TO_TOE = 0.116


class KickClip:
    def __init__(
        self,
        path: str | Path,
        joint_names: list[str],
        body_names: list[str],
        tracked_bodies: tuple[str, ...],
        device: str,
    ):
        data = torch.load(path, map_location="cpu", weights_only=False)
        if data["fps"] != 50:
            raise ValueError(f"{path}: {data['fps']} fps, the policy runs at 50")
        joints = [data["joint_names"].index(n) for n in joint_names]
        bodies = [data["body_names"].index(n) for n in tracked_bodies]
        self.path = Path(path)
        self.meta = data["meta"]
        self.foot = self.meta["foot"]
        self.num_frames = data["joint_pos"].shape[0]
        self.tracked_bodies = tracked_bodies
        if tracked_bodies[0] != "trunk":
            raise ValueError("the first tracked body must be the root")

        def to(x):
            return x.to(device=device, dtype=torch.float32)

        # (T, J) in the robot's joint order; (T, B, .) in tracked_bodies order.
        self.joint_pos = to(data["joint_pos"][:, joints])
        self.joint_vel = to(data["joint_vel"][:, joints])
        self.body_pos_w = to(data["body_pos_w"][:, bodies])
        self.body_quat_w = to(data["body_quat_w"][:, bodies])
        self.body_lin_vel_w = to(data["body_lin_vel_w"][:, bodies])
        self.body_ang_vel_w = to(data["body_ang_vel_w"][:, bodies])

        # Indices the rewards use.
        self.strike_joint_ids = torch.tensor(
            [joint_names.index(n) for n in STRIKE_LEG_JOINTS[self.foot]], device=device
        )
        self.strike_body_ids = torch.tensor(
            [tracked_bodies.index(n) for n in STRIKE_LEG_BODIES[self.foot]], device=device
        )
        self.feet_body_ids = torch.tensor(
            [tracked_bodies.index(n) for n in STRIKE_FOOT_BODY.values()], device=device
        )

        # The strike and the ball, from the full clip (all bodies).
        foot = data["body_names"].index(STRIKE_FOOT_BODY[self.foot])
        root = data["body_names"].index("trunk")
        speed = data["body_lin_vel_w"][:, foot, :2].norm(dim=-1)
        self.strike_frame = int(speed.argmax())
        yaw0 = yaw_quat(data["body_quat_w"][0, root])
        root0 = data["body_pos_w"][0, root]
        t = self.strike_frame
        toe = data["body_pos_w"][t, foot] + quat_apply(
            data["body_quat_w"][t, foot], torch.tensor([ANKLE_TO_TOE, 0.0, 0.0])
        )
        direction = data["body_lin_vel_w"][t, foot].clone()
        direction[2] = 0.0
        direction = direction / direction.norm()
        # The toe sinks half a radius into the ball at the strike's peak.
        ball = toe + direction * (0.5 * BALL_RADIUS)
        self.ball_pos_w = to(ball)  # in the clip's world frame
        self.ball_offset_b = to(quat_apply_inverse(yaw0, ball - root0)[:2])
        # The kick's direction (paper: the skill's nominal bearing beta), in
        # the clip's heading frame.
        heading = quat_apply_inverse(yaw0, direction)
        self.bearing = float(torch.atan2(heading[1], heading[0]))
        # The same direction in the clip's world frame (bearing plus the
        # clip's own starting heading): what align_quat turns into the world.
        self.bearing_w = float(torch.atan2(direction[1], direction[0]))

    def frame(self, t: torch.Tensor) -> torch.Tensor:
        """Clamp frame indices to the clip (the last frame repeats)."""
        return t.clamp(0, self.num_frames - 1)
