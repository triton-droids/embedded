"""The ball: a free sphere next to the robot, one per env.

Size. RoboCup Humanoid League rules (2024 and 2025, Law 2) ask for a "FIFA
size 1" ball in KidSize (robots 40-100 cm tall, the K1 is ~0.95 m) and give no
numbers. Size 1 is 46-51 cm around, so the radius is 7.3-8.1 cm; we take
0.077 m. Its mass is only quoted by retailers (195-205 g, one source; the 2015
rules said "about 150 g"), so 0.2 kg is a nominal value that training should
randomize.

Where it is:
  kick mode  in front of the robot at an offset given in the robot's heading
             frame (yaw only), plus up to 10 cm of noise (the paper's
             training range). The offset comes from the kick clip: where its
             striking foot hits the ball (kick_clip.py).
  loco mode  parked far away (PARK_DISTANCE m ahead of the env origin), so it
             never meets a walking robot.

The ball is placed by TaskModeCommand (kick.py), not by a reset event: mjlab
resets events before commands, so only the command knows the episode's mode
and where the robot was just put.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch
from k1_contract import DECIMATION
from mjlab.entity import EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply, yaw_quat

from k1_mjlab.robot import TRUNK

if TYPE_CHECKING:
    from mjlab.entity import Entity

BALL = "ball"
BALL_RADIUS = 0.077  # m, FIFA size 1 (46-51 cm around)
BALL_MASS = 0.2  # kg, nominal
# Sliding, torsional (m) and rolling (m) friction. condim 6 turns on the
# rolling friction; without it a sphere on a plane rolls for ever. Rolling
# 0.003 m is a resistance of 0.003 / 0.077 = 4% of the weight: a ball kicked
# at 2 m/s rolls a few metres. Not measured; to be randomized.
BALL_FRICTION = (0.6, 0.005, 0.003)

BALL_OFFSET_NOISE = 0.10  # m, uniform in x and y (paper Sec. IV-C)
PARK_DISTANCE = 100.0  # m; a walk episode covers at most 20 m

BALL_CONTACT_SENSOR = "ball_robot_contact"


def ball_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    # Parked by default: mujoco's reset puts a free body back where the model
    # has it, which must not be under the robot.
    body = spec.worldbody.add_body(name=BALL, pos=(PARK_DISTANCE, 0.0, BALL_RADIUS))
    body.add_freejoint(name=f"{BALL}_joint")
    body.add_geom(
        name=f"{BALL}_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(BALL_RADIUS, 0.0, 0.0),
        mass=BALL_MASS,
        condim=6,
        friction=BALL_FRICTION,
        rgba=(1.0, 0.55, 0.1, 1.0),
    )
    return spec


def ball_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=ball_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(PARK_DISTANCE, 0.0, BALL_RADIUS)),
    )


def ball_contact_sensor() -> ContactSensorCfg:
    """Ball against any robot body (the subtree under the trunk). The force of
    every physics substep is kept, so a touch that ends within one policy step
    (10 substeps) is still seen."""
    return ContactSensorCfg(
        name=BALL_CONTACT_SENSOR,
        primary=ContactMatch(mode="body", pattern=BALL, entity=BALL),
        secondary=ContactMatch(mode="subtree", pattern=TRUNK, entity="robot"),
        fields=("found", "force"),
        reduce="netforce",
        history_length=DECIMATION,
    )


def kick_ball_position(
    root: torch.Tensor, offset_b: torch.Tensor, origin: torch.Tensor, noise: float
) -> torch.Tensor:
    """Where a kick's ball goes: ``offset_b`` (N, 2, heading frame) from the
    robot's root pose ``root`` (N, 7, qpos layout), plus uniform noise in
    [-noise, noise] in x and y, resting on the floor at ``origin``'s height."""
    n, dev = len(root), root.device
    offset = torch.zeros(n, 3, device=dev)
    offset[:, :2] = offset_b
    if noise > 0.0:
        offset[:, :2] += torch.empty(n, 2, device=dev).uniform_(-noise, noise)
    pos = root[:, :3] + quat_apply(yaw_quat(root[:, 3:7]), offset)
    pos[:, 2] = origin[:, 2] + BALL_RADIUS
    return pos


def place_ball(
    ball: Entity,
    robot: Entity,
    env_ids: torch.Tensor,
    is_kick: torch.Tensor,
    offset_b: torch.Tensor,
    env_origins: torch.Tensor,
    noise: float = BALL_OFFSET_NOISE,
) -> None:
    """Put the ball at rest: in front of the robot for kick envs, parked for
    the others. ``is_kick`` and ``offset_b`` (N, 2) are for ``env_ids``.

    Reads the robot's root from qpos, not from xpos: in a reset the robot was
    just written to qpos and forward kinematics has not run yet.
    """
    n = len(env_ids)
    dev = env_ids.device
    root = robot.data.data.qpos[env_ids][:, robot.data.indexing.free_joint_q_adr]
    origin = env_origins[env_ids]
    # No noise draw when all walk (RNG parity with the walk env).
    kick_pos = kick_ball_position(root, offset_b, origin, noise if bool(is_kick.any()) else 0.0)
    park_pos = origin.clone()
    park_pos[:, 0] += PARK_DISTANCE
    pos = torch.where(is_kick.unsqueeze(1), kick_pos, park_pos)
    pos[:, 2] = origin[:, 2] + BALL_RADIUS

    state = torch.zeros(n, 13, device=dev)
    state[:, :3] = pos
    state[:, 3] = 1.0  # identity quaternion (w, x, y, z); velocities 0
    ball.write_root_state_to_sim(state, env_ids)
