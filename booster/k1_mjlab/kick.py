"""Task mode, the kick clip it plays, and the kick observations it gates
(arXiv 2609.38852's design).

Every env is in one mode: walk (loco) or kick. The mode decides two things:

1. Observations. The kick observations exist in every step and keep their
   width, but are multiplied by ``is_kick``: in loco mode they are exactly 0.
   The walk observation (Booster's 690 numbers) is on in both modes. The paper
   zeros it in kick mode; we keep it so a kick starts from a robot that can
   still stand and walk.
2. Rewards and terminations: every term is multiplied by the indicator of the
   mode it was written for, a hard 0 in the other mode (gating.py).

A kick episode (the paper's Sec. III-C):
- starts from the walk's reset state (standing, default pose). The clip is
  laid onto the robot: its first root pose is moved and turned (yaw only)
  onto the robot's root, so the reference starts where the robot stands;
- puts the ball where the clip's striking foot hits it (kick_clip.py), at the
  same offset from the robot, plus +-BALL_OFFSET_NOISE (paper: +-10 cm);
- starts the clip at a random frame of its opening stance (start_frames):
  the clip stands still for its first second, so any of these frames
  matches the standing robot, and the envs' episodes stop running in step
  (in lockstep, every PPO batch of 24 steps would show one phase of the
  clip only);
- advances one clip frame per policy step (50 fps);
- when the clip runs out, hands off: the mode becomes loco, the walk's
  observations and rewards take over (the paper's handoff). With
  ``handoff_window_s`` set, the episode then ends as a time-out after that
  long (kick_rewards.handoff_timeout): the walk is frozen during kick
  training, so only the first steps after the handoff, which show whether
  the kick left the robot able to walk, are worth simulating.

Kick observations (no history; the reference is given at FUTURE_FRAMES, i.e.
now and 0.1, 0.2, 0.3 s ahead, so the policy sees the swing coming; past the
clip's end the last frame repeats):

  actor  (KICK_ACTOR_DIM = 129)
    ref_joint_pos   20 x 4  reference joint position minus default, policy
                            order, at each of FUTURE_FRAMES
    ref_ori_b        6 x 4  reference root orientation seen from the robot's
                            root (first two columns of the rotation matrix),
                            at each of FUTURE_FRAMES
    ref_joint_vel   20      reference joint velocity now, x 0.1 (Booster's scale)
    ball_pos_b       3      ball centre minus robot root, in the robot's root
                            frame; the actor's copy has +-BALL_POS_NOISE of
                            uniform noise (camera error), the critic's none
    aim              2      aim angle / 45 deg, and a reserved 0 (as the paper)
  critic (KICK_CRITIC_DIM = 138): the actor's 129, plus what only the
    simulator knows exactly
    ball_vel_b       3  ball velocity in the robot's root frame
    target_pos_b     2  target (paper Eq. 3: 5 m from the ball, along the
                        clip's kick direction turned by the aim), horizontal,
                        in the robot's root frame
    ref_pos_b        3  reference root position seen from the robot's root
    progress         1  clip frame / last frame. Critic only: the returns
                        depend on how much of the clip is left, while the
                        actor reads the timing from the future frames
  mode (MODE_DIM = 2): one-hot [loco, kick], in both modes, never gated

In kick mode the walk frame's velocity command is set to 0: the robot is not
asked to walk while it kicks.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from k1_contract import DOF_VEL_SCALE, POLICY_JOINTS
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    yaw_quat,
)

from k1_mjlab import stance_gate
from k1_mjlab.ball import (
    BALL,
    BALL_CONTACT_SENSOR,
    BALL_OFFSET_NOISE,
    kick_ball_position,
    place_ball,
)
from k1_mjlab.kick_clip import MOTION_DIR, TRACKED_BODIES, KickClip

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv



def clip_path(clip: str) -> Path:
    """A clip name in booster/motions (no .pt), or a path to a .pt."""
    return Path(clip) if clip.endswith(".pt") else MOTION_DIR / f"{clip}.pt"


# The clip a kick task trains on when nothing else picks one: the
# Stage 2 tasks (Booster-K1-Kick-Critic, Booster-K1-Kick) and a checkpoint
# that does not name its clip. $K1_KICK_CLIP picks another, e.g.
# kick_R_p000_t01_swing15 (the swing played 1.5x faster, notes 14.1).
DEFAULT_KICK_CLIP = clip_path(os.environ.get("K1_KICK_CLIP", "kick_R_p000_t01"))


def policy_clip(checkpoint) -> Path:
    """The clip a kick policy was trained on. The kick policies in
    booster/policies name it ("clip"); a training checkpoint (model_*.pt)
    does not, so it gets DEFAULT_KICK_CLIP ($K1_KICK_CLIP). A policy run
    with another clip than its own sees the wrong reference motion."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    clip = state.get("clip")
    return clip_path(clip) if clip else DEFAULT_KICK_CLIP
AIM_REF = math.radians(45.0)  # aim angle that maps to 1.0, as in the paper
FUTURE_FRAMES = (0, 5, 10, 15)  # policy steps ahead (50 Hz): 0, 0.1, 0.2, 0.3 s
TARGET_DISTANCE = 5.0  # m, the paper's D (Eq. 3)

# (name, width) in the order they are concatenated. The tests and the gated
# network read the widths from here.
KICK_ACTOR_TERMS = (
    ("ref_joint_pos", len(POLICY_JOINTS) * len(FUTURE_FRAMES)),
    ("ref_ori_b", 6 * len(FUTURE_FRAMES)),
    ("ref_joint_vel", len(POLICY_JOINTS)),
    ("ball_pos_b", 3),
    ("aim", 2),
)
KICK_CRITIC_EXTRA_TERMS = (
    ("ball_vel_b", 3),
    ("target_pos_b", 2),
    ("ref_pos_b", 3),
    ("progress", 1),
)
KICK_ACTOR_DIM = sum(w for _, w in KICK_ACTOR_TERMS)
KICK_CRITIC_DIM = KICK_ACTOR_DIM + sum(w for _, w in KICK_CRITIC_EXTRA_TERMS)
MODE_DIM = 2
BALL_POS_NOISE = 0.03  # m, actor's ball_pos_b only (camera error)
# The paper's reward group scales for kick mode (Sec. III / Table III).
KICK_GROUP_SCALE = {"tracking": 2.0, "shooting": 0.5, "other": 1.0}


@dataclass(kw_only=True)
class TaskModeCommandCfg(CommandTermCfg):
    kick_probability: float = 0.0
    """Chance that an episode is a kick. 0: everyone walks."""
    aim_range: float = math.radians(15.0)
    """Aim angle drawn uniformly in [-aim_range, aim_range], as in the paper."""
    # One mode per episode: drawn at reset, never re-drawn in between.
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    velocity_command_name: str = "twist"
    """The walk's velocity command, zeroed in kick mode. It must come before
    this term in cfg.commands, so this term runs after it each step."""
    robot_name: str = "robot"
    ball_name: str = BALL
    clip_file: str = str(DEFAULT_KICK_CLIP)
    tracked_bodies: tuple[str, ...] = field(default_factory=lambda: TRACKED_BODIES)
    ball_offset_noise: float = BALL_OFFSET_NOISE
    handoff_window_s: float | None = None
    """Seconds of walking after the clip before a time-out (None: none)."""
    start_frames: tuple[int, int] = (0, 40)
    """A kick starts at a clip frame drawn from [lo, hi]: the clip's
    opening stance (the striking foot starts to move at frame ~50)."""
    walk_before_kick_s: tuple[float, float] | None = None
    """Walk, stop, kick episodes: if set, every episode starts in loco mode,
    walking at the walk's random velocity commands for a time drawn from
    this range, then stops (velocity command 0, still loco mode) for a time
    drawn from stop_before_kick_s, then kicks where it stands (the clip from
    start_frames, laid onto the robot there; the ball placed then). None:
    the mode is drawn at reset (kick_probability) and a kick starts at once."""
    stop_before_kick_s: tuple[float, float] = (0.0, 1.0)
    physical_ball: bool = True
    """False: no ball to touch. The ball stays parked; the kick observations
    see a virtual one, placed where the real one would be (same offset and
    noise), and the ball counts as touched once the clip passes its strike
    frame, so the rewards are those of a kick that met its ball. For
    learning the kick's motion alone (the aim and the ball come later)."""
    walk_speed_curriculum: bool = False
    """Walk, stop, kick: draw the walk's velocity command from the speed
    curriculum's distributions (kick_curriculum.sample_walk_commands) at the
    speed_level, instead of the velocity term's uniform ranges."""
    start_speed_level: int = 0
    """The speed_level at the start (the curriculum raises it)."""
    stance_gate: bool = False
    """Walk, stop, kick: when the kick is due, start it only if the feet
    stand as in the clip's first frame; otherwise re-step and check again
    (stance_gate.py)."""

    def build(self, env: ManagerBasedRlEnv) -> TaskModeCommand:
        return TaskModeCommand(self, env)


class TaskModeCommand(CommandTerm):
    """Each env's mode, its place in the kick clip, and what the kick
    observations and rewards read from them."""

    cfg: TaskModeCommandCfg

    def __init__(self, cfg: TaskModeCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        robot = env.scene[cfg.robot_name]
        self.clip = KickClip(cfg.clip_file, list(robot.joint_names), list(robot.body_names),
                             cfg.tracked_bodies, dev)
        self.robot_body_ids = torch.tensor(
            [robot.body_names.index(b) for b in cfg.tracked_bodies], device=dev
        )
        self.policy_joint_ids = torch.tensor(
            [robot.joint_names.index(j) for j in POLICY_JOINTS], device=dev
        )

        self.is_kick = torch.zeros(n, dtype=torch.bool, device=dev)
        self.aim_angle = torch.zeros(n, device=dev)
        # Has the robot touched the ball? The kick's alive reward is cut 10x
        # before it. Not an observation: the critic can tell from the ball.
        self.ball_touched = torch.zeros(n, dtype=torch.bool, device=dev)
        # Clip playback: frame index, and the transform that lays the clip
        # onto the robot (world = align_quat * clip + align_pos).
        self.clip_t = torch.zeros(n, dtype=torch.long, device=dev)
        self.align_quat = torch.zeros(n, 4, device=dev)
        self.align_quat[:, 0] = 1.0
        self.align_pos = torch.zeros(n, 3, device=dev)
        self.target_w = torch.zeros(n, 3, device=dev)
        # Steps since the clip ended and the env handed off to loco; -1 if
        # it has not (yet) in this episode.
        self.handoff_steps = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.ball_offset_b = self.clip.ball_offset_b.repeat(n, 1)
        self.virtual_ball_w = torch.zeros(n, 3, device=dev)  # physical_ball=False
        # Walk, stop, kick episodes: steps since the episode began, the step
        # the stop and the kick begin (-1: no kick planned), and whether this
        # episode's kick has started (the speed curriculum counts its outcome).
        self.episode_step = torch.zeros(n, dtype=torch.long, device=dev)
        self.stop_at = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.kick_at = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.kick_started = torch.zeros(n, dtype=torch.bool, device=dev)
        # Speed curriculum state (curriculum.py): the level's index, and the
        # kicks started and failed since the level began.
        self.speed_level = cfg.start_speed_level
        self.level_kicks = 0
        self.level_fails = 0
        # Stance gate (stance_gate.py): re-steps taken before this episode's
        # kick, and the step the current re-step began (-1: none running).
        self.feet_ids = [robot.body_names.index(b) for b in stance_gate.FEET]
        self.clip_stance_dx = stance_gate.clip_stance_dx(self.clip)
        self.resteps = torch.zeros(n, dtype=torch.long, device=dev)
        self.restep_at = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.stance_err_at_kick = torch.full((n,), float("nan"), device=dev)

    @property
    def command(self) -> torch.Tensor:
        """One-hot mode, [1, 0] = loco and [0, 1] = kick."""
        kick = self.is_kick.float().unsqueeze(1)
        return torch.cat([1.0 - kick, kick], dim=1)

    # --- the reference, laid onto the robot ---------------------------------

    def ref_frame(self, ahead: int = 0) -> torch.Tensor:
        return self.clip.frame(self.clip_t + ahead)

    def ref_body_pos_w(self, ahead: int = 0) -> torch.Tensor:
        pos = self.clip.body_pos_w[self.ref_frame(ahead)]  # (n, B, 3)
        quat = self.align_quat[:, None].expand(-1, pos.shape[1], -1)
        return quat_apply(quat, pos) + self.align_pos[:, None]

    def ref_body_quat_w(self, ahead: int = 0) -> torch.Tensor:
        q = self.clip.body_quat_w[self.ref_frame(ahead)]
        return quat_mul(self.align_quat[:, None].expand(-1, q.shape[1], -1), q)

    def ref_body_vel_w(self, angular: bool = False) -> torch.Tensor:
        clip = self.clip.body_ang_vel_w if angular else self.clip.body_lin_vel_w
        vel = clip[self.ref_frame()]
        return quat_apply(self.align_quat[:, None].expand(-1, vel.shape[1], -1), vel)

    def ref_joint_pos(self, ahead: int = 0) -> torch.Tensor:
        return self.clip.joint_pos[self.ref_frame(ahead)]  # robot joint order

    def ref_joint_vel(self) -> torch.Tensor:
        return self.clip.joint_vel[self.ref_frame()]

    def ref_body_relative(self) -> tuple[torch.Tensor, torch.Tensor]:
        """BeyondMimic's "relative" reference bodies: the reference pose
        around its root, moved onto the robot's root (horizontal position and
        yaw; the reference keeps its own root height)."""
        robot = self._env.scene[self.cfg.robot_name].data
        ref_pos = self.ref_body_pos_w()
        ref_quat = self.ref_body_quat_w()
        root_pos, root_quat = ref_pos[:, 0], ref_quat[:, 0]
        delta = robot.root_link_pos_w.clone()
        delta[:, 2] = root_pos[:, 2]
        yaw = quat_mul(yaw_quat(robot.root_link_quat_w), quat_inv(yaw_quat(root_quat)))
        yaw = yaw[:, None].expand(-1, ref_pos.shape[1], -1)
        pos = delta[:, None] + quat_apply(yaw, ref_pos - root_pos[:, None])
        return pos, quat_mul(yaw, ref_quat)

    # --- observations ---------------------------------------------------------

    def kick_value(self, name: str) -> torch.Tensor:
        robot = self._env.scene[self.cfg.robot_name].data
        root_pos, root_quat = robot.root_link_pos_w, robot.root_link_quat_w
        if name == "aim":
            aim = self.aim_angle.unsqueeze(1) / AIM_REF
            return torch.cat([aim, torch.zeros_like(aim)], dim=1)
        if name == "ball_pos_b":
            return quat_apply_inverse(root_quat, self.ball_position() - root_pos)
        if name == "ball_vel_b":
            return quat_apply_inverse(root_quat, self.ball_velocity())
        if name == "ref_joint_pos":
            default = robot.default_joint_pos[:, self.policy_joint_ids]
            return torch.cat(
                [self.ref_joint_pos(k)[:, self.policy_joint_ids] - default for k in FUTURE_FRAMES], dim=1
            )
        if name == "ref_ori_b":
            inv = quat_inv(root_quat)
            cols = [matrix_from_quat(quat_mul(inv, self.ref_body_quat_w(k)[:, 0]))[..., :2] for k in FUTURE_FRAMES]
            return torch.cat([c.reshape(-1, 6) for c in cols], dim=1)
        if name == "ref_joint_vel":
            return self.ref_joint_vel()[:, self.policy_joint_ids] * DOF_VEL_SCALE
        if name == "ref_pos_b":
            return quat_apply_inverse(root_quat, self.ref_body_pos_w()[:, 0] - root_pos)
        if name == "target_pos_b":
            return quat_apply_inverse(root_quat, self.target_w - root_pos)[:, :2]
        if name == "progress":
            return (self.ref_frame().float() / (self.clip.num_frames - 1)).unsqueeze(1)
        raise KeyError(name)

    def ball_position(self) -> torch.Tensor:
        """The ball's centre (world): the physical ball's free joint (a kick
        that starts mid-episode places the ball after this step's forward
        kinematics, so its xpos is stale until the next step, its qpos is
        not), or the virtual ball."""
        if not self.cfg.physical_ball:
            return self.virtual_ball_w
        ball = self._env.scene[self.cfg.ball_name].data
        return ball.data.qpos[:, ball.indexing.free_joint_q_adr[:3]]

    def ball_velocity(self) -> torch.Tensor:
        """World linear velocity of the ball's centre (0 for a virtual ball)."""
        if not self.cfg.physical_ball:
            return torch.zeros_like(self.virtual_ball_w)
        ball = self._env.scene[self.cfg.ball_name].data
        return ball.data.qvel[:, ball.indexing.free_joint_v_adr[:3]]

    # --- episode flow -----------------------------------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n, dev = len(env_ids), self.device
        self.handoff_steps[env_ids] = -1
        self.episode_step[env_ids] = 0
        self.kick_started[env_ids] = False
        self.ball_touched[env_ids] = False
        self.aim_angle[env_ids] = 0.0
        self.resteps[env_ids] = 0
        self.restep_at[env_ids] = -1
        self.stance_err_at_kick[env_ids] = float("nan")
        self.clip_t[env_ids] = 0
        if self.cfg.walk_before_kick_s is not None:
            # Walk, stop, kick: loco mode first, the kick planned.
            step_dt = self._env.step_dt
            walk = torch.empty(n, device=dev).uniform_(*self.cfg.walk_before_kick_s)
            stop = torch.empty(n, device=dev).uniform_(*self.cfg.stop_before_kick_s)
            self.stop_at[env_ids] = torch.round(walk / step_dt).long()
            self.kick_at[env_ids] = torch.round((walk + stop) / step_dt).long()
            self.is_kick[env_ids] = False
            self._place_ball(env_ids)  # parked until the kick
            if self.cfg.walk_speed_curriculum:
                from k1_mjlab.kick_curriculum import sample_walk_commands

                twist = self._env.command_manager.get_term(self.cfg.velocity_command_name)
                twist.vel_command_b[env_ids] = sample_walk_commands(self, n)
            return
        self.stop_at[env_ids] = -1
        self.kick_at[env_ids] = -1
        draw = torch.rand(n, device=dev)
        self.is_kick[env_ids] = draw < self.cfg.kick_probability
        kick_ids = env_ids[self.is_kick[env_ids]]
        if len(kick_ids) > 0:
            self._start_kick(kick_ids)
        self._place_ball(env_ids[~self.is_kick[env_ids]])

    def _start_kick(self, env_ids: torch.Tensor) -> None:
        """Start a kick now in env_ids: aim, the clip laid onto the robot
        where it stands, the ball placed for the clip's strike, the target."""
        n, dev = len(env_ids), self.device
        self.is_kick[env_ids] = True
        self.kick_started[env_ids] = True
        self.aim_angle[env_ids] = torch.empty(n, device=dev).uniform_(-self.cfg.aim_range, self.cfg.aim_range)
        self.ball_touched[env_ids] = False
        self.handoff_steps[env_ids] = -1
        lo, hi = self.cfg.start_frames
        start = torch.randint(lo, hi + 1, (n,), device=dev)
        self.clip_t[env_ids] = start

        # Lay the clip's root pose at the start frame onto the robot. Read
        # the robot's root from qpos: after a reset forward kinematics has
        # not run yet (mid-episode qpos is current as well).
        robot = self._env.scene[self.cfg.robot_name]
        root = robot.data.data.qpos[env_ids][:, robot.data.indexing.free_joint_q_adr]
        clip_root_pos = self.clip.body_pos_w[start, 0]
        clip_yaw = yaw_quat(self.clip.body_quat_w[start, 0])
        align = quat_mul(yaw_quat(root[:, 3:7]), quat_inv(clip_yaw))
        align_pos = root[:, :3] - quat_apply(align, clip_root_pos)
        align_pos[:, 2] = self._env.scene.env_origins[env_ids, 2]
        self.align_quat[env_ids] = align
        self.align_pos[env_ids] = align_pos
        # The clip's ball, laid onto the robot the same way, as an offset
        # from the robot's root in its heading frame.
        ball_w = quat_apply(align, self.clip.ball_pos_w.expand(n, 3)) + align_pos
        self.ball_offset_b[env_ids] = quat_apply_inverse(yaw_quat(root[:, 3:7]), ball_w - root[:, :3])[:, :2]
        self._place_ball(env_ids)
        # Paper Eq. 3: the target is D from the ball, along the kick's
        # direction turned by the aim.
        ball_pos = self.ball_position()[env_ids]
        angle = self.clip.bearing_w + self.aim_angle[env_ids]
        direction = torch.stack([torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)], dim=1)
        self.target_w[env_ids] = ball_pos + TARGET_DISTANCE * quat_apply(align, direction)
        self._zero_velocity_command()

    def _place_ball(self, env_ids: torch.Tensor) -> None:
        """In front of the robot for kicking envs, parked for the others."""
        if len(env_ids) == 0:
            return
        robot = self._env.scene[self.cfg.robot_name]
        ball = self._env.scene[self.cfg.ball_name]
        is_kick = self.is_kick[env_ids]
        if not self.cfg.physical_ball:  # the real ball stays parked
            kick_ids = env_ids[is_kick]
            if len(kick_ids) > 0:
                root = robot.data.data.qpos[kick_ids][:, robot.data.indexing.free_joint_q_adr]
                self.virtual_ball_w[kick_ids] = kick_ball_position(
                    root, self.ball_offset_b[kick_ids], self._env.scene.env_origins[kick_ids],
                    self.cfg.ball_offset_noise,
                )
            is_kick = torch.zeros_like(is_kick)
        place_ball(ball, robot, env_ids, is_kick, self.ball_offset_b[env_ids],
                   self._env.scene.env_origins, noise=self.cfg.ball_offset_noise)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        # Advance the clip; at its end, hand off to loco.
        self.clip_t[self.is_kick] += 1
        ended = self.is_kick & (self.clip_t >= self.clip.num_frames)
        self.is_kick[ended] = False
        self.handoff_steps[self.handoff_steps >= 0] += 1
        self.handoff_steps[ended] = 0
        # Walk, stop, kick: a planned kick starts when its step comes.
        self.episode_step += 1
        start = (self.kick_at >= 0) & ~self.kick_started & (self.episode_step >= self.kick_at)
        if bool(start.any()):
            err = self.stance_error()
            self.stance_err_at_kick = torch.where(start, err, self.stance_err_at_kick)
            if self.cfg.stance_gate:
                # Off the clip's stance and re-steps left: re-step instead.
                restep = start & (err.abs() > stance_gate.STANCE_TOL) & (self.resteps < stance_gate.MAX_RESTEPS)
                self.resteps += restep.long()
                self.restep_at = torch.where(restep, self.episode_step, self.restep_at)
                self.kick_at = torch.where(
                    restep, self.episode_step + round(stance_gate.RESTEP_TOTAL_S / self._env.step_dt), self.kick_at
                )
                start &= ~restep
        start_ids = start.nonzero(as_tuple=False).squeeze(-1)
        if len(start_ids) > 0:
            self.restep_at[start_ids] = -1
            self._start_kick(start_ids)
        # The velocity term may have re-drawn or re-aimed its command this step.
        self._zero_velocity_command()
        self._update_ball_touched()

    def _update_ball_touched(self) -> None:
        if not self.cfg.physical_ball:  # the virtual ball is met at the strike
            self.ball_touched |= self.is_kick & (self.clip_t >= self.clip.strike_frame)
            return
        # Any contact force in the last policy step's substeps. Envs reset in
        # this step are skipped: their sensor history still holds the last
        # episode.
        sensor = self._env.scene[BALL_CONTACT_SENSOR]
        hit = sensor.data.force_history.norm(dim=-1).amax(dim=(1, 2)) > 0.0
        running = self._env.episode_length_buf > 0
        self.ball_touched |= hit & running & self.is_kick

    @property
    def stopping(self) -> torch.Tensor:
        """Envs in the stop before a planned kick (loco mode, command 0)."""
        return (self.stop_at >= 0) & ~self.kick_started & (self.episode_step >= self.stop_at)

    def _zero_velocity_command(self) -> None:
        twist = self._env.command_manager.get_term(self.cfg.velocity_command_name)
        twist.vel_command_b[self.is_kick | self.stopping] = 0.0
        # A re-step walks straight ahead on its own schedule.
        stepping = (self.restep_at >= 0) & ~self.kick_started
        if bool(stepping.any()):
            t = (self.episode_step - self.restep_at).float() * self._env.step_dt
            twist.vel_command_b[:, 0] = torch.where(stepping, stance_gate.restep_vx(t), twist.vel_command_b[:, 0])

    def stance_error(self) -> torch.Tensor:
        """The feet's stance minus the clip's first frame's (stance_gate.py), m."""
        robot = self._env.scene[self.cfg.robot_name].data
        pos = robot.body_link_pos_w
        return stance_gate.stance_error(pos[:, self.feet_ids[0]], pos[:, self.feet_ids[1]],
                                        robot.root_link_quat_w, self.clip_stance_dx)

    def _update_metrics(self) -> None:
        pass


# --- Observation terms --------------------------------------------------------


def _mode(env: ManagerBasedRlEnv, command_name: str) -> TaskModeCommand:
    return env.command_manager.get_term(command_name)


def task_mode(env: ManagerBasedRlEnv, command_name: str = "task") -> torch.Tensor:
    """One-hot [loco, kick]. Never gated: the policy must always know its mode."""
    return _mode(env, command_name).command


def gated_kick_obs(
    env: ManagerBasedRlEnv, name: str, noise: float = 0.0, command_name: str = "task"
) -> torch.Tensor:
    """One kick quantity times is_kick: exactly 0 in loco mode (the hard gate).

    ``noise`` adds uniform noise in [-noise, noise] before the gate, so loco
    mode stays exactly 0 (mjlab's own noise would be added after the term,
    on top of the gate's zeros). No draw when every env walks, so a walk-only
    run uses the random numbers the walk environment uses.
    """
    mode = _mode(env, command_name)
    value = mode.kick_value(name)
    if noise > 0.0 and bool(mode.is_kick.any()):
        value = value + torch.empty_like(value).uniform_(-noise, noise)
    return value * mode.is_kick.float().unsqueeze(1)


# --- Kick reward terms (gated to kick mode in env_cfg) -----------------------


def kick_alive(
    env: ManagerBasedRlEnv, pre_contact_scale: float = 0.1, command_name: str = "task"
) -> torch.Tensor:
    """1 per step alive, but only ``pre_contact_scale`` before the ball is
    touched: the paper's fix for a policy that learns to stand still, since
    standing safely would otherwise already earn the full alive reward."""
    touched = _mode(env, command_name).ball_touched
    return torch.where(touched, 1.0, pre_contact_scale)
