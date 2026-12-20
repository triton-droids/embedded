"""Booster K1 in mjlab. Importing this package registers its tasks.

  Booster-K1-Walk-Critic     train a critic for Booster's frozen k1_walk.pt
  Booster-K1-Kick-Critic     gated kick, step 1: warm the critic, actor frozen
  Booster-K1-Kick            gated kick, step 2: train the kick parameters
  Booster-K1-Kick-Walk-Critic  walk, stop, kick: re-warm kick_v1's critic
  Booster-K1-Kick-Walk         walk, stop, kick: train the kick from kick_v1,
                               speed curriculum, ball randomization
  Booster-K1-Kick-Aim          aim (paper Stage 3): shooting rewards, from a
                               Stage 2 kick (default policies/k1_kick.pt)

Files
  robot.py         the K1 entity: Booster's XML, PD gains and default pose
  mdp.py           Booster's observation frame and action as mjlab terms
  env_cfg.py       the velocity-tracking environment (commands, rewards, ...)
  critic_only.py   PPO that loads Booster's actor, freezes it, trains the
                   critic; load_critic (critic_v1 and later critics)
  kick.py          task mode (loco/kick), the kick clip it plays, the kick
                   observations it gates
  kick_clip.py     the kick clips (booster/motions/*.pt): format, the tracked
                   bodies, one clip in the robot's order, where its ball goes
  kick_rewards.py  kick tracking rewards and terminations (paper Stage 2)
  kick_train.py    PPO for the gated kick: critic warm-up, kick training
  kick_curriculum.py  walking speed before a kick opens up as kicks succeed
  ball.py          the ball: entity, contact sensor, where each episode puts it
  gated.py         MLP whose first layer gates the kick inputs (hard zero)
  gating.py        wraps a reward/termination term to count in one mode only
  rl_cfg.py        network sizes and PPO settings
  scripts/         train.py (mjlab's, with these tasks), checks of trained
                   runs (check_walk, check_critic, check_kick, kick_table),
                   reward_audit.py (walk reward calibration), teleop.py

The policy contract (joint order, gains, scales) is in ../k1_contract.py.
"""

from mjlab.tasks.registry import register_mjlab_task

from k1_mjlab.env_cfg import make_k1_kick_env_cfg, make_k1_walk_env_cfg
from k1_mjlab.kick import policy_clip
from k1_mjlab.kick_curriculum import SPEED_LEVELS
from k1_mjlab.kick_train import aim_start_checkpoint
from k1_mjlab.rl_cfg import (
    AIM_RAMP_ITERATIONS,
    make_k1_critic_rl_cfg,
    make_k1_kick_aim_rl_cfg,
    make_k1_kick_critic_rl_cfg,
    make_k1_kick_train_rl_cfg,
    make_k1_kick_walk_critic_rl_cfg,
    make_k1_kick_walk_train_rl_cfg,
)

register_mjlab_task(
    task_id="Booster-K1-Walk-Critic",
    env_cfg=make_k1_walk_env_cfg(),
    play_env_cfg=make_k1_walk_env_cfg(play=True),
    rl_cfg=make_k1_critic_rl_cfg(),
)


# Gated kick (arXiv 2609.38852, Stage 2: tracking). Every episode is a kick:
# the walk is frozen, so walk-only episodes would teach nothing; each kick
# hands off to the walk at the clip's end and runs 1 s more, so the kick is
# judged on leaving the robot able to walk.
KICK_TRAIN_ENV = dict(kick_probability=1.0, handoff_window_s=1.0)

register_mjlab_task(
    task_id="Booster-K1-Kick-Critic",
    env_cfg=make_k1_kick_env_cfg(**KICK_TRAIN_ENV),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0),
    rl_cfg=make_k1_kick_critic_rl_cfg(),
)

register_mjlab_task(
    task_id="Booster-K1-Kick",
    env_cfg=make_k1_kick_env_cfg(**KICK_TRAIN_ENV),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0),
    rl_cfg=make_k1_kick_train_rl_cfg(),
)


# Walk, stop, kick: each episode walks 1-4 s at one velocity command (vx, vy,
# wz), stops (command 0) for 0-1 s, then kicks where it stands; 1 s of walk
# after the clip as above. The command's distribution goes from slow and
# straight to fast and turning as the kicks succeed, with 30% of commands
# from earlier levels (kick_curriculum.py). No ball: the kick's motion alone,
# the kick observations see a virtual ball where the real one would be (the
# ball and the aim come later). Play: the last level, no curriculum.
KICK_WALK_ENV = dict(
    kick_probability=1.0,
    handoff_window_s=1.0,
    walk_before_kick_s=(1.0, 4.0),
    stop_before_kick_s=(0.0, 1.0),
    speed_curriculum=True,
    physical_ball=False,
)
KICK_WALK_PLAY_ENV = dict(
    play=True,
    kick_probability=1.0,
    walk_before_kick_s=(1.0, 4.0),
    walk_speed_level=len(SPEED_LEVELS) - 1,
    physical_ball=False,
)

register_mjlab_task(
    task_id="Booster-K1-Kick-Walk-Critic",
    env_cfg=make_k1_kick_env_cfg(**KICK_WALK_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**KICK_WALK_PLAY_ENV),
    rl_cfg=make_k1_kick_walk_critic_rl_cfg(),
)

register_mjlab_task(
    task_id="Booster-K1-Kick-Walk",
    env_cfg=make_k1_kick_env_cfg(**KICK_WALK_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**KICK_WALK_PLAY_ENV),
    rl_cfg=make_k1_kick_walk_train_rl_cfg(),
)


# Aim (paper Stage 3): the kick from standing as Booster-K1-Kick, plus the
# shooting rewards, their weights ramped from 0 over AIM_RAMP_ITERATIONS, on
# the clip of the policy it starts from (kick_train.aim_start_checkpoint).
_aim_rl = make_k1_kick_aim_rl_cfg()
_aim_clip = str(policy_clip(aim_start_checkpoint()))
register_mjlab_task(
    task_id="Booster-K1-Kick-Aim",
    env_cfg=make_k1_kick_env_cfg(
        **KICK_TRAIN_ENV,
        shooting_ramp_steps=AIM_RAMP_ITERATIONS * _aim_rl.num_steps_per_env,
        clip_file=_aim_clip,
    ),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0, shooting_ramp_steps=0,
                                      clip_file=_aim_clip),
    rl_cfg=_aim_rl,
)
