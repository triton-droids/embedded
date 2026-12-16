"""Booster K1 in mjlab. Importing this package registers its tasks.

  Booster-K1-Walk-Critic     train a critic for Booster's frozen k1_walk.pt
  Booster-K1-Walk-Finetune   plain PPO from k1_walk.pt + critic_v1 (drift test)
  Booster-K1-Kick-Track      track one retargeted kick clip (booster/motions/)

Files
  robot.py         the K1 entity: Booster's XML, PD gains and default pose
  mdp.py           Booster's observation frame and action as mjlab terms
  env_cfg.py       the velocity-tracking environment (commands, rewards, ...)
  critic_only.py   PPO that loads Booster's actor, freezes it, trains the critic
  finetune.py      PPO that loads Booster's actor and critic_v1, trains both
  kick.py          task mode (loco/kick) and the kick observations it gates
  ball.py          the ball: entity, contact sensor, where each episode puts it
  gated.py         MLP whose first layer gates the kick inputs (hard zero)
  gating.py        wraps a reward/termination term to count in one mode only
  rl_cfg.py        network sizes and PPO settings
  motion.py        loads a kick clip (.pt from ~/UCSD/droid/models) for mjlab
  track_cfg.py     the kick tracking task (mjlab's BeyondMimic on the K1)
  track_runner.py  its PPO runner; ONNX metadata in Booster's contract
  scripts/         check_walk.py (does k1_walk.pt walk here?), train.py, play.py

The policy contract (joint order, gains, scales) is in ../k1_contract.py.
"""

from mjlab.tasks.registry import register_mjlab_task

from k1_mjlab.env_cfg import make_k1_walk_env_cfg
from k1_mjlab.rl_cfg import make_k1_critic_rl_cfg, make_k1_walk_finetune_rl_cfg
from k1_mjlab.track_cfg import make_k1_track_env_cfg, make_k1_track_rl_cfg
from k1_mjlab.track_runner import K1MotionTrackingRunner

register_mjlab_task(
    task_id="Booster-K1-Walk-Critic",
    env_cfg=make_k1_walk_env_cfg(),
    play_env_cfg=make_k1_walk_env_cfg(play=True),
    rl_cfg=make_k1_critic_rl_cfg(),
)

register_mjlab_task(
    task_id="Booster-K1-Walk-Finetune",
    env_cfg=make_k1_walk_env_cfg(),
    play_env_cfg=make_k1_walk_env_cfg(play=True),
    rl_cfg=make_k1_walk_finetune_rl_cfg(),
)

register_mjlab_task(
    task_id="Booster-K1-Kick-Track",
    env_cfg=make_k1_track_env_cfg(),
    play_env_cfg=make_k1_track_env_cfg(play=True),
    rl_cfg=make_k1_track_rl_cfg(),
    runner_cls=K1MotionTrackingRunner,
)
