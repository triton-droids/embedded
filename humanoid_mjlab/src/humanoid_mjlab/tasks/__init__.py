"""Registers the humanoid tasks with mjlab. Importing this package registers them.

  Mjlab-Velocity-Flat-Humanoid              walk forward at 0.5 m/s     tasks/walk
  Mjlab-Velocity-Flat-Humanoid-Navigation   walk and turn on command    tasks/walk
  Mjlab-Getup-Flat-Humanoid                 get up from a fall          tasks/getup

Each task folder holds env_cfg.py (environment settings), mdp.py (reward, command and
observation functions) and rl_cfg.py (PPO settings). common.py holds what all tasks
share so their policies can be switched at run time.
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from humanoid_mjlab.tasks.getup.env_cfg import make_getup_env_cfg
from humanoid_mjlab.tasks.getup.rl_cfg import make_getup_rl_cfg
from humanoid_mjlab.tasks.walk.env_cfg import make_env_cfg
from humanoid_mjlab.tasks.walk.rl_cfg import make_rl_cfg

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Humanoid",
    env_cfg=make_env_cfg(),
    play_env_cfg=make_env_cfg(play=True),
    rl_cfg=make_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Humanoid-Navigation",
    env_cfg=make_env_cfg(navigation=True),
    play_env_cfg=make_env_cfg(play=True, navigation=True),
    rl_cfg=make_rl_cfg(navigation=True),
    runner_cls=VelocityOnPolicyRunner,
)


# VelocityOnPolicyRunner only adds ONNX export on every checkpoint save; nothing in it
# is velocity-specific, so get-up uses it too.
register_mjlab_task(
    task_id="Mjlab-Getup-Flat-Humanoid",
    env_cfg=make_getup_env_cfg(),
    play_env_cfg=make_getup_env_cfg(play=True),
    rl_cfg=make_getup_rl_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
