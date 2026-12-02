"""PPO configuration for the get-up task.

Starts from the walking PPO values (mjlab's G1 settings). Differences:
- init_std 0.5 instead of 1.0: actions move the joint targets by beta (1 rad per unit at
  the start, assist.py) per step, so std 1.0 would add +-1 rad of random target per step
  and throw the robot around. (HoST starts at 0.8.)
- max_iterations 10000: getting up is a longer-horizon task than walking.
- logger "tensorboard" (mjlab's default is wandb, which needs an account and login);
  pass --agent.logger wandb to use it.
- Multi-critic PPO (multi_critic.py), as HoST: one value per reward group, advantages
  standardized per group and summed with REWARD_GROUP_WEIGHTS.
"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

# Reward groups by term-name prefix (or full name); every reward term of the get-up env
# must fall in exactly one. HoST groups: task, regu, style, target (post-task); no style
# here.
REWARD_GROUPS = {
    "task": ("task_",),
    "regu": ("regu_", "self_collisions"),
    "post": ("post_",),
}
# Advantage weights after per-group standardization. HoST: task 2.5, regu 0.1, style 1,
# target 1. Task 3.33 here = 2.5 x 4/3, as requested on 2026-12-02.
REWARD_GROUP_WEIGHTS = {"task": 3.33, "regu": 0.1, "post": 1.0}



def make_getup_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    hidden_dims = (512, 256, 128)
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=hidden_dims,
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=hidden_dims,
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",  # lr follows the KL: guards against the collapse a fixed lr allows
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            class_name="humanoid_mjlab.tasks.getup.multi_critic:MultiCriticPPO",
        ),
        experiment_name="humanoid_getup",
        logger="tensorboard",
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=10_000,
    )
