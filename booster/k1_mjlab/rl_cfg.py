"""Training settings for the K1 critic (the actor is Booster's, frozen).

The actor network must have exactly k1_walk.pt's shape (690-512-256-128-20,
ELU, no observation normalization) so its weights can be copied in. The
critic is free; it uses the same hidden sizes and normalizes its inputs.

Action noise: PPO acts with ``mean + std * noise``. The std is frozen at
ACTION_STD. It is small (0.1 x 0.25 rad scale = 0.025 rad on the joint
targets), so the robot walks almost exactly as Booster's policy does, while
the critic already sees the slight noise a later fine-tune will use.
"""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

ACTION_STD = 0.1
HIDDEN = (512, 256, 128)


def make_k1_critic_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=HIDDEN,
            activation="elu",
            obs_normalization=False,  # Booster's actor has none
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": ACTION_STD,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=HIDDEN,
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name="k1_mjlab.critic_only:CriticOnlyPPO",
            learning_rate=1.0e-3,
            schedule="fixed",  # the adaptive schedule follows the policy's KL: 0 here
            entropy_coef=0.0,
            num_learning_epochs=5,
            num_mini_batches=4,
            gamma=0.995,  # booster_gym's: a ~4 s horizon (1 / (1 - gamma) steps)
            lam=0.95,
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            max_grad_norm=1.0,
        ),
        experiment_name="k1_walk_critic",
        logger="tensorboard",
        num_steps_per_env=24,
        max_iterations=500,
        save_interval=50,
    )
