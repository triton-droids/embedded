"""PPO configuration for the humanoid forward-walking task.

Same network and PPO values as mjlab's Unitree G1 velocity task.
"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def make_rl_cfg(
    *, navigation: bool = False, sim2real: bool = False, lipm: bool = False
) -> RslRlOnPolicyRunnerCfg:
    hidden_dims = (768, 512, 256) if (navigation or sim2real) else (512, 256, 128)
    if sim2real:
        experiment_name = "humanoid_sim2real"
    elif lipm:
        experiment_name = "humanoid_lipm"
    elif navigation:
        experiment_name = "humanoid_navigation"
    else:
        experiment_name = "humanoid_forward"
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=hidden_dims,
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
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
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        save_interval=50,  # iterations between checkpoints
        num_steps_per_env=24,
        max_iterations=5_000,
    )
