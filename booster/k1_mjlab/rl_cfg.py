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


KICK_OBS_GROUPS = {
    # Order matters: walk group, then "*_kick" groups, then "mode" (gated.py).
    "actor": ("actor", "actor_kick", "mode"),
    "critic": ("critic", "critic_kick", "mode"),
}


def make_k1_kick_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Gated actor and critic (gated.py) on make_k1_kick_env_cfg's groups.

    Same hidden sizes as the walk networks, so Booster's actor and critic_v1
    load into their walk parts. Phase 1 only builds and tests these; the
    algorithm settings for the kick phases come later.
    """
    cfg = make_k1_critic_rl_cfg()
    cfg.actor.class_name = "k1_mjlab.gated:GatedMLPModel"
    cfg.critic.class_name = "k1_mjlab.gated:GatedMLPModel"
    cfg.obs_groups = dict(KICK_OBS_GROUPS)
    cfg.experiment_name = "k1_kick"
    return cfg


def make_k1_kick_critic_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Step 1 of the kick: warm the gated critic under the frozen actor
    (kick_train.KickCriticWarmupPPO). Same settings as critic_v1's run."""
    cfg = make_k1_kick_rl_cfg()
    cfg.algorithm.class_name = "k1_mjlab.kick_train:KickCriticWarmupPPO"
    cfg.experiment_name = "k1_kick_critic"
    cfg.max_iterations = 500
    cfg.save_interval = 50
    return cfg


def make_k1_kick_train_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Step 2: train the kick parameters with the warmed critic
    (kick_train.KickPPO).

    rsl_rl's adaptive learning rate: it grows while each update changes the
    policy little (KL below desired_kl) and shrinks when it changes too much. The action std starts at
    Booster's 0.1 and may grow; entropy_coef is BeyondMimic's 0.005, a small
    push to explore, since the kick has to move far from standing still.
    """
    cfg = make_k1_kick_rl_cfg()
    cfg.algorithm.class_name = "k1_mjlab.kick_train:KickPPO"
    cfg.algorithm.learning_rate = 1.0e-4
    cfg.algorithm.schedule = "adaptive"
    cfg.algorithm.desired_kl = 0.01
    cfg.algorithm.entropy_coef = 0.005
    cfg.experiment_name = "k1_kick"
    cfg.max_iterations = 5000
    cfg.save_interval = 250
    return cfg


def make_k1_kick_walk_critic_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Walk, stop, kick, step 1: re-warm kick_v1's critic under its frozen
    actor (kick_train.KickWalkCriticWarmupPPO)."""
    cfg = make_k1_kick_critic_rl_cfg()
    cfg.algorithm.class_name = "k1_mjlab.kick_train:KickWalkCriticWarmupPPO"
    cfg.experiment_name = "k1_kick_walk_critic"
    cfg.max_iterations = 300
    return cfg


def make_k1_kick_walk_train_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Walk, stop, kick, step 2 (kick_train.KickWalkPPO): KickPPO's settings
    from kick_v1, with a smaller entropy push (kick_v1's std crept from 0.10
    to 0.25 under 0.005, with a burst of falls on the way; here the kick
    already exists and only has to adapt)."""
    cfg = make_k1_kick_train_rl_cfg()
    cfg.algorithm.class_name = "k1_mjlab.kick_train:KickWalkPPO"
    cfg.algorithm.entropy_coef = 0.002
    cfg.experiment_name = "k1_kick_walk"
    cfg.max_iterations = 4000
    return cfg


AIM_RAMP_ITERATIONS = 2000  # shooting weights 0 -> full (the user's choice)


def make_k1_kick_aim_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Aim (paper Stage 3, kick_train.KickAimPPO): KickPPO's settings from a
    Stage 2 policy, the shooting rewards ramped over AIM_RAMP_ITERATIONS,
    5000 iterations. Entropy as walk-kick's 0.002: the kick already exists
    and only has to adapt."""
    cfg = make_k1_kick_train_rl_cfg()
    cfg.algorithm.class_name = "k1_mjlab.kick_train:KickAimPPO"
    cfg.algorithm.entropy_coef = 0.002
    cfg.experiment_name = "k1_kick_aim"
    cfg.max_iterations = 5000
    return cfg
