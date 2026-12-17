"""Does a trained critic predict the returns the robot actually gets?

A falling value loss during training says the critic fits the data it trained
on. This checks it on fresh rollouts: run Booster's actor (with the same
action noise as in training), record the critic's prediction V(s_t) and the
rewards, compute the real discounted return from each step

    G_t = r_t + gamma * r_{t+1} + ... (cut at falls; at time-outs and at the end
          of the rollout, the critic's own value of the next state stands in)

and compare. Explained variance 1 - Var(G - V) / Var(G): 1 is perfect, 0 is no
better than always predicting the average, negative is worse than that. A
critic fit to start a fine-tune should be well above 0.5.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_critic \
        --checkpoint runs/antioch/k1_walk_critic/<run>/model_499.pt

With --kick: the gated kick env as Booster-K1-Kick trains it (every episode a
kick, 1 s of walking after the clip) and the gated critic, e.g. the one
Booster-K1-Kick-Critic warmed. Booster's actor is the gated actor with its
kick part at 0, so it is used as is. The numbers are also given per mode.

With --walk-kick: the walk, stop, kick env (Booster-K1-Kick-Walk, curriculum
and ball randomization included), and the checkpoint's own gated actor
(e.g. kick_v1's, frozen in Booster-K1-Kick-Walk-Critic), acting with its own
action std as in training.
"""

from __future__ import annotations

import argparse

import torch
from k1_contract import CHECKPOINT
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.models import MLPModel

from k1_mjlab.env_cfg import make_k1_kick_env_cfg, make_k1_walk_env_cfg
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS, make_k1_critic_rl_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--fixed-commands", action="store_true",
        help="never re-draw the command within an episode, to see how much of the "
        "full return's spread comes from future command changes",
    )
    parser.add_argument("--kick", action="store_true", help="the gated kick env and critic")
    parser.add_argument("--walk-kick", action="store_true",
                        help="the walk, stop, kick env, the checkpoint's gated actor")
    args = parser.parse_args()
    if args.walk_kick:
        args.kick = True

    gamma = make_k1_critic_rl_cfg().algorithm.gamma
    if args.walk_kick:
        from k1_mjlab import KICK_WALK_ENV

        cfg = make_k1_kick_env_cfg(**KICK_WALK_ENV)
    elif args.kick:
        cfg = make_k1_kick_env_cfg(kick_probability=1.0, handoff_window_s=1.0)
    else:
        cfg = make_k1_walk_env_cfg()
    cfg.scene.num_envs = args.num_envs
    if args.fixed_commands:
        cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    obs = env.get_observations()

    if args.kick:
        critic = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1,
                               hidden_dims=HIDDEN, activation="elu", obs_normalization=True)
    else:
        critic = MLPModel(obs, {"critic": ["critic"]}, "critic", 1,
                          hidden_dims=HIDDEN, activation="elu", obs_normalization=True)
    critic = critic.to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    critic.load_state_dict(state["critic_state_dict"])
    critic.eval()
    if args.walk_kick:
        dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
        gated = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                              obs_normalization=False, distribution_cfg=dist).to(args.device)
        gated.load_state_dict(state["actor_state_dict"])
        gated.eval()
        action_std = state["actor_state_dict"]["distribution.std_param"].to(args.device)

        def actor(_):
            return gated(obs)
    else:
        actor = torch.jit.load(str(CHECKPOINT), map_location=args.device).actor
        action_std = ACTION_STD

    steps = round(args.seconds / env.unwrapped.step_dt)
    values, rewards, dones, timeouts, kick = [], [], [], [], []
    with torch.no_grad():
        for _ in range(steps):
            values.append(critic(obs).squeeze(-1))
            kick.append(obs["mode"][:, 1].clone() if args.kick else torch.zeros_like(values[-1]))
            mean = actor(obs["actor"])
            action = mean + action_std * torch.randn_like(mean)
            obs, reward, done, extras = env.step(action)
            # clone: the env reuses its reward buffer every step, so storing
            # the tensor itself would leave every entry equal to the last step.
            rewards.append(reward.clone())
            dones.append(done.clone().float())
            timeouts.append(extras["time_outs"].clone().float())
        last_value = critic(obs).squeeze(-1)

    # Real discounted returns, computed backwards from the last step. After a
    # done the next observation belongs to a new episode, so the sum stops
    # there. A fall adds nothing more; a time-out adds gamma * V(s_t), the same
    # stand-in rsl_rl uses in training.
    returns = last_value
    out = [None] * steps
    for t in reversed(range(steps)):
        returns = (
            rewards[t]
            + gamma * (1.0 - dones[t]) * returns
            + gamma * timeouts[t] * values[t]
        )
        out[t] = returns
    # The targets PPO actually trains the critic on: lambda-returns (GAE,
    # lambda 0.95). They mix real rewards with the critic's own later values, so
    # they carry less of the randomness of the far future than full returns.
    lam = make_k1_critic_rl_cfg().algorithm.lam
    next_v = values[1:] + [last_value]
    gae = torch.zeros_like(last_value)
    lam_out = [None] * steps
    for t in reversed(range(steps)):
        target = rewards[t] + gamma * timeouts[t] * values[t]
        delta = target + gamma * (1.0 - dones[t]) * next_v[t] - values[t]
        gae = delta + gamma * lam * (1.0 - dones[t]) * gae
        lam_out[t] = gae + values[t]

    # Skip the last 1/(1-gamma) steps: their returns lean on the critic itself.
    keep = max(1, steps - int(1 / (1 - gamma)))
    v_all = torch.stack(values[:keep]).flatten()
    is_kick = torch.stack(kick[:keep]).flatten() > 0.5
    print(f"{keep} steps x {args.num_envs} envs, gamma {gamma}, lambda {lam}")
    subsets = [("all", torch.ones_like(is_kick))]
    if args.kick:
        subsets += [("kick mode", is_kick), ("loco mode", ~is_kick)]
    for name, mask in subsets:
        v = v_all[mask]
        print(f"-- {name}: {int(mask.sum())} samples")
        print(f"value               mean {v.mean():7.3f}  std {v.std():.3f}")
        for label, series in (("full return", out), ("lambda-return", lam_out)):
            g = torch.stack(series[:keep]).flatten()[mask]
            ev = 1 - (g - v).var() / g.var()
            print(f"{label:19s} mean {g.mean():7.3f}  std {g.std():.3f}  "
                  f"mean |G - V| {(g - v).abs().mean():.3f}  explained variance {ev:+.3f}")
    env.close()


if __name__ == "__main__":
    main()
