"""How far has a fine-tuned walk moved from Booster's k1_walk.pt?

Runs two rollouts with the same seed, so the same commands and resets: one
with Booster's actor, one with the checkpoint's actor, both deterministic (the
mean action, no noise). Prints side by side:

- falls, and the reward per step on every term (reward / weight, as in
  reward_audit). Terms whose score rose show what the fine-tune optimised.
- the action difference: on the states the checkpoint visits, both actors are
  asked for an action and the joint targets compared, in radians. This is the
  direct measure of drift. 0 means the same walk.
- trunk height and sideways feet distance, two visible gait features.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_drift \
        --checkpoint logs/rsl_rl/k1_walk_finetune/<run>/model_999.pt
"""

from __future__ import annotations

import argparse

import torch

from k1_contract import ACTION_SCALE, CHECKPOINT, POLICY_JOINTS
from k1_mjlab.env_cfg import make_k1_walk_env_cfg
from k1_mjlab.robot import FOOT_BODIES
from mjlab.envs import ManagerBasedRlEnv


def load_actor(checkpoint, device):
    """Booster's TorchScript actor, with the checkpoint's MLP weights if given."""
    actor = torch.jit.load(str(CHECKPOINT), map_location=device).actor
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location=device, weights_only=False)["actor_state_dict"]
        actor.load_state_dict({k[len("mlp."):]: v for k, v in state.items() if k.startswith("mlp.")})
    return actor.eval()


def rollout(actor, booster, args):
    cfg = make_k1_walk_env_cfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    robot, rewards = env.scene["robot"], env.reward_manager
    foot_ids, _ = robot.find_bodies(FOOT_BODIES, preserve_order=True)
    steps = round(args.seconds / env.step_dt)
    obs, _ = env.reset()
    per_term = torch.zeros(len(rewards.active_terms), device=env.device)
    diff_sq = torch.zeros(len(POLICY_JOINTS), device=env.device)
    heights, lateral, falls = [], [], 0
    with torch.no_grad():
        for _ in range(steps):
            action = actor(obs["actor"])
            diff_sq += ((action - booster(obs["actor"])) * ACTION_SCALE).pow(2).mean(dim=0)
            obs, _, terminated, truncated, _ = env.step(action)
            falls += int((terminated & ~truncated).sum())
            per_term += rewards._step_reward.mean(dim=0)
            heights.append(robot.data.root_link_pos_w[:, 2].clone())
            feet = robot.data.body_link_pos_w[:, foot_ids, :2]
            q = robot.data.root_link_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                              1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            d = feet[:, 0] - feet[:, 1]
            lateral.append((-torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]).abs())
    weights = torch.tensor([rewards.get_term_cfg(n).weight for n in rewards.active_terms])
    result = {
        "names": rewards.active_terms,
        "weights": weights,
        "per_term": (per_term / steps).cpu(),
        "falls": falls,
        "action_rms": (diff_sq / steps).sqrt().cpu(),
        "height": torch.cat(heights).mean().item(),
        "lateral": torch.cat(lateral).mean().item(),
        "dt": env.step_dt,
    }
    env.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    booster = load_actor(None, args.device)
    base = rollout(booster, booster, args)
    tuned = rollout(load_actor(args.checkpoint, args.device), booster, args)

    print(f"\n{'':24s} {'Booster':>10s} {'checkpoint':>10s}")
    print(f"{'falls':24s} {base['falls']:10d} {tuned['falls']:10d}")
    total_b = base["per_term"].sum().item() * base["dt"]
    total_t = tuned["per_term"].sum().item() * tuned["dt"]
    print(f"{'total reward per step':24s} {total_b:10.4f} {total_t:10.4f}")
    print(f"{'trunk height (m)':24s} {base['height']:10.3f} {tuned['height']:10.3f}")
    print(f"{'feet sideways (m)':24s} {base['lateral']:10.3f} {tuned['lateral']:10.3f}")
    print("\nreward / weight per step. Positive-weight terms: higher is better. Penalty terms"
          "\n(negative weight): the value is the cost, so a rise means more penalty.")
    print(f"{'term':24s} {'Booster':>10s} {'checkpoint':>10s} {'change':>9s}")
    for i, (name, w) in enumerate(zip(base["names"], base["weights"].tolist())):
        b, t = base["per_term"][i].item() / w, tuned["per_term"][i].item() / w
        print(f"{name:24s} {b:+10.4f} {t:+10.4f} {t - b:+9.4f}")
    rms = tuned["action_rms"]
    print(f"\njoint-target difference from Booster's actor, RMS over the checkpoint's states:"
          f" mean {rms.mean():.4f} rad, max {rms.max():.4f} rad")
    for name, value in sorted(zip(POLICY_JOINTS, rms.tolist()), key=lambda x: -x[1])[:6]:
        print(f"  {name:30s} {value:.4f}")


if __name__ == "__main__":
    main()
