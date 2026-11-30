"""Sanity-check the get-up environment before training: resets, physics, reward scale.

Runs the registered get-up task on a handful of envs (CPU works; no GPU needed) for
a few seconds with zero actions and with random actions, and reports:

- where the resets end up after the fall (torso height, uprightness, what touches the
  ground): the starts should be lying on the floor, not standing or stuck in the air,
- whether the physics stays sane (no NaN, joint speeds bounded),
- self-collision activity,
- the mean of every reward term per second (raw value x weight), to see which terms
  dominate before any training.

  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.check_getup
  mjlab/.venv/bin/python -m humanoid_mjlab.scripts.check_getup --num-envs 32 --seconds 4
"""

import argparse

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import humanoid_mjlab.tasks  # noqa: F401  (registers the tasks)

TASK = "Mjlab-Getup-Flat-Humanoid"


def rollout(env, seconds: float, action_std: float, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    env.reset()
    robot = env.scene["robot"]
    n, dim = env.num_envs, env.action_manager.total_action_dim
    steps = int(round(seconds / env.step_dt))
    names = list(env.reward_manager.active_terms)
    term_sum = torch.zeros(len(names))
    max_joint_vel = torch.zeros(n)
    self_contact_steps = torch.zeros(n)
    nan = False
    for _ in range(steps):
        action = torch.randn(n, dim, generator=gen) * action_std if action_std else torch.zeros(n, dim)
        env.step(action)
        term_sum += env.reward_manager._step_reward.mean(dim=0).cpu()
        max_joint_vel = torch.maximum(max_joint_vel, robot.data.joint_vel.abs().max(dim=1).values.cpu())
        if "self_collision" in env.scene.sensors:
            found = env.scene["self_collision"].data.found
            self_contact_steps += (found > 0).any(dim=1).float().cpu()
        nan |= bool(torch.isnan(robot.data.joint_pos).any())
    height = robot.data.root_link_pos_w[:, 2].cpu()
    upright = -robot.data.projected_gravity_b[:, 2].cpu()
    feet = (env.scene["feet_ground_contact"].data.found > 0).any(dim=1).cpu()
    others = (env.scene["body_ground_contact"].data.found > 0).any(dim=1).cpu()
    return dict(
        steps=steps,
        height=height,
        upright=upright,
        feet=feet,
        others=others,
        max_joint_vel=max_joint_vel,
        self_contact_frac=self_contact_steps / steps,
        rewards=dict(zip(names, (term_sum / steps).tolist())),
        nan=nan,
    )


def report(label: str, r: dict) -> None:
    h, u = r["height"], r["upright"]
    print(f"\n== {label}: after {r['steps'] * 0.02:.1f} s")
    print(f"  torso height  min {h.min():.2f}  mean {h.mean():.2f}  max {h.max():.2f} m")
    print(f"  uprightness   min {u.min():.2f}  mean {u.mean():.2f}  max {u.max():.2f}  (1 upright, 0 lying)")
    print(f"  lying (height < 0.35 m)   {(h < 0.35).float().mean():.0%} of envs")
    print(f"  non-foot body on ground   {r['others'].float().mean():.0%},  a sole on ground {r['feet'].float().mean():.0%}")
    print(f"  max |joint vel|           {r['max_joint_vel'].max():.1f} rad/s (mean over envs {r['max_joint_vel'].mean():.1f})")
    print(f"  self-contact              {r['self_contact_frac'].mean():.1%} of steps")
    print(f"  NaN                       {'YES' if r['nan'] else 'no'}")
    print("  reward per second (raw x weight), mean over envs and steps:")
    for name, value in sorted(r["rewards"].items(), key=lambda kv: -abs(kv[1])):
        print(f"    {name:22s} {value:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--action-std", type=float, default=0.5, help="random-action run (the PPO init_std)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg, device=args.device)
    zero = rollout(env, args.seconds, 0.0, seed=0)
    report("zero actions (PD holds the crouch targets)", zero)
    noisy = rollout(env, args.seconds, args.action_std, seed=1)
    report(f"random actions, std {args.action_std}", noisy)

    ok = not zero["nan"] and not noisy["nan"] and float(zero["max_joint_vel"].max()) < 100.0
    ok &= bool((zero["height"] < 0.35).float().mean() > 0.5)  # most resets end up lying
    print("\nPASS" if ok else "\nFAIL: check the resets and physics above")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
