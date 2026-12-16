"""How does Booster's k1_walk.pt score on each of our reward terms?

A reward term that this already-good walk scores badly on disagrees with the
walk. During a later fine-tune PPO would push the gait to satisfy that term,
changing (or breaking) a walk that works. So before training, every term
should either be one the walk already does well on, or a change we actually
want.

Runs the policy deterministically with the environment's random commands and
prints, per term, the mean reward per step divided by its weight. For the
positive terms (exp kernels) that is the fraction of the best possible score,
1.0 = perfect. It also prints how far each joint strays from the default pose
while standing and while walking, to set the posture reward's std.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.reward_audit
"""

from __future__ import annotations

import argparse

import torch
from k1_contract import CHECKPOINT, JOINTS
from mjlab.envs import ManagerBasedRlEnv

from k1_mjlab.env_cfg import make_k1_walk_env_cfg
from k1_mjlab.robot import FOOT_BODIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = make_k1_walk_env_cfg()
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    actor = torch.jit.load(str(CHECKPOINT), map_location=args.device).actor
    robot = env.scene["robot"]
    rewards = env.reward_manager
    names = rewards.active_terms
    weights = torch.tensor([rewards.get_term_cfg(n).weight for n in names], device=env.device)

    obs, _ = env.reset()
    total = torch.zeros(len(names), device=env.device)
    dev = {"standing": [], "walking": []}
    heights, lateral = [], []
    foot_ids, _ = robot.find_bodies(FOOT_BODIES, preserve_order=True)
    falls, steps = 0, round(args.seconds / env.step_dt)
    for _ in range(steps):
        with torch.no_grad():
            obs, _, terminated, truncated, _ = env.step(actor(obs["actor"]))
        falls += int((terminated & ~truncated).sum())
        total += rewards._step_reward.mean(dim=0)  # reward rate, weight applied
        command = env.command_manager.get_command("twist")
        moving = command.norm(dim=1) >= 0.05  # pose reward's walking threshold
        offset = robot.data.joint_pos - robot.data.default_joint_pos
        dev["walking"].append(offset[moving])
        dev["standing"].append(offset[~moving])
        heights.append(robot.data.root_link_pos_w[:, 2].clone())
        feet = robot.data.body_link_pos_w[:, foot_ids, :2]
        quat = robot.data.root_link_quat_w
        yaw = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                          1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        delta = feet[:, 0] - feet[:, 1]
        lateral.append((-torch.sin(yaw) * delta[:, 0] + torch.cos(yaw) * delta[:, 1]).abs())

    print(f"\n{steps} steps x {env.num_envs} envs, falls: {falls}")
    print(f"{'term':24s} {'weight':>8s} {'reward/weight per step':>24s}")
    for name, w, value in zip(names, weights.tolist(), (total / steps).tolist()):
        print(f"{name:24s} {w:+8.3g} {value / w if w else 0.0:+24.4f}")

    h, d = torch.cat(heights), torch.cat(lateral)
    print(f"\ntrunk height: mean {h.mean():.3f} m (5%-95%: {h.quantile(0.05):.3f}-{h.quantile(0.95):.3f})")
    print(f"feet sideways distance: mean {d.mean():.3f} m, 1% {d.quantile(0.01):.3f}, 5% {d.quantile(0.05):.3f}")
    print("\nRMS joint offset from the default pose (rad):")
    print(f"{'joint':30s} {'standing':>9s} {'walking':>9s}")
    rms = {k: torch.cat(v).pow(2).mean(dim=0).sqrt() for k, v in dev.items()}
    for i, name in enumerate(JOINTS):
        print(f"{name:30s} {rms['standing'][i]:9.3f} {rms['walking'][i]:9.3f}")
    env.close()


if __name__ == "__main__":
    main()
