"""Ordinary PPO that starts from Booster's walk and our trained critic.

Why: this is the drift test. Our rewards were reconstructed, not copied from
Booster, so they may disagree with the walk in ways the reward audit cannot
see. Here nothing is frozen: PPO is free to change the walk to earn more of
OUR reward. If the gait barely moves (scripts/check_drift.py), the rewards
agree with Booster's walk and a kick fine-tune can build on them. If it moves
a lot, the terms whose scores rise show what our rewards ask for that Booster's
walk does not do.

How: rsl_rl's PPO, with two changes in ``__init__``:
1. the actor's weights are replaced by Booster's (``load_booster_actor``);
2. the critic's weights, observation normalizer included, are replaced by
   critic_v1, trained under the frozen walk (``load_critic``).
Without 2 the first updates would follow a random critic's advantages and
damage the walk before the critic learned anything; that would be drift caused
by the setup, not by the rewards.
"""

from __future__ import annotations

from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from k1_mjlab.critic_only import load_booster_actor

CRITIC_CHECKPOINT = Path(__file__).resolve().parent.parent / "policies" / "k1_walk_critic_v1.pt"


def load_critic(critic: torch.nn.Module, checkpoint=CRITIC_CHECKPOINT) -> None:
    """Copy a saved critic, observation normalizer included, into ``critic``."""
    from k1_mjlab.gated import load_plain_into

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["critic_state_dict"]
    load_plain_into(critic, state)  # strict; a gated critic's kick part stays 0


class WarmStartPPO(PPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        load_booster_actor(self.actor)
        load_critic(self.critic)
        # The optimizer was built over these same parameter tensors and
        # load_state_dict copies values into them, so it needs no rebuild.

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)
