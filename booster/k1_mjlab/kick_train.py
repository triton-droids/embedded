"""PPO for the gated kick: first warm the critic, then train the kick.

Both start from Booster's k1_walk.pt in the gated actor (gated.py): its walk
part holds Booster's weights, its kick part is 0, so at the start the robot
in kick mode does what Booster does with a zero velocity command: it stands.

1. KickCriticWarmupPPO (task Booster-K1-Kick-Critic). The actor is frozen,
   the critic is trained alone, as for critic_v1. Its walk part starts from
   critic_v1, its kick part from 0. Why first: PPO's first actor updates
   follow the critic's advantages; a critic that knows nothing about kick
   mode would push the kick weights in random directions. A frozen actor
   makes these updates pure value regression, so they cannot hurt anything.
2. KickPPO (task Booster-K1-Kick). Loads the warmed critic
   (KICK_CRITIC_CHECKPOINT, or $K1_KICK_CRITIC) and trains:
     - the actor's kick parameters only (first layer, kick part), so walk
       mode is Booster's policy by construction (the user's choice; the
       paper trains everything, but our walk reward does not pin the gait,
       see research notes, drift_v1);
     - the action std (shared by both modes; it only sets the training
       noise, the deployed policy uses the mean);
     - the whole critic.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.utils.utils import resolve_optimizer

from k1_mjlab.critic_only import CriticOnlyPPO, load_booster_actor
from k1_mjlab.finetune import load_critic

KICK_CRITIC_CHECKPOINT = Path(__file__).resolve().parent.parent / "policies" / "k1_kick_critic_warm.pt"


class KickCriticWarmupPPO(CriticOnlyPPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)  # Booster actor, frozen
        load_critic(self.critic)  # critic_v1 into the walk part

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


def actor_std_parameters(actor: torch.nn.Module) -> list[torch.nn.Parameter]:
    dist = actor.distribution
    return [p for name, p in dist.named_parameters() if "std" in name]


class KickPPO(PPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        load_booster_actor(self.actor)
        load_critic(self.critic, os.environ.get("K1_KICK_CRITIC", KICK_CRITIC_CHECKPOINT))
        trained = [*self.actor.kick_parameters(), *actor_std_parameters(self.actor)]
        ids = {id(p) for p in trained}
        for p in self.actor.parameters():
            p.requires_grad_(id(p) in ids)
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            [*trained, *self.critic.parameters()], lr=self.learning_rate
        )

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)
