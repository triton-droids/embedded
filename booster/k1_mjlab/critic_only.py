"""PPO that trains only the critic, under Booster's frozen walking policy.

Why: PPO improves a policy using the critic's predictions (advantages). If we
fine-tune k1_walk.pt (towards a kick, say) with a fresh, random critic, the
first updates push the policy along random advantages and can wreck a walk that
already works. So the critic is trained first, with the policy held fixed:
the robot walks with Booster's actor, and the critic learns to predict the
returns that walking earns under our rewards. Afterwards both start the
fine-tune together.

How: this is rsl_rl's PPO with three changes, all in ``__init__``:
1. the actor's weights are replaced by Booster's (``load_booster_actor``);
2. every actor parameter, including the action noise std, is frozen;
3. the optimizer holds only the critic's parameters.
PPO's update still computes the policy loss, but nothing in it can change, so
each update is a pure value-function regression.
"""

from __future__ import annotations

from pathlib import Path

import torch
from k1_contract import CHECKPOINT
from rsl_rl.algorithms import PPO
from rsl_rl.utils.utils import resolve_optimizer

# critic_v1: the walk critic this class trained (policies/UPSTREAM.txt).
CRITIC_CHECKPOINT = Path(__file__).resolve().parent.parent / "policies" / "k1_walk_critic_v1.pt"


def load_booster_actor(actor: torch.nn.Module, checkpoint=CHECKPOINT) -> None:
    """Copy k1_walk.pt's MLP weights into an rsl_rl MLPModel actor.

    Works for a plain MLPModel and for a GatedMLPModel.

    Booster's file holds the MLP (690-512-256-128-20, ELU) and an observation
    normalizer whose mean is 0 and std 1, which Booster's deploy code skips. So
    the rsl_rl actor must be built without observation normalization.
    """
    if getattr(actor, "obs_normalization", False):
        raise ValueError("Build the actor with obs_normalization=False.")
    from k1_mjlab.gated import load_plain_into

    booster = torch.jit.load(str(checkpoint), map_location="cpu").actor
    # Raises if any layer shape differs. A gated actor gets Booster's first
    # layer in its walk part; its kick part stays 0 (see gated.py).
    load_plain_into(actor, {"mlp." + k: v for k, v in booster.state_dict().items()})


def load_critic(critic: torch.nn.Module, checkpoint=CRITIC_CHECKPOINT) -> None:
    """Copy a saved critic, observation normalizer included, into ``critic``."""
    from k1_mjlab.gated import load_plain_into

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["critic_state_dict"]
    load_plain_into(critic, state)  # strict; a gated critic's kick part stays 0


class CriticOnlyPPO(PPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        load_booster_actor(self.actor)
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            self.critic.parameters(), lr=self.learning_rate
        )

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # PPO.construct_algorithm builds the models, then calls the class named
        # in cfg["algorithm"]["class_name"], i.e. this one.
        return PPO.construct_algorithm(obs, env, cfg, device)
