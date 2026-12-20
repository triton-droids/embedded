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

Then walk, stop, kick (tasks Booster-K1-Kick-Walk-Critic, Booster-K1-Kick-Walk):
the same two steps, starting from kick_v1 (KICK_V1_CHECKPOINT, or
$K1_KICK_INIT): its actor (the kick learned from standing) and its critic.
3. KickWalkCriticWarmupPPO: kick_v1's actor frozen, its critic re-warmed on
   the new episodes (they now begin with a walk and a stop).
4. KickWalkPPO: as KickPPO, from kick_v1's actor and the re-warmed critic
   ($K1_KICK_CRITIC; default kick_v1's critic), but with the action std
   fixed (KICK_WALK_STD, or $K1_KICK_STD), not trained. Why: the std is
   shared by both modes, and most steps of these episodes are walk mode,
   where the actor's mean is frozen and the std is the only trainable thing
   left. There the entropy bonus pushes the std up and nothing pulls it
   back: in run kick_walk_v1 it went 0.19 -> 0.42 in 500 iterations, and
   falls and failed kicks rose with it.

Aim (paper Stage 3, task Booster-K1-Kick-Aim):
5. KickAimPPO: as KickPPO (kick parameters and std trained, whole critic),
   from a Stage 2 policy's actor and critic ($K1_KICK_INIT; default
   policies/k1_kick.pt, the swing15 clip), on that policy's clip, with the shooting
   rewards ramping up (env_cfg shooting_ramp_steps). No critic warm-up: the
   critic already knows the tracking returns, and the ramp starts the
   shooting ones at 0, so it can follow them as they grow.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from k1_contract import KICK_POLICY
from rsl_rl.algorithms import PPO
from rsl_rl.utils.utils import resolve_optimizer

from k1_mjlab.critic_only import CriticOnlyPPO, load_booster_actor, load_critic

POLICIES = Path(__file__).resolve().parent.parent / "policies"
KICK_CRITIC_CHECKPOINT = POLICIES / "k1_kick_critic_warm.pt"
KICK_V1_CHECKPOINT = POLICIES / "k1_kick_v1.pt"
KICK_WALK_STD = 0.2  # about kick_v1's final std (0.19)
KICK_CHECKPOINT = KICK_POLICY  # the current kick (swing15 clip)


def kick_init_checkpoint() -> str:
    return os.environ.get("K1_KICK_INIT", str(KICK_V1_CHECKPOINT))


def load_gated_actor(actor: torch.nn.Module, checkpoint) -> None:
    """A gated actor saved by a kick run (strict: same network)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor.load_state_dict(state)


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
        self.load_start()
        trained = self.trained_actor_parameters()
        ids = {id(p) for p in trained}
        for p in self.actor.parameters():
            p.requires_grad_(id(p) in ids)
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            [*trained, *self.critic.parameters()], lr=self.learning_rate
        )

    def trained_actor_parameters(self) -> list[torch.nn.Parameter]:
        return [*self.actor.kick_parameters(), *actor_std_parameters(self.actor)]

    def load_start(self) -> None:
        load_booster_actor(self.actor)
        load_critic(self.critic, os.environ.get("K1_KICK_CRITIC", KICK_CRITIC_CHECKPOINT))

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


class KickWalkCriticWarmupPPO(CriticOnlyPPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)  # actor frozen
        load_gated_actor(self.actor, kick_init_checkpoint())
        load_critic(self.critic, kick_init_checkpoint())

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


class KickWalkPPO(KickPPO):
    def load_start(self) -> None:
        load_gated_actor(self.actor, kick_init_checkpoint())
        load_critic(self.critic, os.environ.get("K1_KICK_CRITIC", kick_init_checkpoint()))
        std = float(os.environ.get("K1_KICK_STD", KICK_WALK_STD))
        with torch.no_grad():
            for p in actor_std_parameters(self.actor):
                p.fill_(std)

    def trained_actor_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.actor.kick_parameters())  # the std stays fixed


def aim_start_checkpoint() -> str:
    """Where Booster-K1-Kick-Aim starts: $K1_KICK_INIT, else k1_kick.pt."""
    return os.environ.get("K1_KICK_INIT", str(KICK_CHECKPOINT))


class KickAimPPO(KickPPO):
    def load_start(self) -> None:
        start = aim_start_checkpoint()
        load_gated_actor(self.actor, start)
        load_critic(self.critic, start)
