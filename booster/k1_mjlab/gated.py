"""An rsl_rl MLP whose first layer has a hard-zero gate on the kick inputs.

The input is [walk obs | kick obs | mode one-hot]. A plain first layer
computes W x + b. Split W by columns, and this is the same thing written in
three parts:

    h1 = W_loco x_loco + b  +  g * (W_kick x_kick + b_kick)

with g = the "kick" bit of the mode one-hot (0 or 1). So:

- in loco mode g = 0 and h1 = W_loco x_loco + b: the kick inputs and kick
  weights cannot touch the walk, whatever values they hold;
- W_kick and b_kick start at 0, so even in kick mode the network starts out
  computing exactly what the walk network computes.

b_kick plays the role of the one-hot's kick column (weight times 1). The
loco column would only add a constant to b in loco mode, so it is left out:
that keeps loco mode bit-for-bit the original network.

Everything after the first layer (hidden layers 2-4, the output layer, the
action std) is shared by both modes. Phase 3a trains only W_kick and b_kick
(``kick_parameters``), which leaves the walk unchanged by construction.

Observation normalization (the critic has it): the normalizer subtracts a mean
and divides by a std, so after it a gated 0 is no longer 0, and the mode bits
are no longer 0 and 1. ``get_latent`` therefore puts the raw mode bits back
and re-applies the gate after normalizing. The walk part's statistics are
frozen at their loaded values (critic_v1's): kick states would otherwise shift
them and with them every walk prediction. The kick part's statistics are
updated from kick-mode rows only.
"""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from torch import nn

MODE_GROUP = "mode"
KICK_SUFFIX = "_kick"


class GatedFirstLayer(nn.Module):
    def __init__(self, first: nn.Linear, loco_dim: int, kick_dim: int, mode_dim: int):
        super().__init__()
        if first.in_features != loco_dim + kick_dim + mode_dim:
            raise ValueError("input width does not match the observation groups")
        self.loco_dim, self.kick_dim, self.mode_dim = loco_dim, kick_dim, mode_dim
        out = first.out_features
        self.loco = nn.Linear(loco_dim, out)
        with torch.no_grad():  # keep rsl_rl's initialization for the walk part
            self.loco.weight.copy_(first.weight[:, :loco_dim])
            self.loco.bias.copy_(first.bias)
        self.kick = nn.Linear(kick_dim, out, bias=False)
        self.kick_bias = nn.Parameter(torch.zeros(out))
        nn.init.zeros_(self.kick.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loco = x[..., : self.loco_dim]
        kick = x[..., self.loco_dim : self.loco_dim + self.kick_dim]
        gate = x[..., -1:]  # the kick bit of the one-hot, 0 or 1
        return self.loco(loco) + gate * (self.kick(kick) + self.kick_bias)


class GatedMLPModel(MLPModel):
    """MLPModel with GatedFirstLayer. Observation groups must be ordered
    walk group(s), then groups named "*_kick", then "mode"."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        groups = list(self.obs_groups)
        if groups[-1] != MODE_GROUP:
            raise ValueError(f"last observation group must be '{MODE_GROUP}', got {groups}")
        kick = [g for g in groups[:-1] if g.endswith(KICK_SUFFIX)]
        loco = [g for g in groups[:-1] if not g.endswith(KICK_SUFFIX)]
        if groups[:-1] != loco + kick:
            raise ValueError(f"walk groups must come before kick groups, got {groups}")
        width = lambda names: sum(obs[g].shape[-1] for g in names)  # noqa: E731
        self.loco_dim, self.kick_dim = width(loco), width(kick)
        self.mode_dim = obs[MODE_GROUP].shape[-1]
        self.mlp[0] = GatedFirstLayer(self.mlp[0], self.loco_dim, self.kick_dim, self.mode_dim)

    def kick_parameters(self) -> list[nn.Parameter]:
        """The parameters only kick mode uses (phase 3a trains just these)."""
        first = self.mlp[0]
        return [first.kick.weight, first.kick_bias]

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        if not self.obs_normalization:
            return raw
        latent = self.obs_normalizer(raw)
        start, end = self.loco_dim, self.loco_dim + self.kick_dim
        gate = raw[..., -1:]
        return torch.cat([latent[..., :start], latent[..., start:end] * gate, raw[..., end:]], dim=-1)

    def update_normalization(self, obs) -> None:
        if not self.obs_normalization:
            return
        raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        kick_rows = raw[:, -1] > 0.5
        if not kick_rows.any():
            return
        norm, n = self.obs_normalizer, self.loco_dim
        frozen = [buf[..., :n].clone() for buf in (norm._mean, norm._var, norm._std)]
        norm.update(raw[kick_rows])
        for buf, old in zip((norm._mean, norm._var, norm._std), frozen):
            buf[..., :n] = old

    def as_jit(self):
        raise NotImplementedError("export of the gated model is not written yet")

    def as_onnx(self):
        raise NotImplementedError("export of the gated model is not written yet")


def load_plain_into(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load a plain MLPModel's state dict (mlp.*, obs_normalizer.*) into
    ``model``. For a GatedMLPModel the first layer's weights go into its walk
    part and the normalizer's statistics into its walk slice; the kick part
    keeps its zeros. For a plain MLPModel this is load_state_dict(strict)."""
    device = next(model.parameters()).device
    state = {k: v.to(device) for k, v in state.items()}
    if not isinstance(model, GatedMLPModel) or "mlp.0.loco.weight" in state:
        model.load_state_dict(state)  # plain into plain, or gated into gated
        return
    own = model.state_dict()
    for key, value in state.items():
        if key.startswith("mlp.0."):
            key = key.replace("mlp.0.", "mlp.0.loco.")
        if key.startswith("obs_normalizer._") and value.shape != own[key].shape:
            target = own[key].clone()  # walk slice from `state`, kick/mode keep 0 mean, 1 var
            target[..., : value.shape[-1]] = value
            value = target
        if key not in own or own[key].shape != value.shape:
            raise KeyError(f"cannot load {key} {tuple(value.shape)}")
        own[key] = value
    model.load_state_dict(own)
