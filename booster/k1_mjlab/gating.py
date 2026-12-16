"""Hard mode gates for reward (and termination) terms, arXiv 2609.38852 Eq. 2:

    r_t = sum over terms  g_term(mode) * weight * r_term,   g in {0, 1}

``gate(term_cfg, LOCO)`` returns a copy of a term that computes exactly what
the original computes in envs whose mode is loco, and exactly 0 (or False,
for a termination) in the others. Not a smaller weight: a hard 0, so a walk
term adds nothing to a kick's return and gives the kick no gradient, and the
other way round. The paper's ablation: discounting instead of zeroing (0.1x or
0.5x) made walking-backward tracking worse, 0.46 -> 0.58 -> 0.79.

How: the copy's ``func`` is ``mode_gated``, a manager term class that holds
the original function (or builds the original class term) and multiplies its
output by the mode mask. The original's own params are passed through
unchanged, so mjlab still resolves its SceneEntityCfgs.
"""

from __future__ import annotations

import dataclasses
import inspect

import torch
from mjlab.managers.manager_base import ManagerTermBase

LOCO, KICK = "loco", "kick"
# Prefixed: wrapped terms have their own "command_name" etc.
_GATE_PARAMS = ("gate_inner", "gate_mode", "gate_command")


def mode_mask(env, mode: str, command_name: str = "task") -> torch.Tensor:
    """True for the envs currently in ``mode``."""
    is_kick = env.command_manager.get_term(command_name).is_kick
    if mode == KICK:
        return is_kick
    if mode == LOCO:
        return ~is_kick
    raise ValueError(f"unknown mode {mode!r}")


class mode_gated(ManagerTermBase):
    """The wrapped term in envs of one mode, a hard 0 / False elsewhere."""

    def __init__(self, cfg, env):
        super().__init__(env)
        inner = cfg.params["gate_inner"]
        if inspect.isclass(inner):  # a class term: build it as mjlab would
            own = {k: v for k, v in cfg.params.items() if k not in _GATE_PARAMS}
            inner = inner(cfg=dataclasses.replace(cfg, func=inner, params=own), env=env)
        self.inner = inner

    def __call__(self, env, gate_inner, gate_mode, gate_command="task", **params):
        del gate_inner  # the built one is self.inner
        value = self.inner(env, **params)
        active = mode_mask(env, gate_mode, gate_command)
        if value.dtype == torch.bool:
            return value & active
        return value * active.to(value.dtype)

    def reset(self, env_ids=None):
        if hasattr(self.inner, "reset") and callable(self.inner.reset):
            self.inner.reset(env_ids=env_ids)


def gate(term_cfg, mode: str, command_name: str = "task"):
    """A copy of ``term_cfg`` (reward or termination) active only in ``mode``."""
    if term_cfg.func is mode_gated:
        raise ValueError("term is already gated")
    params = {**term_cfg.params, "gate_inner": term_cfg.func, "gate_mode": mode, "gate_command": command_name}
    return dataclasses.replace(term_cfg, func=mode_gated, params=params)
