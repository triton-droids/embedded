"""Shared walking clock geometry, independent of mjlab task registration."""

import torch

GAIT_CYCLE_PERIOD_S = 1.0
GAIT_STANCE_FRACTION = 0.6


def support_schedule(phase: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """Expected loaded feet, ordered left/right; standing requests both down."""
    local = torch.stack((phase, (phase + 0.5) % 1.0), dim=-1)
    return (local < GAIT_STANCE_FRACTION) | ~moving.unsqueeze(-1)


def swing_progress(phase: torch.Tensor) -> torch.Tensor:
    """Per-foot progress from lift-off (0) to touchdown (1); zero in stance."""
    local = torch.stack((phase, (phase + 0.5) % 1.0), dim=-1)
    return ((local - GAIT_STANCE_FRACTION) / (1.0 - GAIT_STANCE_FRACTION)).clamp(0.0, 1.0)


def left_support_weight(phase: torch.Tensor) -> torch.Tensor:
    """Blend right->left in first DS, left->right in second; constant in SS."""
    half = torch.remainder(phase, 0.5)
    double_support = GAIT_STANCE_FRACTION - 0.5
    blend = (half / double_support).clamp(0.0, 1.0)
    blend = blend.square() * (3.0 - 2.0 * blend)
    return torch.where(phase < 0.5, blend, 1.0 - blend)
