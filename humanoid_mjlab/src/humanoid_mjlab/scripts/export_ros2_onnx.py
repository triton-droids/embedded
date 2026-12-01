"""Export an RSL-RL humanoid checkpoint (`model_*.pt`) to ONNX with ROS 2 contract metadata.

Runs standalone with torch + onnx (no mjlab GPU session required), embedding
`joint_names`, `default_joint_pos`, `action_scale`, PD gains, target bounds,
`frame_convention`, and `ankle_space` inside ONNX `custom_metadata_map`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
import torch
import torch.nn as nn

from humanoid_mjlab.sim2real_bridge import (
    MOTOR_JOINT_NAMES,
    ROBOT_XML,
    contract_vectors,
)

SIM2REAL_OBS_NAMES = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "gait_clock",
    "twist",
)
PRIVILEGED_OBS_NAMES = ("base_lin_vel",) + SIM2REAL_OBS_NAMES


class ExportableActor(nn.Module):
    """Inference-only actor wrapping optional EmpiricalNormalization + MLP."""

    def __init__(
        self,
        mlp: nn.Sequential,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
    ):
        super().__init__()
        self.mlp = mlp
        if obs_mean is not None and obs_std is not None:
            self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32))
            self.register_buffer(
                "obs_std", torch.as_tensor(obs_std, dtype=torch.float32).clamp(min=1e-6)
            )
        else:
            self.obs_mean = None
            self.obs_std = None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.obs_mean is not None and self.obs_std is not None:
            obs = (obs - self.obs_mean) / self.obs_std
        return self.mlp(obs)


def _activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation {name!r}")


def _extract_normalizer(state_dicts: Sequence[dict]) -> tuple[np.ndarray | None, np.ndarray | None]:
    mean = var = std = None
    for sd in state_dicts:
        for k, v in sd.items():
            kl = k.lower()
            if "critic" in kl:
                continue
            if "normaliz" in kl or "obs_norm" in kl:
                arr = v.detach().cpu().numpy().astype(np.float32).reshape(-1)
                if kl.endswith(("mean", "_mean", "running_mean")):
                    mean = arr
                elif kl.endswith(("var", "_var", "running_var")):
                    var = arr
                elif kl.endswith(("std", "_std")):
                    std = arr
    if mean is None:
        return None, None
    if std is not None:
        return mean, std
    if var is not None:
        return mean, np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
    return None, None


def extract_actor_from_checkpoint(
    checkpoint: dict,
    *,
    activation: str = "elu",
) -> tuple[ExportableActor, int, int]:
    """Reconstruct an `ExportableActor` from an RSL-RL checkpoint dictionary."""
    candidates = []
    for key in ("model_state_dict", "actor_state_dict", "policy_state_dict"):
        if isinstance(checkpoint.get(key), dict):
            candidates.append(checkpoint[key])
    if not candidates and isinstance(checkpoint, dict):
        candidates.append(checkpoint)
    if isinstance(checkpoint.get("obs_norm_state_dict"), dict):
        candidates.append({"actor_obs_normalizer." + k: v for k, v in checkpoint["obs_norm_state_dict"].items()})

    # Collect linear weights belonging to the actor MLP.
    layer_weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    layer_pat = re.compile(r"^(?:actor\.(?:mlp\.)?|mlp\.)?(\d+)\.(weight|bias)$")
    raw_by_idx: dict[int, dict[str, torch.Tensor]] = {}
    for sd in candidates:
        for k, v in sd.items():
            if "critic" in k.lower():
                continue
            m = layer_pat.match(k)
            if not m:
                continue
            idx, kind = int(m.group(1)), m.group(2)
            raw_by_idx.setdefault(idx, {})[kind] = v.detach().cpu().float()

    for idx in sorted(raw_by_idx):
        entry = raw_by_idx[idx]
        if "weight" in entry and "bias" in entry:
            layer_weights[idx] = (entry["weight"], entry["bias"])

    if not layer_weights:
        raise ValueError("No actor linear layers found in checkpoint")

    sorted_indices = sorted(layer_weights)
    modules: list[nn.Module] = []
    for pos, idx in enumerate(sorted_indices):
        w, b = layer_weights[idx]
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        modules.append(lin)
        if pos < len(sorted_indices) - 1:
            modules.append(_activation(activation))

    obs_dim = int(layer_weights[sorted_indices[0]][0].shape[1])
    act_dim = int(layer_weights[sorted_indices[-1]][0].shape[0])
    mean, std = _extract_normalizer(candidates)
    if mean is not None and len(mean) != obs_dim:
        mean = std = None

    actor = ExportableActor(nn.Sequential(*modules), obs_mean=mean, obs_std=std)
    actor.eval()
    return actor, obs_dim, act_dim


def export_checkpoint_to_onnx(
    checkpoint_path: Path | str,
    out_path: Path | str,
    *,
    observation_names: Sequence[str] | None = None,
    task_id: str = "Mjlab-Velocity-Flat-Humanoid-Sim2Real",
    activation: str = "elu",
    robot_xml: Path = ROBOT_XML,
    opset: int = 17,
) -> Path:
    """Export an RSL-RL `.pt` checkpoint to ONNX with embedded ROS 2 contract metadata."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor, obs_dim, act_dim = extract_actor_from_checkpoint(ckpt, activation=activation)
    if act_dim != len(MOTOR_JOINT_NAMES):
        raise ValueError(f"Expected {len(MOTOR_JOINT_NAMES)} actions, got {act_dim}")

    if observation_names is None:
        # Infer whether base_lin_vel (3) is included: 63/65 without, 66/68 with.
        obs_names = PRIVILEGED_OBS_NAMES if obs_dim in (66, 68) else SIM2REAL_OBS_NAMES
        if obs_dim in (60,):
            obs_names = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")
        elif obs_dim in (63, 66):
            obs_names = tuple(n for n in obs_names if n != "gait_clock")
    else:
        obs_names = tuple(observation_names)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    torch.onnx.export(
        actor,
        dummy_obs,
        str(out_p),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=opset,
        dynamo=False,
    )

    vec = contract_vectors(MOTOR_JOINT_NAMES, robot_xml)
    meta_map = {
        "format": "mjlab_locomotion_onnx_v1",
        "task_id": task_id,
        "control_hz": "50.0",
        "frame_convention": "+X_forward_+Y_left_+Z_up",
        "ankle_space": "crank_joint",
        "observation_names": ",".join(obs_names),
        "joint_names": ",".join(MOTOR_JOINT_NAMES),
        **{k: ",".join(f"{float(v):.8g}" for v in arr) for k, arr in vec.items()},
    }
    model = onnx.load(str(out_p))
    for k, v in meta_map.items():
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.save(model, str(out_p))

    sha256 = hashlib.sha256(out_p.read_bytes()).hexdigest()
    sidecar = {
        "onnx_file": out_p.name,
        "onnx_sha256": sha256,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        **meta_map,
    }
    out_p.with_suffix(".contract.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-id", default="Mjlab-Velocity-Flat-Humanoid-Sim2Real")
    parser.add_argument("--activation", default="elu")
    parser.add_argument("--robot-xml", type=Path, default=ROBOT_XML)
    args = parser.parse_args()

    out = export_checkpoint_to_onnx(
        args.checkpoint,
        args.output,
        task_id=args.task_id,
        activation=args.activation,
        robot_xml=args.robot_xml,
    )
    print(f"Exported {out} and {out.with_suffix('.contract.json')}")


if __name__ == "__main__":
    main()
