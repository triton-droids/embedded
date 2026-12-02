"""Offline LIPM-MPC trajectory conversion and annealed phase reference prior.

Bridges `walk_ref.py` phase-binned joint poses (recorded from the ROS 2
LIPM MPC + WBC controller in `+Y` forward / `ankle_joint` coordinates) into
`humanoid_mjlab`'s closed-chain four-bar representation (`ankle_crank_joint`
+ `ankle_rod_joint`).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from humanoid_mjlab.sim2real_bridge import (
    MOTOR_JOINT_NAMES,
    PASSIVE_JOINT_NAMES,
    ROBOT_XML,
)

ALL_HINGE_NAMES: tuple[str, ...] = MOTOR_JOINT_NAMES + PASSIVE_JOINT_NAMES


def _side_closure_residual(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    eq_id: int,
    crank_adr: int,
    rod_adr: int,
    crank: float,
    rod: float,
) -> np.ndarray:
    data.qpos[crank_adr] = crank
    data.qpos[rod_adr] = rod
    mujoco.mj_kinematics(model, data)
    mujoco.mj_fwdPosition(model, data)
    mask = (data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (data.efc_id == eq_id)
    return data.efc_pos[mask].copy()


def solve_ankle_fourbar(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    left_ankle: float,
    right_ankle: float,
    *,
    max_iters: int = 25,
    tol: float = 1e-8,
) -> tuple[float, float, float, float, float]:
    """Solve `(left_crank, left_rod, right_crank, right_rod, max_gap)` on `full_body.xml`."""
    mujoco.mj_resetData(model, data)
    results: dict[str, tuple[float, float]] = {}
    worst_gap = 0.0

    for side, target_ankle in (("left", float(left_ankle)), ("right", float(right_ankle))):
        ankle_adr = int(model.jnt_qposadr[model.joint(f"{side}_ankle_joint").id])
        crank_adr = int(model.jnt_qposadr[model.joint(f"{side}_ankle_crank_joint").id])
        rod_adr = int(model.jnt_qposadr[model.joint(f"{side}_ankle_rod_joint").id])
        eq_id = int(model.equality(f"{side}_ankle_linkage").id)

        data.qpos[ankle_adr] = target_ankle
        # Near zero, crank ~ 0.98 * ankle and rod ~ -ankle.
        x = np.array([target_ankle, -target_ankle], dtype=float)
        eps = 1e-6
        for _ in range(max_iters):
            r = _side_closure_residual(model, data, eq_id, crank_adr, rod_adr, x[0], x[1])
            gap = float(np.max(np.abs(r)))
            if gap < tol:
                break
            jac = np.zeros((len(r), 2), dtype=float)
            for j in range(2):
                xp = x.copy()
                xm = x.copy()
                xp[j] += eps
                xm[j] -= eps
                rp = _side_closure_residual(model, data, eq_id, crank_adr, rod_adr, xp[0], xp[1])
                rm = _side_closure_residual(model, data, eq_id, crank_adr, rod_adr, xm[0], xm[1])
                jac[:, j] = (rp - rm) / (2.0 * eps)
            jtj = jac.T @ jac + 1e-10 * np.eye(2)
            dx = np.linalg.solve(jtj, -(jac.T @ r))
            # Backtracking line search to avoid jumping to another branch.
            step = 1.0
            while step > 1e-3:
                cand = x + step * dx
                rc = _side_closure_residual(
                    model, data, eq_id, crank_adr, rod_adr, cand[0], cand[1]
                )
                if float(np.linalg.norm(rc)) < float(np.linalg.norm(r)):
                    x = cand
                    break
                step *= 0.5
            else:
                x = x + 0.25 * dx

        final_r = _side_closure_residual(model, data, eq_id, crank_adr, rod_adr, x[0], x[1])
        worst_gap = max(worst_gap, float(np.max(np.abs(final_r))))
        results[side] = (float(x[0]), float(x[1]))

    lc, lr = results["left"]
    rc, rr = results["right"]
    return lc, lr, rc, rr, worst_gap


def convert_walk_ref(
    src_path: Path | str,
    out_path: Path | str | None = None,
    *,
    robot_xml: Path = ROBOT_XML,
    tol: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Convert a `walk_ref.py` NPZ (`*_ankle_joint`) into closed-chain `mjlab` references."""
    with np.load(src_path, allow_pickle=False) as src:
        phase = src["phase"].astype(np.float64).copy()
        q_src = src["q_ref"].astype(np.float64).copy()
        src_names = [str(n) for n in src["joint_names"]]
        period = float(src["period"])
        stance = float(src["stance"])
        extra = {
            k: src[k].copy()
            for k in ("stride", "vx_range", "q_nominal")
            if k in src.files
        }

    src_index = {name: idx for idx, name in enumerate(src_names)}
    for side in ("left", "right"):
        if f"{side}_ankle_joint" not in src_index:
            raise ValueError(f"Expected {side}_ankle_joint in source walk_ref joint_names")

    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    data = mujoco.MjData(model)

    bins = len(phase)
    q_motors = np.zeros((bins, len(MOTOR_JOINT_NAMES)), dtype=np.float32)
    q_full = np.zeros((bins, len(ALL_HINGE_NAMES)), dtype=np.float32)
    full_idx = {name: idx for idx, name in enumerate(ALL_HINGE_NAMES)}
    max_gap = 0.0

    for b in range(bins):
        left_ankle = float(q_src[b, src_index["left_ankle_joint"]])
        right_ankle = float(q_src[b, src_index["right_ankle_joint"]])
        lc, lr, rc, rr, gap = solve_ankle_fourbar(model, data, left_ankle, right_ankle)
        max_gap = max(max_gap, gap)
        if gap > tol:
            raise RuntimeError(
                f"Four-bar closure exceeded tol ({gap:.3e} > {tol:.3e}) at bin {b}"
            )
        solved = {
            "left_ankle_joint": left_ankle,
            "left_ankle_crank_joint": lc,
            "left_ankle_rod_joint": lr,
            "right_ankle_joint": right_ankle,
            "right_ankle_crank_joint": rc,
            "right_ankle_rod_joint": rr,
        }
        for j, name in enumerate(MOTOR_JOINT_NAMES):
            val = solved[name] if name in solved else float(q_src[b, src_index[name]])
            q_motors[b, j] = val
            q_full[b, full_idx[name]] = val
        for name in PASSIVE_JOINT_NAMES:
            q_full[b, full_idx[name]] = solved[name]

    result: dict[str, np.ndarray] = {
        "phase": phase.astype(np.float32),
        "q_ref": q_motors,
        "q_ref_full": q_full,
        "joint_names": np.asarray(MOTOR_JOINT_NAMES),
        "full_joint_names": np.asarray(ALL_HINGE_NAMES),
        "period": np.float32(period),
        "stance": np.float32(stance),
        "max_closure_gap": np.float32(max_gap),
        **extra,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_p, **result)
    return result


class PhaseReferenceTracker:
    """Batched PyTorch phase-interpolated MPC reference reward with linear annealing."""

    def __init__(
        self,
        ref_npz: Path | str,
        *,
        sigma: float = 0.25,
        joint_indices: np.ndarray | list[int] | None = None,
        device: str | torch.device = "cpu",
    ):
        if sigma <= 0.0:
            raise ValueError("sigma must be positive")
        self.sigma = float(sigma)
        with np.load(ref_npz, allow_pickle=False) as ref:
            phases = ref["phase"].astype(np.float32)
            q_ref = ref["q_ref"].astype(np.float32)
        if phases.ndim != 1 or len(phases) == 0:
            raise ValueError("phase must be a non-empty 1D array")
        self.phases = torch.as_tensor(phases, device=device)
        self.q_ref = torch.as_tensor(q_ref, device=device)
        self.joint_indices = (
            None
            if joint_indices is None
            else torch.as_tensor(joint_indices, dtype=torch.long, device=device)
        )

    def interpolate(self, phase: torch.Tensor) -> torch.Tensor:
        """Circular linear interpolation over `self.phases` for batched phase in [0, 1)."""
        p = torch.remainder(phase, 1.0)
        n = len(self.phases)
        right = torch.searchsorted(self.phases, p, right=True)
        left = right - 1
        lo = torch.where(left >= 0, self.phases[left.clamp(min=0)], self.phases[-1] - 1.0)
        hi = torch.where(right < n, self.phases[right.clamp(max=n - 1)], self.phases[0] + 1.0)
        w = ((p - lo) / (hi - lo).clamp(min=1e-6)).unsqueeze(-1)
        q_lo = self.q_ref[left % n]
        q_hi = self.q_ref[right % n]
        return (1.0 - w) * q_lo + w * q_hi

    @staticmethod
    def anneal_scale(progress: float, anneal_end: float = 0.5) -> float:
        """Linearly anneal from 1.0 at progress=0 to 0.0 at progress>=anneal_end."""
        if anneal_end <= 0.0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - float(progress) / float(anneal_end)))

    def reward(
        self,
        joint_pos: torch.Tensor,
        phase: torch.Tensor,
        moving_mask: torch.Tensor,
        *,
        progress: float = 0.0,
        anneal_end: float = 1.0,
    ) -> torch.Tensor:
        """Return Gaussian pose-match score in [0, 1] gated by `moving_mask` and annealed."""
        scale = self.anneal_scale(progress, anneal_end=anneal_end)
        if scale <= 0.0:
            return torch.zeros(joint_pos.shape[0], dtype=joint_pos.dtype, device=joint_pos.device)
        q_target = self.interpolate(phase)
        if self.joint_indices is not None:
            err = joint_pos[:, self.joint_indices] - q_target[:, self.joint_indices]
        else:
            err = joint_pos - q_target
        match = torch.exp(-err.square().sum(dim=-1) / self.sigma)
        return scale * match * moving_mask.to(joint_pos.dtype)
