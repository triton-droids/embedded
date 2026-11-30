"""Solve the walking reset for a chosen knee bend with native MuJoCo kinematics.

Run: mjlab/.venv/bin/python -m humanoid_mjlab.scripts.fit_crouch --knee-deg 38
Prints CROUCH_HEIGHT and CROUCH_JOINT_POS to paste into crouch.py.

Knees, thighs, arms, and root orientation (upright) are held fixed. Per side,
the solver picks hip pitch (hip1), hip roll (hip2), foot (ankle), crank, and
rod, plus the root height, so that:
- each sole box is level (its z axis vertical),
- both ankle four-bar connect constraints are closed,
- the soles are side by side (same fore/aft position),
- the whole-body COM is centered fore/aft between the two soles.

The CAD legs are not mirror images, so with equal knee bends the two soles
cannot both sit at the same height. The lower sole is placed 1 mm above the
ground; the other ends up slightly higher (printed below).
"""

import argparse
import math

import mujoco
import numpy as np
from mjlab.scene import Scene
from scipy.optimize import least_squares

from humanoid_mjlab.robot.crouch import CROUCH_HEIGHT, CROUCH_JOINT_POS
from humanoid_mjlab.tasks.walk.env_cfg import make_env_cfg

SOLE_GAP = 0.001  # m, lower sole above the ground
FREE = ("hip1", "hip2", "ankle", "ankle_crank", "ankle_rod")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knee-deg", type=float, required=True)
    args = parser.parse_args()

    cfg = make_env_cfg()
    cfg.scene.num_envs = 1
    m = Scene(cfg.scene, device="cpu").compile()
    d = mujoco.MjData(m)

    pose = dict(CROUCH_JOINT_POS)
    for side in ("left", "right"):
        pose[f"{side}_knee_joint"] = -math.radians(args.knee_deg)
    names = [f"{side}_{j}_joint" for side in ("left", "right") for j in FREE]
    adr = {n: m.jnt_qposadr[m.joint("robot/" + n).id] for n in pose}
    soles = [
        m.geom(f"robot/{side}_foot_collision_box").id for side in ("left", "right")
    ]
    root = m.body("robot/floating_base").id
    equality = mujoco.mjtConstraint.mjCNSTR_EQUALITY

    def apply(x: np.ndarray) -> None:
        d.qpos[:] = 0.0
        d.qpos[2] = x[0]
        d.qpos[3] = 1.0  # identity root orientation
        for n, v in pose.items():
            d.qpos[adr[n]] = v
        for n, v in zip(names, x[1:], strict=True):
            d.qpos[adr[n]] = v
        mujoco.mj_forward(m, d)

    def sole_gaps() -> np.ndarray:
        return np.array([d.geom_xpos[g, 2] - m.geom_size[g, 2] for g in soles])

    def residual(x: np.ndarray) -> np.ndarray:
        apply(x)
        out = []
        for g in soles:
            rot = d.geom_xmat[g].reshape(3, 3)
            out += [rot[0, 2], rot[1, 2]]  # level sole
        out += list(d.efc_pos[d.efc_type == equality])  # closed four-bars
        left_x, right_x = d.geom_xpos[soles[0], 0], d.geom_xpos[soles[1], 0]
        out.append(left_x - right_x)  # soles side by side
        out.append(d.subtree_com[root, 0] - 0.5 * (left_x + right_x))  # COM centered
        out.append(sole_gaps().mean() - SOLE_GAP)  # sets the root height
        return np.array(out)

    x0 = np.array([CROUCH_HEIGHT] + [pose[n] for n in names])
    x = least_squares(residual, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    r = residual(x)
    x[0] += SOLE_GAP - sole_gaps().min()  # lift so the lower sole is at SOLE_GAP
    apply(x)
    gaps = sole_gaps()

    for n, v in zip(names, x[1:], strict=True):
        pose[n] = float(v)
    for n, v in pose.items():
        j = m.joint("robot/" + n).id
        lo, hi = m.jnt_range[j]
        if m.jnt_limited[j] and not lo <= v <= hi:
            raise SystemExit(f"{n} = {v:.4f} outside its range [{lo:.4f}, {hi:.4f}]")

    print(f"# knee {args.knee_deg} deg, max residual {np.max(abs(r[:-1])):.2e}")
    print(
        f"# sole bottoms above ground: left {1e3 * gaps[0]:.2f} mm, right {1e3 * gaps[1]:.2f} mm"
    )
    print(f"CROUCH_HEIGHT = {float(x[0])!r}")
    print("CROUCH_JOINT_POS = {")
    for n, v in pose.items():
        print(f'    "{n}": {v!r},')
    print("}")


if __name__ == "__main__":
    main()
