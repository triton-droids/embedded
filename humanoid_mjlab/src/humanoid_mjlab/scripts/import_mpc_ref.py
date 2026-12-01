"""Convert a ROS 2 `walk_ref.py` NPZ (LIPM MPC reference) to mjlab crank/rod format.

Usage:
  PYTHONPATH=humanoid_mjlab/src python3 -m humanoid_mjlab.scripts.import_mpc_ref \
      --src mpc_ref.npz --out mpc_ref_mjlab.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from humanoid_mjlab.sim2real_bridge import ROBOT_XML
from humanoid_mjlab.mpc_ref import convert_walk_ref


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Input walk_ref.py .npz")
    parser.add_argument("--out", type=Path, required=True, help="Output mjlab .npz")
    parser.add_argument("--robot-xml", type=Path, default=ROBOT_XML)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args()

    out = convert_walk_ref(args.src, args.out, robot_xml=args.robot_xml, tol=args.tol)
    print(
        f"Converted {len(out['phase'])} bins -> {args.out} "
        f"(max_closure_gap={float(out['max_closure_gap']):.3e} m)"
    )


if __name__ == "__main__":
    main()
