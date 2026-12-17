"""Antioch scenario: the kick success table (k1_mjlab/scripts/kick_table.py)
for one checkpoint, on a session's GPU.

    antioch scenario run kick_table --session <session id>
    antioch scenario run kick_table --set checkpoint=<project path> --set stop_s=0.5

The scenario runner's Python has no mjlab, so the body runs the script with
the image's $MJLAB_PYTHON. Results: one entry per row (no_fall, and with a
ball hit, ball_speed, dir_error_deg); artifacts: kick_table.png, .md, .json.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import antioch

PROJECT = Path(__file__).resolve().parents[2]


@antioch.scenario(config=None, tags=["k1", "kick", "eval"])
def kick_table(
    run: antioch.ScenarioRun,
    checkpoint: str = antioch.param("booster/policies/k1_kick_v1.pt",
                                    description="Gated kick checkpoint, relative to the project"),
    speeds: str = antioch.param("0,0.25,0.5,1", description="Walk speeds before the kick, fractions of top speed"),
    num_envs: int = antioch.param(1024, description="Envs (kicks) per row", ge=1),
    walk_s: float = antioch.param(2.0, description="Seconds of walking before the stop", ge=0.0),
    walk_jitter: float = antioch.param(1.0, description="Walk time is random in [walk_s, walk_s + this] s, so stops land at different gait phases", ge=0.0),
    stop_s: float = antioch.param(1.0, description="Seconds stopped before the kick", ge=0.0),
    after_s: float = antioch.param(1.0, description="Seconds after the clip that still count", ge=0.0),
    ball: bool = antioch.param(False, description="A real ball, and the ball columns"),
    seed: int = antioch.param(0),
) -> None:
    """Kick success table: no fall (and with a ball, hit) by walk speed before the kick."""
    out = Path(tempfile.mkdtemp(prefix="kick_table_"))
    python = os.environ.get("MJLAB_PYTHON", "/opt/mjlab/.venv/bin/python")
    cmd = [python, "-u", "-m", "k1_mjlab.scripts.kick_table",
           "--checkpoint", str(PROJECT / checkpoint),
           "--speeds", *speeds.replace(",", " ").split(),
           "--num-envs", str(num_envs), "--walk-s", str(walk_s), "--walk-jitter", str(walk_jitter),
           "--stop-s", str(stop_s),
           "--after-s", str(after_s), "--seed", str(seed), "--out", str(out)]
    if ball:
        cmd.append("--ball")
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "booster"), MUJOCO_GL="egl")
    subprocess.run(cmd, cwd=PROJECT, env=env, check=True)

    result = json.loads((out / "kick_table.json").read_text())
    result["checkpoint"] = checkpoint
    rows = {}
    for r in result["rows"]:
        key = f"speed_{r['fraction']:g}"
        rows[key] = {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
    run.add_results({"rows": rows, "num_envs": num_envs, "stop_s": stop_s, "ball": ball})
    for name in ("kick_table.png", "kick_table.md", "kick_table.json"):
        run.add_artifact(out / name)
