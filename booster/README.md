# Booster K1

Work on the Booster K1 for RoboCup: start from Booster's own walking policy and
train a kick from it.

The aim is RoboCup 2027 (Humanoid Soccer League, Middle division); see
[../docs/robocup-2027-qualification.md](../docs/robocup-2027-qualification.md). The Middle
division plays with a FIFA size 3 or 4 ball on 20–30 mm artificial turf. The kick below
was trained with a size 1 ball on a flat floor.

## Contents

| Path | What it is | Source |
|---|---|---|
| `assets/K1/K1_22dof.xml` + `meshes/` | K1 MuJoCo model, 22 joints | `booster_assets` (BSD-3), see `UPSTREAM.txt` |
| `policies/k1_walk.pt` | Booster's pre-trained K1 walking policy (TorchScript) | `booster_deploy` (Apache-2.0), see `UPSTREAM.txt` |
| `policies/k1_kick.pt` | The current kick policy (gated: walk part = `k1_walk.pt`), on clip `kick_R_p000_t01_swing15` | ours, see `policies/UPSTREAM.txt` |
| `policies/k1_kick_v1.pt`, `*_critic*.pt` | The first kick (clip `kick_R_p000_t01`) and the critics training starts from | ours |
| `k1_contract.py` | The policy contract: joint order, default pose, gains, scales | ours, from `booster_deploy` |
| `k1_walk.py` | Runs `k1_walk.pt` in MuJoCo with no dependency on `booster_deploy` | ours |
| `k1_mjlab/` | The K1 as an mjlab training environment, and critic training for `k1_walk.pt` | ours |
| `motions/*.pt` | Retargeted K1 kick clips (50 Hz), made from our own videos | ours, `~/UCSD/droid/models` (`kick.sh`) |
| `tests/` | Checks that `k1_mjlab` matches the contract and `k1_walk.py` | ours |
| `booster_deploy/` | Submodule: our fork of Booster's deployment code, runs policies on the robot | `triton-droids/booster_deploy` (Apache-2.0), forked at `7bb1462`, our work on branch `k1-kick` |

After cloning, fetch the submodule with `git submodule update --init booster/booster_deploy`.
`git submodule update --remote booster/booster_deploy` moves it to the latest `k1-kick`.

The files copied from Booster are unchanged. Each folder's `UPSTREAM.txt` names
the upstream commit, so later changes upstream can be compared with `git diff`.

## Run the walking policy

```bash
uv venv booster/.venv --python 3.11
uv pip install --python booster/.venv/bin/python torch mujoco numpy imageio imageio-ffmpeg
```

```bash
booster/.venv/bin/python booster/k1_walk.py                                # headless, prints tracking
booster/.venv/bin/python booster/k1_walk.py --video runs/videos/k1_walk.mp4
booster/.venv/bin/python booster/k1_walk.py --viewer                       # type "vx vy wz" + Enter
```

## Watch the kick in MuJoCo

```bash
booster/view_kick.sh                    # policies/k1_kick.pt
booster/view_kick.sh <checkpoint.pt>    # another kick policy
```

A MuJoCo window opens; type in the terminal: `1 0 0` + Enter walks at
1 m/s (`vx vy wz`), `k` stops, checks the stance (re-steps if the feet are
staggered, `k1_mjlab/stance_gate.py`), puts a ball in front and kicks, `s`
stops, `q` quits. The script runs `k1_walk.py --viewer --stance-gate --kick`
with mjlab's Python (`mjpython` and its `DYLD_LIBRARY_PATH` on macOS).

A kick policy names the clip it was trained on (key `clip` in the file), and
every tool reads it from there. A training checkpoint (`model_*.pt`) has no
such key: it gets `DEFAULT_KICK_CLIP` (`k1_mjlab/kick.py`), which
`K1_KICK_CLIP=<name in motions/>` overrides. With `--kick` (default
`policies/k1_kick.pt`) `k1_walk.py` also runs headless, e.g. walk 1 m/s for
2.25 s, stop 1 s, gate, kick, as a video:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_walk.py --kick --walk-vx 1.0 --walk-s 2.25 \
    --stance-gate --no-ball --video runs/videos/kick.mp4
```

The headless run walks through standing, 0.5 and 1.0 m/s forward, 0.3 m/s
sideways and a 1.0 rad/s turn. On 2026-12-12 it measured 0.40, 0.93 and 0.27 m/s
and 1.07 rad/s, with no falls.

## Policy contract

These are the inputs and outputs any policy must match to run on the K1 through
`booster_deploy`. A kick policy fine-tuned from `k1_walk.pt` has to keep them.

- 50 Hz policy, joint PD at 500 Hz.
- Input: 10 stacked frames of 69 values, oldest first. Each frame holds:
  - base angular velocity (body frame), 3 values;
  - projected gravity, 3;
  - command vx, vy and yaw rate, 3;
  - joint position minus default, 20;
  - joint velocity × 0.1, 20;
  - previous action, 20.
- Output: 20 actions; the head is not driven.
- Target = default + 0.25 × action, with −0.2 on the right elbow pitch action.
  The target is then low-pass filtered with factor 0.8.
- `k1_walk.py` holds the exact joint order, default pose, gains and effort limits.

`k1_walk.py` was checked against Booster's own controller. Fed the same MuJoCo
state at every step, the two gave actions within 3e-6 of each other over 900
steps.

## K1 in mjlab: training a critic for `k1_walk.pt`

`k1_mjlab/` turns the K1 into an mjlab environment that feeds `k1_walk.pt`
exactly what Booster's robot code does. The observation frame matches
`k1_walk.py` within 1e-5. In the environment the policy walks as it does in
plain MuJoCo: 0.95 m/s at a 1.0 m/s command, 0.98 rad/s at a 1.0 rad/s turn,
and no falls.

The first task, `Booster-K1-Walk-Critic`, keeps Booster's actor frozen and
trains only a critic, a value network for our velocity rewards. A later
fine-tune, such as the kick, then starts with an actor that walks and a critic
that already understands walking. Starting it with a random critic would send
the first updates in random directions.

Use mjlab's Python environment from the repository root. Run every command from
the repository root.

```bash
export PYTHONPATH=booster MUJOCO_GL=disable
```
```bash
mjlab/.venv/bin/python -m unittest discover -s booster/tests          # 43 checks
```
```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.check_walk                 # does k1_walk.pt walk here?
```
```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.train Booster-K1-Walk-Critic \
    --env.scene.num-envs 64 --agent.max-iterations 15 --gpu-ids None  # CPU smoke run, ~25 s
```

The full run uses `--env.scene.num-envs 4096` on a GPU (Antioch), for 500
iterations by default. The result is good when:
- `Mean value loss` falls and levels off;
- `Mean surrogate loss` stays 0 and `Mean action std` stays 0.10, which shows
  the actor is frozen;
- `Episode_Termination/fell_over` stays near 0.

Before training, check what the reward asks for:

```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.reward_audit
```

It runs `k1_walk.pt` and prints each reward term's score per step. A term the
walk already does well on is fine. A term it scores badly on would pull a
fine-tuned policy away from Booster's gait. The posture std was calibrated this
way: first guesses scored 0.40, std set to about 2× Booster's own joint motion
scores 0.80.

To check a trained critic against the real returns (results are not kept in
this README):

```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.check_critic --checkpoint <run>/model_499.pt
```

A plain-PPO fine-tune of the whole walk (the drift test, removed on 2026-12-18;
see git history) showed that our walk reward does not pin Booster's gait. That
is why the kick trains only its own parameters.

### Kick, phase 1: gated observations and networks

The kick follows the task-gated design of arXiv 2609.38852. Each env is in one
mode, walk or kick:

- The kick observations are multiplied by the kick bit, so they are exactly 0
  in walk mode.
- The network's first layer applies the same gate (`k1_mjlab/gated.py`).
- Booster's 690 walk inputs stay on in both modes.

`make_k1_kick_env_cfg` and `make_k1_kick_rl_cfg` build the environment and the
networks. `tests/test_k1_gated.py` checks that in walk mode the gated actor
equals `k1_walk.pt` and the gated critic equals critic_v1. Rewards are hard-gated the same way (`k1_mjlab/gating.py`): the walk terms
count only in walk mode, unchanged, and the `kick_*` terms only in kick mode.
The ball (`k1_mjlab/ball.py`) is a FIFA size 1 ball, the RoboCup KidSize ball.
In kick mode it is placed where the clip's striking foot hits it; in walk mode
it is parked 100 m away.

### Kick, Stage 2: tracking the clip

As the paper's Stage 2, kick mode is trained on motion tracking only
(`k1_mjlab/kick_rewards.py`: its nine tracking terms, alive, regularization;
no shooting terms). A kick episode lays the clip onto the standing robot,
plays it one frame per step, then hands off to walk mode
(`k1_mjlab/kick.py`). Only the actor's kick parameters are trained, so walk
mode stays Booster's policy (`k1_mjlab/kick_train.py`). Two runs, critic
first:

```bash
# 1. warm the critic, actor frozen
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Critic --env.scene.num-envs 4096
# 2. train the kick; K1_KICK_CRITIC points at step 1's checkpoint
#    (default: booster/policies/k1_kick_critic_warm.pt)
K1_KICK_CRITIC=<model_499.pt> PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick --env.scene.num-envs 4096
```

These two train on `DEFAULT_KICK_CLIP` (`motions/kick_R_p000_t01.pt`);
`K1_KICK_CLIP=<name in motions/>` picks another, e.g.
`kick_R_p000_t01_swing15` (the same kick, its swing 1.5x faster, made with
the retargeting repo's `make_pt.py --swing`; `policies/k1_kick.pt` was
trained on it). To keep a run's result as a policy, copy its checkpoint into
`policies/` with the clip's name under the key `clip`.

### Kick, aimed (paper Stage 3)

Each kick draws an aim in ±15° and puts its target 5 m from the ball, along
the clip's kick direction turned by the aim; the actor sees the aim. Stage 3
adds shooting rewards in kick mode (`SHOOTING_TERMS` in
`k1_mjlab/kick_rewards.py`: ball to target, ball velocity towards it,
predicted miss, foot direction at contact, foot near the ball before it),
their weights ramped from 0 over 2000 iterations. One run, from a Stage 2
policy's actor and critic (`K1_KICK_INIT`; default `policies/k1_kick.pt`),
on that policy's clip:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Aim --env.scene.num-envs 4096
```

`check_kick` reports the aim: shot error, success within 0.5 m / 1.0 m (the
paper's suc@0.5 / suc@1.0) and how closely the ball's direction follows the
aim (aim slope). Give the ball time to roll, e.g. `--walk-seconds 5`.

### Kick, from walking: walk, stop, kick

Each episode walks 1-4 s at one velocity command (vx, vy, wz), stops
(command 0) for 0-1 s, then kicks where it stands (`walk_before_kick_s` in
`k1_mjlab/kick.py`). The command always spans the walk's full ranges; what
the curriculum changes is its distribution (`k1_mjlab/kick_curriculum.py`):
five levels from slow and straight (no turning) to fast and turning, the
next one each time at most 5% of 4000 kicks failed, and 30% of each level's
commands drawn at an earlier level so earlier speeds are not forgotten.
At every level 20% of the episodes stand still until the kick, so the kick
from standing (the first stage) is kept too.

There is no ball to kick (`physical_ball=False`): this stage learns the
kick's motion alone. The kick observations see a virtual ball where the real
one would be, and count it touched at the clip's strike frame; the ball and
the aim come back in a later stage. Both runs start from the standing kick,
`policies/k1_kick_v1.pt`, and again train only the kick part:

```bash
# 1. re-warm the critic, actor frozen
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Walk-Critic --env.scene.num-envs 4096
# 2. train; K1_KICK_CRITIC points at step 1's checkpoint
K1_KICK_CRITIC=<model_299.pt> PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Walk --env.scene.num-envs 4096
```

The kick success table (rows: walk speed before the kick, 0 / 25% / 50% /
full; the walk is stopped for `--stop-s` seconds, then the kick; columns:
no fall, and with `--ball` hit, ball speed, direction error) runs locally or
as the Antioch scenario `kick_table` (`booster/scenarios/kick_table.py`).
Each kick walks a random 2–3 s (`--walk-jitter`), so the stop lands at
different gait phases; `--sim mujoco` runs the same rows in plain MuJoCo,
`--video` films one env per row. `--stance-gate` checks the feet before each
kick (`k1_mjlab/stance_gate.py`): if they stand more than 7 cm front/back
off the clip's first frame, the robot re-steps (0.4 m/s for 0.6 s, slows to
0 over 1 s, stands 1 s) and is checked again, up to 4 times. Booster's walk
does not step below about 0.35 m/s, hence 0.4. `k1_walk.py --kick ...
--walk-vx 1.0 --walk-s 2.25 --stance-gate --video out.mp4` shows one such
kick in plain MuJoCo:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.kick_table \
    --stance-gate --out runs/kick_table/k1_kick     # --checkpoint: default policies/k1_kick.pt
antioch scenario run kick_table --session <session> --set checkpoint=<project path> --set stop_s=1.0
antioch scenario download <run id> -o runs/kick_table/<name>
```

To measure a policy (one kick per env; `--baseline` for Booster standing
still; `--checkpoint` defaults to `policies/k1_kick.pt`), or to drive it by
hand in a MuJoCo window running mjlab's physics (`teleop`; the plain-MuJoCo
window is `view_kick.sh` above):

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_kick --num-envs 32
```
```bash
DYLD_LIBRARY_PATH=$(mjlab/.venv/bin/python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))") \
PYTHONPATH=booster mjlab/.venv/bin/mjpython -m k1_mjlab.scripts.teleop --checkpoint <model.pt>
```

## Kick clips

The kick clips in `motions/` are made outside this repo, from videos of a
person kicking: GVHMR (video to human motion) and GMR (human to K1) in
`~/UCSD/droid/models` (see its README). `./kick.sh all <name> --mirror` writes
`models/motions/<name>.pt` and its left/right mirror. Copy both into
`booster/motions/`. `k1_mjlab/kick_clip.py` describes the format and loads a
clip. `DEFAULT_KICK_CLIP` in `k1_mjlab/kick.py` picks the clip the kick tasks
use.

```bash
mjlab/.venv/bin/python -m unittest booster/tests/test_k1_clips.py   # format, poses vs the K1 model
```
