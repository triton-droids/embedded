# Notes for coding agents

Triton Droids, UCSD. This branch (`booster-k1`) holds the Booster K1 work and our own full-body
humanoid's models and tools.

## The goal: RoboCup 2027

The team's main goal is to **qualify for the RoboCup 2027 Humanoid Soccer League with the Booster K1**.
Read [docs/robocup-2027-qualification.md](docs/robocup-2027-qualification.md) before planning work:
it has the deadlines, what the application needs and where the K1 stands. Rules that shape the code:

- The K1 plays in the **Middle division**: FIFA size **3 or 4** ball, artificial turf 20–30 mm, field 6 × 9 to 9 × 14 m.
  The kick currently trains on a size 1 ball on a flat floor; don't assume that is the competition ball.
- The K1 is a pre-approved standard platform. Hardware changes may cost that status: ask before proposing any.
- Every third-party component used to play soccer must be declared in the TDP. When you add a dependency,
  model or policy from elsewhere, say so in the PR so the declaration list stays complete.
- On the robot: all sensing and processing on board, a GameController client (UDP 3838/3939), team messages
  as UDP broadcast on port 10000 + team number, ≤ 512 bytes, ≤ 12,000 per game.
- The application video must show the **physical** robot playing **autonomously**. Simulation results
  alone don't qualify: prefer work that gets skills onto the real robot.

## Layout

| Path | What |
|---|---|
| `booster/` | Booster K1: model, Booster's walk policy, our kick (mjlab training, policies, clips). See [booster/README.md](booster/README.md) |
| `booster/booster_deploy/` | Submodule: our fork of Booster's deployment code (`triton-droids/booster_deploy`, branch `k1-kick`); runs policies on the robot and in MuJoCo |
| `humanoid_mjlab/` | Training for our own humanoid in mjlab |
| `simplified/`, `detailed/`, `config/` | Our full-body humanoid's URDFs and motor registry. See [README.md](README.md) |
| `antioch/`, `antioch.yaml` | Cloud GPU training on Antioch |
| `docs/` | Team documents, including the RoboCup checklist |

Other branches hold the ROS 2 stack for our own robot (vision, behavior tree, localization) and the
team's AI usage contract (`AI_CONTRACT.md` on `main`).

## Working here

- Run commands from the repository root. Booster code uses mjlab's environment and `PYTHONPATH=booster`:
  `PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest discover -s booster/tests`
- `booster/k1_contract.py` is the policy contract (joint order, default pose, gains, scales). Any policy
  for the K1 must keep it, or `booster_deploy` will feed it wrong inputs on the robot.
- After cloning: `git submodule update --init booster/booster_deploy`. Changes inside the submodule are
  committed and pushed to the fork first, then the new pointer is committed here.
- Anything that runs on the real robot: test it in MuJoCo first (`booster_deploy`'s sim2sim, or
  `booster/k1_walk.py`), and first runs on hardware happen on a gantry with someone at the emergency stop.
- Write results (measured numbers, dates) in commit messages, not in READMEs.
