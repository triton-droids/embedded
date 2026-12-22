# Notes for coding agents

Triton Droids, UCSD. This branch (`booster-k1`) holds our own full-body humanoid's models and
mjlab tools. The name is historical: the Booster K1 work moved out (see below).

## The goal: RoboCup 2027

The team's main goal is to **qualify for the RoboCup 2027 Humanoid Soccer League with the Booster K1**.
That work lives in [triton-droids/robocup-simulations](https://github.com/triton-droids/robocup-simulations):

- `booster/` there: the K1 model, Booster's walk policy, our kick (mjlab training, policies,
  clips), the policy contract `k1_contract.py`, and `booster/booster_deploy`, our fork of
  Booster's deployment code (submodule, branch `k1-kick`).
- `docs/robocup-2027-qualification.md` there: deadlines, the application and where the K1
  stands. Read it before planning RoboCup work.
- Its `CLAUDE.md` holds the rules that shape the RoboCup code.

New computer, or K1 work: follow that repository's `docs/new-machine-setup.md` (clone, mjlab
environment, checks, connecting to and deploying on the K1).

Don't add K1 or RoboCup code here; it goes to that repository. Its history up to the move is
also in this branch's history (`booster/`, until the commit that removed it).

## Layout

| Path | What |
|---|---|
| `simplified/`, `detailed/`, `config/` | Our full-body humanoid's URDFs and motor registry. See [README.md](README.md) |
| `humanoid_mjlab/` | Training for our own humanoid in mjlab |
| `antioch/`, `antioch.yaml` | Cloud GPU training on Antioch (`humanoid_mjlab`) |

Other branches hold the ROS 2 stack for our own robot (vision, behavior tree, localization) and the
team's AI usage contract (`AI_CONTRACT.md` on `main`).

## Working here

- Run commands from the repository root; setup and commands are in [README.md](README.md).
- Write results (measured numbers, dates) in commit messages, not in READMEs.
- Anything that runs on real hardware: test it in simulation first; first runs happen on a gantry
  with someone at the emergency stop.
