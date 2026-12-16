"""Kick tracking: the K1 learns to replay one retargeted kick clip.

This is mjlab's motion-tracking task (BeyondMimic, tasks/tracking) on the K1,
reading a clip from booster/motions/ (motion.py). It answers the first
question about a new clip: can the K1, with Booster's gains and actions,
actually do this motion without falling? The policy it trains is a kick expert
on its own; the gated walk+kick policy (env_cfg.make_k1_kick_env_cfg) will use
the same clips for its tracking rewards (phase 2b).

What is the K1's, what is mjlab's:
- robot, physics step (2 ms) and policy rate (50 Hz): as the walk env, so a
  clip at 50 fps advances one frame per policy step;
- action: Booster's 20 joint actions (mdp.BoosterWalkAction: scale 0.25,
  right-elbow offset, low-pass filter, head held), so a trained policy drives
  the robot through the same interface as k1_walk.pt;
- observations: mjlab's tracking inputs without the two the robot cannot
  measure (reference anchor position and base linear velocity, mjlab's
  "No-State-Estimation" variant). The critic keeps them. Base angular
  velocity is the trunk's (the IMU sits at the trunk origin);
- rewards, terminations, pushes and the reference-state-init ranges: mjlab's,
  unchanged (tuned on the G1, a taller robot: a first guess here);
- foot friction randomization is dropped: the K1's sole boxes have no names
  to select them by (the walk env drops it too).
"""

from __future__ import annotations

from k1_contract import DECIMATION, POLICY_DT
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from k1_mjlab.mdp import BoosterWalkActionCfg
from k1_mjlab.motion import MOTION_DIR, K1MotionCommandCfg
from k1_mjlab.robot import TRUNK, k1_robot_cfg

DEFAULT_CLIP = MOTION_DIR / "kick_R_p000_t01.pt"

# Bodies whose pose and velocity are tracked (rewards) and given to the
# critic. The first must be the root: the reference state is written there.
TRACKED_BODIES = (
    TRUNK,
    "left_hip_roll_link",
    "left_knee_pitch_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_pitch_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_pitch_link",
    "left_elbow_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_pitch_link",
    "right_elbow_yaw_link",
)
# End effectors: the episode ends when one is >0.25 m off the reference height.
END_EFFECTORS = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_yaw_link",
    "right_elbow_yaw_link",
)


def make_k1_track_env_cfg(motion_file: str | None = None, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_tracking_env_cfg()

    # --- Scene and time, as the walk env.
    cfg.scene.num_envs = 4096
    cfg.scene.entities = {"robot": k1_robot_cfg()}
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern=TRUNK, entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern=TRUNK, entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )
    cfg.sim.mujoco.timestep = POLICY_DT / DECIMATION
    cfg.decimation = DECIMATION
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None

    # --- Action: Booster's.
    cfg.actions = {"joint_pos": BoosterWalkActionCfg(entity_name="robot")}

    # --- Command: the clip.
    old = cfg.commands["motion"]
    cfg.commands["motion"] = K1MotionCommandCfg(
        entity_name="robot",
        resampling_time_range=old.resampling_time_range,
        debug_vis=old.debug_vis,
        pose_range=old.pose_range,
        velocity_range=old.velocity_range,
        joint_position_range=old.joint_position_range,
        motion_file=str(motion_file or DEFAULT_CLIP),
        anchor_body_name=TRUNK,
        body_names=TRACKED_BODIES,
    )
    motion_cmd = cfg.commands["motion"]

    # --- Observations: K1 has no linear-velocity sensor; use the trunk's state.
    actor = cfg.observations["actor"].terms
    del actor["motion_anchor_pos_b"], actor["base_lin_vel"]
    actor["base_ang_vel"] = ObservationTermCfg(
        func=envs_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)
    )
    critic = cfg.observations["critic"].terms
    critic["base_lin_vel"] = ObservationTermCfg(func=envs_mdp.base_lin_vel)
    critic["base_ang_vel"] = ObservationTermCfg(func=envs_mdp.base_ang_vel)

    # --- Events, terminations, viewer: point them at K1 bodies.
    cfg.events["base_com"].params["asset_cfg"].body_names = (TRUNK,)
    del cfg.events["foot_friction"]
    cfg.terminations["ee_body_pos"].params["body_names"] = END_EFFECTORS
    cfg.viewer.body_name = TRUNK

    if play:
        cfg.scene.num_envs = 1
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.sampling_mode = "start"
    return cfg


def make_k1_track_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """mjlab's G1 tracking PPO settings; a 3 s clip needs far fewer iterations."""
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.experiment_name = "k1_kick_track"
    cfg.logger = "tensorboard"
    cfg.max_iterations = 5000
    cfg.save_interval = 500
    return cfg
