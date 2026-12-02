"""Get-up task settings: from a random fallen pose to standing on the feet.

Built from scratch (not from mjlab's velocity task), so it inherits none of the
walking terms: no velocity command, no foot-swing or air-time rewards, no fall
termination (the robot starts fallen). What it shares with walking comes from
../common.py and robot/crouch.py, so the two policies can be switched at run time.

Episodes start from a pool of fallen poses already at rest on the floor
(start_pool.py; generate it once with scripts/make_getup_start_pool.py). The pool is
made with the "drop" reset below: make_getup_env_cfg(start_pool=False).

Rewards (v2, after HoST): a task reward (torso height above the feet x uprightness),
HoST's regularization terms, and post-task rewards (both feet down, back in the walking
crouch) that switch on per env once the torso is nearly at standing height. v1 (height,
upright, standing-on-feet bonus) learned to launch itself up in 0.5 s and balance on one
leg (run getup_baseline_v1, 2026-12-02). Weights and thresholds are module constants.
"""

import math
from dataclasses import replace
from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from humanoid_mjlab.robot.crouch import (
    CROUCH_HEIGHT,
    continuous_joints,
    joint_target_bounds,
    walking_robot_cfg,
)
from humanoid_mjlab.robot.model import get_spec_with_self_collision
from humanoid_mjlab.tasks.common import (
    DECIMATION,
    MOTOR_JOINTS,
    PHYSICS_DT,
    foot_contact_sensor,
    motor_joints,
)
from humanoid_mjlab.tasks.getup import assist as aid, mdp, start_pool as pool

# ----------------------------------------------------------------------------- settings
EPISODE_S = 10.0  # s per attempt; time-out is the only end (no fall termination)

# Robot-robot contacts. Off for walking (README: "no self-collision"); on here,
# because rolling over and folding the legs under the body makes limbs meet.
SELF_COLLISION = True

# v1/v2 actions only (assist=False; with assist, actions are beta-scaled increments on
# the current angles, assist.py): radians per unit action, relative to the crouch (same
# default pose as walking, so joint_pos observations mean the same thing). Larger than
# walking's 0.1-0.35: getting up needs large joint moves. Targets are clipped to the
# joint limits (joint_target_bounds), and the ankle crank to +-0.5 rad, in both modes.
GETUP_ACTION_SCALE = {
    ".*_hip1_joint": 1.0,
    ".*_hip2_joint": 0.5,
    ".*_thigh_joint": 0.5,
    ".*_knee_joint": 1.0,
    ".*_ankle_crank_joint": 0.3,
    ".*_shoulder_pitch_joint": 1.0,
    ".*_shoulder_roll_joint": 0.5,
    ".*_shoulder_yaw_joint": 0.5,
    ".*_elbow_joint": 0.6,
}
assert tuple(GETUP_ACTION_SCALE) == MOTOR_JOINTS, "GETUP_ACTION_SCALE must list the shared motor joints"

# Drop reset (used to generate the start pool): the robot is placed above the floor in a
# random orientation (prone, supine, on a side, upside down, ...) with random joint
# angles and falls. The ankle joints are not written: mjlab first resets every env to
# the model's zero pose, so crank, foot and rod all start at 0, where the four-bar is
# closed (a random crank angle would not match the passive foot and rod angles).
RESET_EXTRA_HEIGHT = (0.10, 0.20)  # m above the crouch root height (CROUCH_HEIGHT, 0.64 m)
RESET_JOINT_OFFSET = (-0.6, 0.6)  # rad around the crouch, clamped to the joint limits
RESET_JOINTS = tuple(j for j in MOTOR_JOINTS if "ankle" not in j)

# Start pool (start_pool.py, scripts/make_getup_start_pool.py). Generation holds the
# sampled joint pose with the PD controllers while the robot falls, waits until it is at
# rest and drops states that ended up standing (curriculum starts such as kneeling or
# crouching are to be added separately later).
START_POOL_SIZE = 16384  # states; 4x the 4096 training envs, plus random yaw per reset
START_POOL_REST_JOINT_SPEED = 0.1  # rad/s, every joint slower than this ...
START_POOL_REST_ROOT_SPEED = 0.05  # m/s, ... and the root slower than this ...
START_POOL_REST_HOLD_S = 0.2  # s, ... for this long counts as at rest
START_POOL_SETTLE_TIMEOUT_S = 3.0  # s; not at rest by then: dropped
START_POOL_MAX_HEIGHT = 0.45  # m; torso at or above this: standing, dropped
START_POOL_MAX_UPRIGHT = 0.8  # cos(tilt); torso this upright or more: dropped
# Applied at every reset (keeps a resting pose at rest): random heading and floor offset.
START_POOL_XY_RANGE = (-0.2, 0.2)  # m
START_POOL_YAW_RANGE = (-math.pi, math.pi)  # rad

# Rewards after HoST (Huang et al., RSS 2025; mdp.py has the terms). Stage 1 (rising):
# task + regularization. Stage 2 (torso origin above STAGE2_HEIGHT, per env and step):
# post-task rewards switch on as well; the task reward stays. No style rewards.
# Weights below are per second (mjlab multiplies them by the 20 ms step): HoST's
# regularization and post-task scales are the same per-second numbers; its task reward is
# per step, so its weight 1 is 1 / 0.02 = 50 here.
STAGE2_HEIGHT = 0.55  # m; HoST 0.65 m for a G1 standing at 0.75 m (87%); 87% of the crouch
TASK_WEIGHT = 50.0
TASK_HEIGHT_TARGET = 0.58  # m torso above the feet for full credit (crouch: 0.59-0.62 m)
TASK_HEIGHT_MARGIN = 0.5  # m below the target, where the height factor is ...
TASK_HEIGHT_VALUE_AT_MARGIN = 0.1  # ... this (HoST: head 1.0 m above the feet, 1.0, 0.1)
TASK_UPRIGHT_TARGET = 0.99  # cos(tilt) for full credit, as HoST
TASK_UPRIGHT_MARGIN = 1.0
TASK_UPRIGHT_VALUE_AT_MARGIN = 0.05
POST_TASK_WEIGHT = 10.0  # each post-task term, as HoST's target_* terms
# Crouch pose (mdp.crouch_pose): mean over the 18 motor joints of
# 1 / (1 + (angle error / CROUCH_JOINT_SCALE)^2), times the same kernel on sin(torso tilt)
# with CROUCH_TILT_SCALE. Half credit at the scale: 0.3 rad (17 deg) per joint, 20 deg of
# tilt. Continuous joints (shoulder pitch and yaw) have their error wrapped to [-pi, pi].
CROUCH_JOINT_SCALE = 0.3  # rad
CROUCH_TILT_SCALE = math.sin(math.radians(20.0))
# Fraction of each joint range before dof_pos_limits applies. HoST: 0.9, but that puts the
# crouch's elbows (0.08 rad, range 0-2.27) outside it, so the target pose itself would be
# penalized; 0.95 keeps every crouch joint inside (lower elbow bound 0.057 rad).
SOFT_JOINT_LIMIT = 0.95
SELF_COLLISION_WEIGHT = -5.0  # ours, not HoST's: per substep with contact > 10 N (0-4 a step)

# HoST's training aids (assist.py has their settings): pull force on the torso and the
# beta action bound, relaxed together when the envs being reset ended up high. HoST's
# threshold is 0.9 m of head height above the feet for a 1.0 m target.
ASSIST = True
ASSIST_THRESHOLD = 0.9 * TASK_HEIGHT_TARGET  # m torso above the feet, mean at episode end
FEET_BODIES = ("left_foot_link", "right_foot_link")

# Metrics: "standing" = only soles on the ground, torso this high and upright.
STAND_MIN_HEIGHT = 0.55  # m
STAND_MIN_UPRIGHT = math.cos(math.radians(25.0))  # torso within 25 deg of vertical

# Solver: lying on the floor gives many more contacts than walking. With walking's
# 20 line-search iterations MuJoCo Warp warned "linesearch iterations limit reached";
# with 10 solver iterations it warned "solver iterations limit reached" while 4096
# robots fell at once (start pool generation, 2026-12-01). Contact forces from an
# unconverged solve are inexact, and a policy can learn to exploit them.
SOLVER_ITERATIONS = 20
SOLVER_LS_ITERATIONS = 50


def getup_robot_cfg(self_collision: bool = SELF_COLLISION):
    """Walking robot (same gains and default pose), optionally with self-collision."""
    cfg = walking_robot_cfg()  # a fresh copy: changing it does not touch walking
    cfg.articulation.soft_joint_pos_limit_factor = SOFT_JOINT_LIMIT
    if self_collision:
        cfg = replace(cfg, spec_fn=partial(get_spec_with_self_collision, cfg.spec_fn))
    return cfg


def make_getup_env_cfg(
    play: bool = False, start_pool: bool = True, assist: bool = ASSIST
) -> ManagerBasedRlEnvCfg:
    """start_pool: reset from the resting start pool (training); False: drop reset.
    assist: HoST's pull force and beta-scaled relative actions (assist.py), with beta in
    the observation; False: v1/v2 actions (absolute, around the crouch), to replay
    their checkpoints."""
    feet = foot_contact_sensor()
    # Every robot body except the soles, against the ground.
    body_ground = ContactSensorCfg(
        name="body_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=".*",
            entity="robot",
            exclude=("left_foot_link", "right_foot_link"),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )
    sensors = [feet, body_ground]
    if SELF_COLLISION:
        # Robot against robot, as mjlab's G1 task (the subtree below the root body).
        sensors.append(
            ContactSensorCfg(
                name="self_collision",
                primary=ContactMatch(mode="subtree", pattern="torso_link", entity="robot"),
                secondary=ContactMatch(mode="subtree", pattern="torso_link", entity="robot"),
                fields=("found", "force"),
                reduce="none",
                num_slots=1,
                history_length=4,
            )
        )
    contact_params = {"feet_sensor": feet.name, "body_sensor": body_ground.name}
    # "Standing" for the metrics: only soles on the floor (one is enough), torso high and
    # upright. Kept as in v1 so runs stay comparable; both_feet_at_end is the stricter one.
    stand_params = {
        **contact_params,
        "min_height": STAND_MIN_HEIGHT,
        "min_upright": STAND_MIN_UPRIGHT,
    }

    # ------------------------------------------------------------------------- observations
    # Actor: the proprioceptive terms shared with walking (common.PROPRIO_TERMS), same
    # functions and parameters, then (assist) beta, the action bound the policy works
    # under. No velocity command (get-up has no goal input) and no root linear velocity
    # (not measurable on the robot).
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel),
        "projected_gravity": ObservationTermCfg(func=velocity_mdp.projected_gravity),
        "joint_pos": ObservationTermCfg(
            func=velocity_mdp.joint_pos_rel,
            params={"biased": True, "asset_cfg": motor_joints()},
        ),
        "joint_vel": ObservationTermCfg(
            func=velocity_mdp.joint_vel_rel, params={"asset_cfg": motor_joints()}
        ),
        "actions": ObservationTermCfg(func=velocity_mdp.last_action),
    }
    if assist:
        actor_terms["assist_beta"] = ObservationTermCfg(func=aid.assist_beta)
    # Critic (training only): also the true root velocity, height and ground contacts,
    # and (assist) the noise-free beta and the pull force it gets.
    critic_terms = {
        **actor_terms,
        "joint_pos": ObservationTermCfg(
            func=velocity_mdp.joint_pos_rel, params={"asset_cfg": motor_joints()}
        ),
        "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
        "root_height": ObservationTermCfg(func=mdp.root_height),
        "ground_contacts": ObservationTermCfg(func=mdp.ground_contacts, params=contact_params),
    }
    if assist:
        critic_terms["assist_beta"] = ObservationTermCfg(func=aid.assist_beta, params={"noise": 0.0})
        critic_terms["pull_force"] = ObservationTermCfg(func=aid.pull_force_fraction)
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms, concatenate_terms=True, enable_corruption=False
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms, concatenate_terms=True, enable_corruption=False
        ),
    }

    # ------------------------------------------------------------------------- actions
    if assist:
        # HoST: target = current angle + beta * action, beta per env (assist.py), then
        # clipped to the same absolute bounds as v1/v2.
        joint_action = aid.BetaRelativeJointPositionActionCfg(
            entity_name="robot",
            actuator_names=MOTOR_JOINTS,
            target_bounds=joint_target_bounds(MOTOR_JOINTS),
        )
    else:
        joint_action = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=MOTOR_JOINTS,
            scale=GETUP_ACTION_SCALE.copy(),
            use_default_offset=True,  # target = crouch + scale * action
            clip=joint_target_bounds(MOTOR_JOINTS),
        )
    actions = {"joint_pos": joint_action}

    # ------------------------------------------------------------------------- resets (events)
    drop_reset = {
        "reset_fallen_root": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.2, 0.2),
                    "y": (-0.2, 0.2),
                    "z": RESET_EXTRA_HEIGHT,
                    "roll": (-math.pi, math.pi),
                    "pitch": (-math.pi / 2, math.pi / 2),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {},
            },
        ),
        "reset_random_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": RESET_JOINT_OFFSET,
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=RESET_JOINTS),
            },
        ),
    }
    pool_reset = {
        "reset_from_start_pool": EventTermCfg(
            func=pool.reset_from_start_pool,
            mode="reset",
            params={"xy_range": START_POOL_XY_RANGE, "yaw_range": START_POOL_YAW_RANGE},
        ),
    }
    events = {
        **(pool_reset if start_pool else drop_reset),
        # Domain randomization (friction, masses, pushes, encoder bias) goes here later.
    }
    curriculum = {}
    if assist:
        # HoST's pull force: up on the torso while it is fairly upright, every step.
        events["pull_force"] = EventTermCfg(
            func=aid.apply_pull_force,
            mode="step",
            params={"body_name": "torso_link", "min_upright": aid.PULL_MIN_UPRIGHT},
        )
        # Relax force and beta together when the reset envs ended high (HoST).
        curriculum["assist"] = CurriculumTermCfg(
            func=aid.assist_curriculum,
            params={"feet_bodies": FEET_BODIES, "threshold": ASSIST_THRESHOLD},
        )

    # ------------------------------------------------------------------------- rewards
    # After HoST; see the settings above. Weights are per second.
    joints = motor_joints()
    stage2 = {"min_height": STAGE2_HEIGHT}
    crouch_params = {
        "asset_cfg": joints,
        "joint_scale": CROUCH_JOINT_SCALE,
        "tilt_scale": CROUCH_TILT_SCALE,
        "wrap_joints": continuous_joints(MOTOR_JOINTS),
        **stage2,
    }
    rewards = {
        # Task (both stages): torso high above the feet AND upright.
        "task_height_upright": RewardTermCfg(
            func=mdp.task_height_upright,
            weight=TASK_WEIGHT,
            params={
                "feet_bodies": FEET_BODIES,
                "height_target": TASK_HEIGHT_TARGET,
                "height_margin": TASK_HEIGHT_MARGIN,
                "height_value_at_margin": TASK_HEIGHT_VALUE_AT_MARGIN,
                "upright_target": TASK_UPRIGHT_TARGET,
                "upright_margin": TASK_UPRIGHT_MARGIN,
                "upright_value_at_margin": TASK_UPRIGHT_VALUE_AT_MARGIN,
            },
        ),
        # Post-task (stage 2 only): both soles down, back in the walking crouch.
        "post_both_feet": RewardTermCfg(
            func=mdp.both_feet_on_ground,
            weight=POST_TASK_WEIGHT,
            params={**contact_params, **stage2},
        ),
        "post_crouch_pose": RewardTermCfg(
            func=mdp.crouch_pose,
            weight=POST_TASK_WEIGHT,
            params=crouch_params,
        ),
        # Regularization (both stages), HoST's regu_* terms and scales.
        "regu_joint_acc": RewardTermCfg(
            func=envs_mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": joints}
        ),
        "regu_action_rate": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.01),
        "regu_smoothness": RewardTermCfg(func=envs_mdp.action_acc_l2, weight=-0.01),
        "regu_torques": RewardTermCfg(
            func=envs_mdp.joint_torques_l2, weight=-2.5e-6, params={"asset_cfg": joints}
        ),
        "regu_joint_power": RewardTermCfg(
            func=mdp.joint_power, weight=-2.5e-5, params={"asset_cfg": joints}
        ),
        "regu_joint_vel": RewardTermCfg(
            func=envs_mdp.joint_vel_l2, weight=-1e-3, params={"asset_cfg": joints}
        ),
        "regu_joint_tracking_error": RewardTermCfg(
            func=mdp.joint_tracking_error, weight=-2.5e-4, params={"asset_cfg": joints}
        ),
        "regu_dof_pos_limits": RewardTermCfg(
            func=envs_mdp.joint_pos_limits, weight=-100.0, params={"asset_cfg": joints}
        ),
        # HoST's regu_dof_vel_limits needs joint speed limits, which the robot model does
        # not have (URDF velocity="0"): add it once the motors' maximum speeds are known.
    }
    if SELF_COLLISION:
        rewards["self_collisions"] = RewardTermCfg(
            func=velocity_mdp.self_collision_cost,
            weight=SELF_COLLISION_WEIGHT,
            params={"sensor_name": "self_collision", "force_threshold": 10.0},
        )

    # ------------------------------------------------------------------------- terminations
    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "nan": TerminationTermCfg(func=envs_mdp.nan_detection),
    }

    # ------------------------------------------------------------------------- metrics
    # Logged per episode (TensorBoard Episode_Metrics/), not rewarded. "Standing" is
    # mdp.standing_on_feet. time_to_stand also logs standing_at_end_face_down and
    # standing_at_end_face_up (success rate by start side).
    metrics = {
        "standing_at_end": MetricsTermCfg(
            func=mdp.standing_on_feet, params=stand_params, reduce="last"
        ),
        "stood_up": MetricsTermCfg(func=mdp.standing_on_feet, params=stand_params, reduce="max"),
        "time_to_stand": MetricsTermCfg(func=mdp.TimeToStand, params=stand_params, reduce="last"),
        # The post-task terms' values at the end of the episode, unweighted (0-1): both
        # soles down, and how close to the crouch.
        "both_feet_at_end": MetricsTermCfg(
            func=mdp.both_feet_on_ground, params={**contact_params, **stage2}, reduce="last"
        ),
        "crouch_pose_at_end": MetricsTermCfg(
            func=mdp.crouch_pose,
            params=crouch_params,
            reduce="last",
        ),
        "stage2_fraction": MetricsTermCfg(func=mdp.stage2_fraction, params=stage2),
        # Reward per second of each multi-critic group and in total, over the episode.
        **{
            f"reward_{group}": MetricsTermCfg(func=mdp.reward_rate, params={"group": group})
            for group in ("task", "regu", "post", "total")
        },
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": getup_robot_cfg()},
            sensors=tuple(sensors),
            num_envs=4096,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands={},
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum=curriculum,
        metrics=metrics,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="torso_link",
            distance=3.0,
            elevation=-5.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            # Lying, most of the body touches the floor: more contacts than walking
            # (njmax 300). Raise these if MuJoCo Warp reports an overflow.
            nconmax=None,
            njmax=600,
            mujoco=MujocoCfg(
                timestep=PHYSICS_DT,
                iterations=SOLVER_ITERATIONS,
                ls_iterations=SOLVER_LS_ITERATIONS,
            ),
        ),
        decimation=DECIMATION,
        episode_length_s=EPISODE_S,
    )
    if play:
        cfg.scene.num_envs = 1  # episodes keep their 10 s limit: watch repeated attempts
    return cfg
