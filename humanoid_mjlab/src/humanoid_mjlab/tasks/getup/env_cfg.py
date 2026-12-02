"""Get-up task settings: from a random fallen pose to standing on the feet.

Built from scratch (not from mjlab's velocity task), so it inherits none of the
walking terms: no velocity command, no foot-swing or air-time rewards, no fall
termination (the robot starts fallen). What it shares with walking comes from
../common.py and robot/crouch.py, so the two policies can be switched at run time.

Episodes start from a pool of fallen poses already at rest on the floor
(start_pool.py; generate it once with scripts/make_getup_start_pool.py). The pool is
made with the "drop" reset below: make_getup_env_cfg(start_pool=False).

FIRST VERSION: the structure is complete and the env trains end to end, but the
reward weights and action scale are first guesses. They are all module constants or
make_getup_env_cfg() parameters below; tune them with training runs.
"""

import math
from dataclasses import replace
from functools import partial

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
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

from humanoid_mjlab.robot.crouch import CROUCH_HEIGHT, joint_target_bounds, walking_robot_cfg
from humanoid_mjlab.robot.model import get_spec_with_self_collision
from humanoid_mjlab.tasks.common import (
    DECIMATION,
    MOTOR_JOINTS,
    PHYSICS_DT,
    foot_contact_sensor,
    motor_joints,
)
from humanoid_mjlab.tasks.getup import mdp, start_pool as pool

# ----------------------------------------------------------------------------- settings
EPISODE_S = 10.0  # s per attempt; time-out is the only end (no fall termination)

# Robot-robot contacts. Off for walking (README: "no self-collision"); on here,
# because rolling over and folding the legs under the body makes limbs meet.
SELF_COLLISION = True

# Radians per unit action, relative to the crouch (same default pose as walking, so
# joint_pos observations mean the same thing). Larger than walking's 0.1-0.35: getting
# up needs large joint moves. Targets are still clipped to the joint limits
# (joint_target_bounds), and the ankle crank to +-0.5 rad.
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

# Reward thresholds (torso origin height; crouch 0.64 m, lying flat about 0.1-0.2 m).
LYING_HEIGHT = 0.15  # m, height reward is 0 at or below this
STANDING_HEIGHT = CROUCH_HEIGHT  # m, height reward is 1 at or above this
STAND_MIN_HEIGHT = 0.55  # m, "standing" check
STAND_MIN_UPRIGHT = math.cos(math.radians(25.0))  # torso within 25 deg of vertical
RISEN_HEIGHT = 0.45  # m, above this a non-foot ground contact counts as falling again

# Solver: lying on the floor gives many more contacts than walking. With walking's
# 20 line-search iterations MuJoCo Warp warned "linesearch iterations limit reached";
# with 10 solver iterations it warned "solver iterations limit reached" while 4096
# robots fell at once (start pool generation, 2026-12-01). Contact forces from an
# unconverged solve are inexact, and a policy can learn to exploit them.
SOLVER_ITERATIONS = 20
SOLVER_LS_ITERATIONS = 50


def getup_robot_cfg(self_collision: bool = SELF_COLLISION):
    """Walking robot (same gains and default pose), optionally with self-collision."""
    cfg = walking_robot_cfg()
    if self_collision:
        cfg = replace(cfg, spec_fn=partial(get_spec_with_self_collision, cfg.spec_fn))
    return cfg


def make_getup_env_cfg(play: bool = False, start_pool: bool = True) -> ManagerBasedRlEnvCfg:
    """start_pool: reset from the resting start pool (training); False: drop reset."""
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
    # "Standing": only soles on the floor, torso high and upright (reward and metrics).
    stand_params = {
        **contact_params,
        "min_height": STAND_MIN_HEIGHT,
        "min_upright": STAND_MIN_UPRIGHT,
    }

    # ------------------------------------------------------------------------- observations
    # Actor: the proprioceptive terms shared with walking (common.PROPRIO_TERMS), same
    # functions and parameters, nothing else. No velocity command (get-up has no goal
    # input) and no root linear velocity (not measurable on the robot).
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
    # Critic (training only): also the true root velocity, height and ground contacts.
    critic_terms = {
        **actor_terms,
        "joint_pos": ObservationTermCfg(
            func=velocity_mdp.joint_pos_rel, params={"asset_cfg": motor_joints()}
        ),
        "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
        "root_height": ObservationTermCfg(func=mdp.root_height),
        "ground_contacts": ObservationTermCfg(func=mdp.ground_contacts, params=contact_params),
    }
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms, concatenate_terms=True, enable_corruption=False
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms, concatenate_terms=True, enable_corruption=False
        ),
    }

    # ------------------------------------------------------------------------- actions
    actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=MOTOR_JOINTS,
            scale=GETUP_ACTION_SCALE.copy(),
            use_default_offset=True,  # target = crouch + scale * action
            clip=joint_target_bounds(MOTOR_JOINTS),
        )
    }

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

    # ------------------------------------------------------------------------- rewards
    # Weights are per second (mjlab multiplies each term by the 20 ms step).
    rewards = {
        # Task: rise, turn upright, end on the feet only.
        "torso_height": RewardTermCfg(
            func=mdp.torso_height,
            weight=1.0,
            params={"lying_height": LYING_HEIGHT, "standing_height": STANDING_HEIGHT},
        ),
        "upright": RewardTermCfg(func=mdp.upright, weight=1.0),
        "standing_on_feet": RewardTermCfg(
            func=mdp.standing_on_feet, weight=2.0, params=stand_params
        ),
        "body_ground_contact": RewardTermCfg(
            func=mdp.body_ground_contact,
            weight=-1.0,
            params={"body_sensor": body_ground.name, "min_height": RISEN_HEIGHT},
        ),
        # Regularization: smooth, within limits, no wasted effort.
        "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.01),
        "joint_vel_l2": RewardTermCfg(
            func=envs_mdp.joint_vel_l2, weight=-1e-3, params={"asset_cfg": motor_joints()}
        ),
        "joint_torques_l2": RewardTermCfg(
            func=envs_mdp.joint_torques_l2, weight=-1e-6, params={"asset_cfg": motor_joints()}
        ),
        "dof_pos_limits": RewardTermCfg(
            func=envs_mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": motor_joints()}
        ),
    }
    if SELF_COLLISION:
        rewards["self_collisions"] = RewardTermCfg(
            func=velocity_mdp.self_collision_cost,
            weight=-0.5,
            params={"sensor_name": "self_collision", "force_threshold": 10.0},
        )

    # ------------------------------------------------------------------------- terminations
    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "nan": TerminationTermCfg(func=envs_mdp.nan_detection),
    }

    # ------------------------------------------------------------------------- metrics
    # Logged per episode (TensorBoard Episode_Metrics/), not rewarded. "Standing" is the
    # standing_on_feet reward's test. time_to_stand also logs standing_at_end_face_down
    # and standing_at_end_face_up (success rate by start side).
    metrics = {
        "standing_at_end": MetricsTermCfg(
            func=mdp.standing_on_feet, params=stand_params, reduce="last"
        ),
        "stood_up": MetricsTermCfg(func=mdp.standing_on_feet, params=stand_params, reduce="max"),
        "time_to_stand": MetricsTermCfg(func=mdp.TimeToStand, params=stand_params, reduce="last"),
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
        curriculum={},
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
