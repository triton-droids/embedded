"""Walking task settings: flat-ground forward walking and the navigation variant.

Built from mjlab's velocity task (make_velocity_env_cfg). Only what differs for
this robot is set here; the command, reward and observation code is in mdp.py,
the settings shared with the get-up task in ../common.py.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ObjRef, RingPatternCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from humanoid_mjlab.robot.crouch import joint_target_bounds, walking_robot_cfg
from humanoid_mjlab.tasks.common import (
    DECIMATION,
    FOOT_SITES,
    MOTOR_JOINTS,
    PHYSICS_DT,
    foot_contact_sensor,
    motor_joints,
)
from humanoid_mjlab.lipm_dcm import lipm_dcm_capture, lipm_swing_foothold
from humanoid_mjlab.tasks.walk.mdp import (
    FOOT_CONTACT_FORCE_THRESHOLD_N,
    GAIT_CYCLE_PERIOD_S,  # noqa: F401  (walking setting, defined in mdp.py)
    GAIT_STANCE_FRACTION,  # noqa: F401  (walking setting, defined in mdp.py)
    FixedVelocityCommandCfg,
    NavigationVelocityCommandCfg,
    gait_clock_observation,
    loaded_swing_penalty,
    support_tracking,
    touchdown_air_time,
    track_planar_velocity,
    track_yaw_rate,
)

FORWARD_SPEED = 0.5  # m/s, root frame +X
NAV_YAW_RATE = 0.6  # rad/s, positive turns left
FOOT_CLEARANCE = 0.10  # m, mjlab G1 clearance and swing-height target
MIN_TORSO_HEIGHT = 0.50  # m; normal crouch holds the torso origin near 0.66 m

# Radians per unit policy action, relative to the default standing pose.
# These are initial tuning values, not joint limits. The smaller ankle scale
# applies to the motor crank; foot and rod angles follow the passive linkage.
ACTION_SCALE = {
    ".*_hip1_joint": 0.25,
    ".*_hip2_joint": 0.15,
    ".*_thigh_joint": 0.15,
    ".*_knee_joint": 0.35,
    ".*_ankle_crank_joint": 0.10,
    ".*_shoulder_pitch_joint": 0.20,
    ".*_shoulder_roll_joint": 0.15,
    ".*_shoulder_yaw_joint": 0.15,
    ".*_elbow_joint": 0.20,
}
assert tuple(ACTION_SCALE) == MOTOR_JOINTS, "ACTION_SCALE must list the shared motor joints"

# Pose reward: how far (rad) each joint may move from the standing pose. Larger is
# looser. Walking values of mjlab's G1 task.
POSE_STD = {
    ".*_hip1_joint": 0.3,
    ".*_hip2_joint": 0.15,
    ".*_thigh_joint": 0.15,
    ".*_knee_joint": 0.35,
    ".*_ankle_crank_joint": 0.25,
    ".*_shoulder_pitch_joint": 0.15,
    ".*_shoulder_roll_joint": 0.15,
    ".*_shoulder_yaw_joint": 0.1,
    ".*_elbow_joint": 0.15,
}

POSE_STD_RUNNING = {
    ".*_hip1_joint": 0.5,
    ".*_hip2_joint": 0.2,
    ".*_thigh_joint": 0.2,
    ".*_knee_joint": 0.6,
    ".*_ankle_crank_joint": 0.35,
    ".*_shoulder_pitch_joint": 0.5,
    ".*_shoulder_roll_joint": 0.2,
    ".*_shoulder_yaw_joint": 0.15,
    ".*_elbow_joint": 0.35,
}


def make_env_cfg(
    play: bool = False,
    *,
    navigation: bool = False,
    sim2real: bool = False,
    lipm: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()

    # Robot and flat ground.
    cfg.scene.num_envs = 4096
    cfg.scene.entities = {"robot": walking_robot_cfg()}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # 2 ms physics, 50 Hz policy.
    cfg.sim.mujoco.timestep = PHYSICS_DT
    cfg.decimation = DECIMATION
    cfg.sim.njmax = 300  # constraints per robot, as mjlab's flat G1 task
    cfg.sim.nconmax = None

    # Actions: position targets for the 18 motors.
    cfg.actions["joint_pos"].actuator_names = tuple(ACTION_SCALE)
    cfg.actions["joint_pos"].scale = ACTION_SCALE.copy()
    cfg.actions["joint_pos"].clip = joint_target_bounds(tuple(ACTION_SCALE))

    # Command: always walk straight forward. The heading, world, standing and forward
    # command modes are off.
    cfg.commands["twist"] = FixedVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 8.0),
        heading_command=False,
        rel_heading_envs=0.0,
        rel_world_envs=0.0,
        rel_standing_envs=0.0,
        rel_forward_envs=0.0,
        debug_vis=True,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(FORWARD_SPEED, FORWARD_SPEED),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        ),
    )

    if navigation:
        cfg.commands["twist"] = NavigationVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(1.0, 3.0),
            heading_command=False,
            rel_heading_envs=0.0,
            rel_world_envs=0.0,
            rel_standing_envs=0.15,
            rel_forward_envs=0.25,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, FORWARD_SPEED),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-NAV_YAW_RATE, NAV_YAW_RATE),
            ),
        )

    # Foot sensors. The terrain scan is not needed on flat ground.
    foot_height = next(s for s in cfg.scene.sensors if s.name == "foot_height_scan")
    foot_height.frame = tuple(
        ObjRef(type="site", name=name, entity="robot") for name in FOOT_SITES
    )
    foot_height.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)
    cfg.scene.sensors = (foot_height, foot_contact_sensor())

    # Observations. Default debugging configs keep base_lin_vel in actor; sim2real
    # uses asymmetric actor-critic (proprioception + command only in actor).
    for group_name, group in cfg.observations.items():
        if sim2real and group_name == "actor":
            group.terms.pop("base_lin_vel", None)
        else:
            group.terms["base_lin_vel"] = ObservationTermCfg(func=envs_mdp.base_lin_vel)
        group.terms["base_ang_vel"] = ObservationTermCfg(func=envs_mdp.base_ang_vel)
        group.terms["joint_pos"].params["asset_cfg"] = motor_joints()
        group.terms["joint_vel"].params["asset_cfg"] = motor_joints()
        del group.terms["height_scan"]
        group.terms["gait_clock"] = ObservationTermCfg(func=gait_clock_observation)
    cfg.observations["actor"].enable_corruption = bool(sim2real)

    # G1 reward baseline. Tracking, pose, and action-rate weights/stds inherit
    # mjlab's defaults; adapt entity selections to this robot's joint names.
    rewards = cfg.rewards
    rewards["upright"].params["asset_cfg"].body_names = ("torso_link",)
    rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
    rewards["body_ang_vel"].weight = -0.05  # as G1
    rewards["pose"].params["asset_cfg"] = motor_joints()
    rewards["pose"].params["std_standing"] = {".*": 0.05}
    rewards["pose"].params["std_walking"] = POSE_STD.copy()
    rewards["pose"].params["std_running"] = POSE_STD_RUNNING.copy()
    # Score each landing by its swing time, (min(air_time, 0.6) - 0.4).
    rewards["air_time"].func = touchdown_air_time
    rewards["air_time"].weight = 4.0
    rewards["air_time"].params = {
        "sensor_name": "feet_ground_contact",
        "target_air_time": 0.4,
        "max_air_time": 0.6,
        "command_name": "twist",
        "command_threshold": 0.1,
    }
    rewards["foot_clearance"].weight = -3.0  # G1: -2.0; feet stayed far below target
    rewards["support_tracking"] = RewardTermCfg(
        func=support_tracking,
        weight=4.0,
        params={
            "sensor_name": "feet_ground_contact",
            "command_name": "twist",
            "force_threshold": FOOT_CONTACT_FORCE_THRESHOLD_N,
        },
    )
    rewards["loaded_swing_penalty"] = RewardTermCfg(
        func=loaded_swing_penalty,
        weight=-1.0,  # Provisional extra cost per loaded swing foot.
        params={
            "sensor_name": "feet_ground_contact",
            "command_name": "twist",
            "force_threshold": FOOT_CONTACT_FORCE_THRESHOLD_N,
        },
    )

    for name in ("foot_clearance", "foot_slip"):
        rewards[name].params["asset_cfg"].site_names = FOOT_SITES
    for name in ("foot_clearance", "foot_swing_height"):
        rewards[name].params["target_height"] = FOOT_CLEARANCE
    del rewards["angular_momentum"]  # needs a sensor the robot model does not have
    # G1's self-collision cost is omitted: this model disables self-collision.

    if navigation:
        # Score XY and yaw directly. The existing upright and roll/pitch terms
        # continue to penalize tipping while leaving commanded yaw free.
        rewards["track_linear_velocity"].func = track_planar_velocity
        rewards["track_linear_velocity"].weight = 3.0
        rewards["track_linear_velocity"].params["std"] = 0.25
        rewards["track_angular_velocity"].func = track_yaw_rate
        rewards["track_angular_velocity"].weight = 3.0
        rewards["track_angular_velocity"].params["std"] = 0.30

    if lipm or sim2real:
        rewards["lipm_dcm_capture"] = RewardTermCfg(
            func=lipm_dcm_capture,
            weight=0.5,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "force_threshold": FOOT_CONTACT_FORCE_THRESHOLD_N,
            },
        )
        rewards["lipm_swing_foothold"] = RewardTermCfg(
            func=lipm_swing_foothold,
            weight=0.5,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "force_threshold": FOOT_CONTACT_FORCE_THRESHOLD_N,
            },
        )

    # Resets: fitted crouch, zero velocity, including consistent passive joints.
    cfg.events["reset_base"].params["pose_range"] = {}

    if sim2real:
        if "foot_friction" in cfg.events and "asset_cfg" in cfg.events["foot_friction"].params:
            cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg(
                "robot", geom_names=("left_foot_collision_box", "right_foot_collision_box")
            )
        if "base_com" in cfg.events and "asset_cfg" in cfg.events["base_com"].params:
            cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names=("torso_link",)
            )
        if "encoder_bias" in cfg.events and "asset_cfg" in cfg.events["encoder_bias"].params:
            cfg.events["encoder_bias"].params["asset_cfg"] = motor_joints()
    else:
        # First debugging run: no pushes and no randomization.
        for name in ("push_robot", "foot_friction", "encoder_bias", "base_com"):
            del cfg.events[name]

    # The floating root and torso origins coincide. On this flat ground, root Z
    # therefore measures torso height; stop collapsed poses even if still upright.
    del cfg.terminations["out_of_terrain_bounds"]
    cfg.terminations["torso_too_low"] = TerminationTermCfg(
        func=envs_mdp.root_height_below_minimum,
        params={"minimum_height": MIN_TORSO_HEIGHT},
    )
    cfg.curriculum = {}

    cfg.viewer.body_name = "torso_link"

    if play:
        cfg.scene.num_envs = 1
        cfg.episode_length_s = int(1e9)  # no time limit while watching

    return cfg
