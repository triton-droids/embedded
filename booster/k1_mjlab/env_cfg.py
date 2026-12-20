"""K1 velocity-tracking environment, built around Booster's k1_walk.pt.

Starts from mjlab's velocity task (the same base the humanoid walk task uses)
and changes only what the K1 and Booster's policy need:

- robot: K1 with Booster's PD gains (robot.py), 2 ms physics, 50 Hz policy;
- actor observation: Booster's 10 x 69 frame stack (mdp.booster_frame), no
  noise, so k1_walk.pt sees exactly what it saw in training;
- action: Booster's 20 actions, scale, elbow offset and filter (mdp.py);
- critic observation: privileged state the robot cannot measure (true base
  velocity, foot contacts and heights, body height) plus the current frame;
- rewards: mjlab's velocity-task rewards, pointed at the K1's bodies and feet.
  The critic learns to predict the discounted sum of exactly these, so they are
  the rewards a later fine-tune (for example the kick) starts from.
"""

from __future__ import annotations

import math

import torch
from k1_contract import DECIMATION, EFFORT_LIMIT, HISTORY, POLICY_DT
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from k1_mjlab.mdp import (
    BoosterWalkActionCfg,
    booster_frame,
    feet_distance,
    feet_roll_l2,
    feet_yaw_diff_l2,
    lin_vel_z_l2,
    positive_power,
    torque_tiredness,
    trunk_height,
    trunk_height_l2,
)
from k1_mjlab.robot import FOOT_BODIES, FOOT_SITES, TRUNK, k1_robot_cfg

PHYSICS_DT = POLICY_DT / DECIMATION  # 0.002 s

# Commands. Booster's joystick reaches vx 1.6 m/s, but the policy tracks 1.0
# m/s well (0.93 measured) and we do not know its training range, so stay at
# speeds it handles: a critic trained on falls would learn nothing useful.
VX_RANGE = (-0.3, 1.0)
VY_RANGE = (-0.3, 0.3)
WZ_RANGE = (-1.0, 1.0)

FOOT_CLEARANCE = 0.06  # m, swing height target; K1 legs are ~0.5 m long
MIN_TRUNK_HEIGHT = 0.30  # m; standing is 0.547

# Posture reward: exp(-mean((q - default)^2 / std^2)) per step. The std says
# how far each joint may stray from the default pose. It is set to about twice
# the RMS offset Booster's own walk shows (scripts/reward_audit.py, 2026-12-12),
# so k1_walk.pt scores ~0.8 here: the term keeps a fine-tuned policy near
# Booster's style instead of pulling it to a pose Booster's walk never holds.
# (With the first guesses, 0.1-0.5 rad, the walk scored 0.40: its elbows sit
# ~0.5 rad from the default even when standing.) Floor 0.1 rad.
POSE_STD_STANDING = {
    ".*head.*": 0.1,
    ".*shoulder_pitch.*": 0.3,
    ".*shoulder_roll.*": 0.2,
    ".*elbow_pitch.*": 1.0,
    ".*elbow_yaw.*": 0.45,
    ".*hip_pitch.*": 0.25,
    ".*hip_roll.*": 0.1,
    ".*hip_yaw.*": 0.1,
    ".*knee.*": 0.4,
    ".*ankle_pitch.*": 0.2,
    ".*ankle_roll.*": 0.1,
}
POSE_STD_WALKING = {
    ".*head.*": 0.1,
    ".*shoulder_pitch.*": 0.7,
    ".*shoulder_roll.*": 0.2,
    ".*elbow_pitch.*": 1.3,
    ".*elbow_yaw.*": 0.5,
    ".*hip_pitch.*": 0.9,
    ".*hip_roll.*": 0.15,
    ".*hip_yaw.*": 0.15,
    ".*knee.*": 1.2,
    ".*ankle_pitch.*": 0.3,
    ".*ankle_roll.*": 0.15,
}
POSE_STD_RUNNING = {k: v * 1.5 for k, v in POSE_STD_WALKING.items()}


# Targets of the booster_gym terms, calibrated on Booster's K1 walk
# (scripts/reward_audit.py prints the measured values).
TRUNK_HEIGHT_TARGET = 0.52  # m; the walk's mean 0.524 (5-95%: 0.48-0.55)
FEET_MIN_DISTANCE = 0.12  # m, sideways; the walk never goes below 0.13 (1%)
# booster_gym's -2e-3 costs the K1 walk 0.39 per step (193 W summed over the
# joints), 40% of the whole upright reward: on this smaller robot with other
# motors the T1 weight would make a fine-tune trade the gait for less power.
# One tenth keeps the term (energy matters for a kick) at ~0.04 per step.
POWER_WEIGHT = -2.0e-4


def body_ground_contact_sensor() -> ContactSensorCfg:
    """Every robot body except the feet touching the ground (booster_gym's
    "collision" term counts these)."""
    return ContactSensorCfg(
        name="body_ground_contact",
        primary=ContactMatch(mode="body", pattern=".*", entity="robot", exclude=FOOT_BODIES),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )


def foot_contact_sensor() -> ContactSensorCfg:
    """Sole-to-ground contact per foot, with air time (for gait rewards)."""
    return ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="body", pattern=FOOT_BODIES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )


def make_k1_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()

    # --- Scene: K1 on flat ground.
    cfg.scene.num_envs = 4096
    cfg.scene.entities = {"robot": k1_robot_cfg()}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    foot_height = next(s for s in cfg.scene.sensors if s.name == "foot_height_scan")
    foot_height.frame = tuple(
        ObjRef(type="site", name=name, entity="robot") for name in FOOT_SITES
    )
    foot_height.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)
    cfg.scene.sensors = (foot_height, foot_contact_sensor(), body_ground_contact_sensor())

    # --- Time: 2 ms physics, 10 steps per policy step (50 Hz), as Booster.
    cfg.sim.mujoco.timestep = PHYSICS_DT
    cfg.decimation = DECIMATION
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None

    # --- Action: Booster's 20 joint actions (mdp.BoosterWalkAction).
    cfg.actions = {"joint_pos": BoosterWalkActionCfg(entity_name="robot")}

    # --- Command: random walking velocities, resampled every 3-8 s.
    cfg.commands["twist"] = UniformVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 8.0),
        heading_command=False,
        rel_heading_envs=0.0,
        rel_standing_envs=0.1,
        rel_forward_envs=0.2,
        debug_vis=True,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=VX_RANGE, lin_vel_y=VY_RANGE, ang_vel_z=WZ_RANGE
        ),
    )

    # --- Observations.
    # Actor: Booster's frame, 10 frames of history, oldest first, no noise.
    actor = ObservationGroupCfg(
        terms={
            "booster_frame": ObservationTermCfg(
                func=booster_frame, history_length=HISTORY
            )
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    # Critic: the current frame plus what only a simulator knows. Rewards depend
    # on these (true velocity, feet), so the critic can predict them.
    feet = "feet_ground_contact"
    critic = ObservationGroupCfg(
        terms={
            "booster_frame": ObservationTermCfg(func=booster_frame),
            "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
            "trunk_height": ObservationTermCfg(func=trunk_height),
            "foot_height": ObservationTermCfg(
                func=vel_mdp.foot_height, params={"sensor_name": "foot_height_scan"}
            ),
            "foot_air_time": ObservationTermCfg(
                func=vel_mdp.foot_air_time, params={"sensor_name": feet}
            ),
            "foot_contact": ObservationTermCfg(
                func=vel_mdp.foot_contact, params={"sensor_name": feet}
            ),
            "foot_contact_forces": ObservationTermCfg(
                func=vel_mdp.foot_contact_forces, params={"sensor_name": feet}
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations = {"actor": actor, "critic": critic}

    # --- Rewards: mjlab's velocity rewards, pointed at K1 parts.
    rewards = cfg.rewards
    rewards["upright"].params["asset_cfg"].body_names = (TRUNK,)
    rewards["body_ang_vel"].params["asset_cfg"].body_names = (TRUNK,)
    rewards["body_ang_vel"].weight = -0.05
    rewards["pose"].params["std_standing"] = POSE_STD_STANDING
    rewards["pose"].params["std_walking"] = POSE_STD_WALKING
    rewards["pose"].params["std_running"] = POSE_STD_RUNNING
    rewards["air_time"].weight = 1.0
    for name in ("foot_clearance", "foot_slip"):
        rewards[name].params["asset_cfg"].site_names = FOOT_SITES
    for name in ("foot_clearance", "foot_swing_height"):
        rewards[name].params["target_height"] = FOOT_CLEARANCE
    del rewards["angular_momentum"]  # needs a sensor the K1 XML does not have

    # Terms borrowed from Booster's booster_gym T1 walking reward, with its
    # weights (both scale rewards by dt) except power (see POWER_WEIGHT). Not taken: feet_swing (needs a gait
    # clock input that k1_walk.pt does not have), action_rate -1 (T1 actions
    # are in radians, K1's are 4x smaller units; ours stays -0.1),
    # only_positive_rewards (clipping the total would change what the critic
    # predicts) and orientation (``upright`` already covers it).
    feet_params = {"foot_bodies": FOOT_BODIES}
    rewards["survival"] = RewardTermCfg(func=envs_mdp.is_alive, weight=0.25)
    rewards["trunk_height"] = RewardTermCfg(
        func=trunk_height_l2, weight=-20.0, params={"target": TRUNK_HEIGHT_TARGET}
    )
    rewards["lin_vel_z"] = RewardTermCfg(func=lin_vel_z_l2, weight=-2.0)
    rewards["torque_tiredness"] = RewardTermCfg(
        func=torque_tiredness,
        weight=-1.0e-2,
        params={"effort_limit": torch.tensor(EFFORT_LIMIT)},
    )
    rewards["power"] = RewardTermCfg(func=positive_power, weight=POWER_WEIGHT)
    rewards["collision"] = RewardTermCfg(
        func=vel_mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": "body_ground_contact"},
    )
    rewards["feet_distance"] = RewardTermCfg(
        func=feet_distance,
        weight=-1.0,
        params={**feet_params, "min_distance": FEET_MIN_DISTANCE},
    )
    rewards["feet_roll"] = RewardTermCfg(func=feet_roll_l2, weight=-0.1, params=feet_params)
    rewards["feet_yaw_diff"] = RewardTermCfg(
        func=feet_yaw_diff_l2, weight=-1.0, params=feet_params
    )

    # --- Events: random start position and heading; no pushes or
    # randomization yet (first get the critic right on the nominal robot).
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "yaw": (-math.pi, math.pi),
    }
    for name in ("push_robot", "foot_friction", "encoder_bias", "base_com"):
        del cfg.events[name]

    # --- Terminations: fell over (70 deg tilt), trunk too low, or time out.
    del cfg.terminations["out_of_terrain_bounds"]
    cfg.terminations["trunk_too_low"] = TerminationTermCfg(
        func=envs_mdp.root_height_below_minimum,
        params={"minimum_height": MIN_TRUNK_HEIGHT},
    )
    cfg.curriculum = {}  # mjlab's terrain curriculum needs rough terrain

    cfg.viewer.body_name = TRUNK

    if play:
        cfg.scene.num_envs = 1
        cfg.episode_length_s = int(1e9)

    return cfg



# Ball domain randomization (ball_dr), per episode, kept small. Contact
# friction in MuJoCo is the larger of the two geoms': the floor's sliding
# friction (1.0) beats the ball's (0.6), so only the ball's rolling friction
# (0.003 vs the floor's 0.0001) and its mass change how it rolls.
BALL_MASS_SCALE = (0.9, 1.1)
BALL_ROLLING_FRICTION_SCALE = (0.7, 1.3)


def make_k1_kick_env_cfg(
    play: bool = False,
    kick_probability: float = 0.0,
    handoff_window_s: float | None = None,
    walk_before_kick_s: tuple[float, float] | None = None,
    stop_before_kick_s: tuple[float, float] = (0.0, 1.0),
    speed_curriculum: bool = False,
    walk_speed_level: int | None = None,
    ball_dr: bool = False,
    physical_ball: bool = True,
    shooting_ramp_steps: int | None = None,
    clip_file: str | None = None,
):
    """The walk environment plus a ball, a task mode with its kick clip, and
    the gated kick observations, rewards and terminations (kick.py).

    Nothing of the walk changes: the "actor" and "critic" groups are the same
    690 and 85 numbers, and in loco mode the ball is parked 100 m away. Three
    groups are added:
      actor_kick   129  kick inputs for the actor, 0 in loco mode
      critic_kick  138  kick inputs for the critic, 0 in loco mode
      mode          2  one-hot [loco, kick]
    The network sees "actor" + "actor_kick" + "mode" (rl_cfg obs_groups), in
    that order, which the gated first layer relies on.

    walk_before_kick_s: walk, stop, kick episodes (kick.TaskModeCommandCfg);
    the clip then always starts at frame 0. speed_curriculum: the walking
    speed opens up as kicks succeed (kick_curriculum.py), from level 0.
    walk_speed_level: the walk's commands from kick_curriculum's
    distributions at this fixed level, with no curriculum (for play). In
    both, the walk's command is set once per episode, held until the stop.
    ball_dr: the ball's mass and rolling friction are redrawn each episode
    (BALL_MASS_SCALE, BALL_ROLLING_FRICTION_SCALE). physical_ball=False: no
    ball to touch, a virtual one in the kick observations
    (kick.TaskModeCommandCfg.physical_ball); ball_dr then does nothing.

    Rewards: every walk term, unchanged, gated to loco mode; kick terms
    ("kick_*", the paper's Stage 2: tracking, alive, regularization) gated to
    kick mode. Terminations: the walk's falls in both modes, clip-tracking
    failures in kick mode only (kick_rewards.py).

    clip_file: the kick clip (default kick.DEFAULT_KICK_CLIP).

    shooting_ramp_steps: the paper's Stage 3. Adds the shooting terms
    ("kick_shoot_*", kick_rewards.SHOOTING_TERMS), gated to kick mode, their
    weights growing linearly from 0 to full over this many env steps
    (kick_rewards.shooting_ramp; 0: full from the start). None: no shooting.
    """
    from k1_mjlab import kick_rewards
    from k1_mjlab.ball import BALL, ball_cfg, ball_contact_sensor
    from k1_mjlab.gating import KICK, LOCO, gate
    from k1_mjlab.kick import (
        BALL_POS_NOISE,
        KICK_ACTOR_TERMS,
        KICK_CRITIC_EXTRA_TERMS,
        KICK_GROUP_SCALE,
        TaskModeCommandCfg,
        gated_kick_obs,
        kick_alive,
        task_mode,
    )

    cfg = make_k1_walk_env_cfg(play=play)
    cfg.scene.entities[BALL] = ball_cfg()
    cfg.scene.sensors = (*cfg.scene.sensors, ball_contact_sensor())
    cfg.commands["task"] = TaskModeCommandCfg(
        kick_probability=kick_probability,
        handoff_window_s=handoff_window_s,
        walk_before_kick_s=walk_before_kick_s,
        stop_before_kick_s=stop_before_kick_s,
        physical_ball=physical_ball,
    )
    if clip_file is not None:
        cfg.commands["task"].clip_file = str(clip_file)
    if walk_before_kick_s is not None:
        cfg.commands["task"].start_frames = (0, 0)  # the whole stance to settle in
    if speed_curriculum or walk_speed_level is not None:
        # The task term draws the walk's command (kick_curriculum.py); the
        # velocity term must not redraw or zero it.
        cfg.commands["task"].walk_speed_curriculum = True
        cfg.commands["task"].start_speed_level = walk_speed_level or 0
        twist = cfg.commands["twist"]
        twist.resampling_time_range = (1e9, 1e9)
        twist.rel_standing_envs = 0.0
        twist.rel_forward_envs = 0.0
        twist.init_velocity_prob = 0.0
    if speed_curriculum:
        from mjlab.managers.curriculum_manager import CurriculumTermCfg

        from k1_mjlab.kick_curriculum import kick_speed

        cfg.curriculum["kick_speed"] = CurriculumTermCfg(func=kick_speed)
    if ball_dr and physical_ball:
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        cfg.events["ball_mass"] = EventTermCfg(
            mode="reset",
            func=dr.pseudo_inertia,  # mass and inertia together: e^(2 alpha)
            params={
                "asset_cfg": SceneEntityCfg(BALL, body_names=(BALL,)),
                "alpha_range": tuple(0.5 * math.log(x) for x in BALL_MASS_SCALE),
            },
        )
        cfg.events["ball_rolling_friction"] = EventTermCfg(
            mode="reset",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg(BALL, geom_names=(f"{BALL}_geom",)),
                "operation": "scale",
                "ranges": BALL_ROLLING_FRICTION_SCALE,
                "axes": [2],
            },
        )

    # The actor sees the ball through a noisy camera; the critic exactly.
    # The noise is added inside the term, before the gate (kick.py).
    actor_noise = {} if play else {"ball_pos_b": BALL_POS_NOISE}

    def group(terms, noise):
        return ObservationGroupCfg(
            terms={
                name: ObservationTermCfg(
                    func=gated_kick_obs, params={"name": name, "noise": noise.get(name, 0.0)}
                )
                for name, _ in terms
            },
            concatenate_terms=True,
            enable_corruption=False,
        )

    cfg.observations["actor_kick"] = group(KICK_ACTOR_TERMS, actor_noise)
    cfg.observations["critic_kick"] = group(KICK_ACTOR_TERMS + KICK_CRITIC_EXTRA_TERMS, {})
    cfg.observations["mode"] = ObservationGroupCfg(
        terms={"task_mode": ObservationTermCfg(func=task_mode)},
        concatenate_terms=True,
        enable_corruption=False,
    )

    # --- Rewards, hard-gated by mode (gating.py). Every walk term is kept
    # exactly as it is, but counts only in loco mode: in loco mode the reward
    # is the walk's reward to the last digit, so critic_v1 stays correct there.
    rewards = {name: gate(term, LOCO) for name, term in cfg.rewards.items()}
    # Kick-mode terms. Each belongs to one of the paper's groups, whose scale
    # multiplies its weight: tracking 2x, shooting 0.5x, everything else 1x.
    # The paper's Stage 2: tracking (9 terms), alive, and the safety and
    # regularization terms (same physical meaning and weights as the walk's
    # copies). Shooting stays at 0 in Stage 2, so it is not added.
    def kick(func, weight, group="other", **params):
        term = RewardTermCfg(func=func, weight=weight * KICK_GROUP_SCALE[group], params=params)
        return gate(term, KICK)

    walk = cfg.rewards
    for name, (weight, std) in kick_rewards.TRACKING_TERMS.items():
        rewards[f"kick_track_{name}"] = kick(kick_rewards.TRACKING_FUNCS[name], weight, "tracking", std=std)
    rewards["kick_alive"] = kick(kick_alive, 4.0, pre_contact_scale=0.1)
    for name in ("dof_pos_limits", "action_rate_l2", "torque_tiredness", "power", "collision"):
        rewards[f"kick_{name}"] = kick(walk[name].func, walk[name].weight, **walk[name].params)
    if shooting_ramp_steps is not None:  # Stage 3
        from mjlab.managers.curriculum_manager import CurriculumTermCfg

        weights = {}
        for name, (weight, params) in kick_rewards.SHOOTING_TERMS.items():
            term = f"kick_shoot_{name}"
            rewards[term] = kick(kick_rewards.SHOOTING_FUNCS[name], weight, "shooting", **params)
            weights[term] = rewards[term].weight
            if shooting_ramp_steps > 0:
                rewards[term].weight = 0.0  # the ramp raises it
        if shooting_ramp_steps > 0:
            cfg.curriculum["shooting_ramp"] = CurriculumTermCfg(
                func=kick_rewards.shooting_ramp,
                params={"weights": weights, "ramp_steps": shooting_ramp_steps},
            )
    cfg.rewards = rewards

    # --- Terminations. The walk's three (tilt over 70 deg, trunk below
    # 0.30 m, time limit) are plain falls, true in either mode, so they stay
    # shared. Losing the clip ends a kick episode (BeyondMimic's criteria).
    for name, func in (
        ("kick_bad_root_height", kick_rewards.bad_root_height),
        ("kick_bad_root_tilt", kick_rewards.bad_root_tilt),
        ("kick_bad_feet_height", kick_rewards.bad_feet_height),
    ):
        cfg.terminations[name] = gate(TerminationTermCfg(func=func), KICK)
    cfg.terminations["kick_handoff_timeout"] = TerminationTermCfg(
        func=kick_rewards.handoff_timeout, time_out=True
    )
    return cfg
