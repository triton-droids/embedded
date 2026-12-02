"""Settings every humanoid task shares, so walk and get-up policies stay swappable.

A get-up policy hands the robot to the walking policy at run time. That only works
if both were trained against the same interface:

- the same 18 motor joints in the same order (MOTOR_JOINTS),
- the same robot entity, PD gains and default pose (robot/crouch.py walking_robot_cfg):
  joint_pos observations are relative to that pose,
- joint position actions on the same 18 motors, clipped to the same bounds. Walking
  actions are targets around the crouch (crouch + scale * action); get-up actions are
  increments on the current angles (angle + beta * action, beta 0.25 once trained,
  getup/assist.py), so whatever runs a policy on the robot applies each one its own way,
- the same physics step and 50 Hz policy rate (PHYSICS_DT, DECIMATION),
- the same proprioceptive actor terms, in the same order (PROPRIO_TERMS).

Per-task choices (action scale, rewards, resets, extra observations such as the
walking command) stay in each task's env_cfg.py.
"""

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

PHYSICS_DT = 0.002  # s, MuJoCo timestep
DECIMATION = 10  # physics steps per policy step: 2 ms x 10 = 20 ms, 50 Hz

# The 18 motor joints (regex). The four passive ankle joints (foot and rod) follow
# the four-bar and are neither observed nor commanded.
MOTOR_JOINTS = (
    ".*_hip1_joint",
    ".*_hip2_joint",
    ".*_thigh_joint",
    ".*_knee_joint",
    ".*_ankle_crank_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
)

# Actor observation terms every task has, in this relative order, with the same
# functions and parameters (tests/test_task_contract.py checks this). Tasks may add
# their own terms around them: walking has base_lin_vel before and the velocity
# command after; get-up has these and then beta (its action bound).
PROPRIO_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")

FOOT_SITES = ("left_foot", "right_foot")
FOOT_BODIES = r"^(left|right)_foot_link$"


def motor_joints() -> SceneEntityCfg:
    """The 18 motor joints, without the four passive ankle joints."""
    return SceneEntityCfg("robot", joint_names=MOTOR_JOINTS)


def foot_contact_sensor() -> ContactSensorCfg:
    """Net sole-to-ground contact per foot, with air time."""
    return ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="body", pattern=FOOT_BODIES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
