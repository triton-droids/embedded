"""Walk and get-up policies must be switchable at run time: check the shared interface.

Run from embedded: PYTHONPATH=humanoid_mjlab/src mjlab/.venv/bin/python -m unittest discover -s humanoid_mjlab/tests
Config-only checks: no environment is built, no GPU needed.
"""

import unittest

from humanoid_mjlab.tasks.common import DECIMATION, MOTOR_JOINTS, PHYSICS_DT, PROPRIO_TERMS
from humanoid_mjlab.tasks.getup.env_cfg import make_getup_env_cfg
from humanoid_mjlab.tasks.walk.env_cfg import make_env_cfg


def entity_without_model(cfg):
    """Robot entity settings that matter at run time (gains, torque limits, default pose),
    not the model edit (self-collision) or the soft joint limits, which only scale a
    training penalty (joint_pos_limits)."""
    robot = cfg.scene.entities["robot"]
    return repr(robot.init_state), repr(robot.articulation.actuators)


class TaskContractTest(unittest.TestCase):
    def setUp(self):
        self.walk = make_env_cfg()
        self.nav = make_env_cfg(navigation=True)
        self.getup = make_getup_env_cfg()

    def test_actor_shares_proprio_terms(self):
        getup_terms = self.getup.observations["actor"].terms
        self.assertEqual(tuple(getup_terms)[: len(PROPRIO_TERMS)], PROPRIO_TERMS)
        self.assertEqual(tuple(getup_terms)[len(PROPRIO_TERMS) :], ("assist_beta",))
        for walk in (self.walk, self.nav):
            walk_terms = walk.observations["actor"].terms
            shared = tuple(name for name in walk_terms if name in PROPRIO_TERMS)
            self.assertEqual(shared, PROPRIO_TERMS, "same terms in the same relative order")
            for name in PROPRIO_TERMS:
                a, b = walk_terms[name], getup_terms[name]
                self.assertIs(a.func, b.func, name)
                self.assertEqual(repr(a.params), repr(b.params), name)

    def test_same_motors_and_target_bounds(self):
        # Walking: absolute targets around the crouch. Get-up: increments on the current
        # angles (HoST's beta), clipped to the same absolute bounds.
        walk_action = self.walk.actions["joint_pos"]
        getup_action = self.getup.actions["joint_pos"]
        self.assertEqual(tuple(walk_action.actuator_names), MOTOR_JOINTS)
        self.assertEqual(tuple(getup_action.actuator_names), MOTOR_JOINTS)
        self.assertTrue(walk_action.use_default_offset)
        self.assertEqual(walk_action.clip, getup_action.target_bounds)

    def test_same_robot_pose_and_gains(self):
        self.assertEqual(entity_without_model(self.walk), entity_without_model(self.getup))

    def test_same_timing(self):
        for cfg in (self.walk, self.getup):
            self.assertEqual(cfg.sim.mujoco.timestep, PHYSICS_DT)
            self.assertEqual(cfg.decimation, DECIMATION)

    def test_getup_has_no_walking_terms(self):
        self.assertEqual(self.getup.commands, {})
        actor = self.getup.observations["actor"].terms
        self.assertNotIn("command", actor)
        self.assertNotIn("base_lin_vel", actor)
        self.assertNotIn("fell_over", self.getup.terminations)


if __name__ == "__main__":
    unittest.main()
