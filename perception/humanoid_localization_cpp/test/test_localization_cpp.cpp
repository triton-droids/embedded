#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "humanoid_localization_cpp/leg_odometry.hpp"
#include "humanoid_localization_cpp/vio_fusion.hpp"

namespace hlc = humanoid_localization_cpp;

namespace
{

constexpr double kPi = 3.14159265358979323846;

}  // namespace

TEST(VioFusion, InitializesAcceptsRejectsAndRestarts)
{
  hlc::FusionConfig config;
  config.initial_position = {1.0, -0.5, 0.2};
  config.initial_yaw = kPi / 2.0;
  config.max_speed_m_s = 2.0;
  config.max_step_gap_s = 0.5;
  hlc::VioFusion fusion(config);

  const hlc::Mat4 base_from_rig = hlc::transform(hlc::identity3(), {0.05, 0.0, 0.2});
  const hlc::Mat4 vo0 = hlc::transform(hlc::identity3(), {0.0, 0.0, 0.0});
  EXPECT_EQ(fusion.add_vo(1.0, vo0, base_from_rig), "no_imu");
  EXPECT_FALSE(fusion.initialized());

  // Body IMU at yaw = 0; initial_yaw = +pi/2 aligns body +X to world +Y.
  fusion.add_imu(1.0, {1.0, 0.0, 0.0, 0.0});
  EXPECT_EQ(fusion.add_vo(1.0, vo0, base_from_rig), "initialized");
  ASSERT_TRUE(fusion.initialized());
  EXPECT_NEAR((*fusion.position())[0], 1.0, 1e-9);
  EXPECT_NEAR((*fusion.position())[1], -0.5, 1e-9);

  // Move +0.1 m along body +X over 0.1 s -> +0.1 m along world +Y.
  fusion.add_imu(1.1, {1.0, 0.0, 0.0, 0.0});
  const hlc::Mat4 vo1 = hlc::transform(hlc::identity3(), {0.1, 0.0, 0.0});
  EXPECT_EQ(fusion.add_vo(1.1, vo1, base_from_rig), "accepted");
  EXPECT_NEAR((*fusion.position())[0], 1.0, 1e-9);
  EXPECT_NEAR((*fusion.position())[1], -0.4, 1e-9);
  EXPECT_EQ(fusion.accepted(), 1U);

  // Stale stamp rejected without modifying state.
  EXPECT_EQ(fusion.add_vo(1.1, vo1, base_from_rig), "stale");

  // Implausible 5 m jump in 0.1 s (> 2 m/s) is rejected without moving position.
  fusion.add_imu(1.2, {1.0, 0.0, 0.0, 0.0});
  const hlc::Mat4 vo_jump = hlc::transform(hlc::identity3(), {5.1, 0.0, 0.0});
  EXPECT_EQ(fusion.add_vo(1.2, vo_jump, base_from_rig), "rejected");
  EXPECT_EQ(fusion.rejected(), 1U);
  EXPECT_NEAR((*fusion.position())[1], -0.4, 1e-9);

  // Gap > max_step_gap_s restarts without losing accumulated position.
  fusion.add_imu(2.0, {1.0, 0.0, 0.0, 0.0});
  EXPECT_EQ(fusion.add_vo(2.0, vo_jump, base_from_rig), "restarted");
  EXPECT_EQ(fusion.restarts(), 1U);
  EXPECT_NEAR((*fusion.position())[1], -0.4, 1e-9);
}

TEST(VoAttitudeFusion, TracksPoseFromVoAlone)
{
  hlc::FusionConfig config;
  config.initial_position = {0.0, 0.0, 0.0};
  config.initial_yaw = 0.0;
  hlc::VoAttitudeFusion fusion(config);
  const hlc::Mat4 base_from_rig = hlc::transform(hlc::identity3(), {0.05, 0.0, 0.2});
  const hlc::Mat4 vo0 = hlc::transform(hlc::rot_z(0.5), {1.0, 2.0, 0.0});
  EXPECT_EQ(fusion.add_vo(1.0, vo0, base_from_rig), "initialized");
  ASSERT_TRUE(fusion.initialized());
  EXPECT_NEAR(hlc::yaw_of(*fusion.orientation()), 0.0, 1e-9);

  // Move 0.1 m forward along initial rig heading (angle 0.5 in VO odom) -> +0.1 m in world +X.
  const hlc::Mat4 vo1 = hlc::transform(
    hlc::rot_z(0.5), {1.0 + 0.1 * std::cos(0.5), 2.0 + 0.1 * std::sin(0.5), 0.0});
  EXPECT_EQ(fusion.add_vo(1.1, vo1, base_from_rig), "accepted");
  EXPECT_NEAR((*fusion.position())[0], 0.1, 1e-9);
  EXPECT_NEAR((*fusion.position())[1], 0.0, 1e-9);
}

TEST(ComputeVioTf, SelectsLoopFreeRep105Edge)
{
  const hlc::Mat4 world_from_base = hlc::transform(hlc::rot_z(0.3), {2.0, 1.0, 0.7});
  const hlc::Mat4 odom_from_base = hlc::transform(hlc::rot_z(0.1), {0.5, -0.2, 0.7});

  const hlc::VioTf direct = hlc::compute_vio_tf(
    world_from_base, std::nullopt, "world", "odom", "base_link");
  EXPECT_EQ(direct.parent_frame, "world");
  EXPECT_EQ(direct.child_frame, "base_link");
  EXPECT_NEAR(direct.transform(0, 3), 2.0, 1e-12);

  const hlc::VioTf chained = hlc::compute_vio_tf(
    world_from_base, odom_from_base, "world", "odom", "base_link");
  EXPECT_EQ(chained.parent_frame, "world");
  EXPECT_EQ(chained.child_frame, "odom");
  const hlc::Mat4 reconstructed = chained.transform * odom_from_base;
  for (std::size_t r = 0; r < 4; ++r) {
    for (std::size_t c = 0; c < 4; ++c) {
      EXPECT_NEAR(reconstructed(r, c), world_from_base(r, c), 1e-12);
    }
  }
}

TEST(UrdfLegKinematics, MatchesExactUrdfSoleCenters)
{
  const hlc::UrdfLegKinematics kinematics(TEST_URDF_PATH);
  ASSERT_EQ(kinematics.joint_names().size(), 10U);
  EXPECT_EQ(kinematics.joint_names()[0], "left_hip1_joint");
  EXPECT_EQ(kinematics.joint_names()[5], "right_hip1_joint");

  // Zero-joint pose golden values verified against URDF + dynamics.json.
  const auto zero_feet = kinematics.sole_centers(std::vector<double>(10, 0.0), hlc::identity3());
  EXPECT_NEAR(zero_feet[0][0], 0.15008, 1e-9);
  EXPECT_NEAR(zero_feet[0][1], 0.003, 1e-9);
  EXPECT_NEAR(zero_feet[0][2], -0.71173, 1e-9);
  EXPECT_NEAR(zero_feet[1][0], -0.160351, 1e-9);
  EXPECT_NEAR(zero_feet[1][1], 0.003, 1e-9);
  EXPECT_NEAR(zero_feet[1][2], -0.71173, 1e-9);

  // Non-zero joint pose golden values.
  const std::vector<double> posed{0.1, -0.2, 0.3, -0.4, 0.5, -0.15, 0.25, -0.35, 0.45, -0.55};
  const auto posed_feet = kinematics.sole_centers(posed, hlc::identity3());
  EXPECT_NEAR(posed_feet[0][0], 0.2396746024209013, 1e-9);
  EXPECT_NEAR(posed_feet[0][1], -0.040024838132616918, 1e-9);
  EXPECT_NEAR(posed_feet[0][2], -0.68519233990508011, 1e-9);
  EXPECT_NEAR(posed_feet[1][0], -0.25370740702522909, 1e-9);
  EXPECT_NEAR(posed_feet[1][1], 0.024495263901916767, 1e-9);
  EXPECT_NEAR(posed_feet[1][2], -0.69454340439546802, 1e-9);
}

TEST(LegOdometry, AnchorsStandingPoseAndHandlesStanceSwitches)
{
  const hlc::UrdfLegKinematics kinematics(TEST_URDF_PATH);
  hlc::LegOdometry odom(kinematics, "positive_y", hlc::identity3(), 0.01);
  const std::vector<double> zero_joints(10, 0.0);
  const hlc::QuaternionXyzw identity_q{0.0, 0.0, 0.0, 1.0};

  const auto est0 = odom.update(zero_joints, identity_q);
  EXPECT_EQ(est0.stance, "left_foot");
  EXPECT_EQ(est0.switches, 0U);
  EXPECT_NEAR(est0.odom_from_footprint(0, 3), 0.0, 1e-9);
  EXPECT_NEAR(est0.odom_from_footprint(1, 3), 0.0, 1e-9);
  EXPECT_NEAR(est0.odom_from_footprint(2, 3), 0.0, 1e-9);
  EXPECT_NEAR(est0.footprint_from_base(2, 3), 0.71173, 1e-6);

  // External stance switch increments switch counter cleanly without jumping x/y.
  const auto est1 = odom.update(zero_joints, identity_q, std::string("right_foot"));
  EXPECT_EQ(est1.stance, "right_foot");
  EXPECT_EQ(est1.switches, 1U);
  EXPECT_NEAR(est1.odom_from_footprint(0, 3), 0.0, 1e-9);
  EXPECT_NEAR(est1.odom_from_footprint(1, 3), 0.0, 1e-9);

  // Unknown stance throws.
  EXPECT_THROW(odom.update(zero_joints, identity_q, std::string("middle_foot")), std::invalid_argument);
}
