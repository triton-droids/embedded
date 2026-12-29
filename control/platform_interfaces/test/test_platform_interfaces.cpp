#include <gtest/gtest.h>

#include "platform_interfaces/msg/game_compliance.hpp"
#include "platform_interfaces/msg/gaze_target.hpp"
#include "platform_interfaces/msg/high_level_action.hpp"
#include "platform_interfaces/msg/platform_status.hpp"

TEST(PlatformInterfacesTest, GazeTargetFieldsAndConstants)
{
  platform_interfaces::msg::GazeTarget msg;
  msg.header.frame_id = "base_link";
  msg.valid_until.sec = 12;
  msg.valid_until.nanosec = 500000000U;
  msg.mode = platform_interfaces::msg::GazeTarget::MODE_ANGLES;
  msg.gaze_yaw_rad = 0.25F;
  msg.gaze_pitch_rad = -0.10F;
  msg.max_yaw_speed_rad_s = 1.0F;
  msg.max_pitch_speed_rad_s = 0.5F;
  msg.target_point.header.frame_id = "odom";
  msg.target_point.point.x = 1.5;

  EXPECT_EQ(msg.mode, platform_interfaces::msg::GazeTarget::MODE_ANGLES);
  EXPECT_EQ(platform_interfaces::msg::GazeTarget::MODE_NONE, 0U);
  EXPECT_EQ(platform_interfaces::msg::GazeTarget::MODE_POINT_3D, 2U);
  EXPECT_FLOAT_EQ(msg.gaze_yaw_rad, 0.25F);
  EXPECT_FLOAT_EQ(msg.gaze_pitch_rad, -0.10F);
  EXPECT_DOUBLE_EQ(msg.target_point.point.x, 1.5);
  EXPECT_EQ(msg.valid_until.sec, 12);
}

TEST(PlatformInterfacesTest, HighLevelActionAggregatesAllChannels)
{
  platform_interfaces::msg::HighLevelAction action;
  action.header.frame_id = "base_footprint";
  action.valid_until.sec = 100;
  action.velocity_valid = true;
  action.vx = 0.4F;
  action.vy = -0.1F;
  action.wz = 0.3F;

  action.gaze_valid = true;
  action.gaze.mode = platform_interfaces::msg::GazeTarget::MODE_POINT_3D;
  action.gaze.target_point.header.frame_id = "odom";
  action.gaze.target_point.point.x = 2.0;
  action.gaze.target_point.point.y = -0.5;
  action.gaze.target_point.point.z = 0.11;

  action.kick_type = platform_interfaces::msg::HighLevelAction::KICK_KICK;
  action.kick_foot = platform_interfaces::msg::HighLevelAction::FOOT_RIGHT;
  action.kick_direction_rad = 0.05F;
  action.kick_ball_speed_m_s = 3.5F;
  action.mode_request = platform_interfaces::msg::HighLevelAction::MODE_WALK;

  EXPECT_TRUE(action.velocity_valid);
  EXPECT_TRUE(action.gaze_valid);
  EXPECT_EQ(action.kick_type, platform_interfaces::msg::HighLevelAction::KICK_KICK);
  EXPECT_EQ(action.kick_foot, platform_interfaces::msg::HighLevelAction::FOOT_RIGHT);
  EXPECT_EQ(action.mode_request, platform_interfaces::msg::HighLevelAction::MODE_WALK);
  EXPECT_EQ(platform_interfaces::msg::HighLevelAction::MODE_GETUP, 5U);
}

TEST(PlatformInterfacesTest, PlatformStatusFieldsAndConstants)
{
  platform_interfaces::msg::PlatformStatus status;
  status.platform_name = "booster_k1";
  status.state = platform_interfaces::msg::PlatformStatus::STATE_STAND;
  status.fallen = false;
  status.ready_for_commands = true;
  status.estop_active = false;
  status.battery_percentage = 85.0F;
  status.battery_voltage_v = 48.2F;

  EXPECT_EQ(status.platform_name, "booster_k1");
  EXPECT_EQ(status.state, platform_interfaces::msg::PlatformStatus::STATE_STAND);
  EXPECT_TRUE(status.ready_for_commands);
  EXPECT_FALSE(status.fallen);
  EXPECT_FLOAT_EQ(status.battery_percentage, 85.0F);
}

TEST(PlatformInterfacesTest, GameComplianceDefaultsDeny)
{
  using Game = platform_interfaces::msg::GameCompliance;
  Game msg;
  EXPECT_FALSE(msg.motion_allowed || msg.kick_allowed || msg.allow_team_tx);
  EXPECT_EQ(msg.loc_reset_event, Game::LOC_RESET_NONE);
  EXPECT_EQ(Game::STATE_UNKNOWN, 255U);
  EXPECT_EQ(Game::PLAY_MODE_PENALTY_SHOOTOUT, 10U);
}
