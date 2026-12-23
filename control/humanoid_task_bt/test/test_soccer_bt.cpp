#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <behaviortree_cpp/contrib/json.hpp>

#include "humanoid_task_bt/soccer_bt.hpp"

namespace humanoid_task_bt
{
namespace
{

std::string defaultXmlPath()
{
  return std::filesystem::path(__FILE__).parent_path().parent_path() / "config" / "soccer_bt.xml";
}

TEST(SoccerBT, SearchProgressionAndHaltResetOnPreemption)
{
  SoccerBTConfig cfg;
  cfg.search_sweep_s = 2.0;
  cfg.search_turn_s = 3.0;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.ball_state = "lost";

  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "search");
  EXPECT_EQ(intent.active_node, "SweepHeadLastKnown");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_DOUBLE_EQ(intent.wz, 0.0);
  EXPECT_TRUE(intent.head_yaw_offset_rad.has_value());

  // Advance past search_sweep_s -> SequenceWithMemory moves to TurnInPlaceSearch.
  obs.now = 2.1;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "search");
  EXPECT_EQ(intent.active_node, "TurnInPlaceSearch");
  EXPECT_NEAR(intent.wz, cfg.search_wz, 1e-9);

  // Ball found -> ChaseBall preempts SearchLostBall and triggers BT.CPP onHalted().
  obs.now = 2.5;
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{2.0, 0.0};
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "chase");
  EXPECT_EQ(intent.active_node, "WalkTowardBall");
  EXPECT_TRUE(intent.head_track_ball);
  EXPECT_GT(intent.vx, 0.0);

  // Ball lost again -> SearchLostBall restarts cleanly from Step 0 (SweepHeadLastKnown).
  obs.now = 10.0;
  obs.ball_state = "lost";
  obs.ball_base_xy.reset();
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "search");
  EXPECT_EQ(intent.active_node, "SweepHeadLastKnown");
}

TEST(SoccerBT, ChaseHeadingGateAndCoastingUncertainty)
{
  SoccerBTConfig cfg;
  cfg.chase_heading_gate_rad = 0.4;
  cfg.coast_turn_only_std = 0.5;
  cfg.coast_speed_scale = 0.5;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.1;
  obs.robot_mode = "walk";
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{0.5, 1.5};
  obs.ball_pos_std = 0.05;

  // Large bearing -> turn in place.
  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "chase");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_GT(intent.wz, 0.0);
  EXPECT_TRUE(intent.head_track_ball);

  // Aligned -> walk forward.
  obs.now = 0.2;
  obs.ball_base_xy = Point2D{1.5, 0.05};
  intent = bt.tick(obs);
  EXPECT_GT(intent.vx, 0.0);

  // Coasting with high sigma -> turn-only, zero forward speed.
  obs.now = 0.3;
  obs.ball_state = "coasting";
  obs.ball_base_xy = Point2D{1.5, 0.2};
  obs.ball_pos_std = 0.8;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "chase");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_GT(intent.wz, 0.0);
}

TEST(SoccerBT, DribbleZoneWhenGoalIsFarAndHysteresisToChase)
{
  SoccerBTConfig cfg;
  cfg.kick_enter_m = 0.40;
  cfg.dribble_enter_m = 0.70;
  cfg.dribble_exit_m = 0.90;
  cfg.shoot_range_m = 1.5;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.1;
  obs.robot_mode = "walk";
  obs.nav_mode = "navigate";
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{0.35, 0.0};
  obs.goal_base_xy = Point2D{4.35, 0.5};
  obs.ball_pos_std = 0.03;

  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "dribble");
  EXPECT_EQ(intent.active_node, "DribblePush");
  EXPECT_GT(intent.vx, 0.0);
  EXPECT_GT(intent.wz, 0.0);
  EXPECT_TRUE(intent.head_track_ball);

  // Within [dribble_enter_m, dribble_exit_m] -> remains in dribble due to hysteresis.
  obs.now = 0.2;
  obs.ball_base_xy = Point2D{0.82, 0.0};
  obs.goal_base_xy = Point2D{4.82, 0.0};
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "dribble");

  // Past dribble_exit_m -> drops back to chase.
  obs.now = 0.3;
  obs.ball_base_xy = Point2D{0.95, 0.0};
  obs.goal_base_xy = Point2D{4.95, 0.0};
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "chase");
}

TEST(SoccerBT, KickBackwardChainingFootConventionAndAtomicLock)
{
  SoccerBTConfig cfg;
  cfg.kick_settle_s = 0.3;
  cfg.kick_cooldown_s = 1.0;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.standing = false;
  obs.walk_kicks = 2;
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, -0.15};  // robot's right -> URDF 'left_foot'
  obs.ball_pos_std = 0.02;

  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_TRUE(intent.kick_foot.empty());

  obs.now = 0.5;
  obs.standing = true;
  intent = bt.tick(obs);
  EXPECT_TRUE(intent.kick_foot.empty());

  obs.now = 0.85;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_EQ(intent.kick_foot, "left_foot");

  // Leg occludes ball during kick -> atomic lock holds zero and does not fall back to search.
  obs.now = 0.90;
  obs.ball_state = "lost";
  obs.ball_base_xy.reset();
  obs.robot_mode = "kick";
  obs.walk_kick = "kicking";
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_EQ(intent.active_node, "HoldZeroForKick");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_DOUBLE_EQ(intent.wz, 0.0);

  // Kick completes -> cooldown holds zero in kick state.
  obs.now = 1.4;
  obs.robot_mode = "stand";
  obs.walk_kick.clear();
  obs.walk_kicks = 3;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);

  // After cooldown expires -> transitions cleanly to search.
  obs.now = 2.5;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "search");
}

TEST(SoccerBT, KickFootBearingHysteresisPreventsChattering)
{
  SoccerBTConfig cfg;
  cfg.kick_filter_s = 0.0;  // step changes of the raw position: test the bearing band alone
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  // Start inside kick zone (dist ~ 0.36m) with ball slightly inward of left_foot (-0.15):
  // ball at (0.35, -0.09) -> bearing_err = atan2(y,x) - asin(-0.15/dist) ~ +0.176 rad
  // > kick_bearing_enter_rad (0.12) -> TurnToLineUpFoot.
  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.standing = false;
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{0.35, -0.09};
  obs.ball_pos_std = 0.02;

  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_EQ(intent.active_node, "TurnToLineUpFoot");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);

  // Align within enter threshold (bearing_err ~ +0.029 rad <= 0.12) -> enters SlowLineUpApproach.
  obs.now = 0.1;
  obs.ball_base_xy = Point2D{0.35, -0.14};
  intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "SlowLineUpApproach");
  EXPECT_GE(intent.vx, cfg.kick_approach_min_speed);
  EXPECT_LE(std::abs(intent.wz), cfg.kick_approach_max_wz + 1e-9);

  // Sway back to (0.35, -0.09) where bearing_err ~ +0.176 rad (between enter=0.12 and exit=0.24):
  // hysteresis must keep SlowLineUpApproach instead of chattering back to TurnToLineUpFoot.
  obs.now = 0.2;
  obs.ball_base_xy = Point2D{0.35, -0.09};
  intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "SlowLineUpApproach");
  EXPECT_GE(intent.vx, cfg.kick_approach_min_speed);
  EXPECT_LE(std::abs(intent.wz), cfg.kick_approach_max_wz + 1e-9);

  // Exceed exit threshold ((0.35, -0.05) -> bearing_err ~ +0.296 rad > 0.24) -> TurnToLineUpFoot.
  obs.now = 0.3;
  obs.ball_base_xy = Point2D{0.35, -0.05};
  intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "TurnToLineUpFoot");
}

TEST(SoccerBT, KickWindowHoldsZeroToSettleBeforeStriking)
{
  SoccerBTConfig cfg;
  cfg.kick_settle_s = 0.3;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.standing = false;  // still walking / stepping when entering kick window
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, -0.15};  // inside InKickWindow for left_foot
  obs.ball_pos_std = 0.02;

  // Must command HoldZeroForSettle (vx=0, wz=0), NOT fall back to SlowLineUpApproach.
  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_EQ(intent.active_node, "HoldZeroForSettle");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_DOUBLE_EQ(intent.wz, 0.0);
  EXPECT_TRUE(intent.kick_foot.empty());

  // Robot finishes its last step and reports standing=true -> still settles for kick_settle_s.
  obs.now = 0.2;
  obs.standing = true;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "HoldZeroForSettle");
  EXPECT_TRUE(intent.kick_foot.empty());

  // Once settled for >= kick_settle_s -> triggers SendKickRequest.
  obs.now = 0.55;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "SendKickRequest");
  EXPECT_EQ(intent.kick_foot, "left_foot");
}

TEST(SoccerBT, WalkInKickNeedsOnlyANearBallAhead)
{
  Observation obs;
  obs.now = 1.0;
  obs.robot_mode = "walk";
  obs.standing = false;
  obs.ball_state = "coasting";
  obs.ball_base_xy = Point2D{0.6, 0.1};
  obs.ball_pos_std = 0.6;  // what the K1 reports for a ball lying still

  SoccerBehaviorTree lined_up(defaultXmlPath(), SoccerBTConfig{});
  EXPECT_TRUE(lined_up.tick(obs).kick_foot.empty());

  SoccerBTConfig cfg;
  cfg.kick_walk_in = true;
  const auto refuses = [&](Observation o) {
    SoccerBehaviorTree bt(defaultXmlPath(), cfg);
    return bt.tick(o).kick_foot.empty() ? bt.kickBlock() : std::string("kicked");
  };
  Observation bad = obs;
  bad.ball_base_xy = Point2D{0.8, 0.0};
  EXPECT_EQ(refuses(bad), "outside_kick_zone");
  bad.ball_base_xy = Point2D{0.4, 0.3};
  EXPECT_EQ(refuses(bad), "ball_not_ahead");
  bad = obs;
  bad.ball_pos_std = 1.0;
  EXPECT_EQ(refuses(bad), "ball_uncertain");
  bad = obs;
  bad.ball_state = "lost";
  EXPECT_EQ(refuses(bad), "ball_not_tracked");
  bad = obs;
  bad.estop = true;
  EXPECT_NE(refuses(bad), "kicked");

  SoccerBehaviorTree bt(defaultXmlPath(), cfg);
  EXPECT_FALSE(bt.tick(obs).kick_foot.empty());
  obs.now += 0.05;  // one request, then it holds still until the kick is reported
  const auto next = bt.tick(obs);
  EXPECT_TRUE(next.kick_foot.empty());
  EXPECT_DOUBLE_EQ(next.vx, 0.0);
}

TEST(SoccerBT, SafetyPreemptsAllStatesAndClearsMemory)
{
  SoccerBTConfig cfg;
  cfg.kick_settle_s = 0.1;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.standing = true;
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, 0.16};
  obs.ball_pos_std = 0.02;

  bt.tick(obs);
  obs.now = 0.2;
  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.kick_foot, "right_foot");
  EXPECT_TRUE(bt.context().kick_sent_at.has_value());

  // Falling immediately preempts ongoing kick and clears volatile memory.
  obs.now = 0.3;
  obs.robot_mode = "falling";
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "safety");
  EXPECT_EQ(intent.active_node, "HaltAndClearMemory");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_DOUBLE_EQ(intent.wz, 0.0);
  EXPECT_TRUE(intent.kick_foot.empty());
  EXPECT_FALSE(bt.context().kick_sent_at.has_value());

  // NavMode HOLD stops base and scans head features.
  obs.now = 1.0;
  obs.robot_mode = "stand";
  obs.nav_mode = "hold";
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "safety");
  EXPECT_EQ(intent.active_node, "HoldAndScanFeatures");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);
  EXPECT_DOUBLE_EQ(intent.wz, 0.0);
  EXPECT_TRUE(intent.head_yaw_offset_rad.has_value());
}

TEST(SoccerBT, LocalOnlyNavModeForbidsGoalKickButAllowsDribble)
{
  SoccerBTConfig cfg;
  cfg.shoot_range_m = 3.0;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.nav_mode = "local_only";
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, 0.16};
  obs.goal_base_xy = Point2D{1.5, 0.0};
  obs.ball_pos_std = 0.02;
  obs.standing = true;

  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "dribble");
  EXPECT_TRUE(intent.kick_foot.empty());
}

TEST(SoccerBT, SearchRepeatsSweepAndTurnAfterIdle)
{
  SoccerBTConfig cfg;
  cfg.search_sweep_s = 1.0;
  cfg.search_turn_s = 1.0;
  cfg.search_idle_s = 1.0;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.robot_mode = "stand";
  obs.ball_state = "lost";
  const std::vector<std::pair<double, std::string>> steps = {
    {0.0, "SweepHeadLastKnown"}, {1.1, "TurnInPlaceSearch"}, {2.2, "SearchIdleHold"},
    {3.3, "SearchIdleHold"},     // idle elapsed: the search sequence completes ...
    {3.4, "SweepHeadLastKnown"},  // ... and starts again instead of waiting forever
    {4.5, "TurnInPlaceSearch"},
  };
  for (const auto& [now, node] : steps) {
    obs.now = now;
    const auto intent = bt.tick(obs);
    EXPECT_EQ(intent.high_level_state, "search") << now;
    EXPECT_EQ(intent.active_node, node) << now;
  }
}

TEST(SoccerBT, KickBlockNamesTheFirstFailingCheck)
{
  SoccerBTConfig cfg;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "walk";
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, -0.15};  // inside the left-foot kick window
  obs.ball_pos_std = 0.02;

  // A goal without trusted localization: the goal check blocks, and says so.
  obs.nav_mode = "unknown";
  obs.goal_base_xy = Point2D{1.5, -0.15};
  bt.tick(obs);
  EXPECT_EQ(bt.kickBlock(), "goal_needs_nav_navigate_got_unknown");

  // No goal, in the window, but the walking controller does not report standing.
  obs.now = 0.1;
  obs.goal_base_xy.reset();
  obs.nav_mode = "navigate";
  obs.standing = false;
  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "HoldZeroForSettle");
  EXPECT_EQ(bt.kickBlock(), "not_standing");

  obs.now = 0.2;
  obs.standing = true;
  bt.tick(obs);
  EXPECT_EQ(bt.kickBlock(), "settling");

  // Engaged: a ball touched to 0.2 m/s (under kick_keep_ball_speed) keeps the kick branch.
  obs.now = 0.25;
  obs.ball_speed = 0.2;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "kick");
  EXPECT_NE(bt.kickBlock(), "ball_moving");

  // Faster than the keep limit blocks before any geometry check.
  obs.now = 0.3;
  obs.ball_speed = 0.5;
  bt.tick(obs);
  EXPECT_EQ(bt.kickBlock(), "ball_moving");

  // When the kick is sent the block is empty and exported in the snapshot.
  obs.ball_speed = 0.0;
  obs.now = 0.4;
  bt.tick(obs);
  obs.now = 0.8;
  intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "SendKickRequest");
  EXPECT_EQ(bt.kickBlock(), "");
  const auto snap = nlohmann::json::parse(bt.exportTreeSnapshotJson());
  EXPECT_TRUE(snap["memory"].contains("kick_block"));

  // Ball behind the kick point (the gait cannot step back): leave the kick branch.
  obs.now = 5.0;  // after the kick timeout and cooldown
  obs.walk_kicks = 1;
  bt.tick(obs);
  obs.now = 7.0;
  obs.ball_base_xy = Point2D{0.05, -0.15};
  intent = bt.tick(obs);
  EXPECT_EQ(bt.kickBlock(), "overran_ball");
  EXPECT_NE(intent.high_level_state, "kick");
}

TEST(SoccerBT, KickWindowRidesThroughGaitSway)
{
  SoccerBTConfig cfg;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);
  Observation obs;
  obs.robot_mode = "walk";
  obs.ball_state = "tracking";
  obs.ball_pos_std = 0.03;
  obs.standing = false;
  // Stepping in place: the ball estimate swings +-6 cm sideways at 1 Hz around the
  // left foot's line, wider than the +-3.5 cm window; the filtered position stays inside.
  int settle = 0, ticks = 0;
  for (double t = 0.0; t < 6.0; t += 0.05) {
    obs.now = t;
    obs.ball_base_xy = Point2D{cfg.kick_target_x, cfg.left_foot_y + 0.06 * std::sin(2 * M_PI * t)};
    const auto intent = bt.tick(obs);
    if (t > 2.0) {
      ++ticks;
      settle += intent.active_node == "HoldZeroForSettle";
    }
  }
  EXPECT_EQ(settle, ticks);

  // Raw positions (kick_filter_s = 0) leave the window during the sway.
  cfg.kick_filter_s = 0.0;
  SoccerBehaviorTree raw_bt(defaultXmlPath(), cfg);
  settle = ticks = 0;
  for (double t = 0.0; t < 6.0; t += 0.05) {
    obs.now = t;
    obs.ball_base_xy = Point2D{cfg.kick_target_x, cfg.left_foot_y + 0.06 * std::sin(2 * M_PI * t)};
    const auto intent = raw_bt.tick(obs);
    if (t > 2.0) {
      ++ticks;
      settle += intent.active_node == "HoldZeroForSettle";
    }
  }
  EXPECT_LT(settle, ticks);
}

TEST(SoccerBT, XmlContainsTreeNodesModelForGroot2)
{
  std::ifstream ifs(defaultXmlPath());
  ASSERT_TRUE(ifs.is_open());
  std::ostringstream buf;
  buf << ifs.rdbuf();
  const std::string xml = buf.str();
  const auto model_pos = xml.find("<TreeNodesModel>");
  ASSERT_NE(model_pos, std::string::npos);
  const std::string model_section = xml.substr(model_pos);

  const std::string generated = SoccerBehaviorTree::nodesModelXml();
  EXPECT_NE(generated.find("<Condition ID=\"IsBodyNotControllable\">"), std::string::npos);
  // Check every registered node ID appears inside soccer_bt.xml's <TreeNodesModel>.
  for (const char* id : {
           "AimHeadAtBall", "CanAttemptKick", "CanDribble", "DribblePush",
           "FootBearingOK", "HaltAndClearMemory", "HasBallTrack", "HoldAndScanFeatures",
           "HoldZeroForKick", "HoldZeroForSettle", "InKickWindow", "IsBodyNotControllable",
           "IsGoalAligned", "IsKickInFlightOrCooldown", "IsNavHold", "SearchIdleHold",
           "SendKickRequest", "SlowLineUpApproach", "StandingSettled",
           "SweepHeadLastKnown", "TurnInPlaceSearch", "TurnToLineUpFoot",
           "WalkTowardBall"}) {
    EXPECT_NE(model_section.find(std::string("ID=\"") + id + "\""), std::string::npos)
        << "Missing node ID: " << id;
  }
}

std::string readDefaultXml()
{
  std::ifstream ifs(defaultXmlPath());
  std::ostringstream buf;
  buf << ifs.rdbuf();
  return buf.str();
}

std::string replaceOnce(std::string s, const std::string& from, const std::string& to)
{
  const auto pos = s.find(from);
  if (pos != std::string::npos) {
    s.replace(pos, from.size(), to);
  }
  return s;
}

// Remove the substring [from_marker, to_marker + len(to_marker)).
std::string cutBetween(std::string s, const std::string& from_marker, const std::string& to_marker)
{
  const auto a = s.find(from_marker);
  const auto b = s.find(to_marker, a);
  if (a != std::string::npos && b != std::string::npos) {
    s.erase(a, b + to_marker.size() - a);
  }
  return s;
}

std::map<std::string, nlohmann::json> nodesByName(const nlohmann::json& snap)
{
  std::map<std::string, nlohmann::json> out;
  for (const auto& n : snap["nodes"]) {
    out[n["name"].get<std::string>()] = n;
  }
  return out;
}

TEST(SoccerBTSnapshot, StructureNodeCountAndLiveStatus)
{
  SoccerBehaviorTree bt(defaultXmlPath());
  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.ball_state = "lost";
  bt.tick(obs);

  const auto snap = nlohmann::json::parse(bt.exportTreeSnapshotJson(42.5));
  EXPECT_DOUBLE_EQ(snap["tick_us"].get<double>(), 42.5);
  ASSERT_TRUE(snap["nodes"].is_array());
  // soccer_bt.xml: 1 root + 3 safety/kick-lock groups (3 each) + KickBall (15)
  // + Dribble (4) + Chase (4) + Search (4) = 37 nodes.
  EXPECT_EQ(snap["nodes"].size(), 37u);
  EXPECT_EQ(snap["node_count"].get<std::size_t>(), 37u);

  std::set<int> uids;
  std::map<int, nlohmann::json> by_uid;
  const std::set<std::string> statuses{"IDLE", "RUNNING", "SUCCESS", "FAILURE"};
  const std::set<std::string> types{"Control", "Decorator", "Condition", "Action"};
  for (const auto& n : snap["nodes"]) {
    for (const char* key : {"uid", "parent_uid", "name", "registration_name", "type", "status",
                            "children_uids"}) {
      ASSERT_TRUE(n.contains(key)) << "node missing key " << key;
    }
    EXPECT_TRUE(statuses.count(n["status"].get<std::string>())) << n.dump();
    EXPECT_TRUE(types.count(n["type"].get<std::string>())) << n.dump();
    uids.insert(n["uid"].get<int>());
    by_uid[n["uid"].get<int>()] = n;
  }
  EXPECT_EQ(uids.size(), 37u) << "UIDs must be unique";

  // Root is first with parent -1; every child link is mirrored by parent_uid.
  EXPECT_EQ(snap["nodes"][0]["parent_uid"].get<int>(), -1);
  EXPECT_EQ(snap["root_uid"].get<int>(), snap["nodes"][0]["uid"].get<int>());
  for (const auto& [uid, n] : by_uid) {
    for (const auto& c : n["children_uids"]) {
      ASSERT_TRUE(by_uid.count(c.get<int>()));
      EXPECT_EQ(by_uid[c.get<int>()]["parent_uid"].get<int>(), uid);
    }
  }

  auto named = nodesByName(snap);
  EXPECT_EQ(named["RootPriority"]["registration_name"], "ReactiveFallback");
  EXPECT_EQ(named["RootPriority"]["type"], "Control");
  EXPECT_EQ(named["RootPriority"]["status"], "RUNNING");
  EXPECT_EQ(named["SearchLostBall"]["status"], "RUNNING");
  EXPECT_EQ(named["SweepHeadLastKnown"]["status"], "RUNNING");
  EXPECT_EQ(named["SweepHeadLastKnown"]["type"], "Action");
  EXPECT_EQ(named["SafetyBodyGuard"]["status"], "FAILURE");
  EXPECT_EQ(named["IsBodyNotControllable"]["type"], "Condition");
  EXPECT_EQ(named["IsBodyNotControllable"]["ports"]["estop"], "{estop}");
  EXPECT_EQ(named["RootPriority"]["children_uids"].size(), 7u);

  EXPECT_EQ(snap["intent"]["high_level_state"], "search");
  EXPECT_EQ(snap["intent"]["active_node"], "SweepHeadLastKnown");
  EXPECT_EQ(snap["obs"]["ball_state"], "lost");
  EXPECT_TRUE(snap["obs"]["ball_base_xy"].is_null());
  EXPECT_TRUE(snap["obs"]["ball_pos_std"].is_null()) << "inf must export as null";
}

TEST(SoccerBTSnapshot, MemoryAndCfgFields)
{
  SoccerBTConfig cfg;
  cfg.kick_settle_s = 0.3;
  cfg.kick_enter_m = 0.42;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.walk_kicks = 2;
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, -0.15};
  obs.ball_pos_std = 0.02;
  bt.tick(obs);
  obs.now = 0.5;
  obs.standing = true;
  bt.tick(obs);
  obs.now = 0.85;
  const auto intent = bt.tick(obs);
  ASSERT_EQ(intent.kick_foot, "left_foot");

  const auto snap = nlohmann::json::parse(bt.exportTreeSnapshotJson());
  const auto& mem = snap["memory"];
  for (const char* key : {"chosen_foot", "kick_sent_at", "kicks_at_request", "cooldown_until",
                          "standing_since", "last_ball_bearing_rad", "hysteresis",
                          "reject_reason"}) {
    EXPECT_TRUE(mem.contains(key)) << key;
  }
  EXPECT_EQ(mem["chosen_foot"], "left_foot");
  EXPECT_DOUBLE_EQ(mem["kick_sent_at"].get<double>(), 0.85);
  EXPECT_EQ(mem["kicks_at_request"].get<int>(), 2);
  EXPECT_TRUE(mem["hysteresis"].is_object());

  const auto& c = snap["cfg"];
  EXPECT_DOUBLE_EQ(c["left_foot_y"].get<double>(), -0.15);
  EXPECT_DOUBLE_EQ(c["right_foot_y"].get<double>(), 0.16);
  EXPECT_DOUBLE_EQ(c["kick_target_x"].get<double>(), cfg.kick_target_x);
  EXPECT_DOUBLE_EQ(c["kick_window_x"].get<double>(), cfg.kick_window_x);
  EXPECT_DOUBLE_EQ(c["kick_window_y"].get<double>(), cfg.kick_window_y);
  EXPECT_DOUBLE_EQ(c["kick_enter_m"].get<double>(), 0.42);
  for (const char* key : {"kick_exit_m", "dribble_enter_m", "dribble_exit_m", "shoot_range_m"}) {
    EXPECT_TRUE(c[key].is_number()) << key;
  }

  EXPECT_EQ(snap["intent"]["kick_foot"], "left_foot");
  EXPECT_DOUBLE_EQ(snap["obs"]["ball_base_xy"]["y"].get<double>(), -0.15);
  EXPECT_DOUBLE_EQ(snap["obs"]["ball_pos_std"].get<double>(), 0.02);
}

TEST(SoccerBTReload, ValidXmlSwapsTreeAndKeepsKickLock)
{
  SoccerBTConfig cfg;
  cfg.kick_settle_s = 0.1;
  SoccerBehaviorTree bt(defaultXmlPath(), cfg);

  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  obs.standing = true;
  obs.ball_state = "tracking";
  obs.ball_base_xy = Point2D{cfg.kick_target_x, 0.16};
  obs.ball_pos_std = 0.02;
  bt.tick(obs);
  obs.now = 0.2;
  ASSERT_EQ(bt.tick(obs).kick_foot, "right_foot");

  const std::string xml =
      replaceOnce(readDefaultXml(), "name=\"SearchLostBall\"", "name=\"SearchLostBallV2\"");
  std::string err = "stale";
  ASSERT_TRUE(bt.reloadFromXmlText(xml, &err)) << err;
  EXPECT_TRUE(err.empty());
  EXPECT_EQ(bt.reloadCount(), 1u);
  // Kick lock memory survives reload: the in-flight kick still holds zero.
  EXPECT_TRUE(bt.context().kick_sent_at.has_value());

  obs.now = 0.3;
  obs.robot_mode = "kick";
  obs.walk_kick = "kicking";
  obs.ball_state = "lost";
  obs.ball_base_xy.reset();
  auto intent = bt.tick(obs);
  EXPECT_EQ(intent.active_node, "HoldZeroForKick");
  EXPECT_DOUBLE_EQ(intent.vx, 0.0);

  auto named = nodesByName(nlohmann::json::parse(bt.exportTreeSnapshotJson()));
  EXPECT_TRUE(named.count("SearchLostBallV2"));
  EXPECT_FALSE(named.count("SearchLostBall"));

  // reloadFromFile round-trip.
  ASSERT_TRUE(bt.reloadFromFile(defaultXmlPath(), &err)) << err;
  EXPECT_EQ(bt.reloadCount(), 2u);
}

TEST(SoccerBTReload, InvalidXmlRejectedAndActiveTreePreserved)
{
  SoccerBehaviorTree bt(defaultXmlPath());
  Observation obs;
  obs.now = 0.0;
  obs.robot_mode = "stand";
  bt.tick(obs);
  const auto before = nlohmann::json::parse(bt.exportTreeSnapshotJson());
  const std::string good = readDefaultXml();

  const std::vector<std::pair<std::string, std::string>> bad_cases = {
    {"malformed", "<root BTCPP_format=\"4\"><BehaviorTree ID=\"X\"><Sequence>"},
    {"empty", ""},
    {"unknown_node", replaceOnce(good, "<CanDribble/>", "<NoSuchNodeXyz/>")},
    {"safety_removed",
     cutBetween(good, "<ReactiveSequence name=\"SafetyBodyGuard\">", "</ReactiveSequence>")},
    {"safety_renamed",
     replaceOnce(good, "name=\"SafetyBodyGuard\"", "name=\"SomethingElse\"")},
    {"estop_unbound", replaceOnce(good, "estop=\"{estop}\"", "estop=\"false\"")},
    {"root_not_reactive",
     replaceOnce(replaceOnce(good, "<ReactiveFallback name=\"RootPriority\">",
                             "<Fallback name=\"RootPriority\">"),
                 "</ReactiveFallback>\n  </BehaviorTree>", "</Fallback>\n  </BehaviorTree>")},
  };

  for (const auto& [label, xml] : bad_cases) {
    std::string err;
    EXPECT_FALSE(bt.reloadFromXmlText(xml, &err)) << label;
    EXPECT_FALSE(err.empty()) << label;
    EXPECT_EQ(bt.reloadCount(), 0u) << label;
  }
  std::string err;
  EXPECT_FALSE(bt.reloadFromFile("/nonexistent/path/tree.xml", &err));
  EXPECT_NE(err.find("cannot open"), std::string::npos);

  // Active tree untouched: same node names/uids, still ticks, safety still preempts.
  const auto after = nlohmann::json::parse(bt.exportTreeSnapshotJson());
  ASSERT_EQ(after["nodes"].size(), before["nodes"].size());
  for (std::size_t i = 0; i < before["nodes"].size(); ++i) {
    EXPECT_EQ(after["nodes"][i]["uid"], before["nodes"][i]["uid"]);
    EXPECT_EQ(after["nodes"][i]["name"], before["nodes"][i]["name"]);
  }
  obs.now = 0.1;
  obs.robot_mode = "falling";
  const auto intent = bt.tick(obs);
  EXPECT_EQ(intent.high_level_state, "safety");
  EXPECT_EQ(intent.active_node, "HaltAndClearMemory");
}

}  // namespace
}  // namespace humanoid_task_bt
