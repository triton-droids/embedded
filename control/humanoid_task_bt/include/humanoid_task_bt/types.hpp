#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>

namespace humanoid_task_bt
{

struct Point2D
{
  double x{0.0};
  double y{0.0};

  bool isFinite() const
  {
    return std::isfinite(x) && std::isfinite(y);
  }
};

struct SoccerBTConfig
{
  // Foot geometry matching kick.py / URDF convention:
  // 'left_foot' sits on robot's right (y < 0), 'right_foot' on robot's left (y > 0).
  double left_foot_y{-0.15};
  double right_foot_y{0.16};
  double foot_switch_y{0.08};
  // Ball centre ahead of base_footprint at the strike. The current leg model's toe is
  // 0.108 m ahead and the ball radius 0.10 m, so the ball cannot come closer than about
  // 0.21 m in front of a foot: 0.19 (kick.py's default) was unreachable and the approach
  // pushed the ball away. 0.23 is the value the working shoot path (shoot.py) uses.
  double kick_target_x{0.23};
  double kick_window_x{0.04};
  double kick_window_y{0.035};
  double settle_exit_scale{1.6};

  // Kick state thresholds
  bool kick_enabled{true};
  double kick_enter_m{0.55};
  double kick_exit_m{0.70};
  double shoot_range_m{2.0};
  double kick_max_ball_speed{0.15};
  double kick_max_pos_std{0.12};
  // Once the kick zone is engaged, keep it on these wider limits (kick.py keep_ball_speed /
  // keep_pos_std): close to the feet the estimate gets noisier and a touch moves the ball,
  // and dropping out then hands the ball to the dribble branch, which pushes it away.
  double kick_keep_ball_speed{0.30};
  double kick_keep_pos_std{0.25};
  // Time constant of the low-pass on the ball position used for line-up and the kick window.
  // Stepping in place sways the base +-5 cm sideways each step, so the raw estimate in
  // base_footprint swings across the +-3.5 cm window and the robot never settles. 0 = raw.
  double kick_filter_s{0.6};
  double kick_bearing_enter_rad{0.12};
  double kick_bearing_exit_rad{0.24};
  double goal_align_tol_rad{0.18};
  double kick_settle_s{0.3};
  double kick_approach_speed{0.08};
  double kick_approach_min_speed{0.035};
  double kick_approach_max_wz{0.15};
  double kick_max_wz{0.25};
  double kick_timeout_s{3.0};
  double kick_cooldown_s{1.0};
  // A kick that walks its last steps to the ball by itself (Booster K1: k1_bhuman_soccer_bt in
  // booster_deploy) needs the ball near and ahead, not lined up in front of a foot, and starts
  // while walking. The limits stay inside that policy's own; on the K1 a ball lying still has a
  // std of 0.35-0.75 m, because detections are old when they arrive.
  bool kick_walk_in{false};
  double walk_in_distance_m{0.65};
  double walk_in_bearing_rad{0.30};
  double walk_in_pos_std{0.9};

  // Dribble state thresholds
  bool dribble_enabled{true};
  double dribble_enter_m{0.85};
  double dribble_exit_m{1.05};
  double dribble_max_ball_speed{0.50};
  double dribble_max_pos_std{0.20};
  double dribble_recenter_rad{0.35};
  double dribble_speed{0.12};
  double dribble_max_wz{0.25};

  // Chase state thresholds
  double chase_max_speed{0.22};
  double chase_heading_gate_rad{0.40};
  double chase_max_wz{0.35};
  double coast_speed_scale{0.5};
  double coast_turn_only_std{0.5};

  // Search state thresholds
  double search_sweep_s{2.5};
  double search_turn_s{5.0};
  double search_wz{0.18};
  double search_head_amp_rad{0.65};
  // Stand still this long after the in-place turn, then sweep and turn again,
  // so a ball outside the field of view is eventually found (was: wait forever).
  double search_idle_s{2.0};

  // Localization hold scan
  double hold_head_amp_rad{0.45};
};

struct Observation
{
  double now{0.0};
  bool estop{false};
  std::string robot_mode{"stand"};      // Mode values from humanoid_mode_manager
  std::string nav_mode{"navigate"};     // NavMode: navigate | local_only | hold | unknown
  std::string ball_state{"lost"};       // none | tentative | tracking | coasting | lost
  std::optional<Point2D> ball_base_xy;
  double ball_speed{0.0};
  double ball_pos_std{std::numeric_limits<double>::infinity()};
  std::optional<Point2D> goal_base_xy;
  bool standing{false};
  std::string walk_kick;                // "" | "requested" | "armed" | "kicking"
  int walk_kicks{0};
};

struct Intent
{
  double vx{0.0};
  double wz{0.0};
  bool head_track_ball{false};
  std::optional<double> head_yaw_offset_rad;
  std::string kick_foot;                // "" | "left_foot" | "right_foot"
  std::string high_level_state{"safety"};  // safety | kick | dribble | chase | search
  std::string active_node;
};

struct RuntimeContext
{
  SoccerBTConfig cfg;
  Observation obs;
  Intent intent;

  // Scoped cross-tick / cross-branch memory
  std::string chosen_foot;
  std::optional<double> kick_sent_at;
  int kicks_at_request{0};
  std::optional<double> cooldown_until;
  std::optional<double> standing_since;
  double last_ball_bearing_rad{0.0};
  std::unordered_map<std::string, bool> hysteresis;
  std::string reject_reason;
  // Why the kick branch did not send a kick on this tick (first failing check in
  // tree order); cleared at the start of every tick. Diagnostics only.
  std::string kick_block;
  // Low-passed ball position for the kick branch (kick_filter_s); reset on leaving it.
  std::optional<Point2D> kick_ball;
  double kick_ball_t{0.0};

  const Point2D& kickBall() const
  {
    return kick_ball.has_value() ? *kick_ball : *obs.ball_base_xy;
  }

  void blockKick(const std::string& why)
  {
    if (kick_block.empty()) {
      kick_block = why;
    }
  }

  void resetIntent()
  {
    intent = Intent{};
  }

  bool band(const std::string& key, double value, double enter_le, double exit_gt)
  {
    if (!std::isfinite(value)) {
      hysteresis[key] = false;
      return false;
    }
    const bool prev = hysteresis[key];
    const bool active = prev ? (value <= exit_gt) : (value <= enter_le);
    hysteresis[key] = active;
    return active;
  }

  void clearMotionMemory()
  {
    chosen_foot.clear();
    kick_sent_at.reset();
    kicks_at_request = 0;
    cooldown_until.reset();
    standing_since.reset();
    hysteresis.clear();
    reject_reason.clear();
    kick_ball.reset();
  }
};

}  // namespace humanoid_task_bt
