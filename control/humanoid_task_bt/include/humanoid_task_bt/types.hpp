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
  double kick_target_x{0.19};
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

  // Localization hold scan
  double hold_head_amp_rad{0.45};

  // Orbit-behind-ball parameters (align robot behind ball toward goal)
  bool orbit_enabled{true};
  double orbit_enter_rad{0.30};
  double orbit_exit_rad{0.12};
  double orbit_radius_m{0.42};
  double orbit_max_vx{0.10};
  double orbit_vy_speed{0.10};
  double orbit_max_wz{0.30};
  double orbit_bearing_gate_rad{0.45};

  // Field boundary guard (active when nav_mode=="navigate" and robot_field_xy is valid)
  bool field_guard_enabled{true};
  double field_half_length_m{4.5};
  double field_half_width_m{3.0};
  double field_margin_m{0.35};
  double field_exit_hysteresis_m{0.20};
  double boundary_return_speed{0.14};
  double boundary_max_wz{0.30};

  // Active vision glance during far chase when localization uncertainty grows
  bool active_glance_enabled{true};
  double glance_interval_s{6.0};
  double glance_duration_s{0.7};
  double glance_sigma_xy_m{0.35};
  double glance_min_ball_dist_m{1.2};
  double glance_head_yaw_rad{0.55};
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
  std::optional<Point2D> robot_field_xy;
  std::optional<double> robot_field_yaw;
  double loc_sigma_xy{0.0};
  bool standing{false};
  std::string walk_kick;                // "" | "requested" | "armed" | "kicking"
  int walk_kicks{0};
};

struct Intent
{
  double vx{0.0};
  double vy{0.0};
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
  int orbit_dir{0};
  std::optional<Point2D> orbit_target_base_xy;
  std::optional<double> last_glance_started_at;
  bool active_glance_now{false};
  int glance_side{1};
  std::unordered_map<std::string, bool> hysteresis;
  std::string reject_reason;

  void resetIntent()
  {
    intent = Intent{};
    orbit_target_base_xy.reset();
    active_glance_now = false;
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
    orbit_dir = 0;
    orbit_target_base_xy.reset();
    last_glance_started_at.reset();
    active_glance_now = false;
    hysteresis.clear();
    reject_reason.clear();
  }
};

}  // namespace humanoid_task_bt
