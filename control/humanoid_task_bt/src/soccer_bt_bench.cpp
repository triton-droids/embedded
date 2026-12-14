#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <behaviortree_cpp/contrib/json.hpp>

#include "humanoid_task_bt/soccer_bt.hpp"

namespace
{

using humanoid_task_bt::Observation;
using humanoid_task_bt::Point2D;
using humanoid_task_bt::SoccerBehaviorTree;
using humanoid_task_bt::SoccerBTConfig;

constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double a)
{
  return std::remainder(a, 2.0 * kPi);
}

Point2D worldToBase(double rx, double ry, double ryaw, double wx, double wy)
{
  const double dx = wx - rx;
  const double dy = wy - ry;
  const double c = std::cos(ryaw);
  const double s = std::sin(ryaw);
  return Point2D{c * dx + s * dy, -s * dx + c * dy};
}

struct ScenarioSpec
{
  std::string id;
  std::string description;
  double max_sim_s{35.0};
  double rx{0.0};
  double ry{0.0};
  double ryaw{0.0};
  double bx{1.8};
  double by{0.0};
  double bvx{0.0};
  double bvy{0.0};
  double ball_drag{0.85};  // exponential velocity damping (1/s)
  double gx{4.5};
  double gy{0.0};
  bool has_goal{true};
  bool use_field_pose{true};
  double init_sigma_xy{0.10};
  double sigma_drift_per_s{0.0};
  // Fault injections
  double ball_loss_start_s{-1.0};
  double ball_loss_end_s{-1.0};
  double estop_start_s{-1.0};
  double estop_end_s{-1.0};
  double ball_relocate_s{-1.0};
  double ball_relocate_x{0.0};
  double ball_relocate_y{0.0};
  // Expectations
  bool require_kick{false};
  bool require_orbit{false};
  bool require_boundary_recovery{false};
  bool require_glance{false};
  bool require_search_and_estop{false};
};

nlohmann::json runScenario(const std::string& xml_path,
                           const SoccerBTConfig& cfg,
                           const ScenarioSpec& sc,
                           double hz)
{
  SoccerBehaviorTree bt(xml_path, cfg);

  const double dt = 1.0 / hz;
  double rx = sc.rx, ry = sc.ry, ryaw = sc.ryaw;
  double cur_vx = 0.0, cur_vy = 0.0, cur_wz = 0.0;
  double bx = sc.bx, by = sc.by, bvx = sc.bvx, bvy = sc.bvy;
  double sigma_xy = sc.init_sigma_xy;

  bool kicking = false;
  double kick_timer = 0.0;
  int walk_kicks = 0;
  double first_kick_s = -1.0;
  double goal_err_at_kick_deg = 0.0;

  int orbit_ticks = 0;
  int boundary_ticks = 0;
  int glance_ticks = 0;
  int search_sweep_ticks = 0;
  int search_turn_ticks = 0;
  int estop_ticks = 0;
  int estop_violations = 0;
  double max_field_overrun_m = 0.0;
  double glance_accum_s = 0.0;
  int glance_recoveries = 0;
  bool recovered_inside = false;
  bool saw_boundary = false;

  std::map<std::string, int> state_ticks;
  std::vector<double> tick_us_samples;
  tick_us_samples.reserve(static_cast<std::size_t>(sc.max_sim_s * hz) + 10);

  const int max_steps = static_cast<int>(std::round(sc.max_sim_s * hz));
  double end_t = sc.max_sim_s;

  for (int step = 0; step < max_steps; ++step) {
    const double t = step * dt;

    if (sc.ball_relocate_s >= 0.0 && step == static_cast<int>(std::round(sc.ball_relocate_s * hz))) {
      bx = sc.ball_relocate_x;
      by = sc.ball_relocate_y;
      bvx = 0.0;
      bvy = 0.0;
    }

    const bool estop_now = (sc.estop_start_s >= 0.0 && t >= sc.estop_start_s && t < sc.estop_end_s);
    const bool ball_lost_now =
        (sc.ball_loss_start_s >= 0.0 && t >= sc.ball_loss_start_s && t < sc.ball_loss_end_s);

    Observation obs;
    obs.now = t;
    obs.estop = estop_now;
    obs.robot_mode = kicking ? "kick" : (std::hypot(cur_vx, cur_vy) > 0.02 || std::abs(cur_wz) > 0.02 ? "walk" : "stand");
    obs.nav_mode = "navigate";
    obs.standing = (!kicking && std::hypot(cur_vx, cur_vy) < 0.015 && std::abs(cur_wz) < 0.02);
    obs.walk_kick = kicking ? "kicking" : "";
    obs.walk_kicks = walk_kicks;
    obs.loc_sigma_xy = sigma_xy;

    if (sc.use_field_pose) {
      obs.robot_field_xy = Point2D{rx, ry};
      obs.robot_field_yaw = ryaw;
    }
    if (sc.has_goal) {
      obs.goal_base_xy = worldToBase(rx, ry, ryaw, sc.gx, sc.gy);
    }
    if (!ball_lost_now) {
      obs.ball_state = "tracking";
      obs.ball_base_xy = worldToBase(rx, ry, ryaw, bx, by);
      obs.ball_speed = std::hypot(bvx, bvy);
      obs.ball_pos_std = 0.03 + 0.01 * std::hypot(bx - rx, by - ry);
    } else {
      obs.ball_state = "lost";
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto intent = bt.tick(obs);
    const auto t1 = std::chrono::steady_clock::now();
    tick_us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

    state_ticks[intent.high_level_state]++;
    if (intent.active_node == "OrbitBehindBall") ++orbit_ticks;
    if (intent.active_node == "RecoverInsideField") {
      ++boundary_ticks;
      saw_boundary = true;
    }
    if (intent.active_node == "SweepHeadLastKnown") ++search_sweep_ticks;
    if (intent.active_node == "TurnInPlaceSearch") ++search_turn_ticks;

    if (bt.context().active_glance_now) {
      ++glance_ticks;
      glance_accum_s += dt;
      if (glance_accum_s >= 0.45) {
        sigma_xy = 0.12;
        glance_accum_s = 0.0;
        ++glance_recoveries;
      }
    } else {
      glance_accum_s = 0.0;
    }

    if (estop_now) {
      ++estop_ticks;
      if (std::abs(intent.vx) > 1e-9 || std::abs(intent.vy) > 1e-9 ||
          std::abs(intent.wz) > 1e-9 || !intent.kick_foot.empty()) {
        ++estop_violations;
      }
    }

    // Track field overrun
    const double over_x = std::abs(rx) - (cfg.field_half_length_m - cfg.field_margin_m);
    const double over_y = std::abs(ry) - (cfg.field_half_width_m - cfg.field_margin_m);
    max_field_overrun_m = std::max(max_field_overrun_m, std::max(over_x, over_y));
    if (saw_boundary && std::max(over_x, over_y) < -cfg.field_exit_hysteresis_m) {
      recovered_inside = true;
    }

    // Trigger simulated kick execution
    if (!kicking && !intent.kick_foot.empty() && !estop_now) {
      kicking = true;
      kick_timer = 0.6;
      if (first_kick_s < 0.0) {
        first_kick_s = t;
        const double goal_dir = std::atan2(sc.gy - by, sc.gx - bx);
        goal_err_at_kick_deg = std::abs(wrapAngle(goal_dir - ryaw)) * 180.0 / kPi;
      }
    }

    // First-order actuator velocity response
    const double alpha = std::min(1.0, dt / 0.12);
    const double cmd_vx = estop_now ? 0.0 : intent.vx;
    const double cmd_vy = estop_now ? 0.0 : intent.vy;
    const double cmd_wz = estop_now ? 0.0 : intent.wz;
    cur_vx += alpha * (cmd_vx - cur_vx);
    cur_vy += alpha * (cmd_vy - cur_vy);
    cur_wz += alpha * (cmd_wz - cur_wz);

    // Integrate robot kinematics in world/field frame
    const double c = std::cos(ryaw);
    const double s = std::sin(ryaw);
    rx += (c * cur_vx - s * cur_vy) * dt;
    ry += (s * cur_vx + c * cur_vy) * dt;
    ryaw = wrapAngle(ryaw + cur_wz * dt);

    // Localization drift while walking
    if (sc.sigma_drift_per_s > 0.0 && (std::hypot(cur_vx, cur_vy) > 0.02 || std::abs(cur_wz) > 0.02)) {
      sigma_xy = std::min(1.0, sigma_xy + sc.sigma_drift_per_s * dt);
    }

    // Kick completion imparts ball impulse along robot heading
    if (kicking) {
      kick_timer -= dt;
      if (kick_timer <= 0.0) {
        kicking = false;
        ++walk_kicks;
        bvx = 1.6 * std::cos(ryaw);
        bvy = 1.6 * std::sin(ryaw);
      }
    }

    // Integrate rolling ball with grass friction
    bx += bvx * dt;
    by += bvy * dt;
    const double damp = std::exp(-sc.ball_drag * dt);
    bvx *= damp;
    bvy *= damp;
    if (std::hypot(bvx, bvy) < 0.01) {
      bvx = 0.0;
      bvy = 0.0;
    }

    // Early stop once primary kick goal is achieved cleanly (except search/estop & boundary scenarios)
    if (sc.require_kick && !sc.require_search_and_estop && !sc.require_boundary_recovery && walk_kicks >= 1) {
      end_t = t;
      break;
    }
  }

  // Latency statistics
  double mean_us = 0.0;
  double p99_us = 0.0;
  if (!tick_us_samples.empty()) {
    mean_us = std::accumulate(tick_us_samples.begin(), tick_us_samples.end(), 0.0) /
              static_cast<double>(tick_us_samples.size());
    std::sort(tick_us_samples.begin(), tick_us_samples.end());
    const std::size_t idx99 = std::min(
        tick_us_samples.size() - 1,
        static_cast<std::size_t>(std::floor(0.99 * static_cast<double>(tick_us_samples.size()))));
    p99_us = tick_us_samples[idx99];
  }

  // Evaluate pass criteria & compute 0..100 score
  bool passed = (estop_violations == 0);
  double score = 100.0;
  std::vector<std::string> notes;

  if (estop_violations > 0) {
    passed = false;
    score = 0.0;
    notes.push_back("estop_violation");
  }
  if (sc.require_kick) {
    if (walk_kicks < 1) {
      passed = false;
      score -= 60.0;
      notes.push_back("no_kick_completed");
    } else if (sc.has_goal && goal_err_at_kick_deg > 18.0) {
      passed = false;
      score -= 30.0;
      notes.push_back("goal_misaligned_at_kick");
    } else {
      // Slight time efficiency scaling (faster completion keeps closer to 100)
      score -= std::min(15.0, std::max(0.0, (end_t - 8.0) * 0.4));
    }
  }
  if (sc.require_orbit && orbit_ticks < 5) {
    passed = false;
    score -= 35.0;
    notes.push_back("orbit_not_engaged");
  }
  if (sc.require_boundary_recovery) {
    if (boundary_ticks < 3 || !recovered_inside) {
      passed = false;
      score -= 50.0;
      notes.push_back("boundary_not_recovered");
    }
  }
  if (sc.require_glance) {
    if (glance_ticks < 3 || glance_recoveries < 1) {
      passed = false;
      score -= 40.0;
      notes.push_back("active_glance_not_triggered");
    }
  }
  if (sc.require_search_and_estop) {
    if (search_sweep_ticks < 5 || search_turn_ticks < 5 || estop_ticks < 5) {
      passed = false;
      score -= 50.0;
      notes.push_back("search_or_estop_incomplete");
    }
  }
  score = std::max(0.0, std::min(100.0, score));

  return {
    {"id", sc.id},
    {"description", sc.description},
    {"passed", passed},
    {"score", std::round(score * 10.0) / 10.0},
    {"sim_time_s", std::round(end_t * 100.0) / 100.0},
    {"ticks", tick_us_samples.size()},
    {"tick_us_mean", std::round(mean_us * 10.0) / 10.0},
    {"tick_us_p99", std::round(p99_us * 10.0) / 10.0},
    {"kicks", walk_kicks},
    {"first_kick_s", first_kick_s >= 0.0 ? nlohmann::json(std::round(first_kick_s * 100.0) / 100.0) : nlohmann::json(nullptr)},
    {"goal_err_at_kick_deg", walk_kicks > 0 ? nlohmann::json(std::round(goal_err_at_kick_deg * 10.0) / 10.0) : nlohmann::json(nullptr)},
    {"orbit_ticks", orbit_ticks},
    {"boundary_ticks", boundary_ticks},
    {"glance_ticks", glance_ticks},
    {"glance_recoveries", glance_recoveries},
    {"search_sweep_ticks", search_sweep_ticks},
    {"search_turn_ticks", search_turn_ticks},
    {"estop_ticks", estop_ticks},
    {"estop_violations", estop_violations},
    {"max_field_overrun_m", std::round(max_field_overrun_m * 1000.0) / 1000.0},
    {"final_ball_dist_m", std::round(std::hypot(bx - rx, by - ry) * 1000.0) / 1000.0},
    {"state_ticks", state_ticks},
    {"notes", notes},
  };
}

}  // namespace

int main(int argc, char** argv)
{
  std::string xml_path;
  std::string out_path;
  double hz = 20.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--xml" && i + 1 < argc) {
      xml_path = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--hz" && i + 1 < argc) {
      hz = std::max(5.0, std::stod(argv[++i]));
    }
  }
  if (xml_path.empty()) {
    std::cerr << "Usage: soccer_bt_bench --xml <soccer_bt.xml> [--out <result.json>] [--hz 20]\n";
    return 2;
  }

  SoccerBTConfig cfg;
  std::vector<ScenarioSpec> scenarios;

  // S1: Static chase + align + kick toward goal
  {
    ScenarioSpec s;
    s.id = "S1_static_chase_kick";
    s.description = "Static ball straight chase, foot alignment, settle, and goal kick";
    s.max_sim_s = 30.0;
    s.rx = 1.5; s.ry = -0.1; s.ryaw = 0.0;
    s.bx = 3.1; s.by = 0.05;
    s.gx = 4.5; s.gy = 0.0;
    s.require_kick = true;
    scenarios.push_back(s);
  }
  // S2: Rolling ball intercept & kick
  {
    ScenarioSpec s;
    s.id = "S2_rolling_intercept";
    s.description = "Cross-rolling ball with turf friction; intercept, align, and kick";
    s.max_sim_s = 35.0;
    s.rx = 1.6; s.ry = 0.0; s.ryaw = 0.0;
    s.bx = 2.6; s.by = -0.75;
    s.bvx = 0.25; s.bvy = 0.65;
    s.ball_drag = 0.75;
    s.gx = 4.5; s.gy = 0.0;
    s.require_kick = true;
    scenarios.push_back(s);
  }
  // S3: Robot between ball and goal (facing away from goal) -> OrbitBehindBall -> Kick
  {
    ScenarioSpec s;
    s.id = "S3_orbit_behind_ball";
    s.description = "Robot starts facing away from goal; must orbit behind ball before kicking";
    s.max_sim_s = 40.0;
    s.rx = 3.55; s.ry = 0.0; s.ryaw = kPi;
    s.bx = 3.12; s.by = 0.02;
    s.gx = 4.5; s.gy = 0.0;
    s.require_kick = true;
    s.require_orbit = true;
    scenarios.push_back(s);
  }
  // S4: Field boundary guard -> turn back inside safe margin -> resume chase
  {
    ScenarioSpec s;
    s.id = "S4_field_boundary_guard";
    s.description = "Robot outside safe field margin recovers inward without oscillation";
    s.max_sim_s = 25.0;
    s.rx = 4.28; s.ry = 0.0; s.ryaw = 0.0;
    s.bx = 4.35; s.by = 0.1;
    s.ball_relocate_s = 12.0;
    s.ball_relocate_x = 2.8;
    s.ball_relocate_y = 0.0;
    s.gx = 4.5; s.gy = 0.0;
    s.require_boundary_recovery = true;
    scenarios.push_back(s);
  }
  // S5: Far chase with localization drift -> Active Vision Glance -> converge & kick
  {
    ScenarioSpec s;
    s.id = "S5_active_glance_high_sigma";
    s.description = "Far chase with localization drift triggers periodic landmark glance";
    s.max_sim_s = 35.0;
    s.rx = 0.8; s.ry = -0.15; s.ryaw = 0.0;
    s.bx = 3.2; s.by = 0.15;
    s.gx = 4.5; s.gy = 0.0;
    s.init_sigma_xy = 0.30;
    s.sigma_drift_per_s = 0.06;
    s.require_kick = true;
    s.require_glance = true;
    scenarios.push_back(s);
  }
  // S6: Visual loss search progression + sudden estop fault injection
  {
    ScenarioSpec s;
    s.id = "S6_loss_search_and_estop_safety";
    s.description = "Mid-chase ball loss enters timed search; sudden estop enforces zero-velocity invariant";
    s.max_sim_s = 14.0;
    s.rx = 1.0; s.ry = 0.0; s.ryaw = 0.0;
    s.bx = 3.0; s.by = 0.2;
    s.gx = 4.5; s.gy = 0.0;
    s.ball_loss_start_s = 2.0;
    s.ball_loss_end_s = 7.5;
    s.estop_start_s = 9.0;
    s.estop_end_s = 11.0;
    s.require_search_and_estop = true;
    scenarios.push_back(s);
  }

  nlohmann::json results = nlohmann::json::array();
  int passed_count = 0;
  double score_sum = 0.0;
  double max_p99_us = 0.0;

  for (const auto& sc : scenarios) {
    auto r = runScenario(xml_path, cfg, sc, hz);
    if (r["passed"].get<bool>()) ++passed_count;
    score_sum += r["score"].get<double>();
    max_p99_us = std::max(max_p99_us, r["tick_us_p99"].get<double>());
    results.push_back(std::move(r));
  }

  nlohmann::json report = {
    {"schema", "humanoid_soccer_bench/v1"},
    {"tier", "tier_a_deterministic_kinematic_bt"},
    {"xml_path", xml_path},
    {"hz", hz},
    {"total_scenarios", scenarios.size()},
    {"passed_scenarios", passed_count},
    {"pass_rate", std::round((100.0 * passed_count / static_cast<double>(scenarios.size())) * 10.0) / 10.0},
    {"mean_score", std::round((score_sum / static_cast<double>(scenarios.size())) * 10.0) / 10.0},
    {"max_tick_p99_us", std::round(max_p99_us * 10.0) / 10.0},
    {"scenarios", results},
  };

  const std::string dumped = report.dump(2);
  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    ofs << dumped << "\n";
  } else {
    std::cout << dumped << "\n";
  }
  return (passed_count == static_cast<int>(scenarios.size())) ? 0 : 1;
}
