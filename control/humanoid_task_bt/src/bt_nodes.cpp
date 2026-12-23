#include "humanoid_task_bt/bt_nodes.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace humanoid_task_bt
{
namespace
{

constexpr double kPi = 3.14159265358979323846;

double wrapAngle(double angle)
{
  return std::remainder(angle, 2.0 * kPi);
}

double clampVal(double value, double lo, double hi)
{
  return std::max(lo, std::min(hi, value));
}

bool validBall(const Observation& obs)
{
  return (obs.ball_state == "tracking" || obs.ball_state == "coasting") &&
         obs.ball_base_xy.has_value() && obs.ball_base_xy->isFinite();
}

std::pair<double, double> ballDistBearing(const Point2D& ball)
{
  return {std::hypot(ball.x, ball.y), std::atan2(ball.y, ball.x)};
}

std::string chooseFoot(RuntimeContext& ctx)
{
  const auto& cfg = ctx.cfg;
  const double by = ctx.kickBall().y;
  const std::string on_left = (cfg.left_foot_y > 0.0) ? "left_foot" : "right_foot";
  const std::string on_right = (on_left == "left_foot") ? "right_foot" : "left_foot";
  if (ctx.chosen_foot.empty()) {
    ctx.chosen_foot = (by >= 0.0) ? on_left : on_right;
  } else if (ctx.chosen_foot == on_left && by < -cfg.foot_switch_y) {
    ctx.chosen_foot = on_right;
  } else if (ctx.chosen_foot == on_right && by > cfg.foot_switch_y) {
    ctx.chosen_foot = on_left;
  }
  return ctx.chosen_foot;
}

struct FootErrors
{
  double ex{0.0};
  double ey{0.0};
  double bearing_err{0.0};
};

FootErrors computeFootErrors(RuntimeContext& ctx)
{
  const auto& cfg = ctx.cfg;
  const auto ball = ctx.kickBall();
  const std::string foot = chooseFoot(ctx);
  const double fy = (foot == "left_foot") ? cfg.left_foot_y : cfg.right_foot_y;
  const double dist = std::hypot(ball.x, ball.y);
  const double want = std::asin(clampVal(fy / std::max(dist, 1e-6), -1.0, 1.0));
  return {
    ball.x - cfg.kick_target_x,
    ball.y - fy,
    wrapAngle(std::atan2(ball.y, ball.x) - want)
  };
}

double goalHeadingError(const Observation& obs)
{
  if (!obs.goal_base_xy.has_value() || !obs.goal_base_xy->isFinite() ||
      !obs.ball_base_xy.has_value() || !obs.ball_base_xy->isFinite()) {
    return 0.0;
  }
  return std::atan2(obs.goal_base_xy->y - obs.ball_base_xy->y,
                    obs.goal_base_xy->x - obs.ball_base_xy->x);
}

}  // namespace

void registerSoccerNodes(BT::BehaviorTreeFactory& factory,
                         std::shared_ptr<RuntimeContext> ctx)
{
  factory.registerNodeType<IsBodyNotControllable>("IsBodyNotControllable", ctx);
  factory.registerNodeType<HaltAndClearMemory>("HaltAndClearMemory", ctx);
  factory.registerNodeType<IsNavHold>("IsNavHold", ctx);
  factory.registerNodeType<HoldAndScanFeatures>("HoldAndScanFeatures", ctx);

  factory.registerNodeType<IsKickInFlightOrCooldown>("IsKickInFlightOrCooldown", ctx);
  factory.registerNodeType<HoldZeroForKick>("HoldZeroForKick", ctx);
  factory.registerNodeType<CanAttemptKick>("CanAttemptKick", ctx);
  factory.registerNodeType<InKickWindow>("InKickWindow", ctx);
  factory.registerNodeType<IsGoalAligned>("IsGoalAligned", ctx);
  factory.registerNodeType<StandingSettled>("StandingSettled", ctx);
  factory.registerNodeType<FootBearingOK>("FootBearingOK", ctx);
  factory.registerNodeType<SendKickRequest>("SendKickRequest", ctx);
  factory.registerNodeType<HoldZeroForSettle>("HoldZeroForSettle", ctx);
  factory.registerNodeType<SlowLineUpApproach>("SlowLineUpApproach", ctx);
  factory.registerNodeType<TurnToLineUpFoot>("TurnToLineUpFoot", ctx);

  factory.registerNodeType<CanDribble>("CanDribble", ctx);
  factory.registerNodeType<DribblePush>("DribblePush", ctx);

  factory.registerNodeType<HasBallTrack>("HasBallTrack", ctx);
  factory.registerNodeType<AimHeadAtBall>("AimHeadAtBall", ctx);
  factory.registerNodeType<WalkTowardBall>("WalkTowardBall", ctx);

  factory.registerNodeType<SweepHeadLastKnown>("SweepHeadLastKnown", ctx);
  factory.registerNodeType<TurnInPlaceSearch>("TurnInPlaceSearch", ctx);
  factory.registerNodeType<SearchIdleHold>("SearchIdleHold", ctx);
}

// ============================================================================
// 1. Safety State Nodes
// ============================================================================

IsBodyNotControllable::IsBodyNotControllable(const std::string& name,
                                             const BT::NodeConfig& config,
                                             std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList IsBodyNotControllable::providedPorts()
{
  return {
    BT::InputPort<bool>("estop"),
    BT::InputPort<std::string>("robot_mode")
  };
}

BT::NodeStatus IsBodyNotControllable::tick()
{
  const bool estop = getInput<bool>("estop").value_or(ctx_->obs.estop);
  const std::string mode = getInput<std::string>("robot_mode").value_or(ctx_->obs.robot_mode);
  const bool controllable = (mode == "stand" || mode == "walk" || mode == "kick");
  return (estop || !controllable) ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

HaltAndClearMemory::HaltAndClearMemory(const std::string& name,
                                       const BT::NodeConfig& config,
                                       std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList HaltAndClearMemory::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus HaltAndClearMemory::tick()
{
  ctx_->clearMotionMemory();
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("high_level", std::string("safety"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

IsNavHold::IsNavHold(const std::string& name, const BT::NodeConfig& config,
                     std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList IsNavHold::providedPorts()
{
  return {BT::InputPort<std::string>("nav_mode")};
}

BT::NodeStatus IsNavHold::tick()
{
  const std::string nav = getInput<std::string>("nav_mode").value_or(ctx_->obs.nav_mode);
  return (nav == "hold") ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

HoldAndScanFeatures::HoldAndScanFeatures(const std::string& name,
                                         const BT::NodeConfig& config,
                                         std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList HoldAndScanFeatures::providedPorts()
{
  return {
    BT::InputPort<double>("now"),
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("has_head_yaw"),
    BT::OutputPort<double>("head_yaw"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus HoldAndScanFeatures::tick()
{
  const double now = getInput<double>("now").value_or(ctx_->obs.now);
  const double head_yaw = ctx_->cfg.hold_head_amp_rad * std::sin(now * 1.5);
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("has_head_yaw", true);
  setOutput("head_yaw", head_yaw);
  setOutput("high_level", std::string("safety"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

// ============================================================================
// 2. Kick State Nodes
// ============================================================================

IsKickInFlightOrCooldown::IsKickInFlightOrCooldown(const std::string& name,
                                                   const BT::NodeConfig& config,
                                                   std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList IsKickInFlightOrCooldown::providedPorts()
{
  return {
    BT::InputPort<double>("now"),
    BT::InputPort<std::string>("robot_mode"),
    BT::InputPort<std::string>("walk_kick"),
    BT::InputPort<int>("walk_kicks")
  };
}

BT::NodeStatus IsKickInFlightOrCooldown::tick()
{
  const auto& obs = ctx_->obs;
  const auto& cfg = ctx_->cfg;

  if (obs.robot_mode == "kick" || !obs.walk_kick.empty()) {
    ctx_->cooldown_until.reset();
    return BT::NodeStatus::SUCCESS;
  }

  if (ctx_->kick_sent_at.has_value()) {
    if (obs.walk_kicks > ctx_->kicks_at_request) {
      ctx_->kick_sent_at.reset();
      ctx_->cooldown_until = obs.now + cfg.kick_cooldown_s;
      return BT::NodeStatus::SUCCESS;
    }
    if ((obs.now - *ctx_->kick_sent_at) < cfg.kick_timeout_s) {
      return BT::NodeStatus::SUCCESS;
    }
    ctx_->kick_sent_at.reset();
    ctx_->reject_reason = "kick_ack_timeout";
    return BT::NodeStatus::FAILURE;
  }

  if (ctx_->cooldown_until.has_value()) {
    if (obs.now < *ctx_->cooldown_until) {
      return BT::NodeStatus::SUCCESS;
    }
    ctx_->cooldown_until.reset();
  }
  return BT::NodeStatus::FAILURE;
}

HoldZeroForKick::HoldZeroForKick(const std::string& name,
                                 const BT::NodeConfig& config,
                                 std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList HoldZeroForKick::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus HoldZeroForKick::tick()
{
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("high_level", std::string("kick"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

CanAttemptKick::CanAttemptKick(const std::string& name,
                               const BT::NodeConfig& config,
                               std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList CanAttemptKick::providedPorts()
{
  return {};
}

BT::NodeStatus CanAttemptKick::tick()
{
  const auto& cfg = ctx_->cfg;
  const auto& obs = ctx_->obs;
  if (!cfg.kick_enabled || !validBall(obs)) {
    ctx_->hysteresis["kick_zone"] = false;
    ctx_->kick_ball.reset();
    ctx_->standing_since.reset();
    ctx_->blockKick(cfg.kick_enabled ? "ball_not_tracked" : "kick_disabled");
    return BT::NodeStatus::FAILURE;
  }
  if (cfg.kick_walk_in) {
    const auto [dist, bearing] = ballDistBearing(*obs.ball_base_xy);
    ctx_->last_ball_bearing_rad = bearing;
    ctx_->kick_ball.reset();
    const char* why = obs.ball_pos_std > cfg.walk_in_pos_std ? "ball_uncertain"
        : dist > cfg.walk_in_distance_m ? "outside_kick_zone"
        : std::abs(bearing) > cfg.walk_in_bearing_rad ? "ball_not_ahead" : nullptr;
    if (why != nullptr) {
      ctx_->blockKick(why);
      return BT::NodeStatus::FAILURE;
    }
    return BT::NodeStatus::SUCCESS;
  }
  const bool engaged = ctx_->hysteresis["kick_zone"];
  const double max_speed = engaged ? cfg.kick_keep_ball_speed : cfg.kick_max_ball_speed;
  const double max_std = engaged ? cfg.kick_keep_pos_std : cfg.kick_max_pos_std;
  if (obs.ball_speed > max_speed || obs.ball_pos_std > max_std) {
    ctx_->hysteresis["kick_zone"] = false;
    ctx_->kick_ball.reset();
    ctx_->standing_since.reset();
    ctx_->blockKick(obs.ball_speed > max_speed ? "ball_moving" : "ball_uncertain");
    return BT::NodeStatus::FAILURE;
  }
  // Low-pass the ball position (see kick_filter_s); a jump larger than any sway restarts it.
  const Point2D raw = *obs.ball_base_xy;
  if (!ctx_->kick_ball.has_value() || cfg.kick_filter_s <= 0.0 ||
      std::hypot(raw.x - ctx_->kick_ball->x, raw.y - ctx_->kick_ball->y) > 0.15) {
    ctx_->kick_ball = raw;
  } else {
    const double dt = std::max(0.0, obs.now - ctx_->kick_ball_t);
    const double a = dt / (cfg.kick_filter_s + dt);
    ctx_->kick_ball->x += a * (raw.x - ctx_->kick_ball->x);
    ctx_->kick_ball->y += a * (raw.y - ctx_->kick_ball->y);
  }
  ctx_->kick_ball_t = obs.now;
  const auto [dist, bearing] = ballDistBearing(*obs.ball_base_xy);
  ctx_->last_ball_bearing_rad = bearing;
  if (!ctx_->band("kick_zone", dist, cfg.kick_enter_m, cfg.kick_exit_m)) {
    ctx_->standing_since.reset();
    ctx_->kick_ball.reset();
    ctx_->blockKick("outside_kick_zone");
    return BT::NodeStatus::FAILURE;
  }
  if (ctx_->kickBall().x < cfg.kick_target_x - cfg.kick_window_x - 0.05) {
    // Overran the ball: the gait cannot step back (kick.py does the same); let the
    // lower branches move the robot and come back with a fresh approach.
    ctx_->kick_ball.reset();
    ctx_->hysteresis["kick_zone"] = false;
    ctx_->standing_since.reset();
    ctx_->blockKick("overran_ball");
    return BT::NodeStatus::FAILURE;
  }
  if (obs.goal_base_xy.has_value() && obs.goal_base_xy->isFinite()) {
    if (obs.nav_mode != "navigate") {
      ctx_->standing_since.reset();
      ctx_->blockKick("goal_needs_nav_navigate_got_" + obs.nav_mode);
      return BT::NodeStatus::FAILURE;
    }
    const double goal_dist = std::hypot(obs.goal_base_xy->x - obs.ball_base_xy->x,
                                        obs.goal_base_xy->y - obs.ball_base_xy->y);
    if (goal_dist > cfg.shoot_range_m) {
      ctx_->standing_since.reset();
      ctx_->blockKick("goal_out_of_range");
      return BT::NodeStatus::FAILURE;
    }
  }
  return BT::NodeStatus::SUCCESS;
}

InKickWindow::InKickWindow(const std::string& name, const BT::NodeConfig& config,
                           std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList InKickWindow::providedPorts()
{
  return {BT::OutputPort<std::string>("foot")};
}

BT::NodeStatus InKickWindow::tick()
{
  if (ctx_->cfg.kick_walk_in) {
    setOutput("foot", chooseFoot(*ctx_));
    return BT::NodeStatus::SUCCESS;
  }
  const auto err = computeFootErrors(*ctx_);
  const auto& cfg = ctx_->cfg;
  const double scale = ctx_->hysteresis["kick_window"] ? cfg.settle_exit_scale : 1.0;
  const bool ok = std::abs(err.ex) <= cfg.kick_window_x * scale &&
                  std::abs(err.ey) <= cfg.kick_window_y * scale;
  ctx_->hysteresis["kick_window"] = ok;
  setOutput("foot", ctx_->chosen_foot);
  if (!ok) {
    ctx_->blockKick(std::abs(err.ex) > cfg.kick_window_x * scale ? "window_x" : "window_y");
  }
  return ok ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

IsGoalAligned::IsGoalAligned(const std::string& name, const BT::NodeConfig& config,
                             std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList IsGoalAligned::providedPorts()
{
  return {};
}

BT::NodeStatus IsGoalAligned::tick()
{
  if (!ctx_->obs.goal_base_xy.has_value() || !ctx_->obs.goal_base_xy->isFinite()) {
    return BT::NodeStatus::SUCCESS;
  }
  if (std::abs(goalHeadingError(ctx_->obs)) <= ctx_->cfg.goal_align_tol_rad) {
    return BT::NodeStatus::SUCCESS;
  }
  ctx_->blockKick("goal_not_aligned");
  return BT::NodeStatus::FAILURE;
}

StandingSettled::StandingSettled(const std::string& name, const BT::NodeConfig& config,
                                 std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList StandingSettled::providedPorts()
{
  return {};
}

BT::NodeStatus StandingSettled::tick()
{
  if (ctx_->cfg.kick_walk_in) {
    return BT::NodeStatus::SUCCESS;
  }
  const auto& obs = ctx_->obs;
  if (!obs.standing) {
    ctx_->standing_since.reset();
    ctx_->blockKick("not_standing");
    return BT::NodeStatus::FAILURE;
  }
  if (!ctx_->standing_since.has_value()) {
    ctx_->standing_since = obs.now;
  }
  if ((obs.now - *ctx_->standing_since) >= ctx_->cfg.kick_settle_s) {
    return BT::NodeStatus::SUCCESS;
  }
  ctx_->blockKick("settling");
  return BT::NodeStatus::FAILURE;
}

FootBearingOK::FootBearingOK(const std::string& name, const BT::NodeConfig& config,
                             std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList FootBearingOK::providedPorts()
{
  return {};
}

BT::NodeStatus FootBearingOK::tick()
{
  const auto err = computeFootErrors(*ctx_);
  const bool ok = ctx_->band(
      "foot_bearing", std::abs(err.bearing_err),
      ctx_->cfg.kick_bearing_enter_rad, ctx_->cfg.kick_bearing_exit_rad);
  return ok ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

SendKickRequest::SendKickRequest(const std::string& name, const BT::NodeConfig& config,
                                 std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList SendKickRequest::providedPorts()
{
  return {
    BT::InputPort<std::string>("foot"),
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("track_ball"),
    BT::OutputPort<std::string>("kick_foot"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus SendKickRequest::tick()
{
  const std::string foot = getInput<std::string>("foot").value_or(chooseFoot(*ctx_));
  ctx_->kick_sent_at = ctx_->obs.now;
  ctx_->kicks_at_request = ctx_->obs.walk_kicks;
  ctx_->standing_since.reset();
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("track_ball", true);
  setOutput("kick_foot", foot);
  setOutput("high_level", std::string("kick"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

HoldZeroForSettle::HoldZeroForSettle(const std::string& name, const BT::NodeConfig& config,
                                     std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList HoldZeroForSettle::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("track_ball"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus HoldZeroForSettle::tick()
{
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("track_ball", true);
  setOutput("high_level", std::string("kick"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

SlowLineUpApproach::SlowLineUpApproach(const std::string& name, const BT::NodeConfig& config,
                                       std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList SlowLineUpApproach::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("track_ball"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus SlowLineUpApproach::tick()
{
  const auto err = computeFootErrors(*ctx_);
  const auto& cfg = ctx_->cfg;
  double vx = 0.0;
  if (err.ex > cfg.kick_window_x) {
    vx = clampVal(0.8 * err.ex, cfg.kick_approach_min_speed, cfg.kick_approach_speed);
  }
  const double wz = clampVal(1.5 * err.bearing_err,
                             -cfg.kick_approach_max_wz, cfg.kick_approach_max_wz);
  setOutput("vx", vx);
  setOutput("wz", wz);
  setOutput("track_ball", true);
  setOutput("high_level", std::string("kick"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

TurnToLineUpFoot::TurnToLineUpFoot(const std::string& name, const BT::NodeConfig& config,
                                   std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList TurnToLineUpFoot::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("track_ball"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus TurnToLineUpFoot::tick()
{
  const auto err = computeFootErrors(*ctx_);
  const double wz = clampVal(1.5 * err.bearing_err, -ctx_->cfg.kick_max_wz, ctx_->cfg.kick_max_wz);
  setOutput("vx", 0.0);
  setOutput("wz", wz);
  setOutput("track_ball", true);
  setOutput("high_level", std::string("kick"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

// ============================================================================
// 3. Dribble State Nodes
// ============================================================================

CanDribble::CanDribble(const std::string& name, const BT::NodeConfig& config,
                       std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList CanDribble::providedPorts()
{
  return {};
}

BT::NodeStatus CanDribble::tick()
{
  const auto& cfg = ctx_->cfg;
  const auto& obs = ctx_->obs;
  if (!cfg.dribble_enabled || !validBall(obs)) {
    ctx_->hysteresis["dribble_zone"] = false;
    return BT::NodeStatus::FAILURE;
  }
  if (obs.ball_speed > cfg.dribble_max_ball_speed || obs.ball_pos_std > cfg.dribble_max_pos_std) {
    ctx_->hysteresis["dribble_zone"] = false;
    return BT::NodeStatus::FAILURE;
  }
  const auto [dist, bearing] = ballDistBearing(*obs.ball_base_xy);
  ctx_->last_ball_bearing_rad = bearing;
  return ctx_->band("dribble_zone", dist, cfg.dribble_enter_m, cfg.dribble_exit_m)
             ? BT::NodeStatus::SUCCESS
             : BT::NodeStatus::FAILURE;
}

DribblePush::DribblePush(const std::string& name, const BT::NodeConfig& config,
                         std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList DribblePush::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus DribblePush::tick()
{
  const auto& cfg = ctx_->cfg;
  const auto [dist, bearing] = ballDistBearing(*ctx_->obs.ball_base_xy);
  (void)dist;
  const double goal_err = goalHeadingError(ctx_->obs);
  double vx = 0.0;
  double wz = 0.0;
  if (std::abs(bearing) > cfg.dribble_recenter_rad) {
    vx = 0.0;
    wz = clampVal(1.4 * bearing, -cfg.dribble_max_wz, cfg.dribble_max_wz);
  } else {
    vx = cfg.dribble_speed;
    wz = clampVal(1.2 * bearing + 0.5 * goal_err, -cfg.dribble_max_wz, cfg.dribble_max_wz);
  }
  setOutput("vx", vx);
  setOutput("wz", wz);
  setOutput("high_level", std::string("dribble"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

// ============================================================================
// 4. Chase State Nodes
// ============================================================================

HasBallTrack::HasBallTrack(const std::string& name, const BT::NodeConfig& config,
                           std::shared_ptr<RuntimeContext> ctx)
: BT::ConditionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList HasBallTrack::providedPorts()
{
  return {};
}

BT::NodeStatus HasBallTrack::tick()
{
  if (!validBall(ctx_->obs)) {
    return BT::NodeStatus::FAILURE;
  }
  const auto [dist, bearing] = ballDistBearing(*ctx_->obs.ball_base_xy);
  (void)dist;
  ctx_->last_ball_bearing_rad = bearing;
  return BT::NodeStatus::SUCCESS;
}

AimHeadAtBall::AimHeadAtBall(const std::string& name, const BT::NodeConfig& config,
                             std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList AimHeadAtBall::providedPorts()
{
  return {BT::OutputPort<bool>("track_ball")};
}

BT::NodeStatus AimHeadAtBall::tick()
{
  setOutput("track_ball", true);
  return BT::NodeStatus::SUCCESS;
}

WalkTowardBall::WalkTowardBall(const std::string& name, const BT::NodeConfig& config,
                               std::shared_ptr<RuntimeContext> ctx)
: BT::SyncActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList WalkTowardBall::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus WalkTowardBall::tick()
{
  const auto& cfg = ctx_->cfg;
  const auto& obs = ctx_->obs;
  const auto [dist, bearing] = ballDistBearing(*obs.ball_base_xy);
  const bool coasting = (obs.ball_state == "coasting");

  double vx = 0.0;
  const double wz = clampVal(1.5 * bearing, -cfg.chase_max_wz, cfg.chase_max_wz);
  if (coasting && obs.ball_pos_std > cfg.coast_turn_only_std) {
    vx = 0.0;
  } else if (std::abs(bearing) > cfg.chase_heading_gate_rad) {
    vx = 0.0;
  } else {
    const double scale = coasting ? cfg.coast_speed_scale : 1.0;
    vx = clampVal(dist * 0.8, 0.0, cfg.chase_max_speed) * scale;
  }
  setOutput("vx", vx);
  setOutput("wz", wz);
  setOutput("high_level", std::string("chase"));
  setOutput("active_node", name());
  return BT::NodeStatus::SUCCESS;
}

// ============================================================================
// 5. Search State Nodes (StatefulActionNode for multi-step memory + halt)
// ============================================================================

SweepHeadLastKnown::SweepHeadLastKnown(const std::string& name, const BT::NodeConfig& config,
                                       std::shared_ptr<RuntimeContext> ctx)
: BT::StatefulActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList SweepHeadLastKnown::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("has_head_yaw"),
    BT::OutputPort<double>("head_yaw"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus SweepHeadLastKnown::onStart()
{
  started_at_ = ctx_->obs.now;
  return onRunning();
}

BT::NodeStatus SweepHeadLastKnown::onRunning()
{
  const double elapsed = std::max(0.0, ctx_->obs.now - started_at_);
  if (elapsed >= ctx_->cfg.search_sweep_s) {
    return BT::NodeStatus::SUCCESS;
  }
  const double center = clampVal(ctx_->last_ball_bearing_rad, -0.4, 0.4);
  const double head_yaw = center + ctx_->cfg.search_head_amp_rad * std::sin(elapsed * 2.5);
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("has_head_yaw", true);
  setOutput("head_yaw", head_yaw);
  setOutput("high_level", std::string("search"));
  setOutput("active_node", name());
  return BT::NodeStatus::RUNNING;
}

void SweepHeadLastKnown::onHalted()
{
  started_at_ = 0.0;
}

TurnInPlaceSearch::TurnInPlaceSearch(const std::string& name, const BT::NodeConfig& config,
                                     std::shared_ptr<RuntimeContext> ctx)
: BT::StatefulActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList TurnInPlaceSearch::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<bool>("has_head_yaw"),
    BT::OutputPort<double>("head_yaw"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus TurnInPlaceSearch::onStart()
{
  started_at_ = ctx_->obs.now;
  return onRunning();
}

BT::NodeStatus TurnInPlaceSearch::onRunning()
{
  const double elapsed = std::max(0.0, ctx_->obs.now - started_at_);
  if (elapsed >= ctx_->cfg.search_turn_s) {
    return BT::NodeStatus::SUCCESS;
  }
  const double dir = (ctx_->last_ball_bearing_rad >= 0.0) ? 1.0 : -1.0;
  setOutput("vx", 0.0);
  setOutput("wz", dir * ctx_->cfg.search_wz);
  setOutput("has_head_yaw", true);
  setOutput("head_yaw", 0.35 * std::sin(elapsed * 2.5));
  setOutput("high_level", std::string("search"));
  setOutput("active_node", name());
  return BT::NodeStatus::RUNNING;
}

void TurnInPlaceSearch::onHalted()
{
  started_at_ = 0.0;
}

SearchIdleHold::SearchIdleHold(const std::string& name, const BT::NodeConfig& config,
                               std::shared_ptr<RuntimeContext> ctx)
: BT::StatefulActionNode(name, config), ctx_(std::move(ctx))
{}

BT::PortsList SearchIdleHold::providedPorts()
{
  return {
    BT::OutputPort<double>("vx"),
    BT::OutputPort<double>("wz"),
    BT::OutputPort<std::string>("high_level"),
    BT::OutputPort<std::string>("active_node")
  };
}

BT::NodeStatus SearchIdleHold::onStart()
{
  started_at_ = ctx_->obs.now;
  return onRunning();
}

BT::NodeStatus SearchIdleHold::onRunning()
{
  setOutput("vx", 0.0);
  setOutput("wz", 0.0);
  setOutput("high_level", std::string("search"));
  setOutput("active_node", name());
  // SUCCESS completes SearchLostBall; the next tick starts it again from the head
  // sweep, so the robot keeps turning until the ball is back in view.
  const double elapsed = std::max(0.0, ctx_->obs.now - started_at_);
  return (elapsed >= ctx_->cfg.search_idle_s) ? BT::NodeStatus::SUCCESS
                                              : BT::NodeStatus::RUNNING;
}

void SearchIdleHold::onHalted()
{
  started_at_ = 0.0;
}

}  // namespace humanoid_task_bt
