#include "humanoid_safety_cpp/checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace humanoid_safety
{
namespace
{

constexpr double kDegToRad = M_PI / 180.0;
constexpr double kRadToDeg = 180.0 / M_PI;

// Python's f"{value:+.3f}"; printf may write "-nan".
std::string number(double value, int digits, bool sign = false)
{
  if (std::isnan(value)) {
    return sign ? "+nan" : "nan";
  }
  char buffer[352];
  std::snprintf(buffer, sizeof(buffer), sign ? "%+.*f" : "%.*f", digits, value);
  return buffer;
}

void append(std::string& text, const std::string& part, const char* separator = ", ")
{
  if (!text.empty()) {
    text += separator;
  }
  text += part;
}

std::string count(int value, int limit)
{
  return std::to_string(value) + "/" + std::to_string(limit);
}

void countOver(std::map<std::string, int>& counts, const std::string& joint, bool over)
{
  int& value = counts[joint];
  value = over ? value + 1 : 0;
}

double latestOrNan(const NamedValues& values, const std::string& joint)
{
  const auto found = values.find(joint);
  return found == values.end() ? std::numeric_limits<double>::quiet_NaN() : found->second;
}

}  // namespace

// ------------------------------------------------------------------ freshness
FreshnessCheck::FreshnessCheck(std::string name, std::string label, double timeout_s,
                               double startup_grace_s, double started_at, bool enabled)
: name_(std::move(name)), label_(std::move(label)), timeout_s_(std::max(0.0, timeout_s)),
  startup_grace_s_(std::max(0.0, startup_grace_s)), started_at_(started_at), enabled_(enabled)
{}

void FreshnessCheck::mark(double received_at, double source_age_s)
{
  // Receipt of a 200-ms-old sample must not grant another full timeout.
  last_received_at_ = received_at - source_age_s;
}

CheckResult FreshnessCheck::evaluate(double now)
{
  if (!enabled_ || timeout_s_ <= 0.0) {
    return {name_, false, true, true, "disabled"};
  }
  if (!last_received_at_) {
    const double age = now - started_at_;
    const bool in_grace = age <= startup_grace_s_;
    return {name_, !in_grace, in_grace, false,
      in_grace ? "waiting for " + label_ + " (" + number(age, 3) + "s/" +
      number(startup_grace_s_, 3) + "s grace)" :
      "no " + label_ + " received within " + number(startup_grace_s_, 3) + "s"};
  }
  const double age = std::max(0.0, now - *last_received_at_);
  const bool fresh = age <= timeout_s_;
  return {name_, !fresh, fresh, fresh,
    label_ + " age=" + number(age, 3) + "s limit=" + number(timeout_s_, 3) + "s"};
}

// ------------------------------------------------------------------ IMU
ImuFreshnessCheck::ImuFreshnessCheck(double timeout_s, double startup_grace_s, double started_at,
                                     bool enabled)
: FreshnessCheck("imu_freshness", "IMU", timeout_s, startup_grace_s, started_at, enabled)
{}

void ImuFreshnessCheck::observe(const ImuObservation& observation)
{
  if (observation.valid) {
    mark(observation.received_at, observation.source_age_s);
  }
}

// Angle between the body's vertical and gravity: at least the larger of |roll| and |pitch|.
static double totalTilt(const ImuObservation& o)
{
  return std::acos(std::cos(o.roll_rad) * std::cos(o.pitch_rad));
}

FallDetectionCheck::FallDetectionCheck(const FallParams& p)
: roll_limit_(p.roll_limit_deg * kDegToRad), pitch_limit_(p.pitch_limit_deg * kDegToRad),
  reset_roll_(p.reset_roll_deg * kDegToRad), reset_pitch_(p.reset_pitch_deg * kDegToRad),
  tilt_limit_(std::max(roll_limit_, pitch_limit_)),
  reset_tilt_(std::max(reset_roll_, reset_pitch_)),
  glitch_jump_(p.glitch_jump_deg * kDegToRad),
  glitch_max_gyro_(std::max(0.0, p.glitch_max_gyro_rad_s)),
  confirm_samples_(std::max(1, p.confirm_samples)),
  glitch_max_samples_(std::max(0, p.glitch_max_samples))
{}

// A large tilt jump with no matching gyro rate is physically impossible: a sensor glitch. A tilt
// that persists is accepted after glitch_max_samples, e.g. a real fall behind dropped messages.
bool FallDetectionCheck::isGlitch(const ImuObservation& observation) const
{
  if (glitch_jump_ <= 0.0 || !last_accepted_ || !observation.angular_velocity) {
    return false;
  }
  const Vector3& gyro = *observation.angular_velocity;
  if (!std::all_of(gyro.begin(), gyro.end(), [](double v) {return std::isfinite(v);})) {
    return false;
  }
  if (glitches_ >= glitch_max_samples_) {
    return false;
  }
  const double jump = std::max(std::abs(observation.roll_rad - last_accepted_->roll_rad),
                               std::abs(observation.pitch_rad - last_accepted_->pitch_rad));
  const double rate = std::sqrt(gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]);
  return jump >= glitch_jump_ && rate < glitch_max_gyro_;
}

void FallDetectionCheck::observe(const ImuObservation& observation)
{
  latest_ = observation;
  if (!observation.valid) {
    over_limit_ = confirm_samples_;
    active_ = true;
    return;
  }
  const bool over = std::abs(observation.roll_rad) > roll_limit_ ||
    std::abs(observation.pitch_rad) > pitch_limit_ || totalTilt(observation) > tilt_limit_;
  if (over && isGlitch(observation)) {
    ++glitches_;  // Neither counted nor clearing the existing count.
    return;
  }
  glitches_ = 0;
  last_accepted_ = observation;
  over_limit_ = over ? over_limit_ + 1 : 0;
  active_ = over_limit_ >= confirm_samples_;
}

CheckResult FallDetectionCheck::evaluate(double)
{
  const char* name = "fall_detection";
  if (!latest_) {
    return {name, false, false, false, "waiting for first IMU sample"};
  }
  if (!latest_->valid) {
    return {name, true, false, false, "invalid IMU orientation quaternion"};
  }
  const double tilt = totalTilt(*latest_);
  const bool clearable = std::abs(latest_->roll_rad) <= reset_roll_ &&
    std::abs(latest_->pitch_rad) <= reset_pitch_ && tilt <= reset_tilt_;
  std::string reason = "roll=" + number(latest_->roll_rad * kRadToDeg, 1, true) +
    "deg pitch=" + number(latest_->pitch_rad * kRadToDeg, 1, true) +
    "deg tilt=" + number(tilt * kRadToDeg, 1, false) +
    "deg count=" + count(over_limit_, confirm_samples_);
  if (glitches_ > 0) {
    reason += " ignored_glitches=" + std::to_string(glitches_);
  }
  return {name, active_, true, clearable, reason};
}

void FallDetectionCheck::reset()
{
  over_limit_ = 0;
  glitches_ = 0;
  active_ = false;
}

ImuStuckCheck::ImuStuckCheck(int stuck_samples, bool enabled)
: stuck_samples_(std::max(2, stuck_samples)), enabled_(enabled)
{}

void ImuStuckCheck::observe(const ImuObservation& o)
{
  const bool same = last_ && last_->valid == o.valid && last_->roll_rad == o.roll_rad &&
    last_->pitch_rad == o.pitch_rad && last_->angular_velocity == o.angular_velocity &&
    last_->linear_acceleration == o.linear_acceleration;
  repeats_ = same ? repeats_ + 1 : 0;
  last_ = o;
}

CheckResult ImuStuckCheck::evaluate(double)
{
  if (!enabled_) {
    return {"imu_stuck", false, true, true, "disabled"};
  }
  const std::int64_t identical = last_ ? repeats_ + 1 : 0;
  const bool stuck = identical >= stuck_samples_;
  return {"imu_stuck", stuck, !stuck, !stuck,
    "identical samples=" + std::to_string(identical) + "/" + std::to_string(stuck_samples_)};
}

// ------------------------------------------------------------------ motors
MotorTemperatureCheck::MotorTemperatureCheck(double max_temp_c, double reset_temp_c)
: max_temp_c_(max_temp_c), reset_temp_c_(std::min(reset_temp_c, max_temp_c))
{}

void MotorTemperatureCheck::observe(const MotorObservation& observation)
{
  temperatures_ = observation.temperatures_c;
}

CheckResult MotorTemperatureCheck::evaluate(double)
{
  const char* name = "motor_temperature";
  if (!temperatures_) {
    return {name, false, false, false, "waiting for motor telemetry"};
  }
  std::string hot;
  bool warm = false;
  auto hottest = temperatures_->end();
  for (auto it = temperatures_->begin(); it != temperatures_->end(); ++it) {
    const double temp = it->second;
    // A NaN temperature cannot be trusted, so count it as too hot.
    if (!std::isfinite(temp) || temp > max_temp_c_) {
      append(hot, it->first + "=" + number(temp, 1) + "C");
    }
    warm = warm || !std::isfinite(temp) || temp > reset_temp_c_;
    if (hottest == temperatures_->end() || temp > hottest->second) {
      hottest = it;
    }
  }
  std::string reason = "no motors reporting";
  if (!hot.empty()) {
    reason = hot + " over " + number(max_temp_c_, 1) + "C";
  } else if (hottest != temperatures_->end()) {
    reason = "hottest " + hottest->first + "=" + number(hottest->second, 1) + "C limit=" +
      number(max_temp_c_, 1) + "C";
  }
  return {name, !hot.empty(), true, !warm, reason};
}

void MotorFaultCheck::observe(const MotorObservation& observation)
{
  faults_.clear();
  for (const auto& [joint, bits] : observation.fault_bits) {
    if (bits != 0) {
      faults_[joint] = bits;
    }
  }
}

CheckResult MotorFaultCheck::evaluate(double)
{
  if (faults_.empty()) {
    return {"motor_fault", false, true, true, "no motor faults reported"};
  }
  std::string reason;
  for (const auto& [joint, bits] : faults_) {
    char hex[32];
    std::snprintf(hex, sizeof(hex), "=0x%02llx", static_cast<unsigned long long>(bits));
    append(reason, joint + hex);
  }
  return {"motor_fault", true, true, false, "fault bits " + reason};
}

MotorTorqueCheck::MotorTorqueCheck(double default_limit_nm, const NamedValues& limits_nm,
                                   int confirm_samples)
: default_limit_nm_(std::abs(default_limit_nm)), confirm_samples_(std::max(1, confirm_samples))
{
  for (const auto& [joint, value] : limits_nm) {
    limits_nm_[joint] = std::abs(value);
  }
}

double MotorTorqueCheck::limit(const std::string& joint) const
{
  const auto found = limits_nm_.find(joint);
  return found == limits_nm_.end() ? default_limit_nm_ : found->second;
}

void MotorTorqueCheck::observe(const JointObservation& observation)
{
  latest_ = observation.efforts;
  for (const auto& [joint, effort] : latest_) {
    countOver(counts_, joint, !std::isfinite(effort) || std::abs(effort) > limit(joint));
  }
}

CheckResult MotorTorqueCheck::evaluate(double)
{
  std::string over;
  for (const auto& [joint, samples] : counts_) {
    if (samples >= confirm_samples_) {
      append(over, joint + "=" + number(latestOrNan(latest_, joint), 1, true) + "Nm/" +
        number(limit(joint), 1));
    }
  }
  if (!over.empty()) {
    return {"motor_torque", true, true, false, "torque over limit: " + over};
  }
  const bool clearable = std::all_of(latest_.begin(), latest_.end(), [this](const auto& item) {
        return std::isfinite(item.second) && std::abs(item.second) <= limit(item.first);
      });
  return {"motor_torque", false, true, clearable, "torque within limits"};
}

MotorFeedbackCheck::MotorFeedbackCheck(std::vector<std::string> expected_joints, double timeout_s,
                                       double startup_grace_s, double started_at)
: expected_joints_(std::move(expected_joints)), timeout_s_(std::max(0.0, timeout_s)),
  startup_grace_s_(std::max(0.0, startup_grace_s)), started_at_(started_at)
{}

void MotorFeedbackCheck::observe(const JointObservation& observation)
{
  for (const auto& item : observation.positions) {
    last_seen_[item.first] = observation.received_at - observation.source_age_s;
  }
}

CheckResult MotorFeedbackCheck::evaluate(double now)
{
  std::string stale;
  bool any_seen = false;  // A stale joint that did report before.
  for (const auto& joint : expected_joints_) {
    const auto seen = last_seen_.find(joint);
    if (seen == last_seen_.end() || now - seen->second > timeout_s_) {
      append(stale, joint);
      any_seen = any_seen || seen != last_seen_.end();
    }
  }
  if (stale.empty()) {
    return {"motor_feedback", false, true, true,
      std::to_string(expected_joints_.size()) + " joints fresh"};
  }
  const std::string reason = "no feedback within " + number(timeout_s_, 3) + "s: " + stale;
  if (now - started_at_ <= startup_grace_s_ && !any_seen) {
    return {"motor_feedback", false, true, false, "startup grace; " + reason};
  }
  return {"motor_feedback", true, false, false, reason};
}

// ------------------------------------------------------------------ joints
JointPositionLimitCheck::JointPositionLimitCheck(Limits limits_rad, double margin_rad)
: limits_rad_(std::move(limits_rad)), margin_rad_(std::max(0.0, margin_rad))
{}

void JointPositionLimitCheck::observe(const JointObservation& observation)
{
  for (const auto& [joint, position] : observation.positions) {
    if (limits_rad_.count(joint) != 0) {
      positions_[joint] = position;
    }
  }
}

CheckResult JointPositionLimitCheck::evaluate(double)
{
  std::string over;
  bool clearable = true;
  for (const auto& [joint, position] : positions_) {
    const auto& [low, high] = limits_rad_.at(joint);
    const auto outside = [position = position, low = low, high = high](double margin) {
        return !std::isfinite(position) || position < low - margin || position > high + margin;
      };
    clearable = clearable && !outside(0.0);
    if (outside(margin_rad_)) {
      append(over, joint + "=" + number(position, 3, true) + " not in [" + number(low, 3, true) +
        ", " + number(high, 3, true) + "]");
    }
  }
  if (!over.empty()) {
    return {"joint_position", true, true, clearable, "past limit: " + over};
  }
  return {"joint_position", false, true, clearable,
    std::to_string(positions_.size()) + " joints within limits"};
}

JointVelocityLimitCheck::JointVelocityLimitCheck(double max_velocity_rad_s, int confirm_samples)
: max_velocity_(std::abs(max_velocity_rad_s)), confirm_samples_(std::max(1, confirm_samples))
{}

void JointVelocityLimitCheck::observe(const JointObservation& observation)
{
  latest_ = observation.velocities;
  for (const auto& [joint, velocity] : latest_) {
    countOver(counts_, joint, !std::isfinite(velocity) || std::abs(velocity) > max_velocity_);
  }
}

CheckResult JointVelocityLimitCheck::evaluate(double)
{
  std::string over;
  for (const auto& [joint, samples] : counts_) {
    if (samples >= confirm_samples_) {
      append(over, joint + "=" + number(latestOrNan(latest_, joint), 2, true) + "rad/s");
    }
  }
  if (!over.empty()) {
    return {"joint_velocity", true, true, false,
      "over " + number(max_velocity_, 2) + "rad/s: " + over};
  }
  return {"joint_velocity", false, true, true, "joint speeds within limit"};
}

// ------------------------------------------------------------------ CAN and battery
CanLinkCheck::CanLinkCheck(double timeout_s, double startup_grace_s, double started_at)
: FreshnessCheck("can_link", "CAN status", timeout_s, startup_grace_s, started_at, true)
{}

void CanLinkCheck::observe(const CanObservation& observation)
{
  mark(observation.received_at);
  transport_fault_ = observation.transport_fault;
  tx_errors_ = observation.tx_errors;
}

CheckResult CanLinkCheck::evaluate(double now)
{
  CheckResult result = FreshnessCheck::evaluate(now);
  if (transport_fault_) {
    return {result.name, true, false, false, "CAN transport fault reported; " + result.reason};
  }
  if (tx_errors_ != 0) {
    result.reason += " tx_errors=" + std::to_string(tx_errors_);
  }
  return result;
}

BatteryVoltageCheck::BatteryVoltageCheck(double min_voltage_v, double reset_voltage_v,
                                         int confirm_samples)
: min_voltage_v_(min_voltage_v), reset_voltage_v_(std::max(reset_voltage_v, min_voltage_v)),
  confirm_samples_(std::max(1, confirm_samples))
{}

void BatteryVoltageCheck::observe(const PowerObservation& observation)
{
  latest_ = observation.voltage_v;
  const bool low = !std::isfinite(*latest_) || *latest_ < min_voltage_v_;
  low_count_ = low ? low_count_ + 1 : 0;
}

CheckResult BatteryVoltageCheck::evaluate(double)
{
  if (!latest_) {
    return {"battery_voltage", false, false, false, "waiting for battery state"};
  }
  return {"battery_voltage", low_count_ >= confirm_samples_, true,
    std::isfinite(*latest_) && *latest_ >= reset_voltage_v_,
    "voltage=" + number(*latest_, 2) + "V min=" + number(min_voltage_v_, 2) + "V count=" +
    count(low_count_, confirm_samples_)};
}

// ------------------------------------------------------------------ supervisor
SafetySupervisor::SafetySupervisor(std::vector<std::unique_ptr<SafetyCheck>> checks)
: checks_(std::move(checks))
{}

void SafetySupervisor::runChecks(double now)
{
  results_.clear();
  for (auto& check : checks_) {
    results_.push_back(check->evaluate(now));
  }
}

bool SafetySupervisor::evaluate(double now)
{
  runChecks(now);
  if (latched_) {
    return false;
  }
  std::string reason;
  bool active = false;
  for (const auto& result : results_) {
    if (result.active) {
      active = true;
      append(reason, result.name + ": " + result.reason, "; ");
    }
  }
  if (active) {
    latched_ = true;
    reason_ = reason;
  }
  return active;
}

std::pair<bool, std::string> SafetySupervisor::tryReset(double now)
{
  runChecks(now);
  std::string blockers;
  for (const auto& result : results_) {
    if (!result.healthy || !result.clearable) {
      append(blockers, result.name + ": " + result.reason, "; ");
    }
  }
  if (!blockers.empty()) {
    return {false, "reset blocked: " + blockers};
  }
  for (auto& check : checks_) {
    check->reset();
  }
  latched_ = false;
  reason_.clear();
  return {true, "safety latch reset; motors remain disabled until explicitly enabled"};
}

void SafetySupervisor::latch(const std::string& reason)
{
  latched_ = true;
  if (reason_.empty()) {
    reason_ = reason;
  }
}

RollPitch quaternionToRollPitch(double x, double y, double z, double w)
{
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(w)) {
    return {};
  }
  const double norm = std::sqrt(x * x + y * y + z * z + w * w);
  if (norm < 1.0e-6) {
    return {};
  }
  x /= norm;
  y /= norm;
  z /= norm;
  w /= norm;
  const double roll = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
  const double pitch = std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0));
  return {roll, pitch, true};
}

}  // namespace humanoid_safety
