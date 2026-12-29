// Safety checks and the latch, ported from humanoid_safety/checks (Python).
//
// No ROS here: the node turns each message into one of the observations below. The same inputs
// give the same results and the same reason texts as the Python checks (test/test_parity.py).
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace humanoid_safety
{

using Vector3 = std::array<double, 3>;
using NamedValues = std::map<std::string, double>;

struct ImuObservation
{
  double received_at{0.0};  // Host monotonic seconds.
  double roll_rad{0.0};
  double pitch_rad{0.0};
  bool valid{true};
  double source_age_s{0.0};  // Nonnegative source age at receipt.
  std::optional<Vector3> angular_velocity;     // rad/s; empty if not reported.
  std::optional<Vector3> linear_acceleration;  // m/s^2; empty if not reported.
};

struct JointObservation
{
  double received_at{0.0};
  NamedValues positions;   // rad
  NamedValues velocities;  // rad/s
  NamedValues efforts;     // Nm
  double source_age_s{0.0};
};

struct MotorObservation
{
  double received_at{0.0};
  NamedValues temperatures_c;
  std::map<std::string, std::int64_t> fault_bits;
};

struct CanObservation
{
  double received_at{0.0};
  bool transport_fault{false};
  std::int64_t tx_errors{0};
};

struct PowerObservation
{
  double received_at{0.0};
  double voltage_v{std::numeric_limits<double>::quiet_NaN()};
};

struct CheckResult
{
  std::string name;
  bool active{false};
  bool healthy{false};
  bool clearable{false};
  std::string reason;
};

class SafetyCheck
{
public:
  virtual ~SafetyCheck() = default;
  virtual void observe(const ImuObservation&) {}
  virtual void observe(const JointObservation&) {}
  virtual void observe(const MotorObservation&) {}
  virtual void observe(const CanObservation&) {}
  virtual void observe(const PowerObservation&) {}
  virtual CheckResult evaluate(double now) = 0;
  virtual void reset() {}  // Clear internal counters after a supervisor reset.
};

// Trips when a stream stops arriving; before the first sample a startup grace applies.
class FreshnessCheck : public SafetyCheck
{
public:
  FreshnessCheck(std::string name, std::string label, double timeout_s, double startup_grace_s,
                 double started_at, bool enabled);
  CheckResult evaluate(double now) override;

protected:
  void mark(double received_at, double source_age_s = 0.0);

private:
  std::string name_, label_;
  double timeout_s_, startup_grace_s_, started_at_;
  bool enabled_;
  std::optional<double> last_received_at_;
};

class ImuFreshnessCheck : public FreshnessCheck
{
public:
  ImuFreshnessCheck(double timeout_s, double startup_grace_s, double started_at, bool enabled);
  using SafetyCheck::observe;
  void observe(const ImuObservation& observation) override;
};

struct FallParams
{
  double roll_limit_deg{40.0}, pitch_limit_deg{40.0};
  double reset_roll_deg{30.0}, reset_pitch_deg{30.0};
  int confirm_samples{3};
  double glitch_jump_deg{20.0}, glitch_max_gyro_rad_s{0.5};
  int glitch_max_samples{10};
};

// Trips on roll, on pitch, or on their total: a diagonal fall is 54 deg over at 40 and 40.
class FallDetectionCheck : public SafetyCheck
{
public:
  explicit FallDetectionCheck(const FallParams& params);
  using SafetyCheck::observe;
  void observe(const ImuObservation& observation) override;
  CheckResult evaluate(double now) override;
  void reset() override;

private:
  bool isGlitch(const ImuObservation& observation) const;

  double roll_limit_, pitch_limit_, reset_roll_, reset_pitch_;
  double tilt_limit_, reset_tilt_;  // the larger of the two axes' limits
  double glitch_jump_, glitch_max_gyro_;
  int confirm_samples_, glitch_max_samples_;
  int over_limit_{0}, glitches_{0};
  bool active_{false};
  std::optional<ImuObservation> latest_, last_accepted_;
};

// Bit-identical samples in a row: the sensor or its driver has frozen while still publishing.
class ImuStuckCheck : public SafetyCheck
{
public:
  ImuStuckCheck(int stuck_samples, bool enabled);
  using SafetyCheck::observe;
  void observe(const ImuObservation& observation) override;
  CheckResult evaluate(double now) override;

private:
  int stuck_samples_;
  bool enabled_;
  std::optional<ImuObservation> last_;
  std::int64_t repeats_{0};
};

class MotorTemperatureCheck : public SafetyCheck
{
public:
  MotorTemperatureCheck(double max_temp_c, double reset_temp_c);
  using SafetyCheck::observe;
  void observe(const MotorObservation& observation) override;
  CheckResult evaluate(double now) override;

private:
  double max_temp_c_, reset_temp_c_;
  std::optional<NamedValues> temperatures_;
};

class MotorFaultCheck : public SafetyCheck
{
public:
  using SafetyCheck::observe;
  void observe(const MotorObservation& observation) override;
  CheckResult evaluate(double now) override;

private:
  std::map<std::string, std::int64_t> faults_;
};

// Short torque spikes are normal on contact: confirm_samples messages in a row must be over.
class MotorTorqueCheck : public SafetyCheck
{
public:
  MotorTorqueCheck(double default_limit_nm, const NamedValues& limits_nm, int confirm_samples);
  using SafetyCheck::observe;
  void observe(const JointObservation& observation) override;
  CheckResult evaluate(double now) override;
  void reset() override {counts_.clear();}

private:
  double limit(const std::string& joint) const;
  double default_limit_nm_;
  NamedValues limits_nm_, latest_;
  int confirm_samples_;
  std::map<std::string, int> counts_;
};

class MotorFeedbackCheck : public SafetyCheck
{
public:
  MotorFeedbackCheck(std::vector<std::string> expected_joints, double timeout_s,
                     double startup_grace_s, double started_at);
  using SafetyCheck::observe;
  void observe(const JointObservation& observation) override;
  CheckResult evaluate(double now) override;

private:
  std::vector<std::string> expected_joints_;
  double timeout_s_, startup_grace_s_, started_at_;
  NamedValues last_seen_;
};

class JointPositionLimitCheck : public SafetyCheck
{
public:
  using Limits = std::map<std::string, std::pair<double, double>>;
  JointPositionLimitCheck(Limits limits_rad, double margin_rad);
  using SafetyCheck::observe;
  void observe(const JointObservation& observation) override;
  CheckResult evaluate(double now) override;

private:
  Limits limits_rad_;
  double margin_rad_;
  NamedValues positions_;
};

class JointVelocityLimitCheck : public SafetyCheck
{
public:
  JointVelocityLimitCheck(double max_velocity_rad_s, int confirm_samples);
  using SafetyCheck::observe;
  void observe(const JointObservation& observation) override;
  CheckResult evaluate(double now) override;
  void reset() override {counts_.clear();}

private:
  double max_velocity_;
  int confirm_samples_;
  std::map<std::string, int> counts_;
  NamedValues latest_;
};

class CanLinkCheck : public FreshnessCheck
{
public:
  CanLinkCheck(double timeout_s, double startup_grace_s, double started_at);
  using SafetyCheck::observe;
  void observe(const CanObservation& observation) override;
  CheckResult evaluate(double now) override;

private:
  bool transport_fault_{false};
  std::int64_t tx_errors_{0};
};

class BatteryVoltageCheck : public SafetyCheck
{
public:
  BatteryVoltageCheck(double min_voltage_v, double reset_voltage_v, int confirm_samples);
  using SafetyCheck::observe;
  void observe(const PowerObservation& observation) override;
  CheckResult evaluate(double now) override;
  void reset() override {low_count_ = 0;}

private:
  double min_voltage_v_, reset_voltage_v_;
  int confirm_samples_;
  std::optional<double> latest_;
  int low_count_{0};
};

// Evaluates the checks and latches any unsafe condition until try_reset() succeeds.
class SafetySupervisor
{
public:
  explicit SafetySupervisor(std::vector<std::unique_ptr<SafetyCheck>> checks);

  template<typename Observation>
  void observe(const Observation& observation)
  {
    for (auto& check : checks_) {
      check->observe(observation);
    }
  }

  bool evaluate(double now);  // True when this call latched.
  std::pair<bool, std::string> tryReset(double now);
  void latch(const std::string& reason);  // Keeps the reason of an earlier trip.

  bool latched() const {return latched_;}
  const std::string& reason() const {return reason_;}
  const std::vector<CheckResult>& results() const {return results_;}

private:
  void runChecks(double now);
  std::vector<std::unique_ptr<SafetyCheck>> checks_;
  std::vector<CheckResult> results_;
  bool latched_{false};
  std::string reason_;
};

struct RollPitch
{
  double roll{0.0}, pitch{0.0};
  bool valid{false};
};
RollPitch quaternionToRollPitch(double x, double y, double z, double w);

}  // namespace humanoid_safety
