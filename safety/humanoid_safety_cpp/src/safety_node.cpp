// safety_node in C++: same name, parameters, topics, QoS and latch as humanoid_safety's Python node.
//
// Reset: ros2 service call /safety/reset std_srvs/srv/Trigger "{}"
//
// One thread (the executor) takes the inputs, evaluates and publishes /safety/estop. A second one
// publishes diagnostics, so a slow status write never delays the IMU or the estop.
#include <pthread.h>
#include <signal.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/battery_state.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <yaml-cpp/yaml.h>

#include "humanoid_safety_cpp/checks.hpp"

namespace humanoid_safety
{
namespace
{

using diagnostic_msgs::msg::DiagnosticArray;
using diagnostic_msgs::msg::DiagnosticStatus;
using diagnostic_msgs::msg::KeyValue;
using sensor_msgs::msg::BatteryState;
using sensor_msgs::msg::Imu;
using sensor_msgs::msg::JointState;
using std_msgs::msg::Bool;
using std_msgs::msg::String;
using std_srvs::srv::Trigger;

double steadySeconds()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// JSON is read with yaml-cpp, whose NaN is ".nan"; Python writes "NaN".
double jsonDouble(const YAML::Node& node)
{
  return node.Scalar() == "NaN" ? std::nan("") : node.as<double>();
}

std::string jsonString(const std::string& text)
{
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char code[8];
      std::snprintf(code, sizeof(code), "\\u%04x", c);
      out += code;
    } else {
      out += c;
    }
  }
  return out + "\"";
}

KeyValue keyValue(const std::string& key, const std::string& value)
{
  KeyValue out;
  out.key = key;
  out.value = value;
  return out;
}

struct Snapshot
{
  bool latched{false};
  std::string reason;
  std::uint64_t imu_received{0}, imu_rejected_source{0}, imu_rejected_orientation{0};
  std::uint64_t estop_publish_failures{0};
  std::vector<CheckResult> checks;
};

// The payload safety_diagnostics renders (humanoid_safety/status_messages.py, SCHEMA_VERSION 1).
std::string toJson(const Snapshot& s)
{
  const auto boolean = [](bool value) {return value ? "true" : "false";};
  std::string out = std::string("{\"schema_version\": 1, \"latched\": ") + boolean(s.latched) +
    ", \"reason\": " + jsonString(s.reason) +
    ", \"imu_received\": " + std::to_string(s.imu_received) +
    ", \"imu_rejected_source\": " + std::to_string(s.imu_rejected_source) +
    ", \"imu_rejected_orientation\": " + std::to_string(s.imu_rejected_orientation) +
    ", \"estop_publish_failures\": " + std::to_string(s.estop_publish_failures) +
    ", \"checks\": [";
  for (std::size_t i = 0; i < s.checks.size(); ++i) {
    const CheckResult& c = s.checks[i];
    out += std::string(i == 0 ? "" : ", ") + "{\"name\": " + jsonString(c.name) +
      ", \"active\": " + boolean(c.active) + ", \"healthy\": " + boolean(c.healthy) +
      ", \"clearable\": " + boolean(c.clearable) + ", \"reason\": " + jsonString(c.reason) + "}";
  }
  return out + "]}";
}

// The same array as status_messages.render(), for status_publisher:=inline.
DiagnosticArray toDiagnostics(const Snapshot& s)
{
  const auto boolean = [](bool value) {return value ? "True" : "False";};
  DiagnosticArray array;
  DiagnosticStatus summary;
  summary.name = "humanoid_safety/supervisor";
  summary.hardware_id = "humanoid";
  summary.level = DiagnosticStatus::OK;
  summary.message = "all safety checks clear";
  for (const auto& check : s.checks) {
    if (!check.healthy) {
      summary.level = DiagnosticStatus::WARN;
      summary.message = "safety checks initializing or unhealthy";
    }
  }
  if (s.latched) {
    summary.level = DiagnosticStatus::ERROR;
    summary.message = s.reason;
  }
  summary.values = {
    keyValue("imu_received", std::to_string(s.imu_received)),
    keyValue("imu_rejected_source", std::to_string(s.imu_rejected_source)),
    keyValue("imu_rejected_orientation", std::to_string(s.imu_rejected_orientation)),
    keyValue("latched", boolean(s.latched)),
    keyValue("reason", s.reason),
    keyValue("estop_publish_failures", std::to_string(s.estop_publish_failures))};
  array.status.push_back(summary);
  for (const auto& check : s.checks) {
    DiagnosticStatus status;
    status.name = "humanoid_safety/" + check.name;
    status.hardware_id = "humanoid";
    status.level = check.active ? DiagnosticStatus::ERROR :
      check.healthy ? DiagnosticStatus::OK : DiagnosticStatus::WARN;
    status.message = check.reason;
    status.values = {keyValue("active", boolean(check.active)),
      keyValue("healthy", boolean(check.healthy)),
      keyValue("clearable", boolean(check.clearable))};
    array.status.push_back(status);
  }
  return array;
}

struct MotorConfig
{
  std::vector<std::string> joints;  // In file order.
  NamedValues max_torque_nm;
  JointPositionLimitCheck::Limits position_limits;
};

}  // namespace

class SafetyNode : public rclcpp::Node
{
public:
  SafetyNode()
  : Node("safety_node")
  {
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/imu/data_raw");
    const auto estop_topic = declare_parameter<std::string>("estop_topic", "/safety/estop");
    const auto status_topic = declare_parameter<std::string>("status_topic", "/safety/status");
    const auto status_reliability =
      declare_parameter<std::string>("status_reliability", "reliable");
    // inline: publish /safety/status here. external: publish a compact snapshot that
    // safety_diagnostics renders.
    const auto status_publisher = declare_parameter<std::string>("status_publisher", "inline");
    const auto state_topic =
      declare_parameter<std::string>("state_topic", "/safety/supervisor_state");
    const double evaluation_rate_hz = declare_parameter<double>("evaluation_rate_hz", 100.0);
    const double status_rate_hz = declare_parameter<double>("status_rate_hz", 1.0);
    // Samples kept while this process waits for the CPU, so a short stall loses none (the K1's
    // IMU sends 500 Hz). Old samples cannot hide a fault: their source age counts.
    const auto imu_queue_depth = declare_parameter<int>("imu_queue_depth", 20);

    buildChecks();

    if (status_reliability != "reliable" && status_reliability != "best_effort") {
      throw std::invalid_argument("status_reliability must be reliable or best_effort");
    }
    if (status_publisher != "inline" && status_publisher != "external") {
      throw std::invalid_argument("status_publisher must be inline or external");
    }

    estop_pub_ = create_publisher<Bool>(
      estop_topic, rclcpp::QoS(2).reliable().transient_local());
    if (status_publisher == "external") {
      state_pub_ = create_publisher<String>(state_topic, rclcpp::QoS(1).best_effort());
    } else {
      status_pub_ = create_publisher<DiagnosticArray>(
        status_topic, status_reliability == "best_effort" ?
        rclcpp::QoS(2).best_effort() : rclcpp::QoS(2).reliable());
    }

    imu_sub_ = create_subscription<Imu>(
      imu_topic, rclcpp::QoS(static_cast<std::size_t>(std::max<std::int64_t>(1, imu_queue_depth))),
      [this](Imu::ConstSharedPtr msg) {onImu(*msg);});
    subscribeHardware();
    reset_srv_ = create_service<Trigger>(
      "/safety/reset",
      [this](const Trigger::Request::SharedPtr, Trigger::Response::SharedPtr response) {
        onReset(*response);
      });

    // Wall timer: a ROS-time one would stop evaluating when /clock pauses.
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / std::max(1.0, evaluation_rate_hz)),
      [this]() {evaluate();});
    publishEstop();
    status_period_ = std::chrono::duration<double>(1.0 / std::max(1.0, status_rate_hz));
    status_thread_ = std::thread([this]() {statusLoop();});
    RCLCPP_INFO(get_logger(), "Safety node (C++) started: imu=%s, estop=%s",
                imu_topic.c_str(), estop_topic.c_str());
  }

  ~SafetyNode() override
  {
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_stop_ = true;
    }
    status_wake_.notify_one();
    status_thread_.join();
  }

  // The last message of a run is a latched estop. Call after the executor stopped.
  void failClosed()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      supervisor_->latch("safety node shutting down");
    }
    publishEstop();
    estop_pub_->wait_for_all_acked(std::chrono::milliseconds(500));
  }

private:
  // ---------------------------------------------------------------- set-up
  void buildChecks()
  {
    const double started_at = steadySeconds();
    const double grace = declare_parameter<double>("startup_grace_s", 3.0);
    const double imu_timeout = declare_parameter<double>("imu_timeout_s", 0.25);
    // Source validation stays bounded when timeout_s <= 0 disables the receipt watchdog.
    imu_timeout_s_ = imu_timeout > 0.0 ? imu_timeout : 0.25;
    imu_future_tolerance_s_ = declare_parameter<double>("imu_future_tolerance_s", 0.01);

    std::vector<std::unique_ptr<SafetyCheck>> checks;
    FallParams fall;
    const bool fall_enabled = declare_parameter<bool>("fall_detection_enabled", true);
    fall.roll_limit_deg = declare_parameter<double>("fall_roll_deg", fall.roll_limit_deg);
    fall.pitch_limit_deg = declare_parameter<double>("fall_pitch_deg", fall.pitch_limit_deg);
    fall.confirm_samples = declare_parameter<int>("fall_confirm_samples", fall.confirm_samples);
    fall.reset_roll_deg = declare_parameter<double>("reset_roll_deg", fall.reset_roll_deg);
    fall.reset_pitch_deg = declare_parameter<double>("reset_pitch_deg", fall.reset_pitch_deg);
    fall.glitch_jump_deg = declare_parameter<double>("fall_glitch_jump_deg", fall.glitch_jump_deg);
    fall.glitch_max_gyro_rad_s =
      declare_parameter<double>("fall_glitch_max_gyro_rad_s", fall.glitch_max_gyro_rad_s);
    fall.glitch_max_samples =
      declare_parameter<int>("fall_glitch_max_samples", fall.glitch_max_samples);
    if (fall_enabled) {
      checks.push_back(std::make_unique<FallDetectionCheck>(fall));
    }
    checks.push_back(std::make_unique<ImuFreshnessCheck>(
        imu_timeout, grace, started_at, declare_parameter<bool>("trip_on_imu_timeout", true)));
    const bool stuck_enabled = declare_parameter<bool>("trip_on_imu_stuck", true);
    checks.push_back(std::make_unique<ImuStuckCheck>(
        declare_parameter<int>("imu_stuck_samples", 50), stuck_enabled));

    // Motor, joint, CAN and battery checks. All are off by default.
    const bool temperature = declare_parameter<bool>("motor_temperature_enabled", false);
    const double max_temp = declare_parameter<double>("motor_max_temp_c", 80.0);
    const double reset_temp = declare_parameter<double>("motor_reset_temp_c", 70.0);
    const bool fault = declare_parameter<bool>("motor_fault_enabled", false);
    const bool torque = declare_parameter<bool>("motor_torque_enabled", false);
    const double max_torque = declare_parameter<double>("motor_max_torque_nm", 60.0);
    const int torque_samples = declare_parameter<int>("motor_torque_confirm_samples", 5);
    const bool feedback = declare_parameter<bool>("motor_feedback_enabled", false);
    const double feedback_timeout = declare_parameter<double>("motor_feedback_timeout_s", 0.25);
    const bool position = declare_parameter<bool>("joint_position_enabled", false);
    const double margin = declare_parameter<double>("joint_position_margin_rad", 0.05);
    const bool velocity = declare_parameter<bool>("joint_velocity_enabled", false);
    const double max_velocity = declare_parameter<double>("joint_max_velocity_rad_s", 8.0);
    const int velocity_samples = declare_parameter<int>("joint_velocity_confirm_samples", 3);
    const bool can = declare_parameter<bool>("can_link_enabled", false);
    const double can_timeout = declare_parameter<double>("can_timeout_s", 3.0);
    const bool battery = declare_parameter<bool>("battery_enabled", false);
    const double min_voltage = declare_parameter<double>("battery_min_voltage_v", 42.0);
    const double reset_voltage = declare_parameter<double>("battery_reset_voltage_v", 44.0);
    const int battery_samples = declare_parameter<int>("battery_confirm_samples", 10);
    const auto config_file = declare_parameter<std::string>("motor_config_file", "");

    const MotorConfig motors =
      torque || feedback || position ? loadMotorConfig(config_file) : MotorConfig{};
    if (temperature) {
      checks.push_back(std::make_unique<MotorTemperatureCheck>(max_temp, reset_temp));
    }
    if (fault) {
      checks.push_back(std::make_unique<MotorFaultCheck>());
    }
    if (torque) {
      checks.push_back(std::make_unique<MotorTorqueCheck>(
          max_torque, motors.max_torque_nm, torque_samples));
    }
    if (feedback) {
      checks.push_back(std::make_unique<MotorFeedbackCheck>(
          motors.joints, feedback_timeout, grace, started_at));
    }
    if (position) {
      checks.push_back(std::make_unique<JointPositionLimitCheck>(motors.position_limits, margin));
    }
    if (velocity) {
      checks.push_back(std::make_unique<JointVelocityLimitCheck>(max_velocity, velocity_samples));
    }
    if (can) {
      checks.push_back(std::make_unique<CanLinkCheck>(can_timeout, grace, started_at));
    }
    if (battery) {
      checks.push_back(std::make_unique<BatteryVoltageCheck>(
          min_voltage, reset_voltage, battery_samples));
    }
    uses_joints_ = torque || feedback || position || velocity;
    uses_motors_ = temperature || fault;
    uses_can_ = can;
    uses_battery_ = battery;
    supervisor_ = std::make_unique<SafetySupervisor>(std::move(checks));
  }

  // The motors: table of motor_control_hybrid's motors.yaml.
  static MotorConfig loadMotorConfig(std::string path)
  {
    if (path.empty()) {
      path = ament_index_cpp::get_package_share_directory("motor_control_hybrid") +
        "/config/motors.yaml";
    }
    const auto given = [](const YAML::Node& node) {return node && !node.IsNull();};
    const YAML::Node file = YAML::LoadFile(path);
    for (const auto& node_config : file) {
      const YAML::Node config = node_config.second;
      if (!config.IsMap() || !config["ros__parameters"]) {
        continue;
      }
      const YAML::Node motors = config["ros__parameters"]["motors"];
      if (!motors || !motors.IsMap() || motors.size() == 0) {
        continue;
      }
      MotorConfig out;
      for (const auto& item : motors) {
        const auto joint = item.first.as<std::string>();
        const YAML::Node motor = item.second;
        out.joints.push_back(joint);
        if (given(motor["max_torque_nm"])) {
          out.max_torque_nm[joint] = motor["max_torque_nm"].as<double>();
        }
        if (given(motor["min_position"]) && given(motor["max_position"])) {
          out.position_limits[joint] = {
            motor["min_position"].as<double>(), motor["max_position"].as<double>()};
        }
      }
      return out;
    }
    // Fail loudly: an enabled check with no joints would silently pass.
    throw std::invalid_argument("no motors table found in " + path);
  }

  void subscribeHardware()
  {
    // Only listen to streams that an enabled check uses.
    const auto joints = declare_parameter<std::string>("joint_states_topic", "/joint_states");
    const auto motors = declare_parameter<std::string>("motor_telemetry_topic", "/motor_telemetry");
    const auto can = declare_parameter<std::string>("can_timing_topic", "/can_timing");
    const auto battery = declare_parameter<std::string>("battery_topic", "/battery_state");
    if (uses_joints_) {
      joint_sub_ = create_subscription<JointState>(
        joints, 2, [this](JointState::ConstSharedPtr msg) {onJoints(*msg);});
    }
    if (uses_motors_) {
      motor_sub_ = create_subscription<String>(
        motors, 2, [this](String::ConstSharedPtr msg) {onMotorTelemetry(*msg);});
    }
    if (uses_can_) {
      can_sub_ = create_subscription<String>(
        can, 2, [this](String::ConstSharedPtr msg) {onCanTiming(*msg);});
    }
    if (uses_battery_) {
      battery_sub_ = create_subscription<BatteryState>(
        battery, 2, [this](BatteryState::ConstSharedPtr msg) {
          PowerObservation observation;
          observation.received_at = steadySeconds();
          observation.voltage_v = msg->voltage;
          observe(observation);
        });
    }
  }

  // ---------------------------------------------------------------- inputs
  template<typename Observation>
  void observe(const Observation& observation)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    supervisor_->observe(observation);
  }

  static std::int64_t stampNs(const builtin_interfaces::msg::Time& stamp)
  {
    return static_cast<std::int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
  }

  void onImu(const Imu& msg)
  {
    // Source age is in the publisher's ROS epoch, receipt age on the host's steady clock. Rejected
    // messages reach no check and do not renew freshness.
    const std::int64_t stamp = stampNs(msg.header.stamp);
    const double source_age = static_cast<double>(now().nanoseconds() - stamp) * 1e-9;
    const bool rejected = stamp <= 0 || msg.header.stamp.nanosec >= 1000000000u ||
      source_age < -imu_future_tolerance_s_ || source_age > imu_timeout_s_ ||
      (last_imu_stamp_ns_ && stamp <= *last_imu_stamp_ns_);

    ImuObservation observation;
    observation.received_at = steadySeconds();
    if (!rejected) {
      last_imu_stamp_ns_ = stamp;
      const auto& q = msg.orientation;
      const RollPitch attitude = quaternionToRollPitch(q.x, q.y, q.z, q.w);
      observation.source_age_s = std::max(0.0, source_age);
      observation.roll_rad = attitude.roll;
      observation.pitch_rad = attitude.pitch;
      // A covariance[0] of -1 means the field is not reported (REP 145).
      observation.valid = attitude.valid && !(msg.orientation_covariance[0] < 0.0);
      if (!(msg.angular_velocity_covariance[0] < 0.0)) {
        const auto& v = msg.angular_velocity;
        observation.angular_velocity = Vector3{v.x, v.y, v.z};
      }
      if (!(msg.linear_acceleration_covariance[0] < 0.0)) {
        const auto& a = msg.linear_acceleration;
        observation.linear_acceleration = Vector3{a.x, a.y, a.z};
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++counters_.imu_received;
    if (rejected) {
      ++counters_.imu_rejected_source;
      return;
    }
    if (!observation.valid) {
      ++counters_.imu_rejected_orientation;
    }
    supervisor_->observe(observation);
  }

  void onJoints(const JointState& msg)
  {
    const auto by_name = [&msg](const std::vector<double>& values) {
        NamedValues out;
        for (std::size_t i = 0; i < std::min(msg.name.size(), values.size()); ++i) {
          out[msg.name[i]] = values[i];
        }
        return out;
      };
    JointObservation observation;
    observation.received_at = steadySeconds();
    observation.positions = by_name(msg.position);
    observation.velocities = by_name(msg.velocity);
    observation.efforts = by_name(msg.effort);
    const std::int64_t stamp = stampNs(msg.header.stamp);
    if (stamp > 0) {
      observation.source_age_s =
        std::max(0.0, static_cast<double>(now().nanoseconds() - stamp) * 1e-9);
    }
    observe(observation);
  }

  void onMotorTelemetry(const String& msg)
  {
    // {"schema_version": 1, "motors": [{"joint_name": ..., "temperature_c": ..., ...}]}
    MotorObservation observation;
    observation.received_at = steadySeconds();
    try {
      const YAML::Node motors = YAML::Load(msg.data)["motors"];
      if (!motors || !motors.IsSequence()) {
        throw std::runtime_error("no motors list");
      }
      for (const auto& motor : motors) {
        const auto joint = motor["joint_name"].as<std::string>();
        const YAML::Node temperature = motor["temperature_c"];
        observation.temperatures_c[joint] = temperature ? jsonDouble(temperature) : std::nan("");
        if (motor["fault_bits"]) {
          observation.fault_bits[joint] = motor["fault_bits"].as<std::int64_t>();
        }
      }
    } catch (const std::exception& error) {
      RCLCPP_WARN_THROTTLE(get_logger(), throttle_clock_, 1000,
                           "ignoring bad motor telemetry: %s", error.what());
      return;
    }
    observe(observation);
  }

  void onCanTiming(const String& msg)
  {
    CanObservation observation;
    observation.received_at = steadySeconds();
    try {
      const YAML::Node payload = YAML::Load(msg.data);
      if (!payload.IsMap()) {
        throw std::runtime_error("not an object");
      }
      if (payload["interfaces"]) {
        for (const auto& item : payload["interfaces"]) {
          if (item.second["tx_errors"]) {
            observation.tx_errors += item.second["tx_errors"].as<std::int64_t>();
          }
        }
      }
      if (payload["transport_fault"]) {
        observation.transport_fault = payload["transport_fault"].as<bool>();
      }
    } catch (const std::exception& error) {
      RCLCPP_WARN_THROTTLE(get_logger(), throttle_clock_, 1000,
                           "ignoring bad CAN status: %s", error.what());
      return;
    }
    observe(observation);
  }

  // ---------------------------------------------------------------- outputs
  void evaluate()
  {
    bool tripped = false;
    bool latched = false;
    bool all_clear = false;
    std::string reason;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tripped = supervisor_->evaluate(steadySeconds());
      latched = supervisor_->latched();
      all_clear = !latched;
      for (const auto& result : supervisor_->results()) {
        all_clear = all_clear && result.healthy && !result.active;
      }
      if (tripped) {
        reason = supervisor_->reason();
      }
    }
    publishEstop();
    if (tripped) {
      announced_healthy_ = false;
      requestStatus();
      RCLCPP_FATAL(get_logger(), "SAFETY ESTOP LATCHED: %s", reason.c_str());
      return;
    }
    if (all_clear && !announced_healthy_) {
      requestStatus();  // Consumers need not wait a status period after start-up.
    }
    announced_healthy_ = all_clear;
  }

  // Publishes on change; after a failure the next evaluation tries again.
  void publishEstop()
  {
    Bool msg;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      msg.data = supervisor_->latched();
    }
    if (last_published_estop_ == msg.data) {
      return;
    }
    try {
      estop_pub_->publish(msg);
      last_published_estop_ = msg.data;
    } catch (const std::exception& error) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++counters_.estop_publish_failures;
      }
      RCLCPP_ERROR_THROTTLE(get_logger(), throttle_clock_, 5000,
                            "ESTOP publication failed, retrying: %s", error.what());
    }
  }

  void onReset(Trigger::Response& response)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      std::tie(response.success, response.message) = supervisor_->tryReset(steadySeconds());
    }
    if (response.success) {
      RCLCPP_WARN(get_logger(), "%s", response.message.c_str());
    } else {
      RCLCPP_ERROR(get_logger(), "%s", response.message.c_str());
    }
    publishEstop();
    requestStatus();
  }

  void requestStatus()
  {
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_requested_ = true;
    }
    status_wake_.notify_one();
  }

  void statusLoop()
  {
    std::unique_lock<std::mutex> lock(status_mutex_);
    while (!status_stop_) {
      status_wake_.wait_for(lock, status_period_, [this]() {
          return status_requested_ || status_stop_;
        });
      if (status_stop_) {
        return;
      }
      status_requested_ = false;
      lock.unlock();
      publishStatus();
      lock.lock();
    }
  }

  void publishStatus()
  {
    Snapshot snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      snapshot = counters_;
      snapshot.latched = supervisor_->latched();
      snapshot.reason = supervisor_->reason();
      snapshot.checks = supervisor_->results();
    }
    try {
      if (state_pub_) {
        String msg;
        msg.data = toJson(snapshot);
        state_pub_->publish(msg);
      } else {
        DiagnosticArray msg = toDiagnostics(snapshot);
        msg.header.stamp = now();
        status_pub_->publish(msg);
      }
    } catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Safety status publication failed: %s", error.what());
    }
  }

  std::mutex mutex_;  // supervisor_ and counters_
  std::unique_ptr<SafetySupervisor> supervisor_;
  Snapshot counters_;  // Only the counters are kept here.

  double imu_timeout_s_{0.25}, imu_future_tolerance_s_{0.01};
  bool uses_joints_{false}, uses_motors_{false}, uses_can_{false}, uses_battery_{false};
  // Executor thread only.
  std::optional<std::int64_t> last_imu_stamp_ns_;
  std::optional<bool> last_published_estop_;
  bool announced_healthy_{false};
  rclcpp::Clock throttle_clock_{RCL_STEADY_TIME};

  std::mutex status_mutex_;  // status_requested_ and status_stop_
  std::condition_variable status_wake_;
  bool status_requested_{false}, status_stop_{false};
  std::chrono::duration<double> status_period_{1.0};
  std::thread status_thread_;

  rclcpp::Publisher<Bool>::SharedPtr estop_pub_;
  rclcpp::Publisher<String>::SharedPtr state_pub_;
  rclcpp::Publisher<DiagnosticArray>::SharedPtr status_pub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<String>::SharedPtr motor_sub_, can_sub_;
  rclcpp::Subscription<BatteryState>::SharedPtr battery_sub_;
  rclcpp::Service<Trigger>::SharedPtr reset_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace humanoid_safety

int main(int argc, char** argv)
{
  // rclcpp's own handler shuts the context down first, and then nothing can be published. Take the
  // signals here instead; the mask is set before any other thread exists, so all inherit it.
  sigset_t signals;
  sigemptyset(&signals);
  sigaddset(&signals, SIGINT);
  sigaddset(&signals, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &signals, nullptr);
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);

  int exit_code = 0;
  try {
    auto node = std::make_shared<humanoid_safety::SafetyNode>();
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    std::atomic<bool> stop{false};
    std::thread waiter([&]() {
        const timespec period{0, 100000000};
        while (!stop && sigtimedwait(&signals, nullptr, &period) < 0) {
        }
        stop = true;
      });
    try {
      while (!stop && rclcpp::ok()) {
        executor.spin_once(std::chrono::milliseconds(100));  // The timer wakes it at 100 Hz.
      }
    } catch (const std::exception& error) {
      RCLCPP_FATAL(node->get_logger(), "%s", error.what());
      exit_code = 1;
    }
    stop = true;
    waiter.join();
    node->failClosed();
  } catch (const std::exception& error) {
    RCLCPP_FATAL(rclcpp::get_logger("safety_node"), "%s", error.what());
    exit_code = 1;
  }
  rclcpp::shutdown();
  return exit_code;
}
