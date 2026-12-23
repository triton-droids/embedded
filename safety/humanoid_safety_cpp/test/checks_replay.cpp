// Runs the C++ checks on the observations test_parity.py writes to stdin, one per line, and prints
// the supervisor's state after each evaluation or reset.
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "humanoid_safety_cpp/checks.hpp"

using namespace humanoid_safety;  // NOLINT

namespace
{

double value(std::istringstream& in)
{
  std::string token;
  in >> token;
  return std::stod(token);  // Reads nan and inf, unlike operator>>.
}

NamedValues values(std::istringstream& in)
{
  NamedValues out;
  int count = 0;
  in >> count;
  for (int i = 0; i < count; ++i) {
    std::string name;
    in >> name;
    out[name] = value(in);
  }
  return out;
}

void print(const SafetySupervisor& s)
{
  std::cout << "latched=" << s.latched() << "|" << s.reason();
  for (const auto& r : s.results()) {
    std::cout << "|" << r.name << "," << r.active << r.healthy << r.clearable << "," << r.reason;
  }
  std::cout << "\n";
}

}  // namespace

int main()
{
  std::vector<std::unique_ptr<SafetyCheck>> checks;
  checks.push_back(std::make_unique<FallDetectionCheck>(FallParams{}));
  checks.push_back(std::make_unique<ImuFreshnessCheck>(0.3, 3.0, 0.0, true));
  checks.push_back(std::make_unique<ImuStuckCheck>(8, true));
  checks.push_back(std::make_unique<MotorTemperatureCheck>(80.0, 70.0));
  checks.push_back(std::make_unique<MotorFaultCheck>());
  checks.push_back(std::make_unique<MotorTorqueCheck>(60.0, NamedValues{{"b", -20.0}}, 5));
  checks.push_back(std::make_unique<MotorFeedbackCheck>(
      std::vector<std::string>{"c", "a", "b"}, 0.25, 3.0, 0.0));
  checks.push_back(std::make_unique<JointPositionLimitCheck>(
      JointPositionLimitCheck::Limits{{"a", {-1.0, 1.0}}, {"b", {0.0, 2.0}}}, 0.05));
  checks.push_back(std::make_unique<JointVelocityLimitCheck>(8.0, 3));
  checks.push_back(std::make_unique<CanLinkCheck>(3.0, 3.0, 0.0));
  checks.push_back(std::make_unique<BatteryVoltageCheck>(42.0, 44.0, 10));
  SafetySupervisor supervisor(std::move(checks));

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string kind;
    in >> kind;
    const double t = value(in);
    if (kind == "imu") {
      ImuObservation o;
      o.received_at = t;
      o.source_age_s = value(in);
      const double x = value(in), y = value(in), z = value(in), w = value(in);
      const RollPitch attitude = quaternionToRollPitch(x, y, z, w);
      o.roll_rad = attitude.roll;
      o.pitch_rad = attitude.pitch;
      o.valid = attitude.valid;
      if (value(in) != 0.0) {
        const double gx = value(in), gy = value(in), gz = value(in);
        o.angular_velocity = Vector3{gx, gy, gz};
      }
      supervisor.observe(o);
    } else if (kind == "joints") {
      JointObservation o;
      o.received_at = t;
      o.source_age_s = value(in);
      o.positions = values(in);
      o.velocities = values(in);
      o.efforts = values(in);
      supervisor.observe(o);
    } else if (kind == "motors") {
      MotorObservation o;
      o.received_at = t;
      o.temperatures_c = values(in);
      for (const auto& [name, bits] : values(in)) {
        o.fault_bits[name] = static_cast<std::int64_t>(bits);
      }
      supervisor.observe(o);
    } else if (kind == "can") {
      CanObservation o;
      o.received_at = t;
      o.transport_fault = value(in) != 0.0;
      o.tx_errors = static_cast<std::int64_t>(value(in));
      supervisor.observe(o);
    } else if (kind == "power") {
      PowerObservation o;
      o.received_at = t;
      o.voltage_v = value(in);
      supervisor.observe(o);
    } else if (kind == "eval") {
      std::cout << supervisor.evaluate(t) << " ";
      print(supervisor);
    } else if (kind == "reset") {
      const auto [ok, message] = supervisor.tryReset(t);
      std::cout << ok << message << " ";
      print(supervisor);
    } else {
      std::cerr << "unknown line: " << line << "\n";
      return 1;
    }
  }
  return 0;
}
