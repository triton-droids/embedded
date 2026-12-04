/**
 * @file head_state_node.cpp
 * @brief Publish the pan-tilt head joint states for TF until the head MCU reports them.
 *
 * Head interface (kept stable for the planned STS3215 head):
 *   /head/servo_target_rad  std_msgs/Float32   ROS -> MCU, yaw command (absolute rad)
 *   /head/tilt_target_rad   std_msgs/Float32   ROS -> MCU, pitch command (absolute rad)
 *   /head/joint_states      sensor_msgs/JointState  neck_yaw_joint, neck_pitch_joint
 *
 * The current head (PWM servo, no position feedback) cannot report its angles, so
 * this node publishes /head/joint_states from the latest commands: an open-loop
 * estimate, marked by an empty velocity/effort array. Firmware that reads servo
 * positions (STS3215) should publish /head/joint_states itself; then do not start
 * this node (robot.launch.py head_state_source:=mcu).
 *
 * Command angles are MCU command space. joint = sign * command + offset maps them
 * to the URDF joints (neck_yaw_joint +Z turns left, neck_pitch_joint +X tilts up);
 * verify both signs on hardware.
 */
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32.hpp>

namespace humanoid_vision {

class HeadStateNode : public rclcpp::Node {
public:
  HeadStateNode() : Node("head_state_node") {
    const auto yaw_topic = declare_parameter<std::string>("yaw_command_topic", "/head/servo_target_rad");
    const auto pitch_topic = declare_parameter<std::string>("pitch_command_topic", "/head/tilt_target_rad");
    const auto output = declare_parameter<std::string>("output_topic", "/head/joint_states");
    yaw_.name = declare_parameter<std::string>("yaw_joint", "neck_yaw_joint");
    pitch_.name = declare_parameter<std::string>("pitch_joint", "neck_pitch_joint");
    yaw_.sign = declare_parameter<double>("yaw_sign", 1.0);
    pitch_.sign = declare_parameter<double>("pitch_sign", 1.0);
    yaw_.offset = declare_parameter<double>("yaw_offset_rad", 0.0);
    pitch_.offset = declare_parameter<double>("pitch_offset_rad", 0.0);
    yaw_.command = declare_parameter<double>("initial_yaw_rad", 0.0);
    pitch_.command = declare_parameter<double>("initial_pitch_rad", 0.0);
    const double rate = declare_parameter<double>("publish_rate_hz", 50.0);
    for (const Axis *axis : {&yaw_, &pitch_}) {
      if (axis->name.empty() || (axis->sign != 1.0 && axis->sign != -1.0) ||
          !std::isfinite(axis->offset) || !std::isfinite(axis->command)) {
        throw std::invalid_argument("Joint names must be set, signs +/-1, offsets and initial angles finite");
      }
    }
    if (yaw_.name == pitch_.name || !std::isfinite(rate) || rate < 1.0 || rate > 200.0) {
      throw std::invalid_argument("Joint names must differ and publish_rate_hz must be in [1, 200]");
    }

    publisher_ = create_publisher<sensor_msgs::msg::JointState>(output, rclcpp::QoS(2));
    yaw_sub_ = create_subscription<std_msgs::msg::Float32>(yaw_topic, rclcpp::QoS(2),
        [this](std_msgs::msg::Float32::ConstSharedPtr msg) { update(yaw_, msg->data); });
    pitch_sub_ = create_subscription<std_msgs::msg::Float32>(pitch_topic, rclcpp::QoS(2),
        [this](std_msgs::msg::Float32::ConstSharedPtr msg) { update(pitch_, msg->data); });
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate), [this]() { publish(); });
    RCLCPP_INFO(get_logger(),
        "Head joint states from COMMANDS (open-loop, not measured): %s -> %s, %s -> %s, on %s",
        yaw_topic.c_str(), yaw_.name.c_str(), pitch_topic.c_str(), pitch_.name.c_str(), output.c_str());
  }

private:
  struct Axis {
    std::string name;
    double sign = 1.0, offset = 0.0, command = 0.0;
  };

  void update(Axis &axis, float value) {
    if (std::isfinite(value)) axis.command = value;
  }

  void publish() {
    sensor_msgs::msg::JointState msg;
    msg.header.stamp = now();
    msg.name = {yaw_.name, pitch_.name};
    msg.position = {yaw_.sign * yaw_.command + yaw_.offset,
                    pitch_.sign * pitch_.command + pitch_.offset};
    publisher_->publish(msg);
  }

  Axis yaw_, pitch_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr publisher_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr yaw_sub_, pitch_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace humanoid_vision

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<humanoid_vision::HeadStateNode>());
  rclcpp::shutdown();
  return 0;
}
