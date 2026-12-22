#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#if __has_include(<tf2_ros/transform_broadcaster.hpp>)
#include <tf2_ros/transform_broadcaster.hpp>
#else
#include <tf2_ros/transform_broadcaster.h>
#endif

#include "humanoid_localization_cpp/leg_odometry.hpp"

namespace humanoid_localization_cpp
{
namespace
{

std::int64_t stamp_ns(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<std::int64_t>(stamp.sec) * 1'000'000'000LL + stamp.nanosec;
}

Mat3 rpy_matrix(double roll, double pitch, double yaw)
{
  const double cr = std::cos(roll);
  const double sr = std::sin(roll);
  const double cp = std::cos(pitch);
  const double sp = std::sin(pitch);
  const double cy = std::cos(yaw);
  const double sy = std::sin(yaw);
  Mat3 rx;
  rx.data = {1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr};
  Mat3 ry;
  ry.data = {cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp};
  Mat3 rz;
  rz.data = {cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0};
  return rz * ry * rx;
}

geometry_msgs::msg::TransformStamped make_transform(
  const Mat4 & matrix, const std::string & parent, const std::string & child,
  const builtin_interfaces::msg::Time & stamp)
{
  geometry_msgs::msg::TransformStamped message;
  message.header.stamp = stamp;
  message.header.frame_id = parent;
  message.child_frame_id = child;
  const Vec3 translation = translation_of(matrix);
  message.transform.translation.x = translation[0];
  message.transform.translation.y = translation[1];
  message.transform.translation.z = translation[2];
  const QuaternionXyzw quaternion = matrix_to_quat_xyzw(rotation_of(matrix));
  message.transform.rotation.x = quaternion[0];
  message.transform.rotation.y = quaternion[1];
  message.transform.rotation.z = quaternion[2];
  message.transform.rotation.w = quaternion[3];
  return message;
}

}  // namespace

class LegOdometryNode : public rclcpp::Node
{
public:
  LegOdometryNode()
  : Node("leg_odometry")
  {
    const std::string default_urdf =
      ament_index_cpp::get_package_share_directory("humanoid_leg_description") +
      "/urdf/human_offset_corrected.urdf";
    const std::string urdf_param = declare_parameter<std::string>("urdf_path", "");
    const std::string urdf_path = urdf_param.empty() ? default_urdf : urdf_param;
    const std::string forward_axis =
      declare_parameter<std::string>("base_forward_axis", "positive_y");
    const std::vector<double> imu_rpy =
      declare_parameter<std::vector<double>>("imu_to_body_rpy", {0.0, 0.0, 0.0});
    if (imu_rpy.size() != 3U) {throw std::invalid_argument("imu_to_body_rpy must contain 3 values");}
    const double margin = declare_parameter<double>("switch_margin_m", 0.01);
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    footprint_frame_ = declare_parameter<std::string>("base_footprint_frame", "base_footprint");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    const double publish_rate_hz = declare_parameter<double>("publish_rate_hz", 50.0);
    imu_timeout_s_ = declare_parameter<double>("imu_timeout_s", 0.1);
    const std::string odom_topic = declare_parameter<std::string>("odom_topic", "/odom");
    const std::string imu_topic = declare_parameter<std::string>("imu_topic", "/imu/data_raw");
    const std::string joints_topic =
      declare_parameter<std::string>("joint_states_topic", "/joint_states");
    const std::string stance_topic =
      declare_parameter<std::string>("stance_topic", "/walk/stance");

    robot_ = std::make_unique<UrdfLegKinematics>(urdf_path);
    odometry_ = std::make_unique<LegOdometry>(
      *robot_, forward_axis, rpy_matrix(imu_rpy[0], imu_rpy[1], imu_rpy[2]), margin);
    joint_positions_.resize(robot_->joint_names().size());
    joint_indices_.resize(robot_->joint_names().size());
    period_ns_ = static_cast<std::int64_t>(1e9 / publish_rate_hz);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    if (!odom_topic.empty()) {
      odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(odom_topic, rclcpp::QoS(10).reliable());
    }
    status_pub_ = create_publisher<std_msgs::msg::String>("/leg_odometry/status", 2);
    const rclcpp::QoS sensor_qos = rclcpp::QoS(5).best_effort();
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, sensor_qos, std::bind(&LegOdometryNode::on_imu, this, std::placeholders::_1));
    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      joints_topic, sensor_qos,
      std::bind(&LegOdometryNode::on_joints, this, std::placeholders::_1));
    if (!stance_topic.empty()) {
      stance_sub_ = create_subscription<std_msgs::msg::String>(
        stance_topic, rclcpp::QoS(1).reliable().transient_local(),
        std::bind(&LegOdometryNode::on_stance, this, std::placeholders::_1));
    }
    status_timer_ = create_wall_timer(
      std::chrono::seconds(1), std::bind(&LegOdometryNode::publish_status, this));
    RCLCPP_INFO(
      get_logger(), "Leg odometry: %s attitude + %s kinematics -> %s -> %s -> %s at %.0f Hz",
      imu_topic.c_str(), joints_topic.c_str(), odom_frame_.c_str(), footprint_frame_.c_str(),
      base_frame_.c_str(), publish_rate_hz);
  }

private:
  struct ImuSample
  {
    QuaternionXyzw quaternion;
    std::int64_t stamp_ns;
  };

  void on_imu(const sensor_msgs::msg::Imu::ConstSharedPtr message)
  {
    if (message->orientation_covariance[0] < 0.0) {return;}
    imu_ = ImuSample{
      {message->orientation.x, message->orientation.y, message->orientation.z,
        message->orientation.w}, stamp_ns(message->header.stamp)};
  }

  void on_stance(const std_msgs::msg::String::ConstSharedPtr message)
  {
    if (message->data == kFeet[0] || message->data == kFeet[1]) {stance_ = message->data;}
  }

  bool update_joint_cache(const sensor_msgs::msg::JointState & message)
  {
    if (message.name == cached_names_) {return true;}
    std::unordered_map<std::string, std::size_t> index;
    index.reserve(message.name.size());
    for (std::size_t i = 0; i < message.name.size(); ++i) {index.emplace(message.name[i], i);}
    for (std::size_t i = 0; i < robot_->joint_names().size(); ++i) {
      const auto found = index.find(robot_->joint_names()[i]);
      if (found == index.end()) {return false;}
      joint_indices_[i] = found->second;
    }
    cached_names_ = message.name;
    return true;
  }

  void on_joints(const sensor_msgs::msg::JointState::ConstSharedPtr message)
  {
    const std::int64_t current_ns = stamp_ns(message->header.stamp);
    if (last_ns_ && current_ns - *last_ns_ < period_ns_) {return;}
    if (!imu_) {
      ++skipped_no_imu_;
      return;
    }
    if (std::llabs(current_ns - imu_->stamp_ns) > static_cast<std::int64_t>(imu_timeout_s_ * 1e9)) {
      ++skipped_stale_imu_;
      return;
    }
    if (!update_joint_cache(*message)) {
      ++skipped_missing_joints_;
      return;
    }
    for (std::size_t i = 0; i < joint_indices_.size(); ++i) {
      if (joint_indices_[i] >= message->position.size()) {
        ++skipped_missing_joints_;
        return;
      }
      joint_positions_[i] = message->position[joint_indices_[i]];
    }
    OdometryEstimate estimate;
    try {
      estimate = odometry_->update(joint_positions_, imu_->quaternion, stance_);
    } catch (const std::invalid_argument & exception) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Leg odometry update failed: %s", exception.what());
      return;
    }
    last_ns_ = current_ns;
    tf_broadcaster_->sendTransform({
      make_transform(
        estimate.odom_from_footprint, odom_frame_, footprint_frame_, message->header.stamp),
      make_transform(
        estimate.footprint_from_base, footprint_frame_, base_frame_, message->header.stamp)});
    update_velocity(current_ns, estimate.odom_from_footprint);
    if (odom_pub_) {odom_pub_->publish(make_odometry(estimate, message->header.stamp));}
  }

  void update_velocity(std::int64_t current_ns, const Mat4 & odom_from_footprint)
  {
    if (!last_pose_) {
      last_pose_ = std::make_pair(current_ns, odom_from_footprint);
      return;
    }
    const double dt = static_cast<double>(current_ns - last_pose_->first) * 1e-9;
    if (dt < 0.2) {return;}
    const Mat3 rotation = rotation_of(odom_from_footprint);
    const Vec3 linear = transpose(rotation) *
      ((translation_of(odom_from_footprint) - translation_of(last_pose_->second)) / dt);
    const double yaw = std::remainder(
      std::atan2(odom_from_footprint(1, 0), odom_from_footprint(0, 0)) -
      std::atan2(last_pose_->second(1, 0), last_pose_->second(0, 0)), 2.0 * M_PI);
    velocity_linear_ = 0.5 * velocity_linear_ + 0.5 * linear;
    velocity_angular_ = 0.5 * velocity_angular_ + 0.5 * yaw / dt;
    last_pose_ = std::make_pair(current_ns, odom_from_footprint);
  }

  nav_msgs::msg::Odometry make_odometry(
    const OdometryEstimate & estimate, const builtin_interfaces::msg::Time & stamp) const
  {
    nav_msgs::msg::Odometry message;
    message.header.stamp = stamp;
    message.header.frame_id = odom_frame_;
    message.child_frame_id = footprint_frame_;
    message.pose.pose.position.x = estimate.odom_from_footprint(0, 3);
    message.pose.pose.position.y = estimate.odom_from_footprint(1, 3);
    const QuaternionXyzw quaternion = matrix_to_quat_xyzw(rotation_of(estimate.odom_from_footprint));
    message.pose.pose.orientation.x = quaternion[0];
    message.pose.pose.orientation.y = quaternion[1];
    message.pose.pose.orientation.z = quaternion[2];
    message.pose.pose.orientation.w = quaternion[3];
    message.twist.twist.linear.x = velocity_linear_[0];
    message.twist.twist.linear.y = velocity_linear_[1];
    message.twist.twist.angular.z = velocity_angular_;
    message.pose.covariance[0] = message.pose.covariance[7] = 0.02 * 0.02;
    const double yaw_sigma = 2.0 * M_PI / 180.0;
    message.pose.covariance[35] = yaw_sigma * yaw_sigma;
    return message;
  }

  void publish_status()
  {
    std::ostringstream output;
    output << "{\"stance\":";
    if (odometry_->stance()) {output << '\"' << *odometry_->stance() << '\"';} else {output << "null";}
    output << ",\"stance_switches\":" << odometry_->switches()
           << ",\"stance_source\":\"" << (stance_ ? "walk_controller" : "lower_foot")
           << "\",\"skipped\":{\"no_imu\":" << skipped_no_imu_
           << ",\"stale_imu\":" << skipped_stale_imu_
           << ",\"missing_joints\":" << skipped_missing_joints_ << "}}";
    std_msgs::msg::String message;
    message.data = output.str();
    status_pub_->publish(message);
  }

  std::string odom_frame_;
  std::string footprint_frame_;
  std::string base_frame_;
  double imu_timeout_s_{0.1};
  std::int64_t period_ns_{20'000'000};
  std::unique_ptr<UrdfLegKinematics> robot_;
  std::unique_ptr<LegOdometry> odometry_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr stance_sub_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  std::optional<ImuSample> imu_;
  std::optional<std::string> stance_;
  std::optional<std::int64_t> last_ns_;
  std::optional<std::pair<std::int64_t, Mat4>> last_pose_;
  Vec3 velocity_linear_{0.0, 0.0, 0.0};
  double velocity_angular_{0.0};
  std::vector<std::string> cached_names_;
  std::vector<std::size_t> joint_indices_;
  std::vector<double> joint_positions_;
  std::size_t skipped_no_imu_{0};
  std::size_t skipped_stale_imu_{0};
  std::size_t skipped_missing_joints_{0};
};

}  // namespace humanoid_localization_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<humanoid_localization_cpp::LegOdometryNode>());
  rclcpp::shutdown();
  return 0;
}
