#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#if __has_include(<tf2/exceptions.hpp>)
#include <tf2/exceptions.hpp>
#else
#include <tf2/exceptions.h>
#endif
#if __has_include(<tf2_ros/buffer.hpp>)
#include <tf2_ros/buffer.hpp>
#else
#include <tf2_ros/buffer.h>
#endif
#if __has_include(<tf2_ros/transform_broadcaster.hpp>)
#include <tf2_ros/transform_broadcaster.hpp>
#else
#include <tf2_ros/transform_broadcaster.h>
#endif
#if __has_include(<tf2_ros/transform_listener.hpp>)
#include <tf2_ros/transform_listener.hpp>
#else
#include <tf2_ros/transform_listener.h>
#endif

#include "humanoid_localization_cpp/vio_fusion.hpp"

namespace humanoid_localization_cpp
{
namespace
{

double stamp_seconds(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}

Mat4 pose_matrix(const geometry_msgs::msg::Pose & pose)
{
  return transform(
    quat_to_matrix({pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z}),
    {pose.position.x, pose.position.y, pose.position.z});
}

Mat4 transform_matrix(const geometry_msgs::msg::Transform & tf)
{
  return transform(
    quat_to_matrix({tf.rotation.w, tf.rotation.x, tf.rotation.y, tf.rotation.z}),
    {tf.translation.x, tf.translation.y, tf.translation.z});
}

}  // namespace

class VioLocalizerNode : public rclcpp::Node
{
public:
  VioLocalizerNode()
  : Node("vio_localizer"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    imu_topic_ = declare_parameter<std::string>("imu_topic", "/imu/data_raw");
    attitude_source_ = declare_parameter<std::string>("attitude_source", "imu");
    vo_topic_ = declare_parameter<std::string>("vo_topic", "/visual_slam/tracking/odometry");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/localization/odom");
    world_frame_ = declare_parameter<std::string>("world_frame", "world");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    rig_frame_ = declare_parameter<std::string>("rig_frame", "camera_link");
    publish_tf_ = declare_parameter<bool>("publish_tf", true);
    config_.initial_position = {
      declare_parameter<double>("initial_x", 0.0),
      declare_parameter<double>("initial_y", 0.0),
      declare_parameter<double>("initial_z", 0.0)};
    config_.initial_yaw = declare_parameter<double>("initial_yaw", 0.0);
    config_.max_speed_m_s = declare_parameter<double>("max_speed_m_s", 2.0);
    publish_rate_hz_ = declare_parameter<double>("publish_rate_hz", 50.0);
    tf_timeout_s_ = declare_parameter<double>("tf_timeout_s", 0.05);
    if (attitude_source_ != "imu" && attitude_source_ != "vo") {
      throw std::invalid_argument("attitude_source must be imu or vo");
    }
    vo_attitude_ = attitude_source_ == "vo";
    reset_fusion();

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(odom_topic_, 2);
    status_pub_ = create_publisher<std_msgs::msg::String>("/localization/status", 2);
    reset_service_ = create_service<std_srvs::srv::Trigger>(
      "/localization/reset",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
        reset_fusion();
        outcomes_.clear();
        tf_failures_ = 0;
        last_vo_stamp_.reset();
        last_imu_stamp_.reset();
        velocity_ = {0.0, 0.0, 0.0};
        velocity_sample_.reset();
        publish_status();
        response->success = true;
        response->message = "Localization reset";
      });
    if (!vo_attitude_) {
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, rclcpp::SensorDataQoS(),
        std::bind(&VioLocalizerNode::on_imu, this, std::placeholders::_1));
    }
    vo_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      vo_topic_, rclcpp::SensorDataQoS(),
      std::bind(&VioLocalizerNode::on_vo, this, std::placeholders::_1));
    publish_timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / publish_rate_hz_),
      std::bind(&VioLocalizerNode::publish, this));
    status_timer_ = create_wall_timer(
      std::chrono::seconds(1), std::bind(&VioLocalizerNode::publish_status, this));
    if (publish_tf_) {tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);}
  }

private:
  using Fusion = std::variant<VioFusion, VoAttitudeFusion>;

  void reset_fusion()
  {
    if (vo_attitude_) {fusion_.emplace<VoAttitudeFusion>(config_);} else {fusion_.emplace<VioFusion>(config_);}
  }

  bool initialized() const
  {
    return std::visit([](const auto & fusion) {return fusion.initialized();}, fusion_);
  }

  std::optional<Vec3> position() const
  {
    return std::visit([](const auto & fusion) {return fusion.position();}, fusion_);
  }

  std::optional<Mat3> orientation() const
  {
    return std::visit([](const auto & fusion) {return fusion.orientation();}, fusion_);
  }

  void on_imu(const sensor_msgs::msg::Imu::ConstSharedPtr msg)
  {
    if (msg->orientation_covariance[0] < 0.0) {return;}
    try {
      std::get<VioFusion>(fusion_).add_imu(
        stamp_seconds(msg->header.stamp),
        {msg->orientation.w, msg->orientation.x, msg->orientation.y, msg->orientation.z});
    } catch (const std::invalid_argument &) {
      return;
    }
    last_imu_stamp_ = msg->header.stamp;
  }

  void on_vo(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    geometry_msgs::msg::TransformStamped rig_tf;
    try {
      rig_tf = tf_buffer_.lookupTransform(
        base_frame_, rig_frame_, rclcpp::Time(msg->header.stamp),
        rclcpp::Duration::from_seconds(tf_timeout_s_));
    } catch (const tf2::TransformException & exception) {
      ++tf_failures_;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "VO TF lookup %s -> %s failed: %s",
        base_frame_.c_str(), rig_frame_.c_str(), exception.what());
      return;
    }
    const double stamp_s = stamp_seconds(msg->header.stamp);
    const Mat4 odom_from_rig = pose_matrix(msg->pose.pose);
    const Mat4 base_from_rig = transform_matrix(rig_tf.transform);
    const std::string outcome = std::visit(
      [&](auto & fusion) {return fusion.add_vo(stamp_s, odom_from_rig, base_from_rig);}, fusion_);
    ++outcomes_[outcome];
    last_vo_stamp_ = msg->header.stamp;
    const auto current_position = position();
    if (outcome == "accepted" && current_position) {
      if (velocity_sample_ && stamp_s > velocity_sample_->first) {
        velocity_ = (*current_position - velocity_sample_->second) / (stamp_s - velocity_sample_->first);
      }
      velocity_sample_ = std::make_pair(stamp_s, *current_position);
    } else if ((outcome == "restarted" || outcome == "initialized") && current_position) {
      velocity_sample_ = std::make_pair(stamp_s, *current_position);
      velocity_ = {0.0, 0.0, 0.0};
    }
  }

  void publish()
  {
    const auto current_orientation = orientation();
    const auto current_position = position();
    const auto & stamp = vo_attitude_ ? last_vo_stamp_ : last_imu_stamp_;
    if (!current_orientation || !initialized() || !current_position || !stamp) {return;}
    nav_msgs::msg::Odometry message;
    message.header.stamp = *stamp;
    message.header.frame_id = world_frame_;
    message.child_frame_id = base_frame_;
    message.pose.pose.position.x = (*current_position)[0];
    message.pose.pose.position.y = (*current_position)[1];
    message.pose.pose.position.z = (*current_position)[2];
    const QuaternionWxyz quaternion = matrix_to_quat(*current_orientation);
    message.pose.pose.orientation.w = quaternion[0];
    message.pose.pose.orientation.x = quaternion[1];
    message.pose.pose.orientation.y = quaternion[2];
    message.pose.pose.orientation.z = quaternion[3];
    message.twist.twist.linear.x = velocity_[0];
    message.twist.twist.linear.y = velocity_[1];
    message.twist.twist.linear.z = velocity_[2];
    odom_pub_->publish(message);

    if (!tf_broadcaster_) {return;}
    const Mat4 world_from_base = transform(*current_orientation, *current_position);
    std::optional<Mat4> odom_from_base;
    if (!odom_frame_.empty() && odom_frame_ != world_frame_) {
      try {
        const auto odom_tf = tf_buffer_.lookupTransform(odom_frame_, base_frame_, tf2::TimePointZero);
        odom_from_base = transform_matrix(odom_tf.transform);
      } catch (const tf2::TransformException &) {
        odom_from_base.reset();
      }
    }
    const VioTf selected = compute_vio_tf(
      world_from_base, odom_from_base, world_frame_, odom_frame_, base_frame_);
    geometry_msgs::msg::TransformStamped tf_message;
    tf_message.header.stamp = *stamp;
    tf_message.header.frame_id = selected.parent_frame;
    tf_message.child_frame_id = selected.child_frame;
    const Vec3 translation = translation_of(selected.transform);
    tf_message.transform.translation.x = translation[0];
    tf_message.transform.translation.y = translation[1];
    tf_message.transform.translation.z = translation[2];
    const QuaternionWxyz tf_quaternion = matrix_to_quat(rotation_of(selected.transform));
    tf_message.transform.rotation.w = tf_quaternion[0];
    tf_message.transform.rotation.x = tf_quaternion[1];
    tf_message.transform.rotation.y = tf_quaternion[2];
    tf_message.transform.rotation.z = tf_quaternion[3];
    tf_broadcaster_->sendTransform(tf_message);
  }

  std::string age_json(const std::optional<builtin_interfaces::msg::Time> & stamp) const
  {
    if (!stamp) {return "null";}
    const double age = (now() - rclcpp::Time(*stamp)).seconds();
    std::ostringstream output;
    output << std::fixed << std::setprecision(3) << age;
    return output.str();
  }

  void publish_status()
  {
    std::ostringstream output;
    output << "{\"initialized\":" << (initialized() ? "true" : "false") << ",\"vo_outcomes\":{";
    bool first = true;
    for (const auto & [name, count] : outcomes_) {
      if (!first) {output << ',';}
      first = false;
      output << '\"' << name << "\":" << count;
    }
    output << "},\"tf_failures\":" << tf_failures_
           << ",\"vo_age_s\":" << age_json(last_vo_stamp_)
           << ",\"imu_age_s\":" << age_json(last_imu_stamp_)
           << ",\"attitude_source\":\"" << attitude_source_ << "\",\"position\":";
    const auto current_position = position();
    if (!current_position) {
      output << "null";
    } else {
      output << std::fixed << std::setprecision(3) << '[' << (*current_position)[0] << ','
             << (*current_position)[1] << ',' << (*current_position)[2] << ']';
    }
    output << '}';
    std_msgs::msg::String message;
    message.data = output.str();
    status_pub_->publish(message);
  }

  FusionConfig config_;
  bool vo_attitude_{false};
  bool publish_tf_{true};
  double publish_rate_hz_{50.0};
  double tf_timeout_s_{0.05};
  std::string imu_topic_;
  std::string attitude_source_;
  std::string vo_topic_;
  std::string odom_topic_;
  std::string world_frame_;
  std::string odom_frame_;
  std::string base_frame_;
  std::string rig_frame_;
  Fusion fusion_{VioFusion{}};
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr vo_sub_;
  rclcpp::TimerBase::SharedPtr publish_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  std::unordered_map<std::string, std::size_t> outcomes_;
  std::size_t tf_failures_{0};
  std::optional<builtin_interfaces::msg::Time> last_vo_stamp_;
  std::optional<builtin_interfaces::msg::Time> last_imu_stamp_;
  Vec3 velocity_{0.0, 0.0, 0.0};
  std::optional<std::pair<double, Vec3>> velocity_sample_;
};

}  // namespace humanoid_localization_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<humanoid_localization_cpp::VioLocalizerNode>());
  rclcpp::shutdown();
  return 0;
}
