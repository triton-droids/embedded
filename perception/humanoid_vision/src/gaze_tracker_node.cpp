/**
 * @file gaze_tracker_node.cpp
 * @brief Platform-independent 2-axis visual gaze tracker publishing platform_interfaces/GazeTarget.
 *
 * Replaces platform-coupled servo commands (/head/servo_target_rad) in the generic
 * perception layer with REP-103 torso-relative gaze angles:
 *   - gaze_yaw_rad:   +Z CCW (+ left, - right)
 *   - gaze_pitch_rad: +Y right-hand rule (+ look down, - look up)
 *
 * Every published GazeTarget carries header.stamp and an absolute valid_until
 * deadline so downstream platform adapters (Triton STS3215 adapter or Booster
 * RotateHead adapter) fail closed when detections or fallback sweeps go stale.
 *
 * Unlike legacy track_node, this node has NO STS3215 mechanical envelope limits,
 * NO servo polarity parameters, and NO MCU watchdog assumptions.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <platform_interfaces/msg/gaze_target.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/float32.hpp>

namespace humanoid_vision {

class GazeTrackerNode : public rclcpp::Node {
public:
  GazeTrackerNode() : Node("gaze_tracker_node") {
    kp_yaw_ = declare_parameter<double>("kp_yaw", 1.0);
    kp_pitch_ = declare_parameter<double>("kp_pitch", 1.0);
    deadband_px_ = declare_parameter<double>("deadband_px", 8.0);
    yaw_min_ = declare_parameter<double>("yaw_min_rad", -1.65);
    yaw_max_ = declare_parameter<double>("yaw_max_rad", 1.65);
    pitch_min_ = declare_parameter<double>("pitch_min_rad", -0.75);
    pitch_max_ = declare_parameter<double>("pitch_max_rad", 1.00);
    yaw_ = declare_parameter<double>("initial_yaw_rad", 0.0);
    pitch_ = declare_parameter<double>("initial_pitch_rad", 0.0);
    max_yaw_speed_ = declare_parameter<double>("max_yaw_speed_rad_s", 1.2);
    max_yaw_accel_ = declare_parameter<double>("max_yaw_accel_rad_s2", 3.0);
    max_pitch_speed_ = declare_parameter<double>("max_pitch_speed_rad_s", 0.6);
    max_pitch_accel_ = declare_parameter<double>("max_pitch_accel_rad_s2", 1.5);
    target_timeout_s_ = declare_parameter<double>("target_timeout_s", 0.35);
    fallback_timeout_s_ = declare_parameter<double>("fallback_timeout_s", 0.30);
    imu_timeout_s_ = declare_parameter<double>("imu_timeout_s", 0.15);
    command_lifetime_s_ = declare_parameter<double>("command_lifetime_s", 0.25);
    vor_yaw_gain_ = declare_parameter<double>("vor_yaw_gain", 0.8);
    vor_pitch_gain_ = declare_parameter<double>("vor_pitch_gain", 0.25);
    // >= 0: aim at the head angle commanded this long before the image stamp plus the image
    // error, so the head's motion since that image is not corrected twice. The value covers
    // the head's own lag and the camera's delay before the stamp. < 0: off, the error alone
    // sets the speed.
    delay_compensation_s_ = declare_parameter<double>("delay_compensation_s", -1.0);
    allow_off_image_ = declare_parameter<bool>("allow_off_image", true);
    enable_pitch_ = declare_parameter<bool>("enable_pitch", true);
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");

    const double rate = declare_parameter<double>("control_rate_hz", 50.0);
    const std::string target_topic =
        declare_parameter<std::string>("target_topic", "/ball_chase/head_target");
    const std::string info_topic =
        declare_parameter<std::string>("camera_info_topic", "/camera/camera/color/camera_info");
    const std::string gaze_topic =
        declare_parameter<std::string>("gaze_topic", "/platform/gaze_target");
    const std::string fallback_topic =
        declare_parameter<std::string>("fallback_yaw_topic", "/task_bt/head_yaw_rad");
    const std::string imu_topic =
        declare_parameter<std::string>("imu_topic", "/imu/data");

    for (double v : {kp_yaw_, kp_pitch_, deadband_px_, yaw_min_, yaw_max_,
                     pitch_min_, pitch_max_, yaw_, pitch_,
                     max_yaw_speed_, max_yaw_accel_, max_pitch_speed_, max_pitch_accel_,
                     target_timeout_s_, fallback_timeout_s_, imu_timeout_s_,
                     command_lifetime_s_, vor_yaw_gain_, vor_pitch_gain_,
                     delay_compensation_s_, rate}) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument("Non-finite gaze_tracker_node parameter");
      }
    }
    if (kp_yaw_ < 0.0 || kp_pitch_ < 0.0 || deadband_px_ < 0.0 ||
        yaw_min_ >= yaw_max_ || pitch_min_ >= pitch_max_ ||
        yaw_ < yaw_min_ || yaw_ > yaw_max_ || pitch_ < pitch_min_ || pitch_ > pitch_max_ ||
        max_yaw_speed_ <= 0.0 || max_yaw_accel_ <= 0.0 ||
        max_pitch_speed_ <= 0.0 || max_pitch_accel_ <= 0.0 ||
        target_timeout_s_ <= 0.0 || fallback_timeout_s_ <= 0.0 ||
        imu_timeout_s_ <= 0.0 || command_lifetime_s_ <= 0.0 ||
        vor_yaw_gain_ < 0.0 || vor_yaw_gain_ > 1.5 ||
        vor_pitch_gain_ < 0.0 || vor_pitch_gain_ > 1.5 ||
        rate < 10.0 || rate > 200.0) {
      throw std::invalid_argument("Invalid gaze_tracker_node parameter bounds");
    }

    gaze_pub_ = create_publisher<platform_interfaces::msg::GazeTarget>(
        gaze_topic, rclcpp::QoS(2).reliable().durability_volatile());
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        info_topic, rclcpp::SensorDataQoS().keep_last(2),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) { camera_info_ = msg; });
    target_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
        target_topic, rclcpp::SensorDataQoS().keep_last(2),
        [this](geometry_msgs::msg::PointStamped::ConstSharedPtr msg) { receive_target(*msg); });
    if (!fallback_topic.empty()) {
      fallback_sub_ = create_subscription<std_msgs::msg::Float32>(
          fallback_topic, rclcpp::QoS(2),
          [this](std_msgs::msg::Float32::ConstSharedPtr msg) {
            if (!std::isfinite(msg->data)) return;
            fallback_yaw_ = std::clamp(static_cast<double>(msg->data), yaw_min_, yaw_max_);
            fallback_at_ = now();
            fallback_seen_ = true;
          });
    }
    if (vor_yaw_gain_ > 0.0 || vor_pitch_gain_ > 0.0) {
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
          imu_topic, rclcpp::SensorDataQoS().keep_last(2),
          [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) { receive_imu(*msg); });
    }

    last_tick_ = received_at_ = fallback_at_ = imu_at_ = now();
    timer_ = rclcpp::create_timer(
        this, get_clock(), rclcpp::Duration::from_seconds(1.0 / rate),
        [this]() { tick(); });

    RCLCPP_INFO(
        get_logger(),
        "GazeTrackerNode ready -> %s (REP-103 +yaw left, +pitch down; target=%s, fallback=%s)",
        gaze_topic.c_str(), target_topic.c_str(), fallback_topic.c_str());
  }

private:
  bool fresh_stamp(const builtin_interfaces::msg::Time &stamp) {
    if (stamp.sec == 0 && stamp.nanosec == 0) return false;
    const double age = (now() - rclcpp::Time(stamp, get_clock()->get_clock_type())).seconds();
    return age >= -0.05 && age <= target_timeout_s_;
  }

  void invalidate() {
    target_valid_ = false;
    yaw_speed_ = 0.0;
    pitch_speed_ = 0.0;
  }

  void receive_imu(const sensor_msgs::msg::Imu &msg) {
    if (!std::isfinite(msg.angular_velocity.x) ||
        !std::isfinite(msg.angular_velocity.y) ||
        !std::isfinite(msg.angular_velocity.z)) {
      imu_valid_ = false;
      imu_wx_ = imu_wy_ = imu_wz_ = 0.0;
      return;
    }
    imu_wx_ = msg.angular_velocity.x;
    imu_wy_ = msg.angular_velocity.y;
    imu_wz_ = msg.angular_velocity.z;
    imu_at_ = now();
    imu_valid_ = true;
  }

  void receive_target(const geometry_msgs::msg::PointStamped &msg) {
    if (!camera_info_ || !fresh_stamp(msg.header.stamp) ||
        msg.header.frame_id.empty() ||
        msg.header.frame_id != camera_info_->header.frame_id) {
      invalidate();
      return;
    }
    const auto &info = *camera_info_;
    if (info.width == 0 || info.height == 0 ||
        !std::isfinite(msg.point.x) || !std::isfinite(msg.point.y)) {
      invalidate();
      return;
    }
    if (!allow_off_image_ &&
        (msg.point.x < 0.0 || msg.point.y < 0.0 ||
         msg.point.x >= info.width || msg.point.y >= info.height)) {
      invalidate();
      return;
    }
    const double fx = info.k[0], cx = info.k[2];
    const double fy = info.k[4], cy = info.k[5];
    if (!std::isfinite(fx) || fx <= 0.0 || !std::isfinite(cx) ||
        !std::isfinite(fy) || fy <= 0.0 || !std::isfinite(cy)) {
      invalidate();
      return;
    }
    const double u_center = 0.5 * static_cast<double>(info.width);
    const double v_center = 0.5 * static_cast<double>(info.height);
    // Optical frame: +u is right -> target right of center needs -yaw (turn right).
    // Optical frame: +v is down  -> target below center needs +pitch (look down, REP-103 +Y).
    yaw_err_ = std::abs(msg.point.x - u_center) <= deadband_px_ ? 0.0 :
        -(std::atan2(msg.point.x - cx, fx) - std::atan2(u_center - cx, fx));
    pitch_err_ = std::abs(msg.point.y - v_center) <= deadband_px_ ? 0.0 :
        (std::atan2(msg.point.y - cy, fy) - std::atan2(v_center - cy, fy));
    target_stamp_ = msg.header.stamp;
    if (delay_compensation_s_ >= 0.0) {
      const Pose seen = pose_at(
          rclcpp::Time(msg.header.stamp, get_clock()->get_clock_type()) -
          rclcpp::Duration::from_seconds(delay_compensation_s_));
      yaw_goal_ = std::clamp(seen.yaw + yaw_err_, yaw_min_, yaw_max_);
      pitch_goal_ = std::clamp(seen.pitch + pitch_err_, pitch_min_, pitch_max_);
    }
    received_at_ = now();
    target_valid_ = true;
  }

  struct Pose {
    rclcpp::Time at;
    double yaw, pitch;
  };

  // The angles commanded at time t (the oldest kept, or the present ones, outside the history).
  Pose pose_at(const rclcpp::Time &t) const {
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
      if (it->at <= t) return *it;
    }
    return history_.empty() ? Pose{t, yaw_, pitch_} : history_.front();
  }

  void remember(const rclcpp::Time &t) {
    if (delay_compensation_s_ < 0.0) return;
    if (!history_.empty() && t < history_.back().at) history_.clear();  // the clock went back
    history_.push_back({t, yaw_, pitch_});
    const double keep = target_timeout_s_ + delay_compensation_s_ + 0.5;
    while ((t - history_.front().at).seconds() > keep) history_.pop_front();
  }

  static double slew_to_target(double current, double target, double max_speed, double max_accel) {
    const double rem = target - current;
    if (std::abs(rem) < 1e-4) return 0.0;
    const double stop_v = std::sqrt(2.0 * max_accel * std::abs(rem));
    return std::clamp(std::copysign(std::min(stop_v, max_speed), rem), -max_speed, max_speed);
  }

  void tick() {
    const rclcpp::Time current = now();
    const double dt = (current - last_tick_).seconds();
    last_tick_ = current;
    remember(current);
    const bool stalled = dt <= 0.0 || dt > target_timeout_s_;
    const bool target_fresh = target_valid_ && !stalled &&
        (current - received_at_).seconds() <= target_timeout_s_ && fresh_stamp(target_stamp_);
    const bool fallback_fresh = !target_fresh && !stalled && fallback_seen_ &&
        (current - fallback_at_).seconds() <= fallback_timeout_s_;

    if (!target_fresh && !fallback_fresh) {
      target_valid_ = false;
      yaw_speed_ = 0.0;
      pitch_speed_ = 0.0;
      return;
    }

    double wanted_yaw_v = 0.0;
    double wanted_pitch_v = 0.0;
    if (target_fresh) {
      double vor_yaw = 0.0;
      double vor_pitch = 0.0;
      if (imu_valid_) {
        const double imu_age = (current - imu_at_).seconds();
        if (imu_age >= -0.05 && imu_age <= imu_timeout_s_) {
          // REP-103 body rates: +wz turns body left -> counter with -yaw rate.
          // +wy pitches body down -> project onto yawed +Y pitch axis:
          // R_z(yaw) * [0, 1, 0]^T = [-sin(yaw), cos(yaw), 0]^T.
          vor_yaw = -vor_yaw_gain_ * imu_wz_;
          const double pitch_body_rate = -imu_wx_ * std::sin(yaw_) + imu_wy_ * std::cos(yaw_);
          vor_pitch = -vor_pitch_gain_ * pitch_body_rate;
        } else {
          imu_valid_ = false;
        }
      }
      const bool compensate = delay_compensation_s_ >= 0.0;
      const double yaw_err = compensate ? yaw_goal_ - yaw_ : yaw_err_;
      const double pitch_err = compensate ? pitch_goal_ - pitch_ : pitch_err_;
      wanted_yaw_v = std::clamp(kp_yaw_ * yaw_err + vor_yaw, -max_yaw_speed_, max_yaw_speed_);
      if (enable_pitch_) {
        wanted_pitch_v = std::clamp(
            kp_pitch_ * pitch_err + vor_pitch, -max_pitch_speed_, max_pitch_speed_);
      }
    } else {
      wanted_yaw_v = slew_to_target(yaw_, fallback_yaw_, max_yaw_speed_, max_yaw_accel_);
      if (enable_pitch_) {
        wanted_pitch_v = slew_to_target(pitch_, 0.0, max_pitch_speed_, max_pitch_accel_);
      }
    }

    const double yaw_step = max_yaw_accel_ * dt;
    yaw_speed_ += std::clamp(wanted_yaw_v - yaw_speed_, -yaw_step, yaw_step);
    yaw_ = std::clamp(yaw_ + yaw_speed_ * dt, yaw_min_, yaw_max_);
    if ((yaw_ >= yaw_max_ && yaw_speed_ > 0.0) || (yaw_ <= yaw_min_ && yaw_speed_ < 0.0)) {
      yaw_speed_ = 0.0;
    }

    if (enable_pitch_) {
      const double pitch_step = max_pitch_accel_ * dt;
      pitch_speed_ += std::clamp(wanted_pitch_v - pitch_speed_, -pitch_step, pitch_step);
      pitch_ = std::clamp(pitch_ + pitch_speed_ * dt, pitch_min_, pitch_max_);
      if ((pitch_ >= pitch_max_ && pitch_speed_ > 0.0) ||
          (pitch_ <= pitch_min_ && pitch_speed_ < 0.0)) {
        pitch_speed_ = 0.0;
      }
    }

    platform_interfaces::msg::GazeTarget msg;
    msg.header.stamp = current;
    msg.header.frame_id = base_frame_;
    msg.valid_until = current + rclcpp::Duration::from_seconds(command_lifetime_s_);
    msg.mode = platform_interfaces::msg::GazeTarget::MODE_ANGLES;
    msg.gaze_yaw_rad = static_cast<float>(yaw_);
    msg.gaze_pitch_rad = static_cast<float>(pitch_);
    msg.max_yaw_speed_rad_s = static_cast<float>(max_yaw_speed_);
    msg.max_pitch_speed_rad_s = static_cast<float>(max_pitch_speed_);
    gaze_pub_->publish(msg);
  }

  std::string base_frame_;
  double kp_yaw_, kp_pitch_, deadband_px_;
  double yaw_min_, yaw_max_, pitch_min_, pitch_max_;
  double yaw_, pitch_, yaw_speed_ = 0.0, pitch_speed_ = 0.0;
  double max_yaw_speed_, max_yaw_accel_, max_pitch_speed_, max_pitch_accel_;
  double target_timeout_s_, fallback_timeout_s_, imu_timeout_s_, command_lifetime_s_;
  double vor_yaw_gain_, vor_pitch_gain_;
  bool allow_off_image_ = true, enable_pitch_ = true;
  double yaw_err_ = 0.0, pitch_err_ = 0.0;
  double delay_compensation_s_ = -1.0, yaw_goal_ = 0.0, pitch_goal_ = 0.0;
  std::deque<Pose> history_;
  double imu_wx_ = 0.0, imu_wy_ = 0.0, imu_wz_ = 0.0;
  double fallback_yaw_ = 0.0;
  bool target_valid_ = false, fallback_seen_ = false, imu_valid_ = false;
  rclcpp::Time last_tick_, received_at_, fallback_at_, imu_at_;
  builtin_interfaces::msg::Time target_stamp_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  rclcpp::Publisher<platform_interfaces::msg::GazeTarget>::SharedPtr gaze_pub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr target_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr fallback_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace humanoid_vision

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<humanoid_vision::GazeTrackerNode>());
  rclcpp::shutdown();
  return 0;
}
