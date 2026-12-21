#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2/exceptions.hpp"
#include "tf2/time.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "vision_msgs/msg/detection2_d_array.hpp"

#include "humanoid_obstacle_cpp/depth_projection.hpp"
#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace humanoid_obstacle_cpp
{
namespace
{

using SteadyClock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;

std::int64_t stamp_ns(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<std::int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
}

bool host_is_big_endian()
{
  const std::uint16_t value = 0x0102U;
  return *reinterpret_cast<const std::uint8_t *>(&value) == 0x01U;
}

template<typename T>
T read_scalar(const std::uint8_t * source, bool swap_bytes)
{
  std::array<std::uint8_t, sizeof(T)> bytes{};
  std::copy_n(source, sizeof(T), bytes.begin());
  if (swap_bytes) {
    std::reverse(bytes.begin(), bytes.end());
  }
  T value{};
  std::memcpy(&value, bytes.data(), sizeof(T));
  return value;
}

bool valid_depth_layout(const sensor_msgs::msg::Image & message)
{
  const std::size_t bytes_per_pixel = message.encoding == "16UC1" ? 2U :
    (message.encoding == "32FC1" ? 4U : 0U);
  if (bytes_per_pixel == 0 || message.width == 0 || message.height == 0 ||
    message.width > std::numeric_limits<std::size_t>::max() / bytes_per_pixel)
  {
    return false;
  }
  const std::size_t minimum_step = static_cast<std::size_t>(message.width) * bytes_per_pixel;
  if (message.step < minimum_step ||
    static_cast<std::size_t>(message.height) >
    std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(message.step))
  {
    return false;
  }
  return message.data.size() >= static_cast<std::size_t>(message.height) * message.step;
}

std::vector<float> sample_box(const sensor_msgs::msg::Image & message, const Box & box)
{
  std::vector<float> samples;
  if (!valid_depth_layout(message)) {
    return samples;
  }
  const int width = static_cast<int>(message.width);
  const int height = static_cast<int>(message.height);
  const int x0 = std::max(0, static_cast<int>(std::floor(box.u - box.width / 2.0)));
  const int x1 = std::min(width, static_cast<int>(std::ceil(box.u + box.width / 2.0)));
  const int y0 = std::max(0, static_cast<int>(std::floor(box.v - box.height / 2.0)));
  const int y1 = std::min(height, static_cast<int>(std::ceil(box.v + box.height / 2.0)));
  if (x1 <= x0 || y1 <= y0) {
    return samples;
  }
  samples.reserve(static_cast<std::size_t>(x1 - x0) * static_cast<std::size_t>(y1 - y0));
  const bool swap_bytes = static_cast<bool>(message.is_bigendian) != host_is_big_endian();
  const bool is_16u = (message.encoding == "16UC1");
  const std::size_t bytes_per_pixel = is_16u ? 2U : 4U;
  for (int row = y0; row < y1; ++row) {
    const std::uint8_t * row_data = message.data.data() +
      static_cast<std::size_t>(row) * message.step;
    for (int col = x0; col < x1; ++col) {
      const std::uint8_t * pixel = row_data + static_cast<std::size_t>(col) * bytes_per_pixel;
      samples.push_back(is_16u ?
        static_cast<float>(read_scalar<std::uint16_t>(pixel, swap_bytes)) :
        read_scalar<float>(pixel, swap_bytes) * 1000.0F);
    }
  }
  return samples;
}

std::vector<float> sample_box_native(
  const sensor_msgs::msg::Image & message,
  const Box & color_box,
  const DepthColorCalibration & cal)
{
  std::vector<float> samples;
  if (!valid_depth_layout(message) || !cal.valid() ||
    static_cast<int>(message.width) != cal.depth_width ||
    static_cast<int>(message.height) != cal.depth_height)
  {
    return samples;
  }
  const double u0 = color_box.u - 0.5 * color_box.width;
  const double u1 = color_box.u + 0.5 * color_box.width;
  const double v0 = color_box.v - 0.5 * color_box.height;
  const double v1 = color_box.v + 0.5 * color_box.height;
  const DepthWindow win = depth_search_window_for_color_roi(u0, v0, u1, v1, cal, 0.10, 10.0, 2);
  if (win.x1 <= win.x0 || win.y1 <= win.y0) {
    return samples;
  }
  samples.reserve(static_cast<std::size_t>(win.x1 - win.x0) * static_cast<std::size_t>(win.y1 - win.y0));
  const bool swap_bytes = static_cast<bool>(message.is_bigendian) != host_is_big_endian();
  const bool is_16u = (message.encoding == "16UC1");
  const std::size_t bytes_per_pixel = is_16u ? 2U : 4U;
  const auto & kd = cal.depth_intrinsics;
  const auto & kc = cal.color_intrinsics;
  const auto & tf = cal.color_from_depth;

  for (int row = win.y0; row < win.y1; ++row) {
    const std::uint8_t * row_data = message.data.data() +
      static_cast<std::size_t>(row) * message.step;
    const double ry = (static_cast<double>(row) - kd.cy) / kd.fy;
    for (int col = win.x0; col < win.x1; ++col) {
      const std::uint8_t * pixel = row_data + static_cast<std::size_t>(col) * bytes_per_pixel;
      const float mm = is_16u ?
        static_cast<float>(read_scalar<std::uint16_t>(pixel, swap_bytes)) :
        read_scalar<float>(pixel, swap_bytes) * 1000.0F;
      const double z_d = static_cast<double>(mm) * 1.0e-3;
      if (!std::isfinite(z_d) || z_d <= 0.10 || z_d >= 10.0) {
        continue;
      }
      const Vec3 p_d{(static_cast<double>(col) - kd.cx) * z_d / kd.fx, ry * z_d, z_d};
      const Vec3 p_c = transform_point(tf, p_d);
      if (p_c.z <= 0.10 || p_c.z >= 10.0) {
        continue;
      }
      const double uc = kc.fx * p_c.x / p_c.z + kc.cx;
      const double vc = kc.fy * p_c.y / p_c.z + kc.cy;
      if (uc >= u0 && uc <= u1 && vc >= v0 && vc <= v1) {
        samples.push_back(static_cast<float>(p_c.z * 1000.0));
      }
    }
  }
  return samples;
}

Matrix3 quaternion_matrix(const geometry_msgs::msg::Quaternion & quaternion)
{
  const double x = quaternion.x;
  const double y = quaternion.y;
  const double z = quaternion.z;
  const double w = quaternion.w;
  const double squared_norm = x * x + y * y + z * z + w * w;
  if (!std::isfinite(squared_norm) || squared_norm < 1.0e-12) {
    throw std::invalid_argument("invalid quaternion");
  }
  const double scale = 2.0 / squared_norm;
  Matrix3 matrix;
  matrix.data = {
    1.0 - scale * (y * y + z * z), scale * (x * y - z * w),
    scale * (x * z + y * w), scale * (x * y + z * w),
    1.0 - scale * (x * x + z * z), scale * (y * z - x * w),
    scale * (x * z - y * w), scale * (y * z + x * w),
    1.0 - scale * (x * x + y * y)};
  return matrix;
}

Transform3 transform_from_message(const geometry_msgs::msg::TransformStamped & message)
{
  Transform3 transform;
  transform.rotation = quaternion_matrix(message.transform.rotation);
  transform.translation = {
    message.transform.translation.x, message.transform.translation.y,
    message.transform.translation.z};
  return transform;
}

CameraIntrinsics intrinsics_from_message(const sensor_msgs::msg::CameraInfo & message)
{
  return {message.k[0], message.k[4], message.k[2], message.k[5]};
}

bool identity_orientation(const geometry_msgs::msg::Quaternion & quaternion)
{
  return std::abs(quaternion.x) < 1.0e-8 && std::abs(quaternion.y) < 1.0e-8 &&
         std::abs(quaternion.z) < 1.0e-8 && std::abs(std::abs(quaternion.w) - 1.0) < 1.0e-8;
}

bool valid_grid_message(const nav_msgs::msg::OccupancyGrid & message, bool limit_size)
{
  const auto & info = message.info;
  if (message.header.frame_id.empty() || info.width < 1 || info.height < 1 ||
    !std::isfinite(info.resolution) || info.resolution <= 0.0F ||
    !identity_orientation(info.origin.orientation))
  {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(info.width) * info.height;
  if ((limit_size && count > 250000U) || message.data.size() != count) {
    return false;
  }
  return std::all_of(
    message.data.begin(), message.data.end(),
    [](std::int8_t value) {return value >= -1 && value <= 100;});
}

Grid grid_from_message(const nav_msgs::msg::OccupancyGrid & message)
{
  Grid grid(message.info.width, message.info.height);
  grid.cells = message.data;
  return grid;
}

}  // namespace

class AvoidanceNode final : public rclcpp::Node
{
public:
  AvoidanceNode()
  : Node("ball_chase_avoidance"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    mode_ = declare_parameter<std::string>("mode", "A");
    std::transform(mode_.begin(), mode_.end(), mode_.begin(), [](unsigned char value) {
      return static_cast<char>(std::tolower(value));
    });
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/odom");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    auto_floating_base_yaw_ = declare_parameter<bool>("auto_floating_base_yaw", true);
    base_yaw_offset_rad_ = declare_parameter<double>("base_yaw_offset_rad", 0.0);
    detections_topic_ = declare_parameter<std::string>(
      "detections_topic", "/isaac_yolo/detections");
    align_depth_ = declare_parameter<bool>("align_depth", false);
    depth_topic_ = declare_parameter<std::string>("depth_topic", "");
    if (depth_topic_.empty()) {
      depth_topic_ = align_depth_ ?
        "/camera/camera/aligned_depth_to_color/image_raw" :
        "/camera/camera/depth/image_rect_raw";
    }
    camera_info_topic_ = declare_parameter<std::string>(
      "camera_info_topic", "/camera/camera/color/camera_info");
    depth_camera_info_topic_ = declare_parameter<std::string>(
      "depth_camera_info_topic", "/camera/camera/depth/camera_info");
    local_costmap_topic_ = declare_parameter<std::string>(
      "local_costmap_topic", "/local_costmap/costmap");
    robot_class_id_ = declare_parameter<int>("robot_class_id", 2);
    map_resolution_ = declare_parameter<double>("map_resolution", 0.10);
    field_length_m_ = declare_parameter<double>("field_length_m", 9.0);
    field_width_m_ = declare_parameter<double>("field_width_m", 6.0);
    robot_radius_m_ = declare_parameter<double>("robot_radius_m", 0.42);
    fallback_radius_m_ = declare_parameter<double>("fallback_radius_m", 0.30);
    ball_clear_radius_m_ = declare_parameter<double>("ball_clear_radius_m", 0.24);
    max_speed_ = declare_parameter<double>("max_speed", 0.20);
    max_yaw_rate_ = declare_parameter<double>("max_yaw_rate", 0.50);
    command_timeout_s_ = declare_parameter<double>("command_timeout_s", 0.30);
    stop_dist_m_ = declare_parameter<double>("stop_dist_m", 0.22);
    slow_dist_m_ = declare_parameter<double>("slow_dist_m", 0.60);
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 20.0);
    tf_timeout_s_ = declare_parameter<double>("tf_timeout_s", 0.05);
    odom_timeout_s_ = declare_parameter<double>("odom_timeout_s", 0.50);
    ball_timeout_s_ = declare_parameter<double>("ball_timeout_s", 1.50);
    external_timeout_s_ = declare_parameter<double>("external_timeout_s", 1.50);
    require_external_costmap_ = declare_parameter<bool>("require_external_costmap", true);

    if (mode_ != "a" && mode_ != "b" && mode_ != "stvl") {
      throw std::invalid_argument("mode must be A, B or stvl");
    }
    const std::array<double, 16> positive{{
      map_resolution_, field_length_m_, field_width_m_, robot_radius_m_, fallback_radius_m_,
      ball_clear_radius_m_, max_speed_, max_yaw_rate_, command_timeout_s_, stop_dist_m_,
      slow_dist_m_, control_rate_hz_, tf_timeout_s_, odom_timeout_s_, ball_timeout_s_,
      external_timeout_s_}};
    if (!std::all_of(
        positive.begin(), positive.end(),
        [](double value) {return std::isfinite(value) && value > 0.0;}) ||
      !std::isfinite(base_yaw_offset_rad_) || slow_dist_m_ <= stop_dist_m_)
    {
      throw std::invalid_argument("invalid avoidance geometry, limits or timeout");
    }

    map_ = default_field_map();
    command_publisher_ = create_publisher<geometry_msgs::msg::TwistStamped>(
      "/ball_chase/cmd_vel", rclcpp::QoS(2));
    track_grid_publisher_ = create_publisher<nav_msgs::msg::OccupancyGrid>(
      "/obstacles/track_grid", rclcpp::QoS(2));
    direct_subscription_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/ball_chase/cmd_vel_direct", rclcpp::QoS(2),
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr message) {on_direct(*message);});
    odom_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, rclcpp::QoS(2),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr message) {on_odom(*message);});
    ball_subscription_ = create_subscription<geometry_msgs::msg::PointStamped>(
      "/vision/ball_3d_position", rclcpp::SensorDataQoS(),
      [this](geometry_msgs::msg::PointStamped::ConstSharedPtr message) {on_ball(*message);});
    map_subscription_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/ball_chase/map", rclcpp::QoS(rclcpp::KeepLast(2)).transient_local(),
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr message) {on_map(*message);});
    if (mode_ == "b" || mode_ == "stvl") {
      external_subscription_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        local_costmap_topic_, rclcpp::QoS(2),
        [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr message) {
          external_ = std::move(message);
          external_receipt_ = SteadyClock::now();
        });
    }
    if (mode_ == "a" || mode_ == "b") {
      detections_subscription_ = create_subscription<vision_msgs::msg::Detection2DArray>(
        detections_topic_, rclcpp::SensorDataQoS(),
        [this](vision_msgs::msg::Detection2DArray::ConstSharedPtr message) {
          on_detections(*message);
        });
      depth_subscription_ = create_subscription<sensor_msgs::msg::Image>(
        depth_topic_, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Image::ConstSharedPtr message) {
          if (!valid_depth_layout(*message)) {
            return;
          }
          depth_cache_[stamp_ns(message->header.stamp)] = std::move(message);
          while (depth_cache_.size() > 20) {
            depth_cache_.erase(depth_cache_.begin());
          }
        });
      camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        camera_info_topic_, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
          if (message->width > 0 && message->height > 0 &&
            intrinsics_from_message(*message).valid())
          {
            camera_info_ = std::move(message);
          }
        });
      depth_camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        depth_camera_info_topic_, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
          if (message->width > 0 && message->height > 0 &&
            intrinsics_from_message(*message).valid())
          {
            depth_camera_info_ = std::move(message);
          }
        });
    }
    control_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / control_rate_hz_)),
      [this]() {tick();});
  }

private:
  Transform3 lookup_transform(
    const std::string & target, const std::string & source,
    const builtin_interfaces::msg::Time & stamp)
  {
    try {
      return transform_from_message(tf_buffer_.lookupTransform(
        target, source, rclcpp::Time(stamp), tf2::durationFromSec(0.0)));
    } catch (const tf2::TransformException &) {
      return transform_from_message(tf_buffer_.lookupTransform(
        target, source, tf2::TimePointZero, tf2::durationFromSec(0.0)));
    }
  }

  nav_msgs::msg::OccupancyGrid default_field_map() const
  {
    const int width = std::max(3, static_cast<int>(std::ceil(field_length_m_ / map_resolution_)) + 2);
    const int height = std::max(3, static_cast<int>(std::ceil(field_width_m_ / map_resolution_)) + 2);
    nav_msgs::msg::OccupancyGrid message;
    message.header.frame_id = odom_frame_;
    message.info.resolution = static_cast<float>(map_resolution_);
    message.info.width = static_cast<std::uint32_t>(width);
    message.info.height = static_cast<std::uint32_t>(height);
    message.info.origin.position.x = -width * map_resolution_ / 2.0;
    message.info.origin.position.y = -height * map_resolution_ / 2.0;
    message.info.origin.orientation.w = 1.0;
    message.data.assign(static_cast<std::size_t>(width * height), 0);
    return message;
  }

  void on_direct(const geometry_msgs::msg::TwistStamped & message)
  {
    const double vx = message.twist.linear.x;
    const double wz = message.twist.angular.z;
    if (std::isfinite(vx) && std::isfinite(wz)) {
      direct_ = {vx, wz};
      direct_receipt_ = SteadyClock::now();
    }
  }

  void on_odom(const nav_msgs::msg::Odometry & message)
  {
    if (message.header.frame_id != map_.header.frame_id) {
      return;
    }
    const auto & quaternion = message.pose.pose.orientation;
    const auto & position = message.pose.pose.position;
    double yaw = std::atan2(
      2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
      1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z));
    if (auto_floating_base_yaw_ && message.child_frame_id == "floating_base") {
      yaw += kPi / 2.0;
    }
    yaw += base_yaw_offset_rad_;
    yaw = std::atan2(std::sin(yaw), std::cos(yaw));
    if (std::isfinite(position.x) && std::isfinite(position.y) && std::isfinite(yaw)) {
      odom_ = std::array<double, 3>{position.x, position.y, yaw};
      odom_receipt_ = SteadyClock::now();
    }
  }

  void on_ball(const geometry_msgs::msg::PointStamped & message)
  {
    if (message.header.frame_id.empty()) {
      return;
    }
    try {
      const Vec3 point = transform_point(
        lookup_transform(map_.header.frame_id, message.header.frame_id, message.header.stamp),
        {message.point.x, message.point.y, message.point.z});
      if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z)) {
        ball_ = Vec2{point.x, point.y};
        ball_receipt_ = SteadyClock::now();
      }
    } catch (const tf2::TransformException & exception) {
      (void)exception;
    } catch (const std::invalid_argument & exception) {
      (void)exception;
    }
  }

  void on_map(const nav_msgs::msg::OccupancyGrid & message)
  {
    if (!valid_grid_message(message, true)) {
      return;
    }
    map_ = message;
    if (odom_ && message.header.frame_id != odom_frame_) {
      odom_.reset();
      odom_receipt_.reset();
    }
  }

  sensor_msgs::msg::Image::ConstSharedPtr nearest_depth(
    std::int64_t target_ns, std::int64_t tolerance_ns = 50000000LL) const
  {
    if (depth_cache_.empty()) {
      return {};
    }
    auto best = depth_cache_.begin();
    auto best_distance = std::llabs(best->first - target_ns);
    for (auto it = std::next(depth_cache_.begin()); it != depth_cache_.end(); ++it) {
      const auto candidate_distance = std::llabs(it->first - target_ns);
      if (candidate_distance < best_distance) {
        best = it;
        best_distance = candidate_distance;
      }
    }
    return best_distance <= tolerance_ns ? best->second : sensor_msgs::msg::Image::ConstSharedPtr{};
  }

  void on_detections(const vision_msgs::msg::Detection2DArray & message)
  {
    const auto info = camera_info_;
    if (!info) {
      return;
    }
    const std::string frame = message.header.frame_id.empty() ?
      info->header.frame_id : message.header.frame_id;
    if (frame.empty()) {
      return;
    }
    Transform3 odom_from_camera;
    Transform3 camera_from_odom;
    try {
      odom_from_camera = lookup_transform(map_.header.frame_id, frame, message.header.stamp);
      camera_from_odom = inverse_rigid(odom_from_camera);
    } catch (const tf2::TransformException & exception) {
      (void)exception;
      return;
    } catch (const std::invalid_argument & exception) {
      (void)exception;
      return;
    }
    last_camera_from_odom_ = camera_from_odom;
    const CameraIntrinsics intrinsics = intrinsics_from_message(*info);
    const int width = static_cast<int>(info->width);
    const int height = static_cast<int>(info->height);
    const auto depth = nearest_depth(stamp_ns(message.header.stamp));
    std::optional<DepthColorCalibration> depth_cal;
    if (depth) {
      const std::string depth_frame = depth->header.frame_id;
      if ((depth_frame.empty() || depth_frame == frame) &&
        static_cast<int>(depth->width) == width && static_cast<int>(depth->height) == height)
      {
        depth_cal = DepthColorCalibration::aligned(intrinsics, width, height);
      } else if (depth_camera_info_ &&
        depth->width == depth_camera_info_->width && depth->height == depth_camera_info_->height)
      {
        try {
          DepthColorCalibration cal;
          cal.color_intrinsics = intrinsics;
          cal.color_width = width;
          cal.color_height = height;
          cal.depth_intrinsics = intrinsics_from_message(*depth_camera_info_);
          cal.depth_width = static_cast<int>(depth_camera_info_->width);
          cal.depth_height = static_cast<int>(depth_camera_info_->height);
          cal.color_from_depth = lookup_transform(frame, depth_frame, depth->header.stamp);
          depth_cal = cal;
        } catch (const tf2::TransformException &) {
        } catch (const std::invalid_argument &) {
        }
      }
    }
    std::vector<std::tuple<double, double, double>> observations;
    for (const auto & detection : message.detections) {
      if (detection.results.empty()) {
        continue;
      }
      int class_id = 0;
      try {
        class_id = std::stoi(detection.results.front().hypothesis.class_id);
      } catch (const std::exception &) {
        continue;
      }
      if (class_id != robot_class_id_) {
        continue;
      }
      const auto & source_box = detection.bbox;
      const Box box = network_to_image(
        source_box.center.position.x, source_box.center.position.y,
        source_box.size_x, source_box.size_y, width, height);
      std::vector<float> samples;
      const std::vector<float> * samples_ptr = nullptr;
      if (depth && depth_cal) {
        samples = depth_cal->is_aligned() ?
          sample_box(*depth, box) : sample_box_native(*depth, box, *depth_cal);
        samples_ptr = &samples;
      }
      const auto projected = RobotObstacleTracker::project_robot_detection(
        box, width, height, intrinsics, odom_from_camera, samples_ptr);
      if (projected) {
        observations.push_back(*projected);
      }
    }
    tracker_.update(
      steady_seconds(), observations, camera_from_odom, intrinsics, width, height);
    publish_track_grid();
  }

  double steady_seconds() const
  {
    return std::chrono::duration<double>(SteadyClock::now().time_since_epoch()).count();
  }

  Grid track_cells() const
  {
    return tracker_.rasterize(
      static_cast<int>(map_.info.width), static_cast<int>(map_.info.height),
      map_.info.resolution, {map_.info.origin.position.x, map_.info.origin.position.y});
  }

  void publish_track_grid()
  {
    if (mode_ != "a" && mode_ != "b") {
      return;
    }
    nav_msgs::msg::OccupancyGrid message;
    message.header.stamp = now();
    message.header.frame_id = map_.header.frame_id;
    message.info = map_.info;
    message.data = track_cells().cells;
    track_grid_publisher_->publish(message);
  }

  std::optional<Grid> aligned_external_cells(SteadyClock::time_point current_time)
  {
    const auto message = external_;
    if (!message || !external_receipt_ ||
      current_time - *external_receipt_ > std::chrono::duration<double>(external_timeout_s_) ||
      !valid_grid_message(*message, false))
    {
      return std::nullopt;
    }
    Grid aligned(map_.info.width, map_.info.height);
    std::optional<Transform3> target_from_source;
    if (message->header.frame_id != map_.header.frame_id) {
      try {
        target_from_source = lookup_transform(
          map_.header.frame_id, message->header.frame_id, message->header.stamp);
      } catch (const tf2::TransformException & exception) {
        (void)exception;
        return std::nullopt;
      } catch (const std::invalid_argument & exception) {
        (void)exception;
        return std::nullopt;
      }
    }
    for (std::size_t row = 0; row < message->info.height; ++row) {
      for (std::size_t col = 0; col < message->info.width; ++col) {
        const std::int8_t value = message->data[row * message->info.width + col];
        if (value < 50) {
          continue;
        }
        Vec3 point{
          message->info.origin.position.x + (static_cast<double>(col) + 0.5) *
          message->info.resolution,
          message->info.origin.position.y + (static_cast<double>(row) + 0.5) *
          message->info.resolution,
          0.0};
        if (target_from_source) {
          point = transform_point(*target_from_source, point);
        }
        const int target_col = static_cast<int>(std::floor(
          (point.x - map_.info.origin.position.x) / map_.info.resolution));
        const int target_row = static_cast<int>(std::floor(
          (point.y - map_.info.origin.position.y) / map_.info.resolution));
        if (target_col >= 0 && target_row >= 0 &&
          target_col < static_cast<int>(aligned.width) &&
          target_row < static_cast<int>(aligned.height))
        {
          aligned.at(static_cast<std::size_t>(target_row), static_cast<std::size_t>(target_col)) =
            std::clamp<std::int8_t>(value, 0, 100);
        }
      }
    }
    return aligned;
  }

  void tick()
  {
    const auto current_time = SteadyClock::now();
    if ((mode_ == "a" || mode_ == "b") && camera_info_ && last_camera_from_odom_) {
      const auto info = camera_info_;
      tracker_.update(
        steady_seconds(), {}, *last_camera_from_odom_, intrinsics_from_message(*info),
        static_cast<int>(info->width), static_cast<int>(info->height));
      publish_track_grid();
    }

    const double direct_age = direct_receipt_ ?
      std::chrono::duration<double>(current_time - *direct_receipt_).count() :
      std::numeric_limits<double>::infinity();
    const bool odom_fresh = odom_ && odom_receipt_ &&
      current_time - *odom_receipt_ <= std::chrono::duration<double>(odom_timeout_s_);
    const std::optional<Vec2> ball = ball_ && ball_receipt_ &&
      current_time - *ball_receipt_ <= std::chrono::duration<double>(ball_timeout_s_) ?
      ball_ : std::nullopt;
    std::optional<Grid> external = (mode_ == "b" || mode_ == "stvl") ?
      aligned_external_cells(current_time) : std::nullopt;
    const bool costmap_missing = (mode_ == "b" || mode_ == "stvl") &&
      require_external_costmap_ && !external && direct_.first > 0.0;
    if (costmap_missing && (!last_stale_warning_ ||
      current_time - *last_stale_warning_ >= std::chrono::seconds(2)))
    {
      RCLCPP_WARN(
        get_logger(),
        "Local costmap (%s) missing/stale in mode=%s; failing closed (zero cmd_vel).",
        local_costmap_topic_.c_str(), mode_.c_str());
      last_stale_warning_ = current_time;
    }
    const bool fail_closed = !odom_fresh || costmap_missing;

    std::pair<double, double> avoid_command{0.0, 0.0};
    double avoid_age = std::numeric_limits<double>::infinity();
    bool blocked = false;
    double nearest = std::numeric_limits<double>::infinity();
    if (!fail_closed && odom_) {
      const Grid base = grid_from_message(map_);
      std::optional<Grid> tracks;
      std::vector<const Grid *> extras;
      std::vector<const Grid *> protected_grids;
      if (mode_ == "a" || mode_ == "b") {
        tracks = track_cells();
        protected_grids.push_back(&*tracks);
      }
      if (external) {
        extras.push_back(&*external);
      }
      const Vec2 origin{map_.info.origin.position.x, map_.info.origin.position.y};
      const Grid merged = merge_obstacle_grids(
        base, extras, map_.info.resolution, origin, ball, ball_clear_radius_m_,
        protected_grids);
      const Vec2 robot{(*odom_)[0], (*odom_)[1]};
      if (ball) {
        const CorridorStatus status = tracker_.corridor_status(
          robot, *ball, 0.35, {&merged}, map_.info.resolution, origin);
        blocked = status.blocked;
        nearest = status.nearest_distance_m;
        const auto [route, side] = detour_planner_.plan(
          merged, map_.info.resolution, origin, robot, *ball, blocked,
          robot_radius_m_, fallback_radius_m_, true);
        (void)side;
        avoid_command = AvoidFollower::compute(
          (*odom_)[0], (*odom_)[1], (*odom_)[2], route, max_speed_, max_yaw_rate_);
        avoid_age = 0.0;
      } else if (direct_.first > 0.0) {
        const Vec2 probe_goal{
          robot.x + 1.5 * std::cos((*odom_)[2]),
          robot.y + 1.5 * std::sin((*odom_)[2])};
        nearest = tracker_.corridor_status(
          robot, probe_goal, 0.35, {&merged}, map_.info.resolution, origin).nearest_distance_m;
      }
    }

    ArbitrationResult result;
    if (!fail_closed) {
      result = AvoidArbiter::arbitrate(
        direct_, avoid_command, direct_age, avoid_age, blocked, nearest,
        max_speed_, max_yaw_rate_, command_timeout_s_, stop_dist_m_, slow_dist_m_);
    }
    geometry_msgs::msg::TwistStamped command;
    command.header.stamp = now();
    command.header.frame_id = base_frame_;
    command.twist.linear.x = result.vx;
    command.twist.angular.z = result.wz;
    command_publisher_->publish(command);
  }

  std::string mode_;
  std::string odom_topic_;
  std::string odom_frame_;
  std::string base_frame_;
  bool auto_floating_base_yaw_{true};
  double base_yaw_offset_rad_{0.0};
  std::string detections_topic_;
  bool align_depth_{false};
  std::string depth_topic_;
  std::string camera_info_topic_;
  std::string depth_camera_info_topic_;
  std::string local_costmap_topic_;
  int robot_class_id_{2};
  double map_resolution_{0.10};
  double field_length_m_{9.0};
  double field_width_m_{6.0};
  double robot_radius_m_{0.42};
  double fallback_radius_m_{0.30};
  double ball_clear_radius_m_{0.24};
  double max_speed_{0.20};
  double max_yaw_rate_{0.50};
  double command_timeout_s_{0.30};
  double stop_dist_m_{0.22};
  double slow_dist_m_{0.60};
  double control_rate_hz_{20.0};
  double tf_timeout_s_{0.05};
  double odom_timeout_s_{0.50};
  double ball_timeout_s_{1.50};
  double external_timeout_s_{1.50};
  bool require_external_costmap_{true};

  RobotObstacleTracker tracker_;
  DetourPlanner detour_planner_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::pair<double, double> direct_{0.0, 0.0};
  std::optional<SteadyClock::time_point> direct_receipt_;
  std::optional<std::array<double, 3>> odom_;
  std::optional<SteadyClock::time_point> odom_receipt_;
  std::optional<Vec2> ball_;
  std::optional<SteadyClock::time_point> ball_receipt_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr depth_camera_info_;
  std::map<std::int64_t, sensor_msgs::msg::Image::ConstSharedPtr> depth_cache_;
  std::optional<Transform3> last_camera_from_odom_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr external_;
  std::optional<SteadyClock::time_point> external_receipt_;
  std::optional<SteadyClock::time_point> last_stale_warning_;
  nav_msgs::msg::OccupancyGrid map_;

  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr command_publisher_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr track_grid_publisher_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr direct_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr ball_subscription_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_subscription_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr external_subscription_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr depth_camera_info_subscription_;
  rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace humanoid_obstacle_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<humanoid_obstacle_cpp::AvoidanceNode>());
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(rclcpp::get_logger("ball_chase_avoidance"), "%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
