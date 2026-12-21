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
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "tf2/exceptions.hpp"
#include "tf2/time.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "vision_msgs/msg/detection2_d_array.hpp"

#include "humanoid_obstacle_cpp/depth_projection.hpp"
#include "humanoid_obstacle_cpp/ground_plane.hpp"
#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace humanoid_obstacle_cpp
{
namespace
{

using SteadyClock = std::chrono::steady_clock;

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
  std::size_t bytes_per_pixel = 0;
  if (message.encoding == "16UC1") {
    bytes_per_pixel = sizeof(std::uint16_t);
  } else if (message.encoding == "32FC1") {
    bytes_per_pixel = sizeof(float);
  } else {
    return false;
  }
  if (message.width == 0 || message.height == 0 ||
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

std::optional<DepthImage> decode_depth(const sensor_msgs::msg::Image & message)
{
  if (!valid_depth_layout(message)) {
    return std::nullopt;
  }
  DepthImage depth;
  depth.width = message.width;
  depth.height = message.height;
  depth.millimetres.resize(depth.width * depth.height);
  const bool swap_bytes = static_cast<bool>(message.is_bigendian) != host_is_big_endian();
  const bool is_16u = (message.encoding == "16UC1");
  const std::size_t bytes_per_pixel = is_16u ? 2U : 4U;
  for (std::size_t row = 0; row < depth.height; ++row) {
    const std::uint8_t * row_data = message.data.data() + row * message.step;
    float * dst_row = depth.millimetres.data() + row * depth.width;
    if (is_16u && !swap_bytes) {
      for (std::size_t col = 0; col < depth.width; ++col) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, row_data + col * 2U, sizeof(raw));
        dst_row[col] = static_cast<float>(raw);
      }
    } else if (!is_16u && !swap_bytes) {
      for (std::size_t col = 0; col < depth.width; ++col) {
        float raw = 0.0F;
        std::memcpy(&raw, row_data + col * 4U, sizeof(raw));
        dst_row[col] = raw * 1000.0F;
      }
    } else {
      for (std::size_t col = 0; col < depth.width; ++col) {
        const std::uint8_t * pixel = row_data + col * bytes_per_pixel;
        dst_row[col] = is_16u ?
          static_cast<float>(read_scalar<std::uint16_t>(pixel, swap_bytes)) :
          read_scalar<float>(pixel, swap_bytes) * 1000.0F;
      }
    }
  }
  return depth;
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

}  // namespace

class DepthObstacleNode final : public rclcpp::Node
{
public:
  DepthObstacleNode()
  : Node("ball_chase_depth_obstacles"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
  {
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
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
    detections_topic_ = declare_parameter<std::string>(
      "detections_topic", "/isaac_yolo/detections");
    ball_3d_topic_ = declare_parameter<std::string>(
      "ball_3d_topic", "/vision/ball_3d_position");
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/obstacles/depth_points");
    costmap_topic_ = declare_parameter<std::string>("costmap_topic", "/local_costmap/costmap");
    ball_class_id_ = declare_parameter<int>("ball_class_id", 0);
    ball_score_threshold_ = declare_parameter<double>("ball_score_threshold", 0.25);
    ball_mask_ = declare_parameter<bool>("ball_mask", true);
    ball_hold_s_ = declare_parameter<double>("ball_hold_s", 0.85);
    sync_wait_wall_s_ = declare_parameter<double>("sync_wait_wall_s", 0.045);
    stride_ = declare_parameter<int>("stride", 4);
    min_range_m_ = declare_parameter<double>("min_range_m", 0.50);
    max_range_m_ = declare_parameter<double>("max_range_m", 3.0);
    self_body_radius_m_ = declare_parameter<double>("self_body_radius_m", 0.52);
    cloud_rate_hz_ = declare_parameter<double>("cloud_rate_hz", 10.0);
    publish_cloud_ = declare_parameter<bool>("publish_cloud", true);
    publish_local_costmap_ = declare_parameter<bool>("publish_local_costmap", false);
    voxel_size_ = declare_parameter<double>("voxel_size", 0.06);
    voxel_decay_s_ = declare_parameter<double>("voxel_decay_s", 2.5);
    min_obstacle_height_m_ = declare_parameter<double>("min_obstacle_height_m", 0.08);
    max_obstacle_height_m_ = declare_parameter<double>("max_obstacle_height_m", 0.95);
    mark_threshold_ = declare_parameter<int>("mark_threshold", 2);
    costmap_resolution_ = declare_parameter<double>("costmap_resolution", 0.05);
    costmap_size_m_ = declare_parameter<double>("costmap_size_m", 6.0);
    tf_timeout_s_ = declare_parameter<double>("tf_timeout_s", 0.05);
    ground_fit_ = declare_parameter<bool>("ground_fit", false);
    ground_topic_ = declare_parameter<std::string>("ground_topic", "/obstacles/ground_plane");
    ground_cloud_topic_ = declare_parameter<std::string>(
      "ground_cloud_topic", "/obstacles/above_ground_points");
    ground_params_.prior_band_m = declare_parameter<double>("ground_prior_band_m", 0.15);
    ground_params_.inlier_threshold_m = declare_parameter<double>("ground_inlier_threshold_m", 0.03);
    ground_params_.max_tilt_rad =
      declare_parameter<double>("ground_max_tilt_deg", 8.0) * M_PI / 180.0;
    ground_params_.max_offset_shift_m = declare_parameter<double>("ground_max_offset_shift_m", 0.10);
    ground_params_.min_inliers = static_cast<std::size_t>(
      std::max<std::int64_t>(3, declare_parameter<std::int64_t>("ground_min_inliers", 200)));
    ground_params_.min_inlier_ratio = declare_parameter<double>("ground_min_inlier_ratio", 0.40);

    const std::array<double, 9> positive{{
      ball_hold_s_, static_cast<double>(stride_), max_range_m_, cloud_rate_hz_, voxel_size_,
      voxel_decay_s_, max_obstacle_height_m_, static_cast<double>(mark_threshold_),
      costmap_resolution_}};
    if (!std::all_of(
        positive.begin(), positive.end(),
        [](double value) {return std::isfinite(value) && value > 0.0;}) ||
      !std::isfinite(costmap_size_m_) || costmap_size_m_ <= 0.0 ||
      !std::isfinite(tf_timeout_s_) || tf_timeout_s_ <= 0.0 ||
      !std::isfinite(sync_wait_wall_s_) || sync_wait_wall_s_ < 0.0 ||
      !std::isfinite(min_range_m_) || min_range_m_ < 0.0 ||
      max_range_m_ <= min_range_m_ || !std::isfinite(min_obstacle_height_m_) ||
      max_obstacle_height_m_ <= min_obstacle_height_m_)
    {
      throw std::invalid_argument("invalid depth-obstacle parameters");
    }

    masker_ = std::make_unique<BallDepthMasker>(0.10, 0.11, ball_hold_s_);
    voxel_grid_ = std::make_unique<TemporalVoxelGrid>(
      costmap_resolution_, costmap_size_m_, costmap_size_m_, voxel_size_, voxel_decay_s_,
      min_obstacle_height_m_, max_obstacle_height_m_, mark_threshold_, min_range_m_,
      max_range_m_, self_body_radius_m_, stride_);

    const auto sensor_qos = rclcpp::SensorDataQoS();
    cloud_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(cloud_topic_, sensor_qos);
    if (ground_fit_) {
      ground_publisher_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        ground_topic_, rclcpp::QoS(rclcpp::KeepLast(5)));
      ground_cloud_publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        ground_cloud_topic_, sensor_qos);
    }
    costmap_publisher_ = create_publisher<nav_msgs::msg::OccupancyGrid>(
      costmap_topic_, rclcpp::QoS(rclcpp::KeepLast(2)).reliable());
    depth_subscription_ = create_subscription<sensor_msgs::msg::Image>(
      depth_topic_, sensor_qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr message) {on_depth(std::move(message));});
    camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic_, sensor_qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
        on_camera_info(std::move(message));
      });
    depth_camera_info_subscription_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      depth_camera_info_topic_, sensor_qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
        on_depth_camera_info(std::move(message));
      });
    if (ball_mask_) {
      detections_subscription_ = create_subscription<vision_msgs::msg::Detection2DArray>(
        detections_topic_, sensor_qos,
        [this](vision_msgs::msg::Detection2DArray::ConstSharedPtr message) {
          on_detections(std::move(message));
        });
      ball_subscription_ = create_subscription<geometry_msgs::msg::PointStamped>(
        ball_3d_topic_, sensor_qos,
        [this](geometry_msgs::msg::PointStamped::ConstSharedPtr message) {
          on_ball_point(std::move(message));
        });
    }
    flush_timer_ = create_wall_timer(std::chrono::milliseconds(5), [this]() {flush_pending();});
  }

private:
  struct BoxHistory
  {
    SteadyClock::time_point receipt;
    std::vector<Box> boxes;
  };

  struct PendingDepth
  {
    SteadyClock::time_point deadline;
    sensor_msgs::msg::Image::ConstSharedPtr message;
  };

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

  void on_camera_info(sensor_msgs::msg::CameraInfo::ConstSharedPtr message)
  {
    if (message->width > 0 && message->height > 0 && intrinsics_from_message(*message).valid()) {
      camera_info_ = std::move(message);
    }
  }

  void on_depth_camera_info(sensor_msgs::msg::CameraInfo::ConstSharedPtr message)
  {
    if (message->width > 0 && message->height > 0 && intrinsics_from_message(*message).valid()) {
      depth_camera_info_ = std::move(message);
    }
  }

  sensor_msgs::msg::CameraInfo::ConstSharedPtr resolve_depth_info(
    const std::string & depth_frame, std::uint32_t width, std::uint32_t height) const
  {
    for (const auto & cand : {depth_camera_info_, camera_info_}) {
      if (!cand) {
        continue;
      }
      if (cand->width == width && cand->height == height &&
        (depth_frame.empty() || cand->header.frame_id.empty() ||
        cand->header.frame_id == depth_frame))
      {
        return cand;
      }
    }
    return {};
  }

  std::optional<DepthColorCalibration> build_depth_cal(
    const sensor_msgs::msg::CameraInfo & color_info,
    const sensor_msgs::msg::CameraInfo & depth_info,
    const std::string & color_frame,
    const std::string & depth_frame,
    const builtin_interfaces::msg::Time & stamp)
  {
    const CameraIntrinsics kc = intrinsics_from_message(color_info);
    if (depth_frame.empty() || depth_frame == color_frame) {
      return DepthColorCalibration::aligned(
        kc, static_cast<int>(color_info.width), static_cast<int>(color_info.height));
    }
    try {
      DepthColorCalibration cal;
      cal.color_intrinsics = kc;
      cal.color_width = static_cast<int>(color_info.width);
      cal.color_height = static_cast<int>(color_info.height);
      cal.depth_intrinsics = intrinsics_from_message(depth_info);
      cal.depth_width = static_cast<int>(depth_info.width);
      cal.depth_height = static_cast<int>(depth_info.height);
      cal.color_from_depth = lookup_transform(color_frame, depth_frame, stamp);
      return cal;
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    } catch (const std::invalid_argument &) {
      return std::nullopt;
    }
  }

  void on_depth(sensor_msgs::msg::Image::ConstSharedPtr message)
  {
    if (!valid_depth_layout(*message)) {
      return;
    }
    const std::int64_t key = stamp_ns(message->header.stamp);
    depth_cache_[key] = message;
    while (depth_cache_.size() > 30) {
      depth_cache_.erase(depth_cache_.begin());
    }
    const auto now = SteadyClock::now();
    const bool isaac_active = ball_mask_ && last_detection_wall_ &&
      now - *last_detection_wall_ <= std::chrono::duration<double>(2.0);
    if (isaac_active && sync_wait_wall_s_ > 0.0 && !nearest_boxes(key, 5000000LL)) {
      pending_[key] = {
        now + std::chrono::duration_cast<SteadyClock::duration>(
          std::chrono::duration<double>(sync_wait_wall_s_)),
        std::move(message)};
    } else {
      process_depth(std::move(message));
    }
  }

  const std::vector<Box> * nearest_boxes(
    std::int64_t target_ns, std::int64_t tolerance_ns = 40000000LL) const
  {
    if (boxes_.empty()) {
      return nullptr;
    }
    auto best = boxes_.begin();
    auto best_distance = std::llabs(best->first - target_ns);
    for (auto it = std::next(boxes_.begin()); it != boxes_.end(); ++it) {
      const auto candidate_distance = std::llabs(it->first - target_ns);
      if (candidate_distance < best_distance) {
        best = it;
        best_distance = candidate_distance;
      }
    }
    return best_distance <= tolerance_ns ? &best->second.boxes : nullptr;
  }

  sensor_msgs::msg::Image::ConstSharedPtr nearest_depth(
    std::int64_t target_ns, std::int64_t tolerance_ns = 150000000LL) const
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

  void flush_pending()
  {
    const auto now = SteadyClock::now();
    for (auto it = pending_.begin(); it != pending_.end();) {
      if (nearest_boxes(it->first, 5000000LL) != nullptr || now >= it->second.deadline) {
        auto message = it->second.message;
        it = pending_.erase(it);
        process_depth(std::move(message));
      } else {
        ++it;
      }
    }
    const auto cutoff = now - std::chrono::duration_cast<SteadyClock::duration>(
      std::chrono::duration<double>(2.0));
    for (auto it = boxes_.begin(); it != boxes_.end();) {
      if (it->second.receipt < cutoff) {
        it = boxes_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void on_detections(vision_msgs::msg::Detection2DArray::ConstSharedPtr message)
  {
    last_detection_wall_ = SteadyClock::now();
    const auto info = camera_info_;
    if (!info) {
      return;
    }
    std::vector<Box> boxes;
    for (const auto & detection : message->detections) {
      if (detection.results.empty()) {
        continue;
      }
      const auto & hypothesis = detection.results.front().hypothesis;
      int class_id = 0;
      try {
        class_id = std::stoi(hypothesis.class_id);
      } catch (const std::exception &) {
        continue;
      }
      if (class_id != ball_class_id_ || !std::isfinite(hypothesis.score) ||
        hypothesis.score < ball_score_threshold_)
      {
        continue;
      }
      const auto & box = detection.bbox;
      boxes.push_back(network_to_image(
        box.center.position.x, box.center.position.y, box.size_x, box.size_y,
        static_cast<int>(info->width), static_cast<int>(info->height)));
    }
    const std::int64_t key = stamp_ns(message->header.stamp);
    boxes_[key] = {SteadyClock::now(), boxes};
    const std::string frame = message->header.frame_id.empty() ?
      info->header.frame_id : message->header.frame_id;
    if (!boxes.empty() && !frame.empty()) {
      try {
        const Transform3 odom_from_camera = lookup_transform(
          odom_frame_, frame, message->header.stamp);
        auto depth_message = nearest_depth(key);
        std::optional<DepthImage> depth;
        std::optional<DepthColorCalibration> depth_cal;
        if (depth_message) {
          const auto d_info = resolve_depth_info(
            depth_message->header.frame_id, depth_message->width, depth_message->height);
          if (d_info) {
            const std::string d_frame = depth_message->header.frame_id.empty() ?
              d_info->header.frame_id : depth_message->header.frame_id;
            depth_cal = build_depth_cal(*info, *d_info, frame, d_frame, depth_message->header.stamp);
            if (depth_cal) {
              depth = decode_depth(*depth_message);
            }
          }
        }
        masker_->observe(
          key * 1.0e-9, boxes, static_cast<int>(info->width), static_cast<int>(info->height),
          intrinsics_from_message(*info), odom_from_camera,
          depth ? &*depth : nullptr, depth_cal ? &*depth_cal : nullptr);
      } catch (const tf2::TransformException & exception) {
        (void)exception;
      } catch (const std::invalid_argument & exception) {
        (void)exception;
      }
    }
    for (auto it = pending_.begin(); it != pending_.end();) {
      if (std::llabs(it->first - key) <= 5000000LL) {
        auto depth_message = it->second.message;
        it = pending_.erase(it);
        process_depth(std::move(depth_message));
      } else {
        ++it;
      }
    }
  }

  void on_ball_point(geometry_msgs::msg::PointStamped::ConstSharedPtr message)
  {
    if (message->header.frame_id.empty()) {
      return;
    }
    try {
      const Transform3 transform = lookup_transform(
        odom_frame_, message->header.frame_id, message->header.stamp);
      const Vec3 point = transform_point(
        transform, {message->point.x, message->point.y, message->point.z});
      masker_->observe_point(stamp_ns(message->header.stamp) * 1.0e-9, point);
    } catch (const tf2::TransformException & exception) {
      (void)exception;
    } catch (const std::invalid_argument & exception) {
      (void)exception;
    }
  }

  // Fits the floor around the TF prior; returns it only when the fit is valid
  // so the voxel grid otherwise keeps its odom-z height test.
  std::optional<Plane> fit_ground(
    const std::vector<Vec3> & points, const std::string & frame,
    const sensor_msgs::msg::Image & message, bool publish)
  {
    const Plane prior = ground_prior_in_camera(
      lookup_transform(base_frame_, frame, message.header.stamp));
    const auto start = SteadyClock::now();
    const GroundPlaneResult result = estimate_ground_plane(points, prior, ground_params_);
    const double fit_ms =
      std::chrono::duration<double, std::milli>(SteadyClock::now() - start).count();
    if (publish) {
      std_msgs::msg::Float64MultiArray diag;
      // valid, nx, ny, nz, camera_height, prior_camera_height, tilt_deg,
      // height_shift_m, inliers, candidates, fit_ms  (fitted plane in camera
      // frame, reported even when rejected; see `valid`)
      diag.data = {
        result.valid ? 1.0 : 0.0, result.fitted.normal.x, result.fitted.normal.y,
        result.fitted.normal.z, result.fitted.offset, prior.offset,
        result.tilt_rad * 180.0 / M_PI, result.offset_shift_m,
        static_cast<double>(result.inliers), static_cast<double>(result.candidates), fit_ms};
      ground_publisher_->publish(diag);
      std::vector<Vec3> above;
      above.reserve(points.size() / 4);
      for (const Vec3 & point : points) {
        const double height = signed_distance(result.plane, point);
        if (height >= min_obstacle_height_m_ && height <= max_obstacle_height_m_) {
          above.push_back(point);
        }
      }
      ground_cloud_publisher_->publish(pack_pointcloud2(above, message.header.stamp, frame));
      RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "ground %s: height %.3f m (tf %.3f), tilt %.2f deg, inliers %zu/%zu, %.2f ms",
        result.reason.c_str(), result.fitted.offset, prior.offset,
        result.tilt_rad * 180.0 / M_PI, result.inliers, result.candidates, fit_ms);
    }
    if (!result.valid) {
      return std::nullopt;
    }
    return result.plane;
  }

  void process_depth(sensor_msgs::msg::Image::ConstSharedPtr message)
  {
    const auto d_info = resolve_depth_info(
      message->header.frame_id, message->width, message->height);
    const std::string frame = message->header.frame_id.empty() && d_info ?
      d_info->header.frame_id : message->header.frame_id;
    if (!d_info || frame.empty() || message->width != d_info->width || message->height != d_info->height) {
      return;
    }

    const auto now = SteadyClock::now();
    const bool cloud_due = !last_cloud_wall_ ||
      now - *last_cloud_wall_ >= std::chrono::duration<double>(1.0 / cloud_rate_hz_);
    if (!publish_local_costmap_) {
      if (!(publish_cloud_ || ground_fit_) || !cloud_due) {
        return;
      }
    }

    auto depth = decode_depth(*message);
    if (!depth) {
      return;
    }
    try {
      const Transform3 odom_from_camera = lookup_transform(
        odom_frame_, frame, message->header.stamp);
      const Transform3 odom_from_base = lookup_transform(
        odom_frame_, base_frame_, message->header.stamp);
      const Transform3 camera_from_odom = inverse_rigid(odom_from_camera);
      const std::int64_t key = stamp_ns(message->header.stamp);
      const std::vector<Box> * direct_boxes = nearest_boxes(key);
      const CameraIntrinsics intrinsics = intrinsics_from_message(*d_info);
      std::optional<DepthColorCalibration> depth_cal;
      std::vector<Box> active_boxes;
      if (direct_boxes && !direct_boxes->empty()) {
        if (camera_info_) {
          const std::string c_frame = camera_info_->header.frame_id.empty() ?
            frame : camera_info_->header.frame_id;
          depth_cal = build_depth_cal(*camera_info_, *d_info, c_frame, frame, message->header.stamp);
          if (depth_cal || c_frame == frame) {
            active_boxes = *direct_boxes;
          }
        } else {
          active_boxes = *direct_boxes;
        }
      }
      if (ball_mask_) {
        masker_->mask_depth(
          key * 1.0e-9, *depth, intrinsics, &camera_from_odom,
          active_boxes, depth_cal ? &*depth_cal : nullptr);
      }
      const Vec2 robot_xy{odom_from_base.translation.x, odom_from_base.translation.y};
      const std::vector<Vec3> points = voxel_grid_->extract_points_cam(
        *depth, intrinsics, &odom_from_camera, &robot_xy);
      if (cloud_due) {
        if (publish_cloud_) {
          cloud_publisher_->publish(pack_pointcloud2(points, message->header.stamp, frame));
        }
        last_cloud_wall_ = now;
      }
      std::optional<Plane> ground;
      if (ground_fit_) {
        ground = fit_ground(points, frame, *message, cloud_due);
      }
      if (publish_local_costmap_) {
        const double stamp_s = key * 1.0e-9;
        voxel_grid_->update(
          stamp_s, *depth, intrinsics, odom_from_camera, &robot_xy,
          ground ? &*ground : nullptr);
        auto [grid, origin] = voxel_grid_->to_grid(stamp_s, robot_xy);
        nav_msgs::msg::OccupancyGrid costmap;
        costmap.header.stamp = message->header.stamp;
        costmap.header.frame_id = odom_frame_;
        costmap.info.resolution = static_cast<float>(costmap_resolution_);
        costmap.info.width = static_cast<std::uint32_t>(grid.width);
        costmap.info.height = static_cast<std::uint32_t>(grid.height);
        costmap.info.origin.position.x = origin.x;
        costmap.info.origin.position.y = origin.y;
        costmap.info.origin.orientation.w = 1.0;
        costmap.data = std::move(grid.cells);
        costmap_publisher_->publish(costmap);
      }
    } catch (const tf2::TransformException & exception) {
      (void)exception;
    } catch (const std::invalid_argument & exception) {
      (void)exception;
    }
  }

  std::string odom_frame_;
  std::string base_frame_;
  bool align_depth_{false};
  std::string depth_topic_;
  std::string camera_info_topic_;
  std::string depth_camera_info_topic_;
  std::string detections_topic_;
  std::string ball_3d_topic_;
  std::string cloud_topic_;
  std::string costmap_topic_;
  int ball_class_id_{0};
  double ball_score_threshold_{0.25};
  bool ball_mask_{true};
  double ball_hold_s_{0.85};
  double sync_wait_wall_s_{0.045};
  int stride_{4};
  double min_range_m_{0.50};
  double max_range_m_{3.0};
  double self_body_radius_m_{0.52};
  double cloud_rate_hz_{10.0};
  bool publish_cloud_{true};
  bool publish_local_costmap_{false};
  double voxel_size_{0.06};
  double voxel_decay_s_{2.5};
  double min_obstacle_height_m_{0.08};
  double max_obstacle_height_m_{0.95};
  int mark_threshold_{2};
  double costmap_resolution_{0.05};
  double costmap_size_m_{6.0};
  double tf_timeout_s_{0.05};
  bool ground_fit_{false};
  std::string ground_topic_;
  std::string ground_cloud_topic_;
  GroundPlaneParams ground_params_{};

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::unique_ptr<BallDepthMasker> masker_;
  std::unique_ptr<TemporalVoxelGrid> voxel_grid_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr depth_camera_info_;
  std::map<std::int64_t, sensor_msgs::msg::Image::ConstSharedPtr> depth_cache_;
  std::map<std::int64_t, BoxHistory> boxes_;
  std::map<std::int64_t, PendingDepth> pending_;
  std::optional<SteadyClock::time_point> last_detection_wall_;
  std::optional<SteadyClock::time_point> last_cloud_wall_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_publisher_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr ground_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr ground_cloud_publisher_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr depth_camera_info_subscription_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr ball_subscription_;
  rclcpp::TimerBase::SharedPtr flush_timer_;
};

}  // namespace humanoid_obstacle_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<humanoid_obstacle_cpp::DepthObstacleNode>());
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(rclcpp::get_logger("ball_chase_depth_obstacles"), "%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
