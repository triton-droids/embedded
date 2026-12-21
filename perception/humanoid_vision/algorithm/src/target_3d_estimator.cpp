/** @file target_3d_estimator.cpp
 * @brief Local-median depth sampling and optical-frame box-center deprojection.
 * Both overloads reject nonpositive/nonfinite depth samples. They return camera
 * coordinates, not robot/body coordinates, and do not perform synchronization.
 */
#include "humanoid_vision/target_3d_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

#include "humanoid_vision/cv_bridge_compat.hpp"
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#ifdef HUMANOID_VISION_HAS_REALSENSE
#include <librealsense2/rs.hpp>
#include <librealsense2/rsutil.h>

/** @brief Use SDK distances in meters and its distortion-aware deprojection API. */
std::optional<Eigen::Vector3f>
project_2d_to_3d(const cv::Rect2f &box, const rs2_intrinsics &intrinsics,
                 const rs2::depth_frame &depth_frame) {
  if (box.width <= 0 || box.height <= 0) {
    return std::nullopt; // Return empty optional if the bounding box is invalid
  }

  // Calculate the center of the bounding box
  float center_x = box.x + box.width / 2.0f;
  float center_y = box.y + box.height / 2.0f;

  if (center_x < 0 || center_x >= depth_frame.get_width() || center_y < 0 ||
      center_y >= depth_frame.get_height()) {
    return std::nullopt; // Return empty optional if the center is out of bounds
  }

  const int radius = std::clamp(
      static_cast<int>(std::lround(std::min(box.width, box.height) * 0.22F)), 3, 24);
  const int center_pixel_x = static_cast<int>(center_x);
  const int center_pixel_y = static_cast<int>(center_y);

  const int x_min = std::max(0, center_pixel_x - radius);
  const int x_max =
      std::min(depth_frame.get_width() - 1, center_pixel_x + radius);

  const int y_min = std::max(0, center_pixel_y - radius);
  const int y_max =
      std::min(depth_frame.get_height() - 1, center_pixel_y + radius);

  std::vector<float> valid_depths;

  for (int y = y_min; y <= y_max; ++y) {
    for (int x = x_min; x <= x_max; ++x) {
      const float value_m = depth_frame.get_distance(x, y);

      if (std::isfinite(value_m) && value_m >= 0.15F && value_m <= 8.0F) {
        valid_depths.push_back(value_m);
      }
    }
  }

  if (valid_depths.empty()) {
    return std::nullopt;
  }

  // Foreground-biased 30th percentile rejects background floor/wall spillover
  // when a ball is small, off-center, or partially occluded.
  const auto p30 = valid_depths.begin() + (valid_depths.size() * 3) / 10;
  std::nth_element(valid_depths.begin(), p30, valid_depths.end());

  const float depth_value = *p30;

  float pixel[2] = {static_cast<float>(center_x), static_cast<float>(center_y)};
  float point[3];
  rs2_deproject_pixel_to_point(point, &intrinsics, pixel, depth_value);
  return Eigen::Vector3f{point[0], point[1], point[2]};
}
#endif

/** @brief Use ROS depth encodings and a pinhole model with color intrinsics.
 * The caller supplies already aligned images; no distortion model is evaluated.
 */

std::optional<Eigen::Vector3f> project_2d_to_3d(
    const cv::Rect2f &box,
    const sensor_msgs::msg::Image::ConstSharedPtr &depth_msg,
    const sensor_msgs::msg::CameraInfo::ConstSharedPtr &camera_info) {
  if (!depth_msg || !camera_info || box.width <= 0.0F || box.height <= 0.0F) {
    return std::nullopt;
  }

  const int center_x = static_cast<int>(std::lround(box.x + box.width * 0.5F));

  const int center_y = static_cast<int>(std::lround(box.y + box.height * 0.5F));

  if (center_x < 0 || center_x >= static_cast<int>(depth_msg->width) ||
      center_y < 0 || center_y >= static_cast<int>(depth_msg->height)) {
    return std::nullopt;
  }

  const cv_bridge::CvImageConstPtr depth_cv =
      cv_bridge::toCvShare(depth_msg, depth_msg->encoding);

  std::vector<float> valid_depths;
  const int radius = std::clamp(
      static_cast<int>(std::lround(std::min(box.width, box.height) * 0.22F)), 3, 24);

  const int x_min = std::max(0, center_x - radius);
  const int x_max =
      std::min(static_cast<int>(depth_msg->width) - 1, center_x + radius);

  const int y_min = std::max(0, center_y - radius);
  const int y_max =
      std::min(static_cast<int>(depth_msg->height) - 1, center_y + radius);

  for (int y = y_min; y <= y_max; ++y) {
    for (int x = x_min; x <= x_max; ++x) {
      float value_m = 0.0F;

      // Normalize both supported encodings to meters before robust sampling.
      if (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_16UC1) {
        const std::uint16_t value_mm = depth_cv->image.at<std::uint16_t>(y, x);

        value_m = static_cast<float>(value_mm) * 0.001F;
      } else if (depth_msg->encoding ==
                 sensor_msgs::image_encodings::TYPE_32FC1) {
        value_m = depth_cv->image.at<float>(y, x);
      } else {
        return std::nullopt;
      }

      if (std::isfinite(value_m) && value_m >= 0.15F && value_m <= 8.0F) {
        valid_depths.push_back(value_m);
      }
    }
  }

  if (valid_depths.empty()) {
    return std::nullopt;
  }

  // Foreground-biased 30th percentile rejects background floor/wall spillover.
  const auto p30 = valid_depths.begin() + (valid_depths.size() * 3) / 10;

  std::nth_element(valid_depths.begin(), p30, valid_depths.end());

  const float depth_m = *p30;

  if (!std::isfinite(depth_m) || depth_m <= 0.0F) {
    return std::nullopt;
  }

  // K is row-major [fx, 0, cx; 0, fy, cy; 0, 0, 1]. The measured depth is Z
  // along the optical axis, not Euclidean range along the center pixel ray.
  const float fx = static_cast<float>(camera_info->k[0]);
  const float fy = static_cast<float>(camera_info->k[4]);
  const float cx = static_cast<float>(camera_info->k[2]);
  const float cy = static_cast<float>(camera_info->k[5]);

  if (fx <= 0.0F || fy <= 0.0F) {
    return std::nullopt;
  }

  // Optical convention: +X right, +Y down, +Z forward, all in meters.
  const float x = (static_cast<float>(center_x) - cx) * depth_m / fx;

  const float y = (static_cast<float>(center_y) - cy) * depth_m / fy;

  return Eigen::Vector3f{x, y, depth_m};
}

std::optional<Eigen::Vector3f> project_2d_to_3d(
    const cv::Rect2f &box,
    const sensor_msgs::msg::Image::ConstSharedPtr &depth_msg,
    const sensor_msgs::msg::CameraInfo::ConstSharedPtr &color_info,
    const sensor_msgs::msg::CameraInfo::ConstSharedPtr &depth_info,
    const Eigen::Matrix3f &r_color_from_depth,
    const Eigen::Vector3f &t_color_from_depth) {
  if (!depth_msg || !color_info || !depth_info ||
      box.width <= 0.0F || box.height <= 0.0F ||
      depth_msg->width != depth_info->width ||
      depth_msg->height != depth_info->height) {
    return std::nullopt;
  }
  const float fx_c = static_cast<float>(color_info->k[0]);
  const float fy_c = static_cast<float>(color_info->k[4]);
  const float cx_c = static_cast<float>(color_info->k[2]);
  const float cy_c = static_cast<float>(color_info->k[5]);
  const float fx_d = static_cast<float>(depth_info->k[0]);
  const float fy_d = static_cast<float>(depth_info->k[4]);
  const float cx_d = static_cast<float>(depth_info->k[2]);
  const float cy_d = static_cast<float>(depth_info->k[5]);
  if (fx_c <= 0.0F || fy_c <= 0.0F || fx_d <= 0.0F || fy_d <= 0.0F) {
    return std::nullopt;
  }

  const float center_x = box.x + box.width * 0.5F;
  const float center_y = box.y + box.height * 0.5F;
  if (center_x < 0.0F || center_x >= static_cast<float>(color_info->width) ||
      center_y < 0.0F || center_y >= static_cast<float>(color_info->height)) {
    return std::nullopt;
  }

  // Ensure the color ROI covers at least ~1.5 native depth pixels on each side.
  const float scale_x = fx_c / fx_d;
  const float scale_y = fy_c / fy_d;
  const float base_r = std::clamp(std::min(box.width, box.height) * 0.22F, 3.0F, 48.0F);
  const float rx = std::max(base_r, 1.5F * scale_x);
  const float ry = std::max(base_r, 1.5F * scale_y);
  const float u0 = std::clamp(center_x - rx, 0.0F, static_cast<float>(color_info->width - 1));
  const float u1 = std::clamp(center_x + rx, 0.0F, static_cast<float>(color_info->width - 1));
  const float v0 = std::clamp(center_y - ry, 0.0F, static_cast<float>(color_info->height - 1));
  const float v1 = std::clamp(center_y + ry, 0.0F, static_cast<float>(color_info->height - 1));

  // Compute tight search window in native depth by back-projecting ROI corners at [z_min, z_max].
  const Eigen::Matrix3f r_dc = r_color_from_depth.transpose();
  const int dw = static_cast<int>(depth_msg->width);
  const int dh = static_cast<int>(depth_msg->height);
  float min_ud = static_cast<float>(dw);
  float max_ud = 0.0F;
  float min_vd = static_cast<float>(dh);
  float max_vd = 0.0F;
  bool any_corner = false;
  for (float uc : {u0, u1}) {
    for (float vc : {v0, v1}) {
      for (float z : {0.15F, 8.0F}) {
        const Eigen::Vector3f p_c((uc - cx_c) * z / fx_c, (vc - cy_c) * z / fy_c, z);
        const Eigen::Vector3f p_d = r_dc * (p_c - t_color_from_depth);
        if (p_d.z() > 1e-3F) {
          const float ud = fx_d * p_d.x() / p_d.z() + cx_d;
          const float vd = fy_d * p_d.y() / p_d.z() + cy_d;
          min_ud = std::min(min_ud, ud);
          max_ud = std::max(max_ud, ud);
          min_vd = std::min(min_vd, vd);
          max_vd = std::max(max_vd, vd);
          any_corner = true;
        }
      }
    }
  }
  const int x_min = any_corner ? std::max(0, static_cast<int>(std::floor(min_ud)) - 2) : 0;
  const int x_max = any_corner ? std::min(dw - 1, static_cast<int>(std::ceil(max_ud)) + 2) : (dw - 1);
  const int y_min = any_corner ? std::max(0, static_cast<int>(std::floor(min_vd)) - 2) : 0;
  const int y_max = any_corner ? std::min(dh - 1, static_cast<int>(std::ceil(max_vd)) + 2) : (dh - 1);

  const cv_bridge::CvImageConstPtr depth_cv =
      cv_bridge::toCvShare(depth_msg, depth_msg->encoding);
  const bool is_16u = (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_16UC1);
  const bool is_32f = (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_32FC1);
  if (!is_16u && !is_32f) {
    return std::nullopt;
  }

  std::vector<float> valid_depths;
  for (int y = y_min; y <= y_max; ++y) {
    for (int x = x_min; x <= x_max; ++x) {
      const float z_d = is_16u
          ? static_cast<float>(depth_cv->image.at<std::uint16_t>(y, x)) * 0.001F
          : depth_cv->image.at<float>(y, x);
      if (!std::isfinite(z_d) || z_d < 0.15F || z_d > 8.0F) {
        continue;
      }
      const Eigen::Vector3f p_d(
          (static_cast<float>(x) - cx_d) * z_d / fx_d,
          (static_cast<float>(y) - cy_d) * z_d / fy_d,
          z_d);
      const Eigen::Vector3f p_c = r_color_from_depth * p_d + t_color_from_depth;
      if (p_c.z() < 0.15F || p_c.z() > 8.0F) {
        continue;
      }
      const float uc = fx_c * p_c.x() / p_c.z() + cx_c;
      const float vc = fy_c * p_c.y() / p_c.z() + cy_c;
      if (uc >= u0 && uc <= u1 && vc >= v0 && vc <= v1) {
        valid_depths.push_back(p_c.z());
      }
    }
  }

  if (valid_depths.empty()) {
    return std::nullopt;
  }
  const auto p30 = valid_depths.begin() + (valid_depths.size() * 3) / 10;
  std::nth_element(valid_depths.begin(), p30, valid_depths.end());
  const float depth_m = *p30;
  if (!std::isfinite(depth_m) || depth_m <= 0.0F) {
    return std::nullopt;
  }
  const float x_c = (center_x - cx_c) * depth_m / fx_c;
  const float y_c = (center_y - cy_c) * depth_m / fy_c;
  return Eigen::Vector3f{x_c, y_c, depth_m};
}
