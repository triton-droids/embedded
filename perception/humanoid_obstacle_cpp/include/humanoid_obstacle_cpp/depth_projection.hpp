#pragma once

#include <optional>
#include <vector>

#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace humanoid_obstacle_cpp
{

struct DepthColorCalibration
{
  CameraIntrinsics color_intrinsics{};
  int color_width{0};
  int color_height{0};
  CameraIntrinsics depth_intrinsics{};
  int depth_width{0};
  int depth_height{0};
  Transform3 color_from_depth{};

  static DepthColorCalibration aligned(const CameraIntrinsics & intrinsics, int width, int height);
  bool valid() const;
  bool is_aligned() const;
};

struct DepthWindow
{
  int x0{0};
  int y0{0};
  int x1{0};
  int y1{0};
};

DepthWindow depth_search_window_for_color_roi(
  double u0, double v0, double u1, double v1,
  const DepthColorCalibration & cal,
  double z_min_m = 0.15, double z_max_m = 10.0, int pad_px = 2);

std::vector<float> sample_depth_mm_in_color_roi(
  const DepthImage & depth_mm,
  double u0, double v0, double u1, double v1,
  const DepthColorCalibration & cal,
  double z_min_m = 0.10, double z_max_m = 10.0);

std::optional<Box> map_color_box_to_depth_box(
  const Box & color_box,
  const DepthColorCalibration & cal,
  const DepthImage * depth_mm = nullptr,
  double z_min_m = 0.30, double z_max_m = 6.0, double margin_depth_px = 0.0);

void mask_color_boxes_in_native_depth(
  DepthImage & depth_mm,
  const std::vector<Box> & color_boxes,
  const DepthColorCalibration & cal,
  int margin_depth_px = 18,
  double z_min_m = 0.20, double z_max_m = 6.0);

}  // namespace humanoid_obstacle_cpp
