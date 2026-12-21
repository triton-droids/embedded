#include "humanoid_obstacle_cpp/depth_projection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace humanoid_obstacle_cpp
{
namespace
{

bool approx_equal(double a, double b, double tol = 1.0e-6)
{
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

bool valid_transform_values(const Transform3 & transform)
{
  if (!std::isfinite(transform.translation.x) ||
    !std::isfinite(transform.translation.y) ||
    !std::isfinite(transform.translation.z))
  {
    return false;
  }
  return std::all_of(
    transform.rotation.data.begin(), transform.rotation.data.end(),
    [](double v) {return std::isfinite(v);});
}

std::optional<double> median_mm(std::vector<float> values, double min_mm, double max_mm, std::size_t min_count)
{
  values.erase(
    std::remove_if(
      values.begin(), values.end(),
      [min_mm, max_mm](float v) {return !std::isfinite(v) || v <= min_mm || v >= max_mm;}),
    values.end());
  if (values.size() < min_count) {
    return std::nullopt;
  }
  const std::size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
  double result = values[mid];
  if (values.size() % 2 == 0) {
    const auto lower = std::max_element(
      values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    result = 0.5 * (result + *lower);
  }
  return result;
}

}  // namespace

DepthColorCalibration DepthColorCalibration::aligned(
  const CameraIntrinsics & intrinsics, int width, int height)
{
  DepthColorCalibration cal;
  cal.color_intrinsics = intrinsics;
  cal.color_width = width;
  cal.color_height = height;
  cal.depth_intrinsics = intrinsics;
  cal.depth_width = width;
  cal.depth_height = height;
  cal.color_from_depth = Transform3{};
  return cal;
}

bool DepthColorCalibration::valid() const
{
  return color_width > 0 && color_height > 0 &&
         depth_width > 0 && depth_height > 0 &&
         color_intrinsics.valid() && depth_intrinsics.valid() &&
         valid_transform_values(color_from_depth);
}

bool DepthColorCalibration::is_aligned() const
{
  if (color_width != depth_width || color_height != depth_height) {
    return false;
  }
  if (!approx_equal(color_intrinsics.fx, depth_intrinsics.fx) ||
    !approx_equal(color_intrinsics.fy, depth_intrinsics.fy) ||
    !approx_equal(color_intrinsics.cx, depth_intrinsics.cx) ||
    !approx_equal(color_intrinsics.cy, depth_intrinsics.cy))
  {
    return false;
  }
  const std::array<double, 9> eye{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  for (std::size_t i = 0; i < 9; ++i) {
    if (!approx_equal(color_from_depth.rotation.data[i], eye[i])) {
      return false;
    }
  }
  return approx_equal(color_from_depth.translation.x, 0.0) &&
         approx_equal(color_from_depth.translation.y, 0.0) &&
         approx_equal(color_from_depth.translation.z, 0.0);
}

DepthWindow depth_search_window_for_color_roi(
  double u0, double v0, double u1, double v1,
  const DepthColorCalibration & cal,
  double z_min_m, double z_max_m, int pad_px)
{
  const double u_lo = std::clamp(std::min(u0, u1), 0.0, static_cast<double>(cal.color_width - 1));
  const double u_hi = std::clamp(std::max(u0, u1), 0.0, static_cast<double>(cal.color_width - 1));
  const double v_lo = std::clamp(std::min(v0, v1), 0.0, static_cast<double>(cal.color_height - 1));
  const double v_hi = std::clamp(std::max(v0, v1), 0.0, static_cast<double>(cal.color_height - 1));

  const Transform3 depth_from_color = inverse_rigid(cal.color_from_depth);
  const auto & kc = cal.color_intrinsics;
  const auto & kd = cal.depth_intrinsics;

  double min_ud = std::numeric_limits<double>::infinity();
  double max_ud = -std::numeric_limits<double>::infinity();
  double min_vd = std::numeric_limits<double>::infinity();
  double max_vd = -std::numeric_limits<double>::infinity();
  bool any = false;

  const std::array<double, 2> us{u_lo, u_hi};
  const std::array<double, 2> vs{v_lo, v_hi};
  const std::array<double, 2> zs{z_min_m, z_max_m};
  for (double uc : us) {
    const double rx = (uc - kc.cx) / kc.fx;
    for (double vc : vs) {
      const double ry = (vc - kc.cy) / kc.fy;
      for (double z : zs) {
        const Vec3 p_c{rx * z, ry * z, z};
        const Vec3 p_d = transform_point(depth_from_color, p_c);
        if (p_d.z > 1.0e-3) {
          const double ud = kd.fx * p_d.x / p_d.z + kd.cx;
          const double vd = kd.fy * p_d.y / p_d.z + kd.cy;
          min_ud = std::min(min_ud, ud);
          max_ud = std::max(max_ud, ud);
          min_vd = std::min(min_vd, vd);
          max_vd = std::max(max_vd, vd);
          any = true;
        }
      }
    }
  }
  if (!any) {
    return {0, 0, cal.depth_width, cal.depth_height};
  }
  return {
    std::max(0, static_cast<int>(std::floor(min_ud)) - pad_px),
    std::max(0, static_cast<int>(std::floor(min_vd)) - pad_px),
    std::min(cal.depth_width, static_cast<int>(std::ceil(max_ud)) + pad_px + 1),
    std::min(cal.depth_height, static_cast<int>(std::ceil(max_vd)) + pad_px + 1)};
}

std::vector<float> sample_depth_mm_in_color_roi(
  const DepthImage & depth_mm,
  double u0, double v0, double u1, double v1,
  const DepthColorCalibration & cal,
  double z_min_m, double z_max_m)
{
  std::vector<float> samples;
  if (!depth_mm.valid() || !cal.valid() ||
    depth_mm.width != static_cast<std::size_t>(cal.depth_width) ||
    depth_mm.height != static_cast<std::size_t>(cal.depth_height))
  {
    return samples;
  }
  const double u_lo = std::min(u0, u1);
  const double u_hi = std::max(u0, u1);
  const double v_lo = std::min(v0, v1);
  const double v_hi = std::max(v0, v1);

  if (cal.is_aligned()) {
    const int x0 = std::max(0, static_cast<int>(std::floor(u_lo)));
    const int x1 = std::min(cal.depth_width, static_cast<int>(std::ceil(u_hi)) + 1);
    const int y0 = std::max(0, static_cast<int>(std::floor(v_lo)));
    const int y1 = std::min(cal.depth_height, static_cast<int>(std::ceil(v_hi)) + 1);
    if (x1 <= x0 || y1 <= y0) {
      return samples;
    }
    samples.reserve(static_cast<std::size_t>(x1 - x0) * static_cast<std::size_t>(y1 - y0));
    const double min_mm = z_min_m * 1000.0;
    const double max_mm = z_max_m * 1000.0;
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        const float mm = depth_mm.at(static_cast<std::size_t>(y), static_cast<std::size_t>(x));
        if (std::isfinite(mm) && mm > min_mm && mm < max_mm) {
          samples.push_back(mm);
        }
      }
    }
    return samples;
  }

  const DepthWindow win = depth_search_window_for_color_roi(
    u_lo, v_lo, u_hi, v_hi, cal, std::max(0.05, z_min_m), z_max_m, 2);
  if (win.x1 <= win.x0 || win.y1 <= win.y0) {
    return samples;
  }

  const auto & kd = cal.depth_intrinsics;
  const auto & kc = cal.color_intrinsics;
  const auto & tf = cal.color_from_depth;
  samples.reserve(static_cast<std::size_t>(win.x1 - win.x0) * static_cast<std::size_t>(win.y1 - win.y0));

  for (int y = win.y0; y < win.y1; ++y) {
    const double ry = (static_cast<double>(y) - kd.cy) / kd.fy;
    for (int x = win.x0; x < win.x1; ++x) {
      const double z_d = static_cast<double>(
        depth_mm.at(static_cast<std::size_t>(y), static_cast<std::size_t>(x))) * 1.0e-3;
      if (!std::isfinite(z_d) || z_d <= z_min_m || z_d >= z_max_m) {
        continue;
      }
      const Vec3 p_d{(static_cast<double>(x) - kd.cx) * z_d / kd.fx, ry * z_d, z_d};
      const Vec3 p_c = transform_point(tf, p_d);
      if (p_c.z <= std::max(1.0e-4, z_min_m) || p_c.z >= z_max_m) {
        continue;
      }
      const double uc = kc.fx * p_c.x / p_c.z + kc.cx;
      const double vc = kc.fy * p_c.y / p_c.z + kc.cy;
      if (uc >= u_lo && uc <= u_hi && vc >= v_lo && vc <= v_hi) {
        samples.push_back(static_cast<float>(p_c.z * 1000.0));
      }
    }
  }
  return samples;
}

std::optional<Box> map_color_box_to_depth_box(
  const Box & color_box,
  const DepthColorCalibration & cal,
  const DepthImage * depth_mm,
  double z_min_m, double z_max_m, double margin_depth_px)
{
  if (!cal.valid() || !std::isfinite(color_box.u) || !std::isfinite(color_box.v) ||
    !std::isfinite(color_box.width) || !std::isfinite(color_box.height) ||
    color_box.width <= 0.0 || color_box.height <= 0.0)
  {
    return std::nullopt;
  }
  if (cal.is_aligned()) {
    return Box{
      color_box.u, color_box.v,
      color_box.width + 2.0 * margin_depth_px,
      color_box.height + 2.0 * margin_depth_px};
  }
  const double u0 = color_box.u - 0.5 * color_box.width;
  const double u1 = color_box.u + 0.5 * color_box.width;
  const double v0 = color_box.v - 0.5 * color_box.height;
  const double v1 = color_box.v + 0.5 * color_box.height;

  double z_lo = z_min_m;
  double z_hi = z_max_m;
  if (depth_mm != nullptr) {
    auto vals = sample_depth_mm_in_color_roi(*depth_mm, u0, v0, u1, v1, cal, z_min_m, z_max_m);
    if (const auto z_mm = median_mm(std::move(vals), z_min_m * 1000.0, z_max_m * 1000.0, 3)) {
      const double z_est = *z_mm * 1.0e-3;
      z_lo = std::max(z_min_m, z_est * 0.85);
      z_hi = std::min(z_max_m, z_est * 1.15);
    }
  }
  const DepthWindow win = depth_search_window_for_color_roi(
    u0, v0, u1, v1, cal, z_lo, z_hi, static_cast<int>(std::ceil(margin_depth_px)));
  if (win.x1 <= win.x0 || win.y1 <= win.y0) {
    return std::nullopt;
  }
  return Box{
    0.5 * (win.x0 + win.x1), 0.5 * (win.y0 + win.y1),
    static_cast<double>(win.x1 - win.x0), static_cast<double>(win.y1 - win.y0)};
}

void mask_color_boxes_in_native_depth(
  DepthImage & depth_mm,
  const std::vector<Box> & color_boxes,
  const DepthColorCalibration & cal,
  int margin_depth_px,
  double z_min_m, double z_max_m)
{
  if (color_boxes.empty() || !depth_mm.valid() || !cal.valid() ||
    depth_mm.width != static_cast<std::size_t>(cal.depth_width) ||
    depth_mm.height != static_cast<std::size_t>(cal.depth_height))
  {
    return;
  }
  if (cal.is_aligned()) {
    const int width = static_cast<int>(depth_mm.width);
    const int height = static_cast<int>(depth_mm.height);
    for (const Box & box : color_boxes) {
      const int x0 = std::max(0, static_cast<int>(std::floor(box.u - 0.5 * box.width)) - margin_depth_px);
      const int y0 = std::max(0, static_cast<int>(std::floor(box.v - 0.5 * box.height)) - margin_depth_px);
      const int x1 = std::min(width, static_cast<int>(std::ceil(box.u + 0.5 * box.width)) + margin_depth_px);
      const int y1 = std::min(height, static_cast<int>(std::ceil(box.v + 0.5 * box.height)) + margin_depth_px);
      for (int y = y0; y < y1; ++y) {
        std::fill(
          depth_mm.millimetres.begin() + static_cast<std::ptrdiff_t>(y * width + x0),
          depth_mm.millimetres.begin() + static_cast<std::ptrdiff_t>(y * width + x1), 0.0F);
      }
    }
    return;
  }

  const auto & kd = cal.depth_intrinsics;
  const auto & kc = cal.color_intrinsics;
  const auto & tf = cal.color_from_depth;
  const double margin_cx = static_cast<double>(margin_depth_px) * (kc.fx / kd.fx);
  const double margin_cy = static_cast<double>(margin_depth_px) * (kc.fy / kd.fy);

  for (const Box & box : color_boxes) {
    if (!std::isfinite(box.u) || !std::isfinite(box.v) ||
      !std::isfinite(box.width) || !std::isfinite(box.height) ||
      box.width <= 0.0 || box.height <= 0.0)
    {
      continue;
    }
    const double u0 = box.u - 0.5 * box.width - margin_cx;
    const double u1 = box.u + 0.5 * box.width + margin_cx;
    const double v0 = box.v - 0.5 * box.height - margin_cy;
    const double v1 = box.v + 0.5 * box.height + margin_cy;
    const DepthWindow win = depth_search_window_for_color_roi(u0, v0, u1, v1, cal, z_min_m, z_max_m, 2);
    for (int y = win.y0; y < win.y1; ++y) {
      const double ry = (static_cast<double>(y) - kd.cy) / kd.fy;
      for (int x = win.x0; x < win.x1; ++x) {
        float & cell = depth_mm.at(static_cast<std::size_t>(y), static_cast<std::size_t>(x));
        const double z_d = static_cast<double>(cell) * 1.0e-3;
        if (!std::isfinite(z_d) || z_d < z_min_m || z_d > z_max_m) {
          continue;
        }
        const Vec3 p_d{(static_cast<double>(x) - kd.cx) * z_d / kd.fx, ry * z_d, z_d};
        const Vec3 p_c = transform_point(tf, p_d);
        if (p_c.z <= 1.0e-4) {
          continue;
        }
        const double uc = kc.fx * p_c.x / p_c.z + kc.cx;
        const double vc = kc.fy * p_c.y / p_c.z + kc.cy;
        if (uc >= u0 && uc <= u1 && vc >= v0 && vc <= v1) {
          cell = 0.0F;
        }
      }
    }
  }
}

}  // namespace humanoid_obstacle_cpp
