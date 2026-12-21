#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "humanoid_obstacle_cpp/depth_projection.hpp"
#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace humanoid_obstacle_cpp
{
namespace
{

DepthColorCalibration make_d435_cal()
{
  DepthColorCalibration cal;
  // Color: 1280x720 (~69 deg HFOV -> fx ~ 920 px)
  cal.color_width = 1280;
  cal.color_height = 720;
  cal.color_intrinsics = {920.0, 920.0, 640.0, 360.0};
  // Native depth: 640x480 (~87 deg HFOV -> fx ~ 384 px)
  cal.depth_width = 640;
  cal.depth_height = 480;
  cal.depth_intrinsics = {384.0, 384.0, 320.0, 240.0};
  // Realistic D435 depth->color extrinsic: 15 mm X baseline + slight yaw (0.01 rad)
  const double a = 0.01;
  cal.color_from_depth.rotation.data = {
    std::cos(a), 0.0, std::sin(a),
    0.0, 1.0, 0.0,
    -std::sin(a), 0.0, std::cos(a)};
  cal.color_from_depth.translation = {0.015, 0.002, -0.001};
  return cal;
}

// Simulate realsense2_camera align_depth by splatting native depth into color grid.
DepthImage simulate_align_depth(const DepthImage & native_depth, const DepthColorCalibration & cal)
{
  DepthImage aligned;
  aligned.width = static_cast<std::size_t>(cal.color_width);
  aligned.height = static_cast<std::size_t>(cal.color_height);
  aligned.millimetres.assign(aligned.width * aligned.height, 0.0F);
  const auto & kd = cal.depth_intrinsics;
  const auto & kc = cal.color_intrinsics;
  for (int y = 0; y < cal.depth_height; ++y) {
    for (int x = 0; x < cal.depth_width; ++x) {
      const float mm = native_depth.at(static_cast<std::size_t>(y), static_cast<std::size_t>(x));
      if (mm <= 0.0F) {
        continue;
      }
      const double z = static_cast<double>(mm) * 1.0e-3;
      const Vec3 p_d{(x - kd.cx) * z / kd.fx, (y - kd.cy) * z / kd.fy, z};
      const Vec3 p_c = transform_point(cal.color_from_depth, p_d);
      if (p_c.z <= 0.05) {
        continue;
      }
      const int uc = static_cast<int>(std::lround(kc.fx * p_c.x / p_c.z + kc.cx));
      const int vc = static_cast<int>(std::lround(kc.fy * p_c.y / p_c.z + kc.cy));
      if (uc >= 0 && uc < cal.color_width && vc >= 0 && vc < cal.color_height) {
        float & dst = aligned.at(static_cast<std::size_t>(vc), static_cast<std::size_t>(uc));
        const float zc_mm = static_cast<float>(p_c.z * 1000.0);
        if (dst == 0.0F || zc_mm < dst) {
          dst = zc_mm;
        }
      }
    }
  }
  return aligned;
}

TEST(DepthProjectionTest, MatchesAlignDepthWithinOneDepthPixel)
{
  const DepthColorCalibration cal = make_d435_cal();
  // Place a planar target (ball front face) at color-frame 3D point (0.25, -0.05, 1.80) m.
  const Vec3 target_color{0.25, -0.05, 1.80};
  const Transform3 depth_from_color = inverse_rigid(cal.color_from_depth);
  const Vec3 target_depth = transform_point(depth_from_color, target_color);

  const double u_c_true = cal.color_intrinsics.fx * target_color.x / target_color.z + cal.color_intrinsics.cx;
  const double v_c_true = cal.color_intrinsics.fy * target_color.y / target_color.z + cal.color_intrinsics.cy;
  const double u_d_true = cal.depth_intrinsics.fx * target_depth.x / target_depth.z + cal.depth_intrinsics.cx;
  const double v_d_true = cal.depth_intrinsics.fy * target_depth.y / target_depth.z + cal.depth_intrinsics.cy;

  DepthImage native;
  native.width = static_cast<std::size_t>(cal.depth_width);
  native.height = static_cast<std::size_t>(cal.depth_height);
  native.millimetres.assign(native.width * native.height, 4500.0F);  // far background wall

  // Paint a 16-px radius patch around the ball in native depth.
  for (int y = static_cast<int>(v_d_true) - 12; y <= static_cast<int>(v_d_true) + 12; ++y) {
    for (int x = static_cast<int>(u_d_true) - 12; x <= static_cast<int>(u_d_true) + 12; ++x) {
      if (x >= 0 && x < cal.depth_width && y >= 0 && y < cal.depth_height) {
        native.at(static_cast<std::size_t>(y), static_cast<std::size_t>(x)) =
          static_cast<float>(target_depth.z * 1000.0);
      }
    }
  }

  const DepthImage aligned = simulate_align_depth(native, cal);
  const Box color_box{u_c_true, v_c_true, 80.0, 80.0};

  // Native local projection samples vs aligned depth samples inside inner ROI.
  const auto native_samples = sample_depth_mm_in_color_roi(
    native, u_c_true - 20.0, v_c_true - 20.0, u_c_true + 20.0, v_c_true + 20.0, cal);
  ASSERT_GE(native_samples.size(), 10U);

  std::vector<float> aligned_samples;
  for (int y = static_cast<int>(v_c_true) - 20; y <= static_cast<int>(v_c_true) + 20; ++y) {
    for (int x = static_cast<int>(u_c_true) - 20; x <= static_cast<int>(u_c_true) + 20; ++x) {
      const float v = aligned.at(static_cast<std::size_t>(y), static_cast<std::size_t>(x));
      if (v > 100.0F) {
        aligned_samples.push_back(v);
      }
    }
  }
  ASSERT_GE(aligned_samples.size(), 10U);

  auto med = [](std::vector<float> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
  EXPECT_NEAR(med(native_samples), med(aligned_samples), 1.5F);
  EXPECT_NEAR(med(native_samples), static_cast<float>(target_color.z * 1000.0), 3.0F);

  // Mapped depth box center must be within 1 depth pixel of true projected depth center.
  const auto depth_box = map_color_box_to_depth_box(color_box, cal, &native);
  ASSERT_TRUE(depth_box.has_value());
  EXPECT_NEAR(depth_box->u, u_d_true, 1.0);
  EXPECT_NEAR(depth_box->v, v_d_true, 1.0);
}

TEST(DepthProjectionTest, MaskColorBoxesClearsBallAndKeepsBackgroundObstacle)
{
  const DepthColorCalibration cal = make_d435_cal();
  const Vec3 ball_c{0.0, 0.1, 1.5};
  const Vec3 obs_c{0.7, 0.0, 1.5};
  const Transform3 d_from_c = inverse_rigid(cal.color_from_depth);
  const Vec3 ball_d = transform_point(d_from_c, ball_c);
  const Vec3 obs_d = transform_point(d_from_c, obs_c);

  const int ub = static_cast<int>(std::lround(cal.depth_intrinsics.fx * ball_d.x / ball_d.z + cal.depth_intrinsics.cx));
  const int vb = static_cast<int>(std::lround(cal.depth_intrinsics.fy * ball_d.y / ball_d.z + cal.depth_intrinsics.cy));
  const int uo = static_cast<int>(std::lround(cal.depth_intrinsics.fx * obs_d.x / obs_d.z + cal.depth_intrinsics.cx));
  const int vo = static_cast<int>(std::lround(cal.depth_intrinsics.fy * obs_d.y / obs_d.z + cal.depth_intrinsics.cy));

  DepthImage native;
  native.width = static_cast<std::size_t>(cal.depth_width);
  native.height = static_cast<std::size_t>(cal.depth_height);
  native.millimetres.assign(native.width * native.height, 0.0F);
  for (int dy = -6; dy <= 6; ++dy) {
    for (int dx = -6; dx <= 6; ++dx) {
      native.at(static_cast<std::size_t>(vb + dy), static_cast<std::size_t>(ub + dx)) =
        static_cast<float>(ball_d.z * 1000.0);
      native.at(static_cast<std::size_t>(vo + dy), static_cast<std::size_t>(uo + dx)) =
        static_cast<float>(obs_d.z * 1000.0);
    }
  }

  const double uc = cal.color_intrinsics.fx * ball_c.x / ball_c.z + cal.color_intrinsics.cx;
  const double vc = cal.color_intrinsics.fy * ball_c.y / ball_c.z + cal.color_intrinsics.cy;
  BallDepthMasker masker;
  masker.mask_depth(1.0, native, cal.depth_intrinsics, nullptr, {Box{uc, vc, 100.0, 100.0}}, &cal);

  EXPECT_FLOAT_EQ(native.at(static_cast<std::size_t>(vb), static_cast<std::size_t>(ub)), 0.0F);
  EXPECT_GT(native.at(static_cast<std::size_t>(vo), static_cast<std::size_t>(uo)), 1000.0F);
}

}  // namespace
}  // namespace humanoid_obstacle_cpp
