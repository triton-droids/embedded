#include <cmath>
#include <random>
#include <vector>

#include "gtest/gtest.h"

#include "humanoid_obstacle_cpp/ground_plane.hpp"
#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace hoc = humanoid_obstacle_cpp;

namespace
{

constexpr double kDeg = M_PI / 180.0;

hoc::CameraIntrinsics camera()
{
  return {500.0, 500.0, 320.0, 240.0};
}

// Optical camera (z forward, y down) at `height`, looking along base +x and
// pitched down by `pitch` (rad); `roll` rotates about the viewing axis.
hoc::Transform3 base_from_camera(double height, double pitch, double roll = 0.0)
{
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const double cr = std::cos(roll), sr = std::sin(roll);
  // R = Ry(pitch) * Rx(roll) * R_optical
  const double ry[9] = {cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp};
  const double rx[9] = {1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr};
  const double ro[9] = {0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0};
  double tmp[9] = {}, out[9] = {};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        tmp[i * 3 + j] += ry[i * 3 + k] * rx[k * 3 + j];
      }
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        out[i * 3 + j] += tmp[i * 3 + k] * ro[k * 3 + j];
      }
    }
  }
  hoc::Transform3 t;
  for (int i = 0; i < 9; ++i) {
    t.rotation.data[static_cast<std::size_t>(i)] = out[i];
  }
  t.translation = {0.0, 0.0, height};
  return t;
}

std::vector<hoc::Vec3> to_camera(const hoc::Transform3 & base_from_cam, const std::vector<hoc::Vec3> & base)
{
  const hoc::Transform3 cam_from_base = hoc::inverse_rigid(base_from_cam);
  std::vector<hoc::Vec3> out;
  out.reserve(base.size());
  for (const auto & p : base) {
    out.push_back(hoc::transform_point(cam_from_base, p));
  }
  return out;
}

// Depth image of an infinite floor seen by `truth` (base_from_camera).
hoc::DepthImage render_floor(const hoc::Transform3 & truth)
{
  const auto intr = camera();
  const hoc::Plane plane = hoc::ground_prior_in_camera(truth);
  hoc::DepthImage depth{640, 480, std::vector<float>(640U * 480U, 0.0F)};
  for (std::size_t row = 0; row < depth.height; ++row) {
    for (std::size_t col = 0; col < depth.width; ++col) {
      const hoc::Vec3 ray{
        (static_cast<double>(col) - intr.cx) / intr.fx,
        (static_cast<double>(row) - intr.cy) / intr.fy, 1.0};
      const double denom = plane.normal.x * ray.x + plane.normal.y * ray.y + plane.normal.z * ray.z;
      if (denom < -1.0e-9) {
        const double z = -plane.offset / denom;
        depth.at(row, col) = static_cast<float>(z * 1000.0);
      }
    }
  }
  return depth;
}

std::size_t occupied(const hoc::Grid & grid)
{
  std::size_t n = 0;
  for (auto c : grid.cells) {
    n += c > 0 ? 1U : 0U;
  }
  return n;
}

}  // namespace

TEST(GroundPlane, PriorFromTransformGivesCameraHeight)
{
  const auto t = base_from_camera(0.50, 30.0 * kDeg);
  const hoc::Plane prior = hoc::ground_prior_in_camera(t);
  EXPECT_NEAR(prior.offset, 0.50, 1e-9);
  // A ground point 2 m ahead is on the plane; one 0.3 m above it is 0.3 m high.
  const auto cam = to_camera(t, {{2.0, 0.4, 0.0}, {2.0, 0.4, 0.3}});
  EXPECT_NEAR(hoc::signed_distance(prior, cam[0]), 0.0, 1e-9);
  EXPECT_NEAR(hoc::signed_distance(prior, cam[1]), 0.3, 1e-9);
}

TEST(GroundPlane, RecoversTrueFloorDespitePriorErrorObstaclesAndNoise)
{
  const auto truth = base_from_camera(0.52, 32.0 * kDeg, 1.5 * kDeg);
  const auto prior_tf = base_from_camera(0.50, 29.0 * kDeg);  // 3 deg pitch, 1.5 deg roll, 2 cm off

  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 0.008);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  std::vector<hoc::Vec3> base;
  for (double x = 0.6; x <= 3.0; x += 0.04) {
    for (double y = -1.0; y <= 1.0; y += 0.04) {
      base.push_back({x, y, noise(rng)});
    }
  }
  for (double y = -0.2; y <= 0.2; y += 0.02) {  // 0.3 m tall box face at x = 1.5
    for (double z = 0.0; z <= 0.3; z += 0.02) {
      base.push_back({1.5, y, z});
    }
  }
  for (int i = 0; i < 300; ++i) {  // random outliers
    base.push_back({0.6 + 2.4 * uni(rng), -1.0 + 2.0 * uni(rng), -0.1 + 0.25 * uni(rng)});
  }

  const auto cam = to_camera(truth, base);
  const auto result = hoc::estimate_ground_plane(cam, hoc::ground_prior_in_camera(prior_tf));
  ASSERT_TRUE(result.valid) << result.reason;
  const hoc::Plane expected = hoc::ground_prior_in_camera(truth);
  const double cosang = result.plane.normal.x * expected.normal.x +
    result.plane.normal.y * expected.normal.y + result.plane.normal.z * expected.normal.z;
  EXPECT_LT(std::acos(std::min(1.0, cosang)), 0.3 * kDeg);
  EXPECT_NEAR(result.plane.offset, 0.52, 0.005);
  EXPECT_GT(result.tilt_rad, 2.0 * kDeg);  // the prior really was off
  // Top of the box measures ~0.3 m above the fitted floor.
  const auto top = to_camera(truth, {{1.5, 0.0, 0.3}});
  EXPECT_NEAR(hoc::signed_distance(result.plane, top[0]), 0.3, 0.01);
}

TEST(GroundPlane, FallsBackToPriorWithoutEnoughFloor)
{
  const auto t = base_from_camera(0.50, 10.0 * kDeg);
  const hoc::Plane prior = hoc::ground_prior_in_camera(t);

  const auto empty = hoc::estimate_ground_plane({}, prior);
  EXPECT_FALSE(empty.valid);
  EXPECT_EQ(empty.reason, "too_few_candidates");
  EXPECT_DOUBLE_EQ(empty.plane.offset, prior.offset);

  std::vector<hoc::Vec3> wall;  // camera facing a wall 1 m ahead, no floor in view
  for (double y = -1.0; y <= 1.0; y += 0.01) {
    for (double z = 0.0; z <= 1.0; z += 0.01) {
      wall.push_back({1.0, y, z});
    }
  }
  const auto wall_result = hoc::estimate_ground_plane(to_camera(t, wall), prior);
  EXPECT_FALSE(wall_result.valid) << wall_result.reason;
  EXPECT_DOUBLE_EQ(wall_result.plane.offset, prior.offset);
  EXPECT_DOUBLE_EQ(empty.fitted.offset, prior.offset);

  const auto bad = hoc::estimate_ground_plane(to_camera(t, wall), hoc::Plane{{0, 0, 0}, 0.5});
  EXPECT_FALSE(bad.valid);
  EXPECT_EQ(bad.reason, "invalid_prior");
}

TEST(GroundPlane, FittedFloorRemovesFarPhantomObstaclesFromPitchError)
{
  // TF thinks the camera is pitched 2 deg less than it really is, so far floor
  // appears to rise above min_obstacle_height (0.08 m) in odom.
  const auto truth = base_from_camera(0.50, 30.0 * kDeg);
  const auto tf = base_from_camera(0.50, 28.0 * kDeg);
  const hoc::DepthImage depth = render_floor(truth);
  const auto intr = camera();

  hoc::TemporalVoxelGrid odom_height;
  odom_height.update(1.0, depth, intr, tf);
  EXPECT_GT(occupied(odom_height.to_grid(1.0, {0.0, 0.0}).first), 0U);

  hoc::TemporalVoxelGrid plane_height;
  const auto points = plane_height.extract_points_cam(depth, intr);
  const auto fit = hoc::estimate_ground_plane(points, hoc::ground_prior_in_camera(tf));
  ASSERT_TRUE(fit.valid) << fit.reason;
  plane_height.update(1.0, depth, intr, tf, nullptr, &fit.plane);
  EXPECT_EQ(occupied(plane_height.to_grid(1.0, {0.0, 0.0}).first), 0U);
}
