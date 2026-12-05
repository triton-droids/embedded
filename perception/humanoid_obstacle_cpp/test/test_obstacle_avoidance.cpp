#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace hoc = humanoid_obstacle_cpp;

namespace
{

hoc::CameraIntrinsics camera()
{
  return {500.0, 500.0, 320.0, 240.0};
}

hoc::Transform3 optical_camera_at(double height)
{
  hoc::Transform3 transform;
  transform.rotation.data = {
    0.0, 0.0, 1.0,
    -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0};
  transform.translation = {0.0, 0.0, height};
  return transform;
}

}  // namespace

TEST(NetworkToImage, RemovesCenteredLetterboxPadding)
{
  const hoc::Box box = hoc::network_to_image(320.0, 320.0, 50.0, 40.0, 1280, 720);
  EXPECT_DOUBLE_EQ(box.u, 640.0);
  EXPECT_DOUBLE_EQ(box.v, 360.0);
  EXPECT_DOUBLE_EQ(box.width, 100.0);
  EXPECT_DOUBLE_EQ(box.height, 80.0);
  EXPECT_THROW(hoc::network_to_image(0, 0, 1, 1, 0, 720), std::invalid_argument);
}

TEST(BallDepthMasker, AppliesDirectAndHeldThreeDimensionalMasks)
{
  hoc::BallDepthMasker masker(0.10, 0.10, 0.45, 0.35, 16, 4);
  ASSERT_TRUE(masker.observe_point(1.0, {0.0, 0.0, 2.0}).has_value());
  hoc::DepthImage depth{640, 480, std::vector<float>(640U * 480U, 2000.0F)};
  hoc::Transform3 identity;
  masker.mask_depth(1.25, depth, camera(), &identity, {{100.0, 100.0, 10.0, 10.0}});
  EXPECT_FLOAT_EQ(depth.at(240, 320), 0.0F);
  EXPECT_FLOAT_EQ(depth.at(100, 100), 0.0F);

  hoc::DepthImage expired{640, 480, std::vector<float>(640U * 480U, 2000.0F)};
  masker.mask_depth(1.60, expired, camera(), &identity);
  EXPECT_FLOAT_EQ(expired.at(240, 320), 2000.0F);
  EXPECT_FALSE(masker.observe_point(2.0, {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.1}));
}

TEST(BallDepthMasker, ObservesBoxUsingDepthAndGroundRay)
{
  hoc::BallDepthMasker masker;
  hoc::DepthImage depth{640, 480, std::vector<float>(640U * 480U, 2000.0F)};
  const double v = 240.0 + 500.0 * 0.9 / 2.0;
  const auto point = masker.observe(
    1.0, {{320.0, v, 50.0, 50.0}}, 640, 480, camera(), optical_camera_at(1.0), &depth);
  ASSERT_TRUE(point.has_value());
  EXPECT_NEAR(point->x, 2.0, 0.15);
  EXPECT_NEAR(point->y, 0.0, 0.15);
}

TEST(TemporalVoxelGrid, ExtractsFiltersMarksAndDecays)
{
  hoc::TemporalVoxelGrid grid(
    0.10, 4.0, 4.0, 0.06, 1.0, 0.08, 0.95, 2, 0.45, 3.0, 0.42, 1);
  hoc::CameraIntrinsics intrinsics{100.0, 100.0, 50.0, 50.0};
  const hoc::Transform3 transform = optical_camera_at(0.5);
  hoc::DepthImage depth{100, 100, std::vector<float>(10000, 0.0F)};
  for (std::size_t row = 82; row < 85; ++row) {
    for (std::size_t col = 48; col < 53; ++col) {
      depth.at(row, col) = 1500.0F;
    }
  }
  depth.at(50, 20) = 1500.0F;
  for (std::size_t row = 49; row < 52; ++row) {
    for (std::size_t col = 49; col < 52; ++col) {
      depth.at(row, col) = 1500.0F;
    }
  }
  const hoc::Vec2 robot{0.0, 0.0};
  const auto points = grid.extract_points_cam(depth, intrinsics, &transform, &robot);
  ASSERT_FALSE(points.empty());
  bool has_floor = false;
  for (const auto & point : points) {
    const auto odom = hoc::transform_point(transform, point);
    has_floor = has_floor || odom.z < 0.05;
    EXPECT_GE(std::hypot(odom.x, odom.y), 0.42);
  }
  EXPECT_TRUE(has_floor);

  grid.update(10.0, depth, intrinsics, transform, &robot);
  auto [occupied, origin] = grid.to_grid(10.0, robot);
  const auto col = static_cast<std::size_t>(std::floor((1.5 - origin.x) / 0.10));
  const auto row = static_cast<std::size_t>(std::floor((0.0 - origin.y) / 0.10));
  EXPECT_EQ(occupied.at(row, col), 100);
  auto [late, ignored_origin] = grid.to_grid(11.5, robot);
  (void)ignored_origin;
  EXPECT_TRUE(std::all_of(late.cells.begin(), late.cells.end(), [](std::int8_t value) {
    return value == 0;
  }));
}

TEST(RobotObstacleTracker, ProjectsTracksRasterizesAndChecksCorridor)
{
  const hoc::Box upright{320.0, 300.0, 80.0, 180.0};
  std::vector<float> samples(20, 2000.0F);
  const auto projected = hoc::RobotObstacleTracker::project_robot_detection(
    upright, 640, 480, camera(), optical_camera_at(1.0), &samples);
  ASSERT_TRUE(projected.has_value());
  EXPECT_GT(std::get<0>(*projected), 0.0);
  EXPECT_DOUBLE_EQ(std::get<2>(*projected), 0.25);

  const hoc::Box fallen{320.0, 250.0, 180.0, 80.0};
  EXPECT_FALSE(hoc::RobotObstacleTracker::project_robot_detection(
    fallen, 640, 480, camera(), optical_camera_at(1.0), nullptr));
  const auto fallen_projected = hoc::RobotObstacleTracker::project_robot_detection(
    fallen, 640, 480, camera(), optical_camera_at(1.0), &samples);
  ASSERT_TRUE(fallen_projected.has_value());
  EXPECT_DOUBLE_EQ(std::get<2>(*fallen_projected), 0.42);

  hoc::RobotObstacleTracker tracker;
  hoc::Transform3 camera_from_odom;
  tracker.update(1.0, {{1.0, 0.0, 0.25}}, camera_from_odom, camera(), 640, 480);
  ASSERT_EQ(tracker.tracks().size(), 1U);
  tracker.update(1.2, {{1.1, 0.0, 0.25}}, camera_from_odom, camera(), 640, 480);
  EXPECT_GT(tracker.tracks().front().vx, 0.0);
  const hoc::Grid raster = tracker.rasterize(60, 40, 0.1, {-1.0, -2.0});
  EXPECT_TRUE(std::any_of(raster.cells.begin(), raster.cells.end(), [](std::int8_t value) {
    return value == 100;
  }));
  const auto status = tracker.corridor_status({0.0, 0.0}, {2.0, 0.0});
  EXPECT_TRUE(status.blocked);
  EXPECT_LT(status.nearest_distance_m, 1.0);
}

TEST(DetourPlanner, RoutesAroundObstacleAndKeepsCommittedSide)
{
  hoc::DetourPlanner planner(0.45, 2);
  constexpr double resolution = 0.05;
  const hoc::Vec2 origin{-1.0, -2.0};
  hoc::Grid grid(80, 80);
  for (std::size_t row = 0; row < grid.height; ++row) {
    for (std::size_t col = 0; col < grid.width; ++col) {
      const double x = origin.x + (static_cast<double>(col) + 0.5) * resolution;
      const double y = origin.y + (static_cast<double>(row) + 0.5) * resolution;
      if ((x - 1.2) * (x - 1.2) + (y - 0.02) * (y - 0.02) <= 0.25 * 0.25) {
        grid.at(row, col) = 100;
      }
    }
  }
  auto [first_route, first_side] = planner.plan(
    grid, resolution, origin, {0.0, 0.0}, {2.4, 0.0}, true, 0.30);
  ASSERT_FALSE(first_route.empty());
  ASSERT_NE(first_side, 0);

  hoc::Grid perturbed(80, 80);
  const double shift = -0.08 * first_side;
  for (std::size_t row = 0; row < perturbed.height; ++row) {
    for (std::size_t col = 0; col < perturbed.width; ++col) {
      const double x = origin.x + (static_cast<double>(col) + 0.5) * resolution;
      const double y = origin.y + (static_cast<double>(row) + 0.5) * resolution;
      if ((x - 1.2) * (x - 1.2) + (y - shift) * (y - shift) <= 0.25 * 0.25) {
        perturbed.at(row, col) = 100;
      }
    }
  }
  auto [second_route, second_side] = planner.plan(
    perturbed, resolution, origin, {0.15, 0.05 * first_side}, {2.4, 0.0}, true, 0.30);
  EXPECT_FALSE(second_route.empty());
  EXPECT_EQ(second_side, first_side);

  auto [clear_route, clear_side] = planner.plan(
    hoc::Grid(80, 80), resolution, origin, {1.8, 0.0}, {2.4, 0.0}, false);
  EXPECT_FALSE(clear_route.empty());
  EXPECT_EQ(clear_side, 0);
}

TEST(AvoidFollower, TurnsInPlaceForLargeHeadingAndFollowsSmallHeading)
{
  auto [vx, wz] = hoc::AvoidFollower::compute(0.0, 0.0, 0.0, {{0.0, 1.0}}, 0.2, 0.5);
  EXPECT_DOUBLE_EQ(vx, 0.0);
  EXPECT_DOUBLE_EQ(wz, 0.5);
  std::tie(vx, wz) = hoc::AvoidFollower::compute(
    0.0, 0.0, 0.0, {{0.5, 0.05}, {1.0, 0.05}}, 0.2, 0.5);
  EXPECT_DOUBLE_EQ(vx, 0.2);
  EXPECT_GT(wz, 0.0);
}

TEST(AvoidArbiter, EnforcesCapsTimeoutStopAndSlowRamp)
{
  auto result = hoc::AvoidArbiter::arbitrate(
    {0.08, 0.1}, {0.9, 5.0}, 0.0, 0.0, true, 2.0);
  EXPECT_DOUBLE_EQ(result.vx, 0.2);
  EXPECT_DOUBLE_EQ(result.wz, 0.5);
  EXPECT_EQ(result.reason, "avoid");

  result = hoc::AvoidArbiter::arbitrate(
    {0.2, 0.1}, {0.2, -0.4}, 0.0, 0.0, true, 0.34);
  EXPECT_DOUBLE_EQ(result.vx, 0.0);
  EXPECT_EQ(result.reason, "obstacle_stop");
  result = hoc::AvoidArbiter::arbitrate(
    {0.2, 0.1}, {0.2, -0.4}, 0.0, 0.0, true, 0.675);
  EXPECT_NEAR(result.vx, 0.1, 1.0e-9);
  EXPECT_EQ(result.reason, "obstacle_slow");
  result = hoc::AvoidArbiter::arbitrate(
    {0.1, 0.0}, {0.1, 0.2}, 0.31, 0.0, true, 2.0);
  EXPECT_DOUBLE_EQ(result.vx, 0.0);
  EXPECT_EQ(result.reason, "timeout");
  result = hoc::AvoidArbiter::arbitrate({0.0, 0.0}, {0.2, 0.5}, 0.0, 0.0, true, 2.0);
  EXPECT_EQ(result.reason, "direct_stop");
}

TEST(MergeObstacleGrids, BallClearDoesNotEraseProtectedRobot)
{
  hoc::Grid base(40, 40);
  hoc::Grid depth(40, 40);
  hoc::Grid robot(40, 40);
  depth.at(20, 20) = 100;
  robot.at(20, 23) = 100;
  const hoc::Grid merged = hoc::merge_obstacle_grids(
    base, {&depth}, 0.05, {0.0, 0.0}, hoc::Vec2{1.025, 1.025}, 0.22, {&robot});
  EXPECT_EQ(merged.at(20, 20), 0);
  EXPECT_EQ(merged.at(20, 23), 100);
}

TEST(PackPointCloud2, FiltersNonFiniteAndPacksFloatXyz)
{
  builtin_interfaces::msg::Time stamp;
  stamp.sec = 1;
  stamp.nanosec = 500;
  const auto message = hoc::pack_pointcloud2(
    {{0.1, 0.2, 1.5}, {std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0},
      {0.3, -0.4, 2.0}},
    stamp, "camera_color_optical_frame");
  EXPECT_EQ(message.header.frame_id, "camera_color_optical_frame");
  EXPECT_EQ(message.width, 2U);
  EXPECT_EQ(message.height, 1U);
  EXPECT_EQ(message.point_step, 12U);
  ASSERT_EQ(message.data.size(), 24U);
  std::array<float, 6> unpacked{};
  std::memcpy(unpacked.data(), message.data.data(), message.data.size());
  EXPECT_FLOAT_EQ(unpacked[0], 0.1F);
  EXPECT_FLOAT_EQ(unpacked[1], 0.2F);
  EXPECT_FLOAT_EQ(unpacked[2], 1.5F);
  EXPECT_FLOAT_EQ(unpacked[3], 0.3F);
  EXPECT_FLOAT_EQ(unpacked[4], -0.4F);
  EXPECT_FLOAT_EQ(unpacked[5], 2.0F);
}
