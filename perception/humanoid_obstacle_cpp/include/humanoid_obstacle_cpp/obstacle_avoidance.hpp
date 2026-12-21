#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "builtin_interfaces/msg/time.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

namespace humanoid_obstacle_cpp
{

struct Vec2
{
  double x{0.0};
  double y{0.0};
};

struct Vec3
{
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

struct Matrix3
{
  std::array<double, 9> data{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double operator()(std::size_t row, std::size_t col) const;
  double & operator()(std::size_t row, std::size_t col);
};

struct Transform3
{
  Matrix3 rotation{};
  Vec3 translation{};
};

struct CameraIntrinsics
{
  double fx{0.0};
  double fy{0.0};
  double cx{0.0};
  double cy{0.0};
  bool valid() const;
};

struct Box
{
  double u{0.0};
  double v{0.0};
  double width{0.0};
  double height{0.0};
};

struct DepthImage
{
  std::size_t width{0};
  std::size_t height{0};
  std::vector<float> millimetres;

  bool valid() const;
  float & at(std::size_t row, std::size_t col);
  float at(std::size_t row, std::size_t col) const;
};

struct Grid
{
  std::size_t width{0};
  std::size_t height{0};
  std::vector<std::int8_t> cells;

  Grid() = default;
  Grid(std::size_t width_in, std::size_t height_in, std::int8_t value = 0);
  bool valid() const;
  std::int8_t & at(std::size_t row, std::size_t col);
  std::int8_t at(std::size_t row, std::size_t col) const;
};

using Path = std::vector<Vec2>;

struct Plane;
struct DepthColorCalibration;

Box network_to_image(
  double cx, double cy, double box_width, double box_height,
  int image_width, int image_height, int network_size = 640);

Vec3 transform_point(const Transform3 & transform, const Vec3 & point);
Transform3 inverse_rigid(const Transform3 & transform);

class BallDepthMasker
{
public:
  BallDepthMasker(
    double ball_radius_m = 0.10, double pad_m = 0.11, double hold_s = 0.45,
    double max_predict_s = 0.35, int min_radius_px = 20, int direct_margin_px = 18);

  bool has_track() const;
  std::optional<Vec3> observe_point(double stamp_s, Vec3 point_odom);
  std::optional<Vec3> observe(
    double stamp_s, const std::vector<Box> & ball_boxes, int width, int height,
    const CameraIntrinsics & intrinsics, const Transform3 & odom_from_camera,
    const DepthImage * depth_mm = nullptr,
    const DepthColorCalibration * depth_cal = nullptr);
  void mask_depth(
    double stamp_s, DepthImage & depth_mm, const CameraIntrinsics & intrinsics,
    const Transform3 * camera_from_odom = nullptr,
    const std::vector<Box> & direct_boxes = {},
    const DepthColorCalibration * depth_cal = nullptr) const;

private:
  std::optional<Vec3> update_point(double stamp_s, Vec3 point_odom);

  double ball_radius_m_;
  double pad_m_;
  double hold_s_;
  double max_predict_s_;
  int min_radius_px_;
  int direct_margin_px_;
  std::optional<Vec3> position_odom_;
  Vec3 velocity_odom_{};
  double last_seen_s_{-std::numeric_limits<double>::infinity()};
};

class TemporalVoxelGrid
{
public:
  TemporalVoxelGrid(
    double resolution = 0.05, double width_m = 6.0, double height_m = 6.0,
    double voxel_size = 0.06, double voxel_decay_s = 2.5,
    double min_obstacle_height_m = 0.08, double max_obstacle_height_m = 0.95,
    int mark_threshold = 2, double min_range_m = 0.50, double max_range_m = 3.0,
    double self_body_radius_m = 0.52, int stride = 4);

  std::vector<Vec3> extract_points_cam(
    const DepthImage & depth_mm, const CameraIntrinsics & intrinsics,
    const Transform3 * odom_from_camera = nullptr,
    const Vec2 * robot_xy = nullptr) const;
  // With `ground_cam` (camera-frame ground plane), point height is measured
  // from that plane instead of odom z.
  void update(
    double stamp_s, const DepthImage & depth_mm, const CameraIntrinsics & intrinsics,
    const Transform3 & odom_from_camera, const Vec2 * robot_xy = nullptr,
    const Plane * ground_cam = nullptr);
  std::pair<Grid, Vec2> to_grid(double stamp_s, Vec2 center_xy);

private:
  void prune(double stamp_s);

  double resolution_;
  double width_m_;
  double height_m_;
  double voxel_size_;
  double voxel_decay_s_;
  double min_obstacle_height_m_;
  double max_obstacle_height_m_;
  int mark_threshold_;
  double min_range_m_;
  double max_range_m_;
  double self_body_radius_m_;
  int stride_;
  std::unordered_map<std::int64_t, double> columns_;
};

struct RobotTrack
{
  double x{0.0};
  double y{0.0};
  double radius{0.0};
  double vx{0.0};
  double vy{0.0};
  double stamp{0.0};
  double last_seen{0.0};
  Vec2 position_at(double query_stamp) const;
};

struct CorridorStatus
{
  bool blocked{false};
  double nearest_distance_m{std::numeric_limits<double>::infinity()};
};

class RobotObstacleTracker
{
public:
  static constexpr double association_gate_m = 0.65;
  static constexpr double ttl_in_fov_s = 0.5;
  static constexpr double ttl_out_of_fov_s = 2.0;

  static std::optional<std::tuple<double, double, double>> project_robot_detection(
    const Box & box, int width, int height, const CameraIntrinsics & intrinsics,
    const Transform3 & odom_from_camera,
    const std::vector<float> * depth_samples_mm = nullptr);
  void update(
    double stamp_s, const std::vector<std::tuple<double, double, double>> & observations,
    const Transform3 & camera_from_odom, const CameraIntrinsics & intrinsics,
    int width, int height);
  Grid rasterize(
    int width_cells, int height_cells, double resolution, Vec2 origin_xy,
    double safety_margin_m = 0.10, double predict_s = 0.4) const;
  CorridorStatus corridor_status(
    Vec2 robot_xy, Vec2 goal_xy, double corridor_half_width_m = 0.35,
    const std::vector<const Grid *> & external_grids = {}, double resolution = 0.0,
    Vec2 origin_xy = {}) const;

  const std::vector<RobotTrack> & tracks() const;

private:
  static bool in_fov(
    const RobotTrack & track, const Transform3 & camera_from_odom,
    const CameraIntrinsics & intrinsics, int width, int height);

  std::vector<RobotTrack> tracks_;
  double stamp_{0.0};
};

class DetourPlanner
{
public:
  explicit DetourPlanner(
    double switch_margin_m = 0.45, int switch_confirm_frames = 2,
    double barrier_offset_m = 0.10, double end_clearance_m = 0.30);
  void reset();
  std::pair<Path, int> plan(
    const Grid & grid, double resolution, Vec2 origin_xy, Vec2 start_xy, Vec2 goal_xy,
    bool corridor_blocked, double robot_radius = 0.36, double fallback_radius = 0.25,
    bool approach_snap = true);
  int committed_side() const;

private:
  std::vector<Vec2> goal_candidates(Vec2 start_xy, Vec2 goal_xy, bool approach_snap) const;
  Path plan_any_goal(
    const Grid & grid, double resolution, Vec2 origin_xy, Vec2 start_xy,
    const std::vector<Vec2> & goals, const std::vector<double> & radii) const;
  Grid apply_side_barrier(
    const Grid & grid, double resolution, Vec2 origin_xy, Vec2 start_xy,
    Vec2 goal_xy, int side) const;

  double switch_margin_m_;
  int switch_confirm_frames_;
  double barrier_offset_m_;
  double end_clearance_m_;
  int committed_side_{0};
  int switch_votes_{0};
  std::optional<std::pair<Vec2, Vec2>> axis_anchor_;
};

class AvoidFollower
{
public:
  static std::pair<double, double> compute(
    double robot_x, double robot_y, double robot_yaw, const Path & path,
    double max_speed = 0.2, double max_yaw_rate = 0.5, double lookahead_m = 0.45);
};

struct ArbitrationResult
{
  double vx{0.0};
  double wz{0.0};
  std::string reason{"timeout"};
};

class AvoidArbiter
{
public:
  static ArbitrationResult arbitrate(
    std::pair<double, double> direct_cmd, std::pair<double, double> avoid_cmd,
    double direct_age_s, double avoid_age_s, bool corridor_blocked,
    double nearest_dist_m, double max_speed = 0.2, double max_yaw_rate = 0.5,
    double timeout_s = 0.30, double stop_dist_m = 0.35, double slow_dist_m = 1.0);
};

Grid merge_obstacle_grids(
  const Grid & base_grid, const std::vector<const Grid *> & extra_grids,
  double resolution, Vec2 origin_xy, const std::optional<Vec2> & ball_xy = std::nullopt,
  double ball_clear_radius_m = 0.22,
  const std::vector<const Grid *> & protected_grids = {});

sensor_msgs::msg::PointCloud2 pack_pointcloud2(
  const std::vector<Vec3> & points_xyz, const builtin_interfaces::msg::Time & stamp,
  const std::string & frame_id);

}  // namespace humanoid_obstacle_cpp
