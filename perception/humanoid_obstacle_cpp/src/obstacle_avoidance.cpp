#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"
#include "humanoid_obstacle_cpp/depth_projection.hpp"
#include "humanoid_obstacle_cpp/ground_plane.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#include "sensor_msgs/msg/point_field.hpp"

namespace humanoid_obstacle_cpp
{
namespace
{

constexpr double kEpsilon = 1.0e-12;
constexpr double kPi = 3.14159265358979323846;

bool finite(double value) {return std::isfinite(value);}
bool finite(const Vec2 & value) {return finite(value.x) && finite(value.y);}
bool finite(const Vec3 & value) {return finite(value.x) && finite(value.y) && finite(value.z);}

Vec2 add(Vec2 a, Vec2 b) {return {a.x + b.x, a.y + b.y};}
Vec2 subtract(Vec2 a, Vec2 b) {return {a.x - b.x, a.y - b.y};}
Vec2 scale(Vec2 value, double factor) {return {value.x * factor, value.y * factor};}
double dot(Vec2 a, Vec2 b) {return a.x * b.x + a.y * b.y;}
double norm(Vec2 value) {return std::hypot(value.x, value.y);}
double distance(Vec2 a, Vec2 b) {return norm(subtract(a, b));}

Vec3 add(Vec3 a, Vec3 b) {return {a.x + b.x, a.y + b.y, a.z + b.z};}
Vec3 subtract(Vec3 a, Vec3 b) {return {a.x - b.x, a.y - b.y, a.z - b.z};}
Vec3 scale(Vec3 value, double factor) {return {value.x * factor, value.y * factor, value.z * factor};}
double norm(Vec3 value) {return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z);}

Vec3 rotate(const Matrix3 & matrix, const Vec3 & point)
{
  return {
    matrix(0, 0) * point.x + matrix(0, 1) * point.y + matrix(0, 2) * point.z,
    matrix(1, 0) * point.x + matrix(1, 1) * point.y + matrix(1, 2) * point.z,
    matrix(2, 0) * point.x + matrix(2, 1) * point.y + matrix(2, 2) * point.z};
}

bool valid_transform(const Transform3 & transform)
{
  if (!finite(transform.translation)) {
    return false;
  }
  return std::all_of(
    transform.rotation.data.begin(), transform.rotation.data.end(),
    [](double value) {return std::isfinite(value);});
}

double clamp(double value, double low, double high)
{
  return std::max(low, std::min(high, value));
}

double wrap(double angle) {return std::atan2(std::sin(angle), std::cos(angle));}

double point_segment_distance(Vec2 point, Vec2 start, Vec2 end)
{
  const Vec2 delta = subtract(end, start);
  const double denominator = dot(delta, delta);
  if (denominator <= 1.0e-15) {
    return distance(point, start);
  }
  const double t = clamp(dot(subtract(point, start), delta) / denominator, 0.0, 1.0);
  return distance(point, add(start, scale(delta, t)));
}

std::optional<double> median(std::vector<float> values, double low, double high, std::size_t minimum = 1)
{
  values.erase(
    std::remove_if(
      values.begin(), values.end(),
      [low, high](float value) {
        return !std::isfinite(value) || value <= low || value >= high;
      }),
    values.end());
  if (values.size() < minimum) {
    return std::nullopt;
  }
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle), values.end());
  double result = values[middle];
  if (values.size() % 2 == 0) {
    const auto lower = std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle));
    result = 0.5 * (result + *lower);
  }
  return result;
}

std::int64_t column_key(std::int32_t x, std::int32_t y)
{
  const auto packed = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32U) |
    static_cast<std::uint32_t>(y);
  return static_cast<std::int64_t>(packed);
}

std::pair<std::int32_t, std::int32_t> decode_column(std::int64_t key)
{
  const auto packed = static_cast<std::uint64_t>(key);
  return {
    static_cast<std::int32_t>(packed >> 32U),
    static_cast<std::int32_t>(packed & 0xffffffffU)};
}

double path_length(const Path & path)
{
  double total = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    total += distance(path[i - 1], path[i]);
  }
  return total;
}

int path_lateral_side(const Path & path, Vec2 start, Vec2 goal, double min_excursion_m = 0.12)
{
  if (path.size() < 3) {
    return 0;
  }
  const Vec2 delta = subtract(goal, start);
  const double length = norm(delta);
  if (length <= 1.0e-6) {
    return 0;
  }
  const Vec2 left{-delta.y / length, delta.x / length};
  double selected = 0.0;
  for (const auto & point : path) {
    const double lateral = dot(subtract(point, start), left);
    if (std::abs(lateral) > std::abs(selected)) {
      selected = lateral;
    }
  }
  if (std::abs(selected) < min_excursion_m) {
    return 0;
  }
  return selected > 0.0 ? 1 : -1;
}

Path astar_plan(
  const Grid & grid, double resolution, Vec2 origin, Vec2 start, Vec2 goal,
  double radius, int occupied_threshold, int max_expansions)
{
  if (!grid.valid() || grid.cells.size() > 250000 || !finite(resolution) || resolution <= 0.0 ||
    !finite(origin) || !finite(start) || !finite(goal) || !finite(radius) || radius < 0.0 ||
    occupied_threshold < 1 || occupied_threshold > 100 || max_expansions < 1)
  {
    throw std::invalid_argument("Invalid grid, geometry, threshold or search budget");
  }
  for (const auto cell : grid.cells) {
    if (cell < -1 || cell > 100) {
      throw std::invalid_argument("Invalid grid, geometry, threshold or search budget");
    }
  }
  if (2.0 * radius > static_cast<double>(std::min(grid.width, grid.height)) * resolution) {
    return {};
  }

  std::vector<bool> blocked(grid.cells.size(), false);
  for (std::size_t i = 0; i < grid.cells.size(); ++i) {
    blocked[i] = grid.cells[i] < 0 || grid.cells[i] >= occupied_threshold;
  }
  std::vector<bool> inflated = blocked;
  const int reach = std::min(
    static_cast<int>(std::ceil(radius / resolution + 0.5)),
    static_cast<int>(std::max(grid.width, grid.height)));
  for (int dy = -reach; dy <= reach; ++dy) {
    for (int dx = -reach; dx <= reach; ++dx) {
      const double cell_distance = std::hypot(
        std::max(std::abs(dx) - 0.5, 0.0), std::max(std::abs(dy) - 0.5, 0.0));
      if (cell_distance > radius / resolution) {
        continue;
      }
      for (int y = 0; y < static_cast<int>(grid.height); ++y) {
        for (int x = 0; x < static_cast<int>(grid.width); ++x) {
          const int source_x = x - dx;
          const int source_y = y - dy;
          if (source_x >= 0 && source_y >= 0 && source_x < static_cast<int>(grid.width) &&
            source_y < static_cast<int>(grid.height) &&
            blocked[static_cast<std::size_t>(source_y) * grid.width + static_cast<std::size_t>(source_x)])
          {
            inflated[static_cast<std::size_t>(y) * grid.width + static_cast<std::size_t>(x)] = true;
          }
        }
      }
    }
  }
  const double margin = radius / resolution;
  for (std::size_t y = 0; y < grid.height; ++y) {
    for (std::size_t x = 0; x < grid.width; ++x) {
      if (static_cast<double>(x) + 0.5 < margin ||
        static_cast<double>(grid.width - x) - 0.5 < margin ||
        static_cast<double>(y) + 0.5 < margin ||
        static_cast<double>(grid.height - y) - 0.5 < margin)
      {
        inflated[y * grid.width + x] = true;
      }
    }
  }

  const auto to_cell = [resolution, origin](Vec2 point) {
      return std::pair<int, int>{
        static_cast<int>(std::floor((point.x - origin.x) / resolution)),
        static_cast<int>(std::floor((point.y - origin.y) / resolution))};
    };
  const auto index = [&grid](int x, int y) {
      return y * static_cast<int>(grid.width) + x;
    };
  const auto is_free = [&grid, &inflated, &index](int x, int y) {
      return x >= 0 && y >= 0 && x < static_cast<int>(grid.width) &&
             y < static_cast<int>(grid.height) && !inflated[static_cast<std::size_t>(index(x, y))];
    };
  const auto source = to_cell(start);
  const auto target = to_cell(goal);
  if (!is_free(source.first, source.second) || !is_free(target.first, target.second)) {
    return {};
  }

  struct QueueItem {double priority; double cost; int x; int y;};
  struct QueueGreater {
    bool operator()(const QueueItem & a, const QueueItem & b) const
    {
      if (a.priority != b.priority) {return a.priority > b.priority;}
      if (a.cost != b.cost) {return a.cost > b.cost;}
      if (a.x != b.x) {return a.x > b.x;}
      return a.y > b.y;
    }
  };
  const std::size_t count = grid.cells.size();
  std::vector<double> costs(count, std::numeric_limits<double>::infinity());
  std::vector<int> parents(count, -1);
  std::priority_queue<QueueItem, std::vector<QueueItem>, QueueGreater> queue;
  const int source_index = index(source.first, source.second);
  const int target_index = index(target.first, target.second);
  costs[static_cast<std::size_t>(source_index)] = 0.0;
  queue.push({distance(
      {static_cast<double>(source.first), static_cast<double>(source.second)},
      {static_cast<double>(target.first), static_cast<double>(target.second)}),
    0.0, source.first, source.second});
  int expanded = 0;
  constexpr std::array<std::pair<int, int>, 8> directions{{
    {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
  while (!queue.empty() && expanded < max_expansions) {
    const QueueItem current = queue.top();
    queue.pop();
    const int current_index = index(current.x, current.y);
    if (current.cost != costs[static_cast<std::size_t>(current_index)]) {
      continue;
    }
    if (current_index == target_index) {
      std::vector<int> reversed{current_index};
      while (reversed.back() != source_index) {
        reversed.push_back(parents[static_cast<std::size_t>(reversed.back())]);
      }
      Path route;
      route.reserve(reversed.size());
      for (auto it = reversed.rbegin(); it != reversed.rend(); ++it) {
        const int y = *it / static_cast<int>(grid.width);
        const int x = *it % static_cast<int>(grid.width);
        route.push_back({
          origin.x + (static_cast<double>(x) + 0.5) * resolution,
          origin.y + (static_cast<double>(y) + 0.5) * resolution});
      }
      return route;
    }
    ++expanded;
    for (const auto & [dx, dy] : directions) {
      const int next_x = current.x + dx;
      const int next_y = current.y + dy;
      if (!is_free(next_x, next_y)) {
        continue;
      }
      if (dx != 0 && dy != 0 &&
        (!is_free(current.x + dx, current.y) || !is_free(current.x, current.y + dy)))
      {
        continue;
      }
      const double candidate = current.cost + std::hypot(dx, dy);
      const int next_index = index(next_x, next_y);
      if (candidate < costs[static_cast<std::size_t>(next_index)]) {
        costs[static_cast<std::size_t>(next_index)] = candidate;
        parents[static_cast<std::size_t>(next_index)] = current_index;
        const double heuristic = std::hypot(target.first - next_x, target.second - next_y);
        queue.push({candidate + heuristic, candidate, next_x, next_y});
      }
    }
  }
  return {};
}

}  // namespace

double Matrix3::operator()(std::size_t row, std::size_t col) const {return data.at(row * 3 + col);}
double & Matrix3::operator()(std::size_t row, std::size_t col) {return data.at(row * 3 + col);}

bool CameraIntrinsics::valid() const
{
  return finite(fx) && finite(fy) && finite(cx) && finite(cy) && fx > 0.0 && fy > 0.0;
}

bool DepthImage::valid() const
{
  return width > 0 && height > 0 && width <= std::numeric_limits<std::size_t>::max() / height &&
         millimetres.size() == width * height;
}
float & DepthImage::at(std::size_t row, std::size_t col) {return millimetres.at(row * width + col);}
float DepthImage::at(std::size_t row, std::size_t col) const {return millimetres.at(row * width + col);}

Grid::Grid(std::size_t width_in, std::size_t height_in, std::int8_t value)
: width(width_in), height(height_in), cells(width_in * height_in, value) {}
bool Grid::valid() const
{
  return width > 0 && height > 0 && width <= std::numeric_limits<std::size_t>::max() / height &&
         cells.size() == width * height;
}
std::int8_t & Grid::at(std::size_t row, std::size_t col) {return cells.at(row * width + col);}
std::int8_t Grid::at(std::size_t row, std::size_t col) const {return cells.at(row * width + col);}

Box network_to_image(
  double cx, double cy, double box_width, double box_height,
  int image_width, int image_height, int network_size)
{
  if (image_width <= 0 || image_height <= 0 || network_size <= 0) {
    throw std::invalid_argument("image and network dimensions must be positive");
  }
  const double scale_factor = std::min(
    static_cast<double>(network_size) / image_width,
    static_cast<double>(network_size) / image_height);
  const double pad_x = (network_size - image_width * scale_factor) / 2.0;
  const double pad_y = (network_size - image_height * scale_factor) / 2.0;
  return {
    (cx - pad_x) / scale_factor, (cy - pad_y) / scale_factor,
    box_width / scale_factor, box_height / scale_factor};
}

Vec3 transform_point(const Transform3 & transform, const Vec3 & point)
{
  return add(rotate(transform.rotation, point), transform.translation);
}

Transform3 inverse_rigid(const Transform3 & transform)
{
  Transform3 inverse;
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {
      inverse.rotation(row, col) = transform.rotation(col, row);
    }
  }
  inverse.translation = scale(rotate(inverse.rotation, transform.translation), -1.0);
  return inverse;
}

BallDepthMasker::BallDepthMasker(
  double ball_radius_m, double pad_m, double hold_s, double max_predict_s,
  int min_radius_px, int direct_margin_px)
: ball_radius_m_(ball_radius_m), pad_m_(pad_m), hold_s_(hold_s),
  max_predict_s_(max_predict_s), min_radius_px_(min_radius_px),
  direct_margin_px_(direct_margin_px)
{
}

bool BallDepthMasker::has_track() const {return position_odom_.has_value();}

std::optional<Vec3> BallDepthMasker::update_point(double stamp_s, Vec3 point_odom)
{
  if (!finite(stamp_s) || !finite(point_odom)) {
    return std::nullopt;
  }
  if (position_odom_ && stamp_s - last_seen_s_ > 0.005 && stamp_s - last_seen_s_ <= 0.6) {
    const double dt = stamp_s - last_seen_s_;
    Vec3 raw_velocity = scale(subtract(point_odom, *position_odom_), 1.0 / dt);
    const double speed = std::hypot(raw_velocity.x, raw_velocity.y);
    if (speed > 3.0) {
      raw_velocity.x *= 3.0 / speed;
      raw_velocity.y *= 3.0 / speed;
    }
    raw_velocity.z = 0.0;
    velocity_odom_ = add(scale(velocity_odom_, 0.6), scale(raw_velocity, 0.4));
    position_odom_ = add(scale(*position_odom_, 0.35), scale(point_odom, 0.65));
  } else {
    position_odom_ = point_odom;
    velocity_odom_ = {};
  }
  last_seen_s_ = stamp_s;
  return position_odom_;
}

std::optional<Vec3> BallDepthMasker::observe_point(double stamp_s, Vec3 point_odom)
{
  if (!finite(point_odom)) {
    return std::nullopt;
  }
  point_odom.z = point_odom.z <= 0.0 ? ball_radius_m_ : clamp(point_odom.z, 0.04, 0.35);
  return update_point(stamp_s, point_odom);
}

std::optional<Vec3> BallDepthMasker::observe(
  double stamp_s, const std::vector<Box> & ball_boxes, int width, int height,
  const CameraIntrinsics & intrinsics, const Transform3 & odom_from_camera,
  const DepthImage * depth_mm, const DepthColorCalibration * depth_cal)
{
  if (ball_boxes.empty() || width <= 0 || height <= 0 || !intrinsics.valid() ||
    !valid_transform(odom_from_camera))
  {
    return std::nullopt;
  }
  std::optional<Vec3> best;
  double best_distance = std::numeric_limits<double>::infinity();
  for (const Box & box : ball_boxes) {
    if (!finite(box.u) || !finite(box.v) || !finite(box.width) || !finite(box.height) ||
      box.width <= 0.0 || box.height <= 0.0)
    {
      continue;
    }
    const Vec3 ray{
      (box.u - intrinsics.cx) / intrinsics.fx,
      (box.v - intrinsics.cy) / intrinsics.fy, 1.0};
    const double ray_norm = norm(ray);
    std::optional<Vec3> depth_point;
    if (depth_mm && depth_mm->valid()) {
      std::vector<float> samples;
      if (depth_cal && !depth_cal->is_aligned()) {
        samples = sample_depth_mm_in_color_roi(
          *depth_mm,
          box.u - 0.25 * box.width, box.v - 0.25 * box.height,
          box.u + 0.25 * box.width, box.v + 0.25 * box.height,
          *depth_cal, 0.25, 6.0);
      } else if (depth_mm->width == static_cast<std::size_t>(width) &&
        depth_mm->height == static_cast<std::size_t>(height))
      {
        const int x0 = std::max(0, static_cast<int>(std::floor(box.u - 0.25 * box.width)));
        const int x1 = std::min(width, static_cast<int>(std::ceil(box.u + 0.25 * box.width)) + 1);
        const int y0 = std::max(0, static_cast<int>(std::floor(box.v - 0.25 * box.height)));
        const int y1 = std::min(height, static_cast<int>(std::ceil(box.v + 0.25 * box.height)) + 1);
        samples.reserve(static_cast<std::size_t>(std::max(0, x1 - x0) * std::max(0, y1 - y0)));
        for (int y = y0; y < y1; ++y) {
          for (int x = x0; x < x1; ++x) {
            samples.push_back(depth_mm->at(static_cast<std::size_t>(y), static_cast<std::size_t>(x)));
          }
        }
      }
      if (const auto z_mm = median(std::move(samples), 249.999, 6000.001, 3)) {
        Vec3 camera_point = scale(ray, *z_mm * 1.0e-3);
        camera_point = scale(camera_point, 1.0 + ball_radius_m_ / std::max(1.0e-6, norm(camera_point)));
        depth_point = transform_point(odom_from_camera, camera_point);
      }
    }

    std::optional<Vec3> ground_point;
    const Vec3 ray_odom = rotate(odom_from_camera.rotation, ray);
    if (ray_odom.z < -1.0e-4 && odom_from_camera.translation.z > ball_radius_m_ + 0.05) {
      const double hit = (odom_from_camera.translation.z - ball_radius_m_) / (-ray_odom.z);
      if (hit * ray_norm >= 0.2 && hit * ray_norm <= 6.0) {
        ground_point = add(odom_from_camera.translation, scale(ray_odom, hit));
      }
    }

    std::optional<Vec3> candidate;
    if (depth_point && ground_point) {
      const double disagreement = std::hypot(
        depth_point->x - ground_point->x, depth_point->y - ground_point->y);
      candidate = disagreement <= 0.45 ?
        add(scale(*depth_point, 0.6), scale(*ground_point, 0.4)) : *ground_point;
    } else if (ground_point) {
      candidate = ground_point;
    } else if (depth_point) {
      candidate = depth_point;
    }
    if (!candidate) {
      continue;
    }
    candidate->z = ball_radius_m_;
    const double candidate_distance = std::hypot(
      candidate->x - odom_from_camera.translation.x,
      candidate->y - odom_from_camera.translation.y);
    if (candidate_distance < best_distance) {
      best_distance = candidate_distance;
      best = candidate;
    }
  }
  return best ? update_point(stamp_s, *best) : std::nullopt;
}

void BallDepthMasker::mask_depth(
  double stamp_s, DepthImage & depth_mm, const CameraIntrinsics & intrinsics,
  const Transform3 * camera_from_odom, const std::vector<Box> & direct_boxes,
  const DepthColorCalibration * depth_cal) const
{
  if (!depth_mm.valid()) {
    return;
  }
  const int width = static_cast<int>(depth_mm.width);
  const int height = static_cast<int>(depth_mm.height);
  const auto clear_rectangle = [&depth_mm, width, height](int x0, int y0, int x1, int y1) {
      x0 = std::max(0, x0); y0 = std::max(0, y0);
      x1 = std::min(width, x1); y1 = std::min(height, y1);
      for (int y = y0; y < y1; ++y) {
        std::fill(
          depth_mm.millimetres.begin() + static_cast<std::ptrdiff_t>(y * width + x0),
          depth_mm.millimetres.begin() + static_cast<std::ptrdiff_t>(y * width + x1), 0.0F);
      }
    };
  if (!direct_boxes.empty()) {
    if (depth_cal && !depth_cal->is_aligned()) {
      mask_color_boxes_in_native_depth(depth_mm, direct_boxes, *depth_cal, direct_margin_px_);
    } else {
      for (const Box & box : direct_boxes) {
        clear_rectangle(
          static_cast<int>(std::floor(box.u - 0.5 * box.width)) - direct_margin_px_,
          static_cast<int>(std::floor(box.v - 0.5 * box.height)) - direct_margin_px_,
          static_cast<int>(std::ceil(box.u + 0.5 * box.width)) + direct_margin_px_,
          static_cast<int>(std::ceil(box.v + 0.5 * box.height)) + direct_margin_px_);
      }
    }
  }
  if (!position_odom_ || camera_from_odom == nullptr || !intrinsics.valid() ||
    !valid_transform(*camera_from_odom))
  {
    return;
  }
  const double dt = stamp_s - last_seen_s_;
  if (dt < -0.20 || dt > hold_s_) {
    return;
  }
  const double prediction_dt = clamp(dt, 0.0, max_predict_s_);
  const Vec3 predicted = add(*position_odom_, scale(velocity_odom_, prediction_dt));
  const Vec3 camera_point = transform_point(*camera_from_odom, predicted);
  if (!(camera_point.z > 0.20 && camera_point.z < 6.0)) {
    return;
  }
  const double u = intrinsics.fx * camera_point.x / camera_point.z + intrinsics.cx;
  const double v = intrinsics.fy * camera_point.y / camera_point.z + intrinsics.cy;
  const double speed = std::hypot(velocity_odom_.x, velocity_odom_.y);
  const double world_radius = ball_radius_m_ + pad_m_ + speed * std::max(0.0, dt);
  const int pixel_radius = std::max(
    min_radius_px_, static_cast<int>(std::ceil(
      std::max(intrinsics.fx, intrinsics.fy) * world_radius / camera_point.z)));
  clear_rectangle(
    static_cast<int>(std::floor(u)) - pixel_radius,
    static_cast<int>(std::floor(v)) - pixel_radius,
    static_cast<int>(std::ceil(u)) + pixel_radius + 1,
    static_cast<int>(std::ceil(v)) + pixel_radius + 1);
}

TemporalVoxelGrid::TemporalVoxelGrid(
  double resolution, double width_m, double height_m, double voxel_size,
  double voxel_decay_s, double min_obstacle_height_m, double max_obstacle_height_m,
  int mark_threshold, double min_range_m, double max_range_m,
  double self_body_radius_m, int stride)
: resolution_(resolution), width_m_(width_m), height_m_(height_m), voxel_size_(voxel_size),
  voxel_decay_s_(voxel_decay_s), min_obstacle_height_m_(min_obstacle_height_m),
  max_obstacle_height_m_(max_obstacle_height_m), mark_threshold_(mark_threshold),
  min_range_m_(min_range_m), max_range_m_(max_range_m),
  self_body_radius_m_(self_body_radius_m), stride_(stride)
{
  const std::array<double, 10> values{{
    resolution, width_m, height_m, voxel_size, voxel_decay_s, min_obstacle_height_m,
    max_obstacle_height_m, min_range_m, max_range_m, self_body_radius_m}};
  if (!std::all_of(values.begin(), values.end(), [](double value) {return std::isfinite(value);}) ||
    resolution <= 0.0 || width_m <= 0.0 || height_m <= 0.0 || voxel_size <= 0.0 ||
    voxel_decay_s <= 0.0 || min_obstacle_height_m < 0.0 ||
    max_obstacle_height_m <= min_obstacle_height_m || min_range_m < 0.0 ||
    max_range_m <= min_range_m || self_body_radius_m < 0.0 || mark_threshold < 1 || stride < 1)
  {
    throw std::invalid_argument("invalid temporal voxel-grid parameters");
  }
}

void TemporalVoxelGrid::prune(double stamp_s)
{
  const double cutoff = stamp_s - voxel_decay_s_;
  for (auto it = columns_.begin(); it != columns_.end();) {
    if (it->second < cutoff) {
      it = columns_.erase(it);
    } else {
      ++it;
    }
  }
}

std::vector<Vec3> TemporalVoxelGrid::extract_points_cam(
  const DepthImage & depth_mm, const CameraIntrinsics & intrinsics,
  const Transform3 * odom_from_camera, const Vec2 * robot_xy) const
{
  std::vector<Vec3> points;
  if (!depth_mm.valid() || !intrinsics.valid()) {
    return points;
  }
  points.reserve(depth_mm.width * depth_mm.height / static_cast<std::size_t>(stride_ * stride_));
  for (std::size_t row = 0; row < depth_mm.height; row += static_cast<std::size_t>(stride_)) {
    for (std::size_t col = 0; col < depth_mm.width; col += static_cast<std::size_t>(stride_)) {
      const double z = depth_mm.at(row, col) * 1.0e-3;
      if (!finite(z) || z < min_range_m_ || z > max_range_m_) {
        continue;
      }
      const Vec3 point{
        (static_cast<double>(col) - intrinsics.cx) * z / intrinsics.fx,
        (static_cast<double>(row) - intrinsics.cy) * z / intrinsics.fy, z};
      if (odom_from_camera && robot_xy && valid_transform(*odom_from_camera) && finite(*robot_xy)) {
        const Vec3 odom = transform_point(*odom_from_camera, point);
        if (std::hypot(odom.x - robot_xy->x, odom.y - robot_xy->y) < self_body_radius_m_) {
          continue;
        }
      }
      points.push_back(point);
    }
  }
  return points;
}

void TemporalVoxelGrid::update(
  double stamp_s, const DepthImage & depth_mm, const CameraIntrinsics & intrinsics,
  const Transform3 & odom_from_camera, const Vec2 * robot_xy, const Plane * ground_cam)
{
  if (!finite(stamp_s) || !valid_transform(odom_from_camera)) {
    return;
  }
  std::map<std::tuple<std::int32_t, std::int32_t, std::int32_t>, int> counts;
  for (const Vec3 & camera_point : extract_points_cam(
      depth_mm, intrinsics, &odom_from_camera, robot_xy))
  {
    const Vec3 point = transform_point(odom_from_camera, camera_point);
    const double height = ground_cam ? signed_distance(*ground_cam, camera_point) : point.z;
    if (!finite(height) || height < min_obstacle_height_m_ || height > max_obstacle_height_m_) {
      continue;
    }
    const auto voxel = std::make_tuple(
      static_cast<std::int32_t>(std::floor(point.x / voxel_size_)),
      static_cast<std::int32_t>(std::floor(point.y / voxel_size_)),
      static_cast<std::int32_t>(std::floor(point.z / voxel_size_)));
    ++counts[voxel];
  }
  for (const auto & [voxel, count] : counts) {
    if (count >= mark_threshold_) {
      columns_[column_key(std::get<0>(voxel), std::get<1>(voxel))] = stamp_s;
    }
  }
  prune(stamp_s);
}

std::pair<Grid, Vec2> TemporalVoxelGrid::to_grid(double stamp_s, Vec2 center_xy)
{
  if (!finite(stamp_s) || !finite(center_xy)) {
    throw std::invalid_argument("invalid grid stamp or centre");
  }
  prune(stamp_s);
  const int width = std::max(1, static_cast<int>(std::lround(width_m_ / resolution_)));
  const int height = std::max(1, static_cast<int>(std::lround(height_m_ / resolution_)));
  const Vec2 snapped{
    std::round(center_xy.x / resolution_) * resolution_,
    std::round(center_xy.y / resolution_) * resolution_};
  const Vec2 origin{
    snapped.x - width * resolution_ / 2.0,
    snapped.y - height * resolution_ / 2.0};
  Grid grid(static_cast<std::size_t>(width), static_cast<std::size_t>(height));
  for (const auto & [key, seen] : columns_) {
    (void)seen;
    const auto [voxel_x, voxel_y] = decode_column(key);
    const double x = (static_cast<double>(voxel_x) + 0.5) * voxel_size_;
    const double y = (static_cast<double>(voxel_y) + 0.5) * voxel_size_;
    const int col = static_cast<int>(std::floor((x - origin.x) / resolution_));
    const int row = static_cast<int>(std::floor((y - origin.y) / resolution_));
    if (col >= 0 && row >= 0 && col < width && row < height) {
      grid.at(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) = 100;
    }
  }
  return {std::move(grid), origin};
}

Vec2 RobotTrack::position_at(double query_stamp) const
{
  const double dt = std::max(0.0, query_stamp - stamp);
  return {x + vx * dt, y + vy * dt};
}

std::optional<std::tuple<double, double, double>> RobotObstacleTracker::project_robot_detection(
  const Box & box, int width, int height, const CameraIntrinsics & intrinsics,
  const Transform3 & odom_from_camera, const std::vector<float> * depth_samples_mm)
{
  if (!finite(box.u) || !finite(box.v) || !finite(box.width) || !finite(box.height) ||
    width <= 0 || height <= 0 || box.width <= 0.0 || box.height <= 0.0 ||
    !intrinsics.valid() || !valid_transform(odom_from_camera))
  {
    return std::nullopt;
  }
  const bool fallen = box.width > 1.2 * box.height;
  const bool clipped = box.v + box.height / 2.0 >= height - 3;
  const double ref_u = clamp(box.u, 0.0, width - 1.0);
  const double ref_v = clamp(fallen ? box.v : box.v + box.height / 2.0, 0.0, height - 1.0);
  const Vec3 ray_camera{
    (ref_u - intrinsics.cx) / intrinsics.fx,
    (ref_v - intrinsics.cy) / intrinsics.fy, 1.0};
  const Vec3 ray_odom = rotate(odom_from_camera.rotation, ray_camera);
  std::optional<Vec2> ground;
  if (!fallen && !clipped && ray_odom.z < -1.0e-6) {
    const double ray_distance = -odom_from_camera.translation.z / ray_odom.z;
    if (ray_distance > 0.0) {
      const Vec3 point = add(odom_from_camera.translation, scale(ray_odom, ray_distance));
      if (finite(point)) {
        ground = Vec2{point.x, point.y};
      }
    }
  }
  std::optional<Vec2> depth;
  if (depth_samples_mm) {
    if (const auto depth_mm = median(*depth_samples_mm, 100.0, 10000.0)) {
      const double center_v = clamp(box.v, 0.0, height - 1.0);
      const Vec3 center_ray{
        (ref_u - intrinsics.cx) / intrinsics.fx,
        (center_v - intrinsics.cy) / intrinsics.fy, 1.0};
      const Vec3 point = transform_point(odom_from_camera, scale(center_ray, *depth_mm * 1.0e-3));
      if (finite(point)) {
        depth = Vec2{point.x, point.y};
      }
    }
  }
  std::optional<Vec2> selected;
  if (fallen || clipped) {
    selected = depth;
  } else if (ground && depth) {
    selected = distance(*ground, *depth) <= 0.75 ?
      add(scale(*ground, 0.4), scale(*depth, 0.6)) : *ground;
  } else {
    selected = ground ? ground : depth;
  }
  if (!selected || !finite(*selected)) {
    return std::nullopt;
  }
  return std::tuple<double, double, double>{selected->x, selected->y, fallen ? 0.42 : 0.25};
}

bool RobotObstacleTracker::in_fov(
  const RobotTrack & track, const Transform3 & camera_from_odom,
  const CameraIntrinsics & intrinsics, int width, int height)
{
  if (!valid_transform(camera_from_odom) || !intrinsics.valid() || width <= 0 || height <= 0) {
    return false;
  }
  const Vec3 point = transform_point(camera_from_odom, {track.x, track.y, 0.0});
  if (point.z <= 1.0e-6) {
    return false;
  }
  const double u = intrinsics.fx * point.x / point.z + intrinsics.cx;
  const double v = intrinsics.fy * point.y / point.z + intrinsics.cy;
  return u >= 0.0 && u < width && v >= 0.0 && v < height;
}

void RobotObstacleTracker::update(
  double stamp_s, const std::vector<std::tuple<double, double, double>> & observations,
  const Transform3 & camera_from_odom, const CameraIntrinsics & intrinsics,
  int width, int height)
{
  if (!finite(stamp_s) || stamp_s < stamp_) {
    return;
  }
  std::vector<std::tuple<double, double, double>> valid_observations;
  for (const auto & observation : observations) {
    const auto [x, y, radius] = observation;
    if (finite(x) && finite(y) && finite(radius) && radius > 0.0) {
      valid_observations.push_back(observation);
    }
  }
  std::vector<Vec2> predicted;
  predicted.reserve(tracks_.size());
  for (const auto & track : tracks_) {
    predicted.push_back(track.position_at(stamp_s));
  }
  std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
  for (std::size_t track_index = 0; track_index < tracks_.size(); ++track_index) {
    for (std::size_t observation_index = 0; observation_index < valid_observations.size(); ++observation_index) {
      const auto & observation = valid_observations[observation_index];
      const double pair_distance = distance(
        predicted[track_index], {std::get<0>(observation), std::get<1>(observation)});
      if (pair_distance <= association_gate_m) {
        pairs.emplace_back(pair_distance, track_index, observation_index);
      }
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<bool> used_tracks(tracks_.size(), false);
  std::vector<bool> used_observations(valid_observations.size(), false);
  for (const auto & [pair_distance, track_index, observation_index] : pairs) {
    (void)pair_distance;
    if (used_tracks[track_index] || used_observations[observation_index]) {
      continue;
    }
    RobotTrack & track = tracks_[track_index];
    const auto & observation = valid_observations[observation_index];
    const Vec2 measurement{std::get<0>(observation), std::get<1>(observation)};
    const Vec2 previous{track.x, track.y};
    const double dt = stamp_s - track.stamp;
    const Vec2 filtered = add(scale(measurement, 0.65), scale(predicted[track_index], 0.35));
    if (dt > 1.0e-6) {
      const Vec2 measured_velocity = scale(subtract(measurement, previous), 1.0 / dt);
      track.vx = 0.35 * measured_velocity.x + 0.65 * track.vx;
      track.vy = 0.35 * measured_velocity.y + 0.65 * track.vy;
    }
    track.x = filtered.x;
    track.y = filtered.y;
    track.radius = 0.7 * track.radius + 0.3 * std::get<2>(observation);
    track.stamp = stamp_s;
    track.last_seen = stamp_s;
    used_tracks[track_index] = true;
    used_observations[observation_index] = true;
  }
  for (std::size_t i = 0; i < valid_observations.size(); ++i) {
    if (!used_observations[i]) {
      tracks_.push_back({
        std::get<0>(valid_observations[i]), std::get<1>(valid_observations[i]),
        std::get<2>(valid_observations[i]), 0.0, 0.0, stamp_s, stamp_s});
      used_tracks.push_back(false);
    }
  }
  std::vector<RobotTrack> kept;
  kept.reserve(tracks_.size());
  for (std::size_t i = 0; i < tracks_.size(); ++i) {
    RobotTrack track = tracks_[i];
    if (!used_tracks[i] && track.last_seen < stamp_s) {
      const Vec2 position = track.position_at(stamp_s);
      track.x = position.x;
      track.y = position.y;
      track.stamp = stamp_s;
    }
    const double ttl = in_fov(track, camera_from_odom, intrinsics, width, height) ?
      ttl_in_fov_s : ttl_out_of_fov_s;
    if (stamp_s - track.last_seen <= ttl) {
      kept.push_back(track);
    }
  }
  tracks_ = std::move(kept);
  stamp_ = stamp_s;
}

Grid RobotObstacleTracker::rasterize(
  int width_cells, int height_cells, double resolution, Vec2 origin_xy,
  double safety_margin_m, double predict_s) const
{
  if (width_cells <= 0 || height_cells <= 0 || !finite(resolution) || resolution <= 0.0 ||
    !finite(origin_xy) || !finite(safety_margin_m) || safety_margin_m < 0.0 ||
    !finite(predict_s) || predict_s < 0.0)
  {
    throw std::invalid_argument("Invalid grid or capsule geometry");
  }
  Grid grid(static_cast<std::size_t>(width_cells), static_cast<std::size_t>(height_cells));
  for (const auto & track : tracks_) {
    const Vec2 start{track.x, track.y};
    const Vec2 end{track.x + predict_s * track.vx, track.y + predict_s * track.vy};
    const double radius = track.radius + safety_margin_m;
    for (int row = 0; row < height_cells; ++row) {
      for (int col = 0; col < width_cells; ++col) {
        const Vec2 point{
          origin_xy.x + (col + 0.5) * resolution,
          origin_xy.y + (row + 0.5) * resolution};
        if (point_segment_distance(point, start, end) <= radius) {
          grid.at(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) = 100;
        }
      }
    }
  }
  return grid;
}

CorridorStatus RobotObstacleTracker::corridor_status(
  Vec2 robot_xy, Vec2 goal_xy, double corridor_half_width_m,
  const std::vector<const Grid *> & external_grids, double resolution, Vec2 origin_xy) const
{
  if (!finite(robot_xy) || !finite(goal_xy)) {
    throw std::invalid_argument("Invalid corridor endpoints");
  }
  CorridorStatus status;
  for (const auto & track : tracks_) {
    const Vec2 start{track.x, track.y};
    const Vec2 end{track.x + 0.4 * track.vx, track.y + 0.4 * track.vy};
    const double surface = point_segment_distance(robot_xy, start, end) - track.radius;
    status.nearest_distance_m = std::min(status.nearest_distance_m, std::max(0.0, surface));
    if (std::min(
        point_segment_distance(start, robot_xy, goal_xy),
        point_segment_distance(end, robot_xy, goal_xy)) <= corridor_half_width_m + track.radius)
    {
      status.blocked = true;
    }
  }
  if (!external_grids.empty() && (!finite(resolution) || resolution <= 0.0 || !finite(origin_xy))) {
    throw std::invalid_argument("External grid geometry is required");
  }
  const Vec2 corridor_delta = subtract(goal_xy, robot_xy);
  const double corridor_denominator = dot(corridor_delta, corridor_delta);
  const double cell_radius = resolution / std::sqrt(2.0);
  for (const Grid * grid : external_grids) {
    if (grid == nullptr || !grid->valid()) {
      throw std::invalid_argument("External grids must be 2-D");
    }
    for (std::size_t row = 0; row < grid->height; ++row) {
      for (std::size_t col = 0; col < grid->width; ++col) {
        if (grid->at(row, col) < 50) {
          continue;
        }
        const Vec2 point{
          origin_xy.x + (static_cast<double>(col) + 0.5) * resolution,
          origin_xy.y + (static_cast<double>(row) + 0.5) * resolution};
        status.nearest_distance_m = std::min(
          status.nearest_distance_m, std::max(0.0, distance(point, robot_xy) - cell_radius));
        if (!status.blocked) {
          const double t = corridor_denominator <= 1.0e-15 ? 0.0 :
            clamp(dot(subtract(point, robot_xy), corridor_delta) / corridor_denominator, 0.0, 1.0);
          const Vec2 projection = add(robot_xy, scale(corridor_delta, t));
          if (distance(point, projection) <= corridor_half_width_m + cell_radius) {
            status.blocked = true;
          }
        }
      }
    }
  }
  return status;
}

const std::vector<RobotTrack> & RobotObstacleTracker::tracks() const {return tracks_;}

DetourPlanner::DetourPlanner(
  double switch_margin_m, int switch_confirm_frames,
  double barrier_offset_m, double end_clearance_m)
: switch_margin_m_(switch_margin_m), switch_confirm_frames_(std::max(1, switch_confirm_frames)),
  barrier_offset_m_(barrier_offset_m), end_clearance_m_(end_clearance_m)
{
}

void DetourPlanner::reset()
{
  committed_side_ = 0;
  switch_votes_ = 0;
  axis_anchor_.reset();
}

std::vector<Vec2> DetourPlanner::goal_candidates(
  Vec2 start_xy, Vec2 goal_xy, bool approach_snap) const
{
  std::vector<Vec2> candidates{goal_xy};
  if (!approach_snap) {
    return candidates;
  }
  const Vec2 toward_start = subtract(start_xy, goal_xy);
  const double length = norm(toward_start);
  if (length <= 1.0e-4) {
    return candidates;
  }
  const Vec2 unit = scale(toward_start, 1.0 / length);
  const Vec2 perpendicular{-unit.y, unit.x};
  for (const double offset : {0.25, 0.35}) {
    const Vec2 base = add(goal_xy, scale(unit, offset));
    candidates.push_back(base);
    candidates.push_back(add(base, scale(perpendicular, 0.15)));
    candidates.push_back(add(base, scale(perpendicular, -0.15)));
  }
  return candidates;
}

Path DetourPlanner::plan_any_goal(
  const Grid & grid, double resolution, Vec2 origin_xy, Vec2 start_xy,
  const std::vector<Vec2> & goals, const std::vector<double> & radii) const
{
  const int max_expansions = std::min(6000, std::max(1500, static_cast<int>(grid.cells.size() / 2)));
  for (const double radius : radii) {
    for (const Vec2 goal : goals) {
      Path route = astar_plan(grid, resolution, origin_xy, start_xy, goal, radius, 50, max_expansions);
      if (!route.empty()) {
        return route;
      }
    }
  }
  return {};
}

Grid DetourPlanner::apply_side_barrier(
  const Grid & grid, double resolution, Vec2 origin_xy, Vec2 start_xy,
  Vec2 goal_xy, int side) const
{
  if (side == 0) {
    return grid;
  }
  const Vec2 anchor_start = axis_anchor_ ? axis_anchor_->first : start_xy;
  const Vec2 anchor_goal = axis_anchor_ ? axis_anchor_->second : goal_xy;
  const Vec2 delta = subtract(anchor_goal, anchor_start);
  const double length = norm(delta);
  if (length <= 2.0 * end_clearance_m_) {
    return grid;
  }
  const Vec2 unit = scale(delta, 1.0 / length);
  const Vec2 left{-unit.y, unit.x};
  Grid masked = grid;
  for (std::size_t row = 0; row < grid.height; ++row) {
    for (std::size_t col = 0; col < grid.width; ++col) {
      const Vec2 point{
        origin_xy.x + (static_cast<double>(col) + 0.5) * resolution,
        origin_xy.y + (static_cast<double>(row) + 0.5) * resolution};
      const Vec2 relative = subtract(point, anchor_start);
      const double along = dot(relative, unit);
      const double lateral = dot(relative, left);
      const bool near_start = distance(point, start_xy) <= end_clearance_m_;
      const bool near_goal = distance(point, goal_xy) <= end_clearance_m_;
      if (along >= 0.0 && along <= length && !near_start && !near_goal &&
        lateral * side < -barrier_offset_m_)
      {
        masked.at(row, col) = 100;
      }
    }
  }
  return masked;
}

std::pair<Path, int> DetourPlanner::plan(
  const Grid & grid, double resolution, Vec2 origin_xy, Vec2 start_xy, Vec2 goal_xy,
  bool corridor_blocked, double robot_radius, double fallback_radius, bool approach_snap)
{
  const auto goals = goal_candidates(start_xy, goal_xy, approach_snap);
  std::vector<double> radii{robot_radius};
  if (fallback_radius < robot_radius) {
    radii.push_back(fallback_radius);
  }
  if (*std::min_element(radii.begin(), radii.end()) > 0.20) {
    radii.push_back(0.20);
  }
  if (!corridor_blocked) {
    reset();
    return {plan_any_goal(grid, resolution, origin_xy, start_xy, goals, radii), 0};
  }
  Path route_free = plan_any_goal(grid, resolution, origin_xy, start_xy, goals, radii);
  if (committed_side_ == 0) {
    const int side = path_lateral_side(route_free, start_xy, goal_xy);
    if (side != 0) {
      committed_side_ = side;
      axis_anchor_ = std::make_pair(start_xy, goal_xy);
      switch_votes_ = 0;
    }
    return {std::move(route_free), committed_side_};
  }
  const Grid locked_grid = apply_side_barrier(
    grid, resolution, origin_xy, start_xy, goal_xy, committed_side_);
  Path route_locked = plan_any_goal(locked_grid, resolution, origin_xy, start_xy, goals, radii);
  if (route_locked.empty()) {
    committed_side_ = path_lateral_side(route_free, start_xy, goal_xy);
    if (committed_side_ != 0) {
      axis_anchor_ = std::make_pair(start_xy, goal_xy);
    } else {
      axis_anchor_.reset();
    }
    switch_votes_ = 0;
    return {std::move(route_free), committed_side_};
  }
  if (!route_free.empty()) {
    const int free_side = path_lateral_side(route_free, start_xy, goal_xy);
    if (free_side != 0 && free_side != committed_side_ &&
      path_length(route_free) + switch_margin_m_ < path_length(route_locked))
    {
      ++switch_votes_;
      if (switch_votes_ >= switch_confirm_frames_) {
        committed_side_ = free_side;
        axis_anchor_ = std::make_pair(start_xy, goal_xy);
        switch_votes_ = 0;
        return {std::move(route_free), committed_side_};
      }
    } else {
      switch_votes_ = 0;
    }
  }
  return {std::move(route_locked), committed_side_};
}

int DetourPlanner::committed_side() const {return committed_side_;}

std::pair<double, double> AvoidFollower::compute(
  double robot_x, double robot_y, double robot_yaw, const Path & path,
  double max_speed, double max_yaw_rate, double lookahead_m)
{
  if (!finite(robot_x) || !finite(robot_y) || !finite(robot_yaw) || !finite(max_speed) ||
    !finite(max_yaw_rate) || !finite(lookahead_m) || max_speed < 0.0 ||
    max_yaw_rate < 0.0 || lookahead_m <= 0.0 || path.empty() ||
    !std::all_of(path.begin(), path.end(), [](Vec2 value) {return finite(value);}))
  {
    return {0.0, 0.0};
  }
  const Vec2 robot{robot_x, robot_y};
  std::size_t index = path.size() - 1;
  for (std::size_t i = 0; i < path.size(); ++i) {
    if (distance(path[i], robot) >= lookahead_m) {
      index = i;
      break;
    }
  }
  const Vec2 delta = subtract(path[index], robot);
  const double target_distance = norm(delta);
  if (target_distance <= 1.0e-9) {
    return {0.0, 0.0};
  }
  const double error = wrap(std::atan2(delta.y, delta.x) - robot_yaw);
  if (std::abs(error) > 0.7) {
    return {0.0, clamp(1.5 * error, -max_yaw_rate, max_yaw_rate)};
  }
  const double yaw_rate = 2.0 * max_speed * std::sin(error) /
    std::max(target_distance, lookahead_m);
  return {max_speed, clamp(yaw_rate, -max_yaw_rate, max_yaw_rate)};
}

ArbitrationResult AvoidArbiter::arbitrate(
  std::pair<double, double> direct_cmd, std::pair<double, double> avoid_cmd,
  double direct_age_s, double avoid_age_s, bool corridor_blocked,
  double nearest_dist_m, double max_speed, double max_yaw_rate,
  double timeout_s, double stop_dist_m, double slow_dist_m)
{
  const std::array<double, 11> values{{
    direct_cmd.first, direct_cmd.second, avoid_cmd.first, avoid_cmd.second,
    direct_age_s, avoid_age_s, max_speed, max_yaw_rate, timeout_s, stop_dist_m, slow_dist_m}};
  if (!std::all_of(values.begin(), values.end(), [](double value) {return std::isfinite(value);}) ||
    std::isnan(nearest_dist_m) || max_speed < 0.0 || max_yaw_rate < 0.0 || timeout_s < 0.0 ||
    stop_dist_m < 0.0 || slow_dist_m <= stop_dist_m || direct_age_s < 0.0 ||
    direct_age_s > timeout_s ||
    (corridor_blocked && (avoid_age_s < 0.0 || avoid_age_s > timeout_s)))
  {
    return {};
  }
  if (std::abs(direct_cmd.first) < 1.0e-6 && std::abs(direct_cmd.second) < 1.0e-6) {
    return {0.0, 0.0, "direct_stop"};
  }
  const auto selected = corridor_blocked ? avoid_cmd : direct_cmd;
  const double speed_cap = corridor_blocked ? max_speed : std::min(std::abs(direct_cmd.first), max_speed);
  const double lower_vx = corridor_blocked ? 0.0 : (direct_cmd.first >= 0.0 ? 0.0 : -speed_cap);
  ArbitrationResult result{
    clamp(selected.first, lower_vx, speed_cap),
    clamp(selected.second, -max_yaw_rate, max_yaw_rate),
    corridor_blocked ? "avoid" : "direct"};
  if (nearest_dist_m < stop_dist_m) {
    result.vx = 0.0;
    result.reason = "obstacle_stop";
  } else if (nearest_dist_m < slow_dist_m) {
    const double factor = clamp(
      (nearest_dist_m - stop_dist_m) / (slow_dist_m - stop_dist_m), 0.0, 1.0);
    result.vx *= factor;
    result.reason = "obstacle_slow";
  }
  if (result.vx == 0.0) {result.vx = 0.0;}
  if (result.wz == 0.0) {result.wz = 0.0;}
  return result;
}

Grid merge_obstacle_grids(
  const Grid & base_grid, const std::vector<const Grid *> & extra_grids,
  double resolution, Vec2 origin_xy, const std::optional<Vec2> & ball_xy,
  double ball_clear_radius_m, const std::vector<const Grid *> & protected_grids)
{
  if (!base_grid.valid() || !finite(resolution) || resolution <= 0.0 || !finite(origin_xy) ||
    !finite(ball_clear_radius_m) || ball_clear_radius_m < 0.0)
  {
    throw std::invalid_argument("Invalid base grid or geometry");
  }
  const auto validate = [&base_grid](const Grid * grid, const char * message) {
      if (grid == nullptr || !grid->valid() || grid->width != base_grid.width ||
        grid->height != base_grid.height)
      {
        throw std::invalid_argument(message);
      }
      for (const auto value : grid->cells) {
        if (value < -1 || value > 100) {
          throw std::invalid_argument("Invalid occupancy values");
        }
      }
    };
  validate(&base_grid, "Invalid base grid or geometry");
  Grid merged = base_grid;
  for (const Grid * extra : extra_grids) {
    validate(extra, "Extra grids must match the base grid");
    for (std::size_t i = 0; i < merged.cells.size(); ++i) {
      merged.cells[i] = std::max(merged.cells[i], extra->cells[i]);
    }
  }
  if (ball_xy) {
    if (!finite(*ball_xy)) {
      throw std::invalid_argument("Invalid ball position");
    }
    const double radius_squared = ball_clear_radius_m * ball_clear_radius_m;
    for (std::size_t row = 0; row < merged.height; ++row) {
      for (std::size_t col = 0; col < merged.width; ++col) {
        const double x = origin_xy.x + (static_cast<double>(col) + 0.5) * resolution;
        const double y = origin_xy.y + (static_cast<double>(row) + 0.5) * resolution;
        if ((x - ball_xy->x) * (x - ball_xy->x) +
          (y - ball_xy->y) * (y - ball_xy->y) <= radius_squared)
        {
          merged.at(row, col) = 0;
        }
      }
    }
  }
  for (const Grid * protected_grid : protected_grids) {
    validate(protected_grid, "Protected grids must match the base grid");
    for (std::size_t i = 0; i < merged.cells.size(); ++i) {
      merged.cells[i] = std::max(merged.cells[i], protected_grid->cells[i]);
    }
  }
  return merged;
}

sensor_msgs::msg::PointCloud2 pack_pointcloud2(
  const std::vector<Vec3> & points_xyz, const builtin_interfaces::msg::Time & stamp,
  const std::string & frame_id)
{
  sensor_msgs::msg::PointCloud2 message;
  message.header.stamp = stamp;
  message.header.frame_id = frame_id;
  message.height = 1;
  message.fields.resize(3);
  message.fields[0].name = "x";
  message.fields[0].offset = 0;
  message.fields[0].datatype = sensor_msgs::msg::PointField::FLOAT32;
  message.fields[0].count = 1;
  message.fields[1].name = "y";
  message.fields[1].offset = 4;
  message.fields[1].datatype = sensor_msgs::msg::PointField::FLOAT32;
  message.fields[1].count = 1;
  message.fields[2].name = "z";
  message.fields[2].offset = 8;
  message.fields[2].datatype = sensor_msgs::msg::PointField::FLOAT32;
  message.fields[2].count = 1;
  message.is_bigendian = false;
  message.point_step = 12;
  message.is_dense = true;
  std::vector<Vec3> finite_points;
  finite_points.reserve(points_xyz.size());
  std::copy_if(
    points_xyz.begin(), points_xyz.end(), std::back_inserter(finite_points),
    [](const Vec3 & p) {return finite(p);});
  message.width = static_cast<std::uint32_t>(finite_points.size());
  message.row_step = message.point_step * message.width;
  message.data.resize(message.row_step);
  for (std::size_t i = 0; i < finite_points.size(); ++i) {
    const std::array<float, 3> values{{
      static_cast<float>(finite_points[i].x), static_cast<float>(finite_points[i].y),
      static_cast<float>(finite_points[i].z)}};
    std::memcpy(message.data.data() + i * message.point_step, values.data(), message.point_step);
  }
  return message;
}

}  // namespace humanoid_obstacle_cpp
