#include "humanoid_localization_cpp/vio_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace humanoid_localization_cpp
{

Mat3 identity3()
{
  Mat3 result;
  for (std::size_t i = 0; i < 3; ++i) {result(i, i) = 1.0;}
  return result;
}

Mat4 identity4()
{
  Mat4 result;
  for (std::size_t i = 0; i < 4; ++i) {result(i, i) = 1.0;}
  return result;
}

Mat3 transpose(const Mat3 & matrix)
{
  Mat3 result;
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {result(row, col) = matrix(col, row);}
  }
  return result;
}

Mat3 operator*(const Mat3 & lhs, const Mat3 & rhs)
{
  Mat3 result;
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {
      for (std::size_t k = 0; k < 3; ++k) {result(row, col) += lhs(row, k) * rhs(k, col);}
    }
  }
  return result;
}

Vec3 operator*(const Mat3 & lhs, const Vec3 & rhs)
{
  Vec3 result{};
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {result[row] += lhs(row, col) * rhs[col];}
  }
  return result;
}

Mat4 operator*(const Mat4 & lhs, const Mat4 & rhs)
{
  Mat4 result;
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t col = 0; col < 4; ++col) {
      for (std::size_t k = 0; k < 4; ++k) {result(row, col) += lhs(row, k) * rhs(k, col);}
    }
  }
  return result;
}

Vec3 operator+(const Vec3 & lhs, const Vec3 & rhs)
{
  return {lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]};
}

Vec3 operator-(const Vec3 & lhs, const Vec3 & rhs)
{
  return {lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]};
}

Vec3 operator*(double scalar, const Vec3 & value)
{
  return {scalar * value[0], scalar * value[1], scalar * value[2]};
}

Vec3 operator/(const Vec3 & value, double scalar)
{
  return {value[0] / scalar, value[1] / scalar, value[2] / scalar};
}

double norm(const Vec3 & value)
{
  return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

bool finite(const Vec3 & value)
{
  return std::all_of(value.begin(), value.end(), [](double item) {return std::isfinite(item);});
}

Mat3 rotation_of(const Mat4 & matrix)
{
  Mat3 result;
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {result(row, col) = matrix(row, col);}
  }
  return result;
}

Vec3 translation_of(const Mat4 & matrix)
{
  return {matrix(0, 3), matrix(1, 3), matrix(2, 3)};
}

QuaternionWxyz quat_to_wxyz(const QuaternionXyzw & quaternion)
{
  return {quaternion[3], quaternion[0], quaternion[1], quaternion[2]};
}

QuaternionXyzw quat_to_xyzw(const QuaternionWxyz & quaternion)
{
  return {quaternion[1], quaternion[2], quaternion[3], quaternion[0]};
}

Mat3 quat_to_matrix(const QuaternionWxyz & quaternion)
{
  auto [w, x, y, z] = quaternion;
  const double length = std::sqrt(w * w + x * x + y * y + z * z);
  if (!std::isfinite(length) || length < 1e-6) {throw std::invalid_argument("Invalid quaternion");}
  w /= length;
  x /= length;
  y /= length;
  z /= length;
  Mat3 result;
  result.data = {
    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
    2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
    2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)};
  return result;
}

QuaternionWxyz matrix_to_quat(const Mat3 & r)
{
  QuaternionWxyz q{};
  const double trace = r(0, 0) + r(1, 1) + r(2, 2);
  if (trace > 0.0) {
    const double s = 2.0 * std::sqrt(trace + 1.0);
    q = {0.25 * s, (r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s,
      (r(1, 0) - r(0, 1)) / s};
  } else if (r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2)) {
    const double s = 2.0 * std::sqrt(1.0 + r(0, 0) - r(1, 1) - r(2, 2));
    q = {(r(2, 1) - r(1, 2)) / s, 0.25 * s, (r(0, 1) + r(1, 0)) / s,
      (r(0, 2) + r(2, 0)) / s};
  } else if (r(1, 1) > r(2, 2)) {
    const double s = 2.0 * std::sqrt(1.0 + r(1, 1) - r(0, 0) - r(2, 2));
    q = {(r(0, 2) - r(2, 0)) / s, (r(0, 1) + r(1, 0)) / s, 0.25 * s,
      (r(1, 2) + r(2, 1)) / s};
  } else {
    const double s = 2.0 * std::sqrt(1.0 + r(2, 2) - r(0, 0) - r(1, 1));
    q = {(r(1, 0) - r(0, 1)) / s, (r(0, 2) + r(2, 0)) / s,
      (r(1, 2) + r(2, 1)) / s, 0.25 * s};
  }
  if (q[0] < 0.0) {for (double & value : q) {value = -value;}}
  return q;
}

Mat4 transform(const Mat3 & rotation, const Vec3 & translation)
{
  Mat4 result = identity4();
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {result(row, col) = rotation(row, col);}
    result(row, 3) = translation[row];
  }
  return result;
}

Mat4 invert(const Mat4 & matrix)
{
  const Mat3 rotation_transpose = transpose(rotation_of(matrix));
  return transform(rotation_transpose, -1.0 * (rotation_transpose * translation_of(matrix)));
}

double yaw_of(const Mat3 & rotation)
{
  return std::atan2(rotation(1, 0), rotation(0, 0));
}

Mat3 rot_z(double angle)
{
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  Mat3 result;
  result.data = {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
  return result;
}

VioFusion::VioFusion(FusionConfig config)
: config_(std::move(config))
{
}

void VioFusion::add_imu(
  double stamp_s, const QuaternionWxyz & quaternion, const std::optional<Mat3> & base_from_imu)
{
  Mat3 rotation = quat_to_matrix(quaternion);
  if (base_from_imu) {rotation = rotation * transpose(*base_from_imu);}
  if (!imu_.empty() && stamp_s < imu_.back().first) {return;}
  imu_.emplace_back(stamp_s, rotation);
  while (!imu_.empty() && imu_.front().first < stamp_s - config_.imu_history_s) {imu_.pop_front();}
}

std::optional<Mat3> VioFusion::imu_at(double stamp_s) const
{
  if (imu_.empty()) {return std::nullopt;}
  auto best = std::min_element(
    imu_.begin(), imu_.end(), [stamp_s](const auto & lhs, const auto & rhs) {
      return std::abs(lhs.first - stamp_s) < std::abs(rhs.first - stamp_s);
    });
  return std::abs(best->first - stamp_s) < 0.05 ? std::optional<Mat3>(best->second) : std::nullopt;
}

std::optional<Mat3> VioFusion::orientation(std::optional<double> stamp_s) const
{
  if (!yaw_offset_ || imu_.empty()) {return std::nullopt;}
  const std::optional<Mat3> rotation = stamp_s ? imu_at(*stamp_s) : std::optional<Mat3>(imu_.back().second);
  return rotation ? std::optional<Mat3>(rot_z(*yaw_offset_) * *rotation) : std::nullopt;
}

std::string VioFusion::add_vo(
  double stamp_s, const Mat4 & odom_from_rig, const Mat4 & base_from_rig)
{
  const auto attitude = imu_at(stamp_s);
  if (!attitude) {return "no_imu";}
  if (!yaw_offset_) {
    yaw_offset_ = config_.initial_yaw - yaw_of(*attitude);
    position_ = config_.initial_position;
    previous_ = VoSample{stamp_s, odom_from_rig, base_from_rig};
    return "initialized";
  }
  const double dt = stamp_s - previous_->stamp_s;
  if (dt <= 0.0) {return "stale";}
  const VoSample previous = *previous_;
  previous_ = VoSample{stamp_s, odom_from_rig, base_from_rig};
  if (dt > config_.max_step_gap_s) {
    ++restarts_;
    return "restarted";
  }
  const Mat4 rig_motion = invert(previous.odom_from_rig) * odom_from_rig;
  const Mat4 base_motion = previous.base_from_rig * rig_motion * invert(base_from_rig);
  const Vec3 step = translation_of(base_motion);
  if (!finite(step) || norm(step) > config_.max_speed_m_s * dt) {
    ++rejected_;
    return "rejected";
  }
  const auto world_from_previous_base = orientation(previous.stamp_s);
  if (!world_from_previous_base) {
    ++rejected_;
    return "no_imu";
  }
  position_ = *position_ + *world_from_previous_base * step;
  ++accepted_;
  return "accepted";
}

VoAttitudeFusion::VoAttitudeFusion(FusionConfig config)
: config_(std::move(config))
{
}

std::optional<Mat3> VoAttitudeFusion::orientation(std::optional<double> stamp_s) const
{
  (void)stamp_s;
  return attitude_;
}

std::string VoAttitudeFusion::add_vo(
  double stamp_s, const Mat4 & odom_from_rig, const Mat4 & base_from_rig)
{
  const Mat4 odom_from_base = odom_from_rig * invert(base_from_rig);
  if (!world_from_odom_) {
    world_from_odom_ = rot_z(config_.initial_yaw) * transpose(rotation_of(odom_from_base));
    position_ = config_.initial_position;
    attitude_ = rot_z(config_.initial_yaw);
    previous_ = VoSample{stamp_s, odom_from_rig, base_from_rig};
    return "initialized";
  }
  const double dt = stamp_s - previous_->stamp_s;
  if (dt <= 0.0) {return "stale";}
  const VoSample previous = *previous_;
  previous_ = VoSample{stamp_s, odom_from_rig, base_from_rig};
  if (dt > config_.max_step_gap_s) {
    ++restarts_;
    return "restarted";
  }
  const Mat4 previous_odom_base = previous.odom_from_rig * invert(previous.base_from_rig);
  const Vec3 step = transpose(rotation_of(previous_odom_base)) *
    (translation_of(odom_from_base) - translation_of(previous_odom_base));
  if (!finite(step) || norm(step) > config_.max_speed_m_s * dt) {
    ++rejected_;
    return "rejected";
  }
  const Mat3 world_from_previous_base = *world_from_odom_ * rotation_of(previous_odom_base);
  position_ = *position_ + world_from_previous_base * step;
  attitude_ = *world_from_odom_ * rotation_of(odom_from_base);
  ++accepted_;
  return "accepted";
}

VioTf compute_vio_tf(
  const Mat4 & world_from_base, const std::optional<Mat4> & odom_from_base,
  const std::string & world_frame, const std::string & odom_frame,
  const std::string & base_frame)
{
  if (!odom_frame.empty() && odom_from_base) {
    return {world_frame, odom_frame, world_from_base * invert(*odom_from_base)};
  }
  return {world_frame, base_frame, world_from_base};
}

}  // namespace humanoid_localization_cpp
