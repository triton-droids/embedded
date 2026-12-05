#pragma once

#include <array>
#include <cstddef>
#include <deque>
#include <optional>
#include <string>
#include <tuple>

namespace humanoid_localization_cpp
{

using Vec3 = std::array<double, 3>;
using QuaternionWxyz = std::array<double, 4>;
using QuaternionXyzw = std::array<double, 4>;

struct Mat3
{
  std::array<double, 9> data{};
  double & operator()(std::size_t row, std::size_t col) {return data[row * 3 + col];}
  double operator()(std::size_t row, std::size_t col) const {return data[row * 3 + col];}
};

struct Mat4
{
  std::array<double, 16> data{};
  double & operator()(std::size_t row, std::size_t col) {return data[row * 4 + col];}
  double operator()(std::size_t row, std::size_t col) const {return data[row * 4 + col];}
};

Mat3 identity3();
Mat4 identity4();
Mat3 transpose(const Mat3 & matrix);
Mat3 operator*(const Mat3 & lhs, const Mat3 & rhs);
Vec3 operator*(const Mat3 & lhs, const Vec3 & rhs);
Mat4 operator*(const Mat4 & lhs, const Mat4 & rhs);
Vec3 operator+(const Vec3 & lhs, const Vec3 & rhs);
Vec3 operator-(const Vec3 & lhs, const Vec3 & rhs);
Vec3 operator*(double scalar, const Vec3 & value);
Vec3 operator/(const Vec3 & value, double scalar);
double norm(const Vec3 & value);
bool finite(const Vec3 & value);

Mat3 rotation_of(const Mat4 & transform_matrix);
Vec3 translation_of(const Mat4 & transform_matrix);
QuaternionWxyz quat_to_wxyz(const QuaternionXyzw & quaternion);
QuaternionXyzw quat_to_xyzw(const QuaternionWxyz & quaternion);
Mat3 quat_to_matrix(const QuaternionWxyz & quaternion);
QuaternionWxyz matrix_to_quat(const Mat3 & rotation);
Mat4 transform(const Mat3 & rotation, const Vec3 & translation);
Mat4 invert(const Mat4 & transform_matrix);
double yaw_of(const Mat3 & rotation);
Mat3 rot_z(double angle);

struct FusionConfig
{
  Vec3 initial_position{0.0, 0.0, 0.0};
  double initial_yaw{0.0};
  double max_speed_m_s{2.0};
  double max_step_gap_s{0.5};
  double imu_history_s{2.0};
};

class VioFusion
{
public:
  explicit VioFusion(FusionConfig config = {});

  bool initialized() const {return position_.has_value();}
  const std::optional<Vec3> & position() const {return position_;}
  std::size_t accepted() const {return accepted_;}
  std::size_t rejected() const {return rejected_;}
  std::size_t restarts() const {return restarts_;}

  void add_imu(
    double stamp_s, const QuaternionWxyz & quaternion,
    const std::optional<Mat3> & base_from_imu = std::nullopt);
  std::optional<Mat3> orientation(std::optional<double> stamp_s = std::nullopt) const;
  std::string add_vo(double stamp_s, const Mat4 & odom_from_rig, const Mat4 & base_from_rig);

private:
  struct VoSample
  {
    double stamp_s;
    Mat4 odom_from_rig;
    Mat4 base_from_rig;
  };

  std::optional<Mat3> imu_at(double stamp_s) const;

  FusionConfig config_;
  std::deque<std::pair<double, Mat3>> imu_;
  std::optional<double> yaw_offset_;
  std::optional<Vec3> position_;
  std::optional<VoSample> previous_;
  std::size_t accepted_{0};
  std::size_t rejected_{0};
  std::size_t restarts_{0};
};

class VoAttitudeFusion
{
public:
  explicit VoAttitudeFusion(FusionConfig config = {});

  bool initialized() const {return position_.has_value();}
  const std::optional<Vec3> & position() const {return position_;}
  std::size_t accepted() const {return accepted_;}
  std::size_t rejected() const {return rejected_;}
  std::size_t restarts() const {return restarts_;}

  std::optional<Mat3> orientation(std::optional<double> stamp_s = std::nullopt) const;
  std::string add_vo(double stamp_s, const Mat4 & odom_from_rig, const Mat4 & base_from_rig);

private:
  struct VoSample
  {
    double stamp_s;
    Mat4 odom_from_rig;
    Mat4 base_from_rig;
  };

  FusionConfig config_;
  std::optional<Vec3> position_;
  std::optional<Mat3> world_from_odom_;
  std::optional<VoSample> previous_;
  std::optional<Mat3> attitude_;
  std::size_t accepted_{0};
  std::size_t rejected_{0};
  std::size_t restarts_{0};
};

struct VioTf
{
  std::string parent_frame;
  std::string child_frame;
  Mat4 transform;
};

VioTf compute_vio_tf(
  const Mat4 & world_from_base, const std::optional<Mat4> & odom_from_base,
  const std::string & world_frame, const std::string & odom_frame,
  const std::string & base_frame);

}  // namespace humanoid_localization_cpp
