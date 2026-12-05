#pragma once

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "humanoid_localization_cpp/vio_fusion.hpp"

namespace humanoid_localization_cpp
{

inline constexpr std::array<const char *, 2> kFeet{"left_foot", "right_foot"};

Mat3 body_from_base(const std::string & forward_axis);
Mat3 quat_xyzw_to_matrix(const QuaternionXyzw & quaternion);
QuaternionXyzw matrix_to_quat_xyzw(const Mat3 & rotation);
Mat4 footprint(const Mat4 & transform_matrix);

class UrdfLegKinematics
{
public:
  explicit UrdfLegKinematics(const std::string & urdf_path);

  const std::vector<std::string> & joint_names() const {return joint_names_;}
  std::array<Vec3, 2> sole_centers(
    const std::vector<double> & joint_positions, const Mat3 & world_from_body) const;
  Vec3 sole_local_center(const std::string & foot) const;
  const Mat4 & base_offset() const {return base_offset_;}

private:
  enum class JointKind {kFixed, kRevolute, kPrismatic};
  struct ChainJoint
  {
    std::string name;
    JointKind kind;
    Mat4 origin;
    Vec3 axis;
    std::optional<std::size_t> position_index;
  };

  std::vector<std::string> joint_names_;
  std::unordered_map<std::string, std::size_t> joint_index_;
  std::array<std::vector<ChainJoint>, 2> chains_;
  std::array<Vec3, 2> sole_local_centers_{};
  Mat4 base_offset_{identity4()};
};

struct OdometryEstimate
{
  Mat4 odom_from_base;
  Mat4 odom_from_footprint;
  Mat4 footprint_from_base;
  std::string stance;
  std::size_t switches;
};

class LegOdometry
{
public:
  explicit LegOdometry(
    const UrdfLegKinematics & robot, const std::string & forward_axis = "positive_y",
    const Mat3 & imu_to_body = identity3(), double switch_margin_m = 0.01);

  void reset();
  std::array<Vec3, 2> feet(
    const std::vector<double> & joint_positions, const Mat3 & world_from_body) const;
  OdometryEstimate update(
    const std::vector<double> & joint_positions, const QuaternionXyzw & imu_quaternion,
    const std::optional<std::string> & stance = std::nullopt);
  OdometryEstimate update_from_feet(
    const std::array<Vec3, 2> & feet, const Mat3 & world_from_body,
    const std::optional<std::string> & stance = std::nullopt);

  const std::optional<std::string> & stance() const {return stance_;}
  std::size_t switches() const {return switches_;}

private:
  static std::size_t foot_index(const std::string & foot);

  const UrdfLegKinematics & robot_;
  Mat3 body_from_base_;
  Mat3 imu_to_body_;
  double margin_;
  std::optional<std::string> stance_;
  Vec3 anchor_{};
  std::optional<Mat4> world_from_odom_;
  std::size_t switches_{0};
};

}  // namespace humanoid_localization_cpp
