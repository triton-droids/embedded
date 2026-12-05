#include "humanoid_localization_cpp/leg_odometry.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <utility>

#include <urdf/model.h>
#include <yaml-cpp/yaml.h>

namespace humanoid_localization_cpp
{
namespace
{

Mat3 axis_angle(const Vec3 & input_axis, double angle)
{
  const double length = norm(input_axis);
  if (!(length > 0.0) || !std::isfinite(length)) {throw std::invalid_argument("invalid joint axis");}
  const Vec3 axis = input_axis / length;
  const double x = axis[0];
  const double y = axis[1];
  const double z = axis[2];
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double one_minus_c = 1.0 - c;
  Mat3 result;
  result.data = {
    c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s,
    y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s,
    z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c};
  return result;
}

Mat4 urdf_pose(const urdf::Pose & pose)
{
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double w = 1.0;
  pose.rotation.getQuaternion(x, y, z, w);
  return transform(
    quat_xyzw_to_matrix({x, y, z, w}),
    {pose.position.x, pose.position.y, pose.position.z});
}

Vec3 yaml_vec3(const YAML::Node & node)
{
  if (!node.IsSequence() || node.size() != 3U) {throw std::runtime_error("expected a 3-vector");}
  return {node[0].as<double>(), node[1].as<double>(), node[2].as<double>()};
}

Mat3 yaml_mat3(const YAML::Node & node)
{
  if (!node.IsSequence() || node.size() != 3U) {throw std::runtime_error("expected a 3x3 matrix");}
  Mat3 result;
  for (std::size_t row = 0; row < 3; ++row) {
    if (!node[row].IsSequence() || node[row].size() != 3U) {
      throw std::runtime_error("expected a 3x3 matrix");
    }
    for (std::size_t col = 0; col < 3; ++col) {result(row, col) = node[row][col].as<double>();}
  }
  return result;
}

}  // namespace

Mat3 body_from_base(const std::string & forward_axis)
{
  if (forward_axis != "negative_y" && forward_axis != "positive_y") {
    throw std::invalid_argument("base_forward_axis must be negative_y or positive_y");
  }
  const double sign = forward_axis == "positive_y" ? 1.0 : -1.0;
  Mat3 result;
  result.data = {0.0, -sign, 0.0, sign, 0.0, 0.0, 0.0, 0.0, 1.0};
  return result;
}

Mat3 quat_xyzw_to_matrix(const QuaternionXyzw & quaternion)
{
  return quat_to_matrix(quat_to_wxyz(quaternion));
}

QuaternionXyzw matrix_to_quat_xyzw(const Mat3 & rotation)
{
  return quat_to_xyzw(matrix_to_quat(rotation));
}

Mat4 footprint(const Mat4 & matrix)
{
  const double yaw = std::atan2(matrix(1, 0), matrix(0, 0));
  Mat4 result = transform(rot_z(yaw), {matrix(0, 3), matrix(1, 3), 0.0});
  return result;
}

UrdfLegKinematics::UrdfLegKinematics(const std::string & urdf_path)
{
  urdf::Model model;
  if (!model.initFile(urdf_path)) {throw std::runtime_error("failed to load URDF: " + urdf_path);}
  const auto root = model.getRoot();
  if (!root) {throw std::runtime_error("URDF has no root link: " + urdf_path);}

  std::function<void(const urdf::LinkConstSharedPtr &)> collect_joints;
  collect_joints = [&](const urdf::LinkConstSharedPtr & link) {
      for (const auto & joint : link->child_joints) {
        if (joint->type == urdf::Joint::REVOLUTE || joint->type == urdf::Joint::CONTINUOUS ||
          joint->type == urdf::Joint::PRISMATIC)
        {
          joint_index_.emplace(joint->name, joint_names_.size());
          joint_names_.push_back(joint->name);
        }
        const auto child = model.getLink(joint->child_link_name);
        if (child) {collect_joints(child);}
      }
    };
  collect_joints(root);

  for (std::size_t foot_index_value = 0; foot_index_value < kFeet.size(); ++foot_index_value) {
    auto link = model.getLink(kFeet[foot_index_value]);
    if (!link) {throw std::runtime_error(std::string("URDF missing foot link ") + kFeet[foot_index_value]);}
    std::vector<urdf::JointConstSharedPtr> reversed;
    while (link->parent_joint) {
      reversed.push_back(link->parent_joint);
      link = model.getLink(link->parent_joint->parent_link_name);
      if (!link) {throw std::runtime_error("broken URDF parent chain");}
    }
    std::reverse(reversed.begin(), reversed.end());
    for (const auto & joint : reversed) {
      JointKind kind = JointKind::kFixed;
      if (joint->type == urdf::Joint::REVOLUTE || joint->type == urdf::Joint::CONTINUOUS) {
        kind = JointKind::kRevolute;
      } else if (joint->type == urdf::Joint::PRISMATIC) {
        kind = JointKind::kPrismatic;
      } else if (joint->type != urdf::Joint::FIXED) {
        throw std::runtime_error("unsupported URDF joint type in leg chain: " + joint->name);
      }
      std::optional<std::size_t> position_index;
      const auto index = joint_index_.find(joint->name);
      if (index != joint_index_.end()) {position_index = index->second;}
      chains_[foot_index_value].push_back(
        {joint->name, kind, urdf_pose(joint->parent_to_joint_origin_transform),
          {joint->axis.x, joint->axis.y, joint->axis.z}, position_index});
    }
  }

  std::filesystem::path dynamics_path(urdf_path);
  dynamics_path.replace_extension(".dynamics.json");
  const YAML::Node dynamics = YAML::LoadFile(dynamics_path.string());
  const YAML::Node offset = dynamics["mujoco_base_to_pin_root"];
  if (!offset) {throw std::runtime_error("dynamics sidecar missing mujoco_base_to_pin_root");}
  base_offset_ = transform(yaml_mat3(offset["rotation"]), yaml_vec3(offset["translation"]));
  for (std::size_t foot = 0; foot < kFeet.size(); ++foot) {
    const YAML::Node points = dynamics["contact_points"][kFeet[foot]];
    if (!points.IsSequence() || points.size() != 3U) {
      throw std::runtime_error(std::string("invalid contact_points for ") + kFeet[foot]);
    }
    Vec3 center{};
    for (std::size_t row = 0; row < 3; ++row) {
      if (!points[row].IsSequence() || points[row].size() != 4U) {
        throw std::runtime_error(std::string("contact_points must have shape 3x4 for ") + kFeet[foot]);
      }
      for (std::size_t col = 0; col < 4; ++col) {center[row] += points[row][col].as<double>();}
      center[row] /= 4.0;
    }
    sole_local_centers_[foot] = center;
  }
}

std::array<Vec3, 2> UrdfLegKinematics::sole_centers(
  const std::vector<double> & joint_positions, const Mat3 & world_from_body) const
{
  if (joint_positions.size() != joint_names_.size()) {
    throw std::invalid_argument("joint_positions size does not match joint_names");
  }
  std::array<Vec3, 2> result{};
  const Mat4 world_from_root = transform(world_from_body, {0.0, 0.0, 0.0}) * base_offset_;
  for (std::size_t foot = 0; foot < chains_.size(); ++foot) {
    Mat4 world_from_link = world_from_root;
    for (const ChainJoint & joint : chains_[foot]) {
      world_from_link = world_from_link * joint.origin;
      if (joint.kind == JointKind::kRevolute) {
        world_from_link = world_from_link * transform(
          axis_angle(joint.axis, joint_positions[*joint.position_index]), {0.0, 0.0, 0.0});
      } else if (joint.kind == JointKind::kPrismatic) {
        world_from_link = world_from_link * transform(
          identity3(), joint_positions[*joint.position_index] * joint.axis);
      }
    }
    result[foot] = translation_of(
      world_from_link * transform(identity3(), sole_local_centers_[foot]));
  }
  return result;
}

Vec3 UrdfLegKinematics::sole_local_center(const std::string & foot) const
{
  if (foot == kFeet[0]) {return sole_local_centers_[0];}
  if (foot == kFeet[1]) {return sole_local_centers_[1];}
  throw std::invalid_argument("unknown foot " + foot);
}

LegOdometry::LegOdometry(
  const UrdfLegKinematics & robot, const std::string & forward_axis,
  const Mat3 & imu_to_body, double switch_margin_m)
: robot_(robot), body_from_base_(body_from_base(forward_axis)), imu_to_body_(imu_to_body),
  margin_(switch_margin_m)
{
  reset();
}

void LegOdometry::reset()
{
  stance_.reset();
  anchor_ = {0.0, 0.0, 0.0};
  world_from_odom_.reset();
  switches_ = 0;
}

std::array<Vec3, 2> LegOdometry::feet(
  const std::vector<double> & joint_positions, const Mat3 & world_from_body) const
{
  return robot_.sole_centers(joint_positions, world_from_body);
}

OdometryEstimate LegOdometry::update(
  const std::vector<double> & joint_positions, const QuaternionXyzw & imu_quaternion,
  const std::optional<std::string> & stance)
{
  const Mat3 world_from_body = quat_xyzw_to_matrix(imu_quaternion) * transpose(imu_to_body_);
  return update_from_feet(feet(joint_positions, world_from_body), world_from_body, stance);
}

std::size_t LegOdometry::foot_index(const std::string & foot)
{
  if (foot == kFeet[0]) {return 0;}
  if (foot == kFeet[1]) {return 1;}
  throw std::invalid_argument("unknown stance foot '" + foot + "'");
}

OdometryEstimate LegOdometry::update_from_feet(
  const std::array<Vec3, 2> & feet_value, const Mat3 & world_from_body,
  const std::optional<std::string> & stance)
{
  if (stance) {(void)foot_index(*stance);}
  if (!stance_) {
    const std::size_t selected = stance ? foot_index(*stance) :
      (feet_value[0][2] <= feet_value[1][2] ? 0U : 1U);
    stance_ = kFeet[selected];
    anchor_ = {feet_value[selected][0], feet_value[selected][1], 0.0};
  } else {
    const std::size_t current = foot_index(*stance_);
    const std::size_t other = 1U - current;
    const bool should_switch = stance ? foot_index(*stance) == other :
      feet_value[other][2] < feet_value[current][2] - margin_;
    if (should_switch) {
      const Vec3 base = anchor_ - feet_value[current];
      const Vec3 landed = base + feet_value[other];
      anchor_ = {landed[0], landed[1], 0.0};
      stance_ = kFeet[other];
      ++switches_;
    }
  }
  const std::size_t current = foot_index(*stance_);
  const Vec3 base = anchor_ - feet_value[current];
  const Mat4 world_from_base = transform(world_from_body * body_from_base_, base);
  if (!world_from_odom_) {world_from_odom_ = footprint(world_from_base);}
  const Mat4 odom_from_base = invert(*world_from_odom_) * world_from_base;
  const Mat4 odom_from_footprint = footprint(odom_from_base);
  return {
    odom_from_base, odom_from_footprint, invert(odom_from_footprint) * odom_from_base,
    *stance_, switches_};
}

}  // namespace humanoid_localization_cpp
