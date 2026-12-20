#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "humanoid_obstacle_cpp/obstacle_avoidance.hpp"

namespace humanoid_obstacle_cpp
{

// Plane n.p + d = 0 with |n| = 1. Ground planes are oriented so that n points
// away from the ground toward the camera; in the camera frame d is then the
// camera height above the plane and n.p + d is a point's height above ground.
struct Plane
{
  Vec3 normal{0.0, 0.0, 1.0};
  double offset{0.0};
};

double signed_distance(const Plane & plane, const Vec3 & point);

// Ground (z = 0 of `base_from_camera`'s target frame, e.g. base_footprint)
// expressed in the camera frame.
Plane ground_prior_in_camera(const Transform3 & base_from_camera);

struct GroundPlaneParams
{
  double prior_band_m{0.15};        // candidates: |height above prior| <= band
  double inlier_threshold_m{0.03};  // RANSAC / refinement inlier distance
  double max_tilt_rad{0.14};        // ~8 deg allowed between fit and prior normals
  double max_offset_shift_m{0.10};  // allowed camera-height change vs prior
  std::size_t min_inliers{200};
  double min_inlier_ratio{0.40};    // inliers / candidates
  int iterations{60};
  std::size_t max_ransac_points{2000};
  std::uint32_t seed{12345U};
};

struct GroundPlaneResult
{
  bool valid{false};
  Plane plane{};             // fitted plane when valid, prior otherwise
  Plane fitted{};            // best fit even when rejected (diagnostics only)
  std::size_t candidates{0};
  std::size_t inliers{0};
  double tilt_rad{0.0};      // angle between fitted and prior normals
  double offset_shift_m{0.0};  // fitted minus prior camera height
  std::string reason{"not_run"};
};

// RANSAC + least-squares ground fit around a TF prior. Never throws for bad
// data: an invalid result carries the prior so callers can fall back to it.
GroundPlaneResult estimate_ground_plane(
  const std::vector<Vec3> & points_cam, const Plane & prior_cam,
  const GroundPlaneParams & params = {});

}  // namespace humanoid_obstacle_cpp
