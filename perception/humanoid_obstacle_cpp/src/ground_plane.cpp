#include "humanoid_obstacle_cpp/ground_plane.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <random>

namespace humanoid_obstacle_cpp
{
namespace
{

double dot(const Vec3 & a, const Vec3 & b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3 & a, const Vec3 & b)
{
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

double norm(const Vec3 & a)
{
  return std::sqrt(dot(a, a));
}

bool finite3(const Vec3 & a)
{
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}

// Point expressed in the prior's frame: in-plane coordinates (a, b) and
// height h above the prior plane.
struct Local
{
  double a;
  double b;
  double h;
};

// Height model h = alpha*a + beta*b + gamma relative to the prior plane.
struct Model
{
  double alpha{0.0};
  double beta{0.0};
  double gamma{0.0};

  double residual(const Local & p) const
  {
    return (p.h - alpha * p.a - beta * p.b - gamma) / std::sqrt(1.0 + alpha * alpha + beta * beta);
  }
  double tilt() const {return std::atan(std::hypot(alpha, beta));}
};

std::optional<std::array<double, 3>> solve3(
  const std::array<double, 9> & m, const std::array<double, 3> & r)
{
  const auto det = [](const std::array<double, 9> & a) {
      return a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
             a[2] * (a[3] * a[7] - a[4] * a[6]);
    };
  const double d = det(m);
  if (!std::isfinite(d) || std::abs(d) < 1.0e-12) {
    return std::nullopt;
  }
  std::array<double, 3> x{};
  for (std::size_t col = 0; col < 3; ++col) {
    std::array<double, 9> c = m;
    for (std::size_t row = 0; row < 3; ++row) {
      c[row * 3 + col] = r[row];
    }
    x[col] = det(c) / d;
  }
  return x;
}

std::optional<Model> fit_exact(const Local & p0, const Local & p1, const Local & p2)
{
  const auto x = solve3(
    {p0.a, p0.b, 1.0, p1.a, p1.b, 1.0, p2.a, p2.b, 1.0}, {p0.h, p1.h, p2.h});
  if (!x) {
    return std::nullopt;
  }
  return Model{(*x)[0], (*x)[1], (*x)[2]};
}

std::optional<Model> fit_least_squares(const std::vector<Local> & points)
{
  if (points.size() < 3) {
    return std::nullopt;
  }
  // Centre a, b for conditioning; normal equations of [a b 1] x = h.
  double ma = 0.0, mb = 0.0;
  for (const Local & p : points) {
    ma += p.a;
    mb += p.b;
  }
  ma /= static_cast<double>(points.size());
  mb /= static_cast<double>(points.size());
  std::array<double, 9> ata{};
  std::array<double, 3> atb{};
  for (const Local & p : points) {
    const std::array<double, 3> row{p.a - ma, p.b - mb, 1.0};
    for (std::size_t i = 0; i < 3; ++i) {
      atb[i] += row[i] * p.h;
      for (std::size_t j = 0; j < 3; ++j) {
        ata[i * 3 + j] += row[i] * row[j];
      }
    }
  }
  const auto x = solve3(ata, atb);
  if (!x) {
    return std::nullopt;
  }
  return Model{(*x)[0], (*x)[1], (*x)[2] - (*x)[0] * ma - (*x)[1] * mb};
}

std::size_t count_inliers(const std::vector<Local> & points, const Model & model, double threshold)
{
  return static_cast<std::size_t>(std::count_if(
      points.begin(), points.end(),
      [&](const Local & p) {return std::abs(model.residual(p)) <= threshold;}));
}

}  // namespace

double signed_distance(const Plane & plane, const Vec3 & point)
{
  return dot(plane.normal, point) + plane.offset;
}

Plane ground_prior_in_camera(const Transform3 & base_from_camera)
{
  // p_base = R p_cam + t, ground: e_z . p_base = 0  =>  (R^T e_z) . p_cam + t_z = 0.
  const Matrix3 & r = base_from_camera.rotation;
  Plane plane{{r(2, 0), r(2, 1), r(2, 2)}, base_from_camera.translation.z};
  const double n = norm(plane.normal);
  if (!std::isfinite(n) || n < 1.0e-9 || !std::isfinite(plane.offset)) {
    return Plane{{0.0, 0.0, 0.0}, std::nan("")};
  }
  plane.normal = {plane.normal.x / n, plane.normal.y / n, plane.normal.z / n};
  plane.offset /= n;
  return plane;
}

GroundPlaneResult estimate_ground_plane(
  const std::vector<Vec3> & points_cam, const Plane & prior_cam, const GroundPlaneParams & params)
{
  GroundPlaneResult result;
  result.plane = prior_cam;
  result.fitted = prior_cam;
  const double prior_norm = norm(prior_cam.normal);
  if (!finite3(prior_cam.normal) || !std::isfinite(prior_cam.offset) ||
    std::abs(prior_norm - 1.0) > 1.0e-6)
  {
    result.reason = "invalid_prior";
    return result;
  }

  // Orthonormal basis (u, v, n) around the prior normal.
  const Vec3 & n = prior_cam.normal;
  const Vec3 seed_axis = std::abs(n.x) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
  Vec3 u = cross(n, seed_axis);
  const double un = norm(u);
  u = {u.x / un, u.y / un, u.z / un};
  const Vec3 v = cross(n, u);

  std::vector<Local> candidates;
  candidates.reserve(points_cam.size());
  for (const Vec3 & p : points_cam) {
    if (!finite3(p)) {
      continue;
    }
    const double h = dot(n, p) + prior_cam.offset;
    if (std::abs(h) <= params.prior_band_m) {
      candidates.push_back({dot(u, p), dot(v, p), h});
    }
  }
  result.candidates = candidates.size();
  if (candidates.size() < std::max<std::size_t>(params.min_inliers, 3)) {
    result.reason = "too_few_candidates";
    return result;
  }

  // RANSAC on a strided subset, then least-squares refinement on all candidates.
  std::vector<Local> sample;
  const std::size_t stride = std::max<std::size_t>(
    1, candidates.size() / std::max<std::size_t>(params.max_ransac_points, 3));
  for (std::size_t i = 0; i < candidates.size(); i += stride) {
    sample.push_back(candidates[i]);
  }
  std::mt19937 rng(params.seed);
  std::uniform_int_distribution<std::size_t> pick(0, sample.size() - 1);
  std::optional<Model> best;
  std::size_t best_count = 0;
  for (int it = 0; it < params.iterations; ++it) {
    const std::size_t i0 = pick(rng), i1 = pick(rng), i2 = pick(rng);
    if (i0 == i1 || i1 == i2 || i0 == i2) {
      continue;
    }
    const auto model = fit_exact(sample[i0], sample[i1], sample[i2]);
    if (!model || model->tilt() > params.max_tilt_rad) {
      continue;
    }
    const std::size_t count = count_inliers(sample, *model, params.inlier_threshold_m);
    if (count > best_count) {
      best_count = count;
      best = model;
    }
  }
  if (!best) {
    result.reason = "ransac_failed";
    return result;
  }

  Model model = *best;
  std::vector<Local> inliers;
  for (int refine = 0; refine < 2; ++refine) {
    inliers.clear();
    for (const Local & p : candidates) {
      if (std::abs(model.residual(p)) <= params.inlier_threshold_m) {
        inliers.push_back(p);
      }
    }
    const auto refined = fit_least_squares(inliers);
    if (!refined) {
      break;
    }
    model = *refined;
  }
  result.inliers = count_inliers(candidates, model, params.inlier_threshold_m);

  // Back to camera frame: (n - alpha u - beta v) . p + (d - gamma) = 0, normalised.
  Vec3 fitted{
    n.x - model.alpha * u.x - model.beta * v.x,
    n.y - model.alpha * u.y - model.beta * v.y,
    n.z - model.alpha * u.z - model.beta * v.z};
  const double fn = norm(fitted);
  const Plane plane{
    {fitted.x / fn, fitted.y / fn, fitted.z / fn}, (prior_cam.offset - model.gamma) / fn};
  result.fitted = plane;
  result.tilt_rad = model.tilt();
  result.offset_shift_m = plane.offset - prior_cam.offset;

  const double ratio = static_cast<double>(result.inliers) / static_cast<double>(result.candidates);
  if (result.inliers < params.min_inliers) {
    result.reason = "too_few_inliers";
  } else if (ratio < params.min_inlier_ratio) {
    result.reason = "low_inlier_ratio";
  } else if (result.tilt_rad > params.max_tilt_rad) {
    result.reason = "tilt_exceeds_limit";
  } else if (std::abs(result.offset_shift_m) > params.max_offset_shift_m) {
    result.reason = "offset_exceeds_limit";
  } else {
    result.valid = true;
    result.plane = plane;
    result.reason = "ok";
  }
  return result;
}

}  // namespace humanoid_obstacle_cpp
