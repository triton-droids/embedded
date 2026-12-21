#include "humanoid_vision/roi_zoom.hpp"

#include <algorithm>
#include <cmath>

namespace humanoid_vision {

RoiPlan plan_roi_window(
    int img_w,
    int img_h,
    const std::optional<cv::Point2f> &prior_raw,
    const std::optional<cv::Point2f> &last_raw,
    double zoom_scale,
    int crop_width,
    int crop_height,
    float horizon_u_ratio,
    float horizon_v_ratio,
    bool rotate_180) {
  RoiPlan plan;
  const int w = std::max(1, img_w);
  const int h = std::max(1, img_h);
  const int min_w = std::min(160, w);
  const int min_h = std::min(120, h);

  int rw = (crop_width > 0)
      ? std::clamp(crop_width, min_w, w)
      : std::clamp(static_cast<int>(std::lround(w / std::max(1.05, zoom_scale))), min_w, w);
  int rh = (crop_height > 0)
      ? std::clamp(crop_height, min_h, h)
      : std::clamp(static_cast<int>(std::lround(h / std::max(1.05, zoom_scale))), min_h, h);
  if (rw > 2) rw = std::max(min_w, rw & ~1);
  if (rh > 2) rh = std::max(min_h, rh & ~1);

  float u_inf = static_cast<float>(w) * horizon_u_ratio;
  float v_inf = static_cast<float>(h) * horizon_v_ratio;
  plan.source = RoiSource::Horizon;

  if (prior_raw && std::isfinite(prior_raw->x) && std::isfinite(prior_raw->y) &&
      prior_raw->x >= -0.25F * w && prior_raw->x <= 1.25F * w &&
      prior_raw->y >= -0.25F * h && prior_raw->y <= 1.25F * h) {
    u_inf = rotate_180 ? (static_cast<float>(w) - prior_raw->x) : prior_raw->x;
    v_inf = rotate_180 ? (static_cast<float>(h) - prior_raw->y) : prior_raw->y;
    plan.source = RoiSource::Prior3D;
  } else if (last_raw && std::isfinite(last_raw->x) && std::isfinite(last_raw->y) &&
             last_raw->x >= 0.0F && last_raw->x <= static_cast<float>(w) &&
             last_raw->y >= 0.0F && last_raw->y <= static_cast<float>(h)) {
    u_inf = rotate_180 ? (static_cast<float>(w) - last_raw->x) : last_raw->x;
    v_inf = rotate_180 ? (static_cast<float>(h) - last_raw->y) : last_raw->y;
    plan.source = RoiSource::LastBall;
  }

  const int rx = std::clamp(static_cast<int>(std::lround(u_inf - rw * 0.5F)), 0, w - rw);
  const int ry = std::clamp(static_cast<int>(std::lround(v_inf - rh * 0.5F)), 0, h - rh);
  plan.infer_rect = cv::Rect(rx, ry, rw, rh);
  if (rotate_180) {
    plan.raw_rect = cv::Rect(w - (rx + rw), h - (ry + rh), rw, rh);
  } else {
    plan.raw_rect = plan.infer_rect;
  }
  return plan;
}

void map_roi_detections_to_raw(
    std::vector<Detection2D> &roi_dets,
    const RoiPlan &plan,
    int img_w,
    int img_h,
    bool rotate_180) {
  const float fw = static_cast<float>(img_w);
  const float fh = static_cast<float>(img_h);
  for (auto &d : roi_dets) {
    d.box.x += static_cast<float>(plan.infer_rect.x);
    d.box.y += static_cast<float>(plan.infer_rect.y);
    if (rotate_180) {
      d.box.x = fw - (d.box.x + d.box.width);
      d.box.y = fh - (d.box.y + d.box.height);
    }
    const float x0 = std::clamp(d.box.x, 0.0F, fw);
    const float y0 = std::clamp(d.box.y, 0.0F, fh);
    const float x1 = std::clamp(d.box.x + d.box.width, x0, fw);
    const float y1 = std::clamp(d.box.y + d.box.height, y0, fh);
    d.box = cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
  }
}

float rect_iou(const cv::Rect2f &a, const cv::Rect2f &b) {
  const float x0 = std::max(a.x, b.x);
  const float y0 = std::max(a.y, b.y);
  const float x1 = std::min(a.x + a.width, b.x + b.width);
  const float y1 = std::min(a.y + a.height, b.y + b.height);
  const float iw = std::max(0.0F, x1 - x0);
  const float ih = std::max(0.0F, y1 - y0);
  const float inter = iw * ih;
  if (inter <= 0.0F) {
    return 0.0F;
  }
  const float area_a = std::max(0.0F, a.width) * std::max(0.0F, a.height);
  const float area_b = std::max(0.0F, b.width) * std::max(0.0F, b.height);
  const float denom = area_a + area_b - inter;
  return denom > 1e-9F ? inter / denom : 0.0F;
}

std::vector<Detection2D> merge_detections_nms(
    const std::vector<Detection2D> &global_dets,
    const std::vector<Detection2D> &roi_dets,
    float iou_threshold) {
  std::vector<Detection2D> combined;
  combined.reserve(global_dets.size() + roi_dets.size());
  for (const auto &d : global_dets) {
    if (d.box.width > 0.0F && d.box.height > 0.0F && std::isfinite(d.confidence)) {
      combined.push_back(d);
    }
  }
  for (const auto &d : roi_dets) {
    if (d.box.width > 0.0F && d.box.height > 0.0F && std::isfinite(d.confidence)) {
      combined.push_back(d);
    }
  }
  std::sort(combined.begin(), combined.end(),
            [](const Detection2D &a, const Detection2D &b) {
              return a.confidence > b.confidence;
            });

  std::vector<Detection2D> kept;
  kept.reserve(combined.size());
  for (const auto &cand : combined) {
    bool duplicate = false;
    for (const auto &prev : kept) {
      if (prev.class_id == cand.class_id &&
          rect_iou(prev.box, cand.box) >= iou_threshold) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      kept.push_back(cand);
    }
  }
  return kept;
}

}  // namespace humanoid_vision
