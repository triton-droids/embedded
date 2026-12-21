/** @file roi_zoom.hpp
 * @brief 3D-prior / horizon far-field ROI planning, unmapping, and NMS merge.
 *
 * Extracted and generalized from commit e7589c8a's 3D-prior ROI zoom in
 * ball_detection_node.cpp so both dual-pass and miss-triggered inference share
 * one unit-tested coordinate transform and deduplication path.
 */
#pragma once

#include <optional>
#include <vector>

#include <opencv2/core/types.hpp>

#include "humanoid_vision/types.hpp"

namespace humanoid_vision {

enum class RoiSource {
  Prior3D,
  LastBall,
  Horizon,
};

struct RoiPlan {
  cv::Rect infer_rect;  ///< Crop rect in inference-oriented (upright) image.
  cv::Rect raw_rect;    ///< Counterpart rect in raw sensor image (for GPU rot180).
  RoiSource source = RoiSource::Horizon;
};

/** @brief Plan an ROI crop window from 3D prior -> last ball -> horizon fallback. */
RoiPlan plan_roi_window(
    int img_w,
    int img_h,
    const std::optional<cv::Point2f> &prior_raw,
    const std::optional<cv::Point2f> &last_raw,
    double zoom_scale = 1.6,
    int crop_width = 0,
    int crop_height = 0,
    float horizon_u_ratio = 0.50F,
    float horizon_v_ratio = 0.42F,
    bool rotate_180 = false);

/** @brief Shift ROI crop detections into raw full-image pixel coordinates. */
void map_roi_detections_to_raw(
    std::vector<Detection2D> &roi_dets,
    const RoiPlan &plan,
    int img_w,
    int img_h,
    bool rotate_180);

/** @brief Compute IoU of two axis-aligned rectangles. */
float rect_iou(const cv::Rect2f &a, const cv::Rect2f &b);

/** @brief Merge global and ROI detections with class-aware greedy IoU NMS. */
std::vector<Detection2D> merge_detections_nms(
    const std::vector<Detection2D> &global_dets,
    const std::vector<Detection2D> &roi_dets,
    float iou_threshold = 0.45F);

}  // namespace humanoid_vision
