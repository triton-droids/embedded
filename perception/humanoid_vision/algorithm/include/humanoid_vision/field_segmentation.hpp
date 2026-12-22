/** @file field_segmentation.hpp
 * @brief Decode the dual-head YOLO field/line segmentation output and derive a
 * field boundary for filtering off-field detections.
 *
 * Pure OpenCV/C++: no ROS, CUDA, or TensorRT dependencies. Every function here
 * works in upright inference space (y = 0 towards the horizon, y = H - 1 at the
 * robot's feet); callers rotate back to raw optical coordinates themselves.
 */
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "humanoid_vision/types.hpp"

namespace humanoid_vision {

/** @brief One letterbox geometry shared by detection and segmentation decoding.
 * pad_* are in model-input pixels and describe the image that preprocessing
 * produced (before any in-graph 180-degree rotation). The resized content is
 * exactly (input_width - pad_left - pad_right) x (input_height - pad_top - pad_bottom).
 */
struct LetterboxInfo {
  float scale = 1.0F;  ///< Original pixels -> resized pixels.
  int pad_left = 0;
  int pad_right = 0;
  int pad_top = 0;
  int pad_bottom = 0;
  int input_width = 640;
  int input_height = 640;
};

/** @brief Per-pixel probability thresholds for the 3-class seg output. */
struct SegDecodeConfig {
  float field_threshold = 0.45F;
  float line_threshold = 0.40F;
};

/** @brief Per-column upper envelope of the bottom-connected field region.
 * top_y[col] is a mask row, or -1 when that column holds no kept field pixel
 * (callers must fail open there). valid is false when the kept field area is
 * too small to trust (callers must fail open everywhere).
 */
struct FieldBoundary {
  std::vector<int> top_y;
  int mask_width = 0;
  int mask_height = 0;
  bool valid = false;
};

/** @brief Seg class labels written by decode_seg_mask(). */
enum SegClass : unsigned char {
  kSegBackground = 0,
  kSegField = 1,
  kSegLine = 2,
};

/** @brief Unpad and classify a post-softmax seg tensor into an upright label mask.
 * @param seg_probs Contiguous CV_32F [1, S, H_s, W_s] (S >= 3: bg, field, line).
 * @param lb Letterbox used to build the model input.
 * @param cfg Class thresholds (see class rule in the implementation).
 * @param orig_w Width of the upright image that was letterboxed.
 * @param orig_h Height of the upright image that was letterboxed.
 * @param gpu_rotated_180 True when the engine rotated the letterboxed input by
 *        180 degrees in-graph; the output is then upright with pads swapped, so
 *        pad_right/pad_bottom are the leading pads.
 * @return Contiguous CV_8UC1 mask of size
 *         ceil(resized_w / stride_x) x ceil(resized_h / stride_y), whose cell
 *         (mx, my) is centred at upright pixel ((mx + 0.5) * orig_w / mask_w,
 *         (my + 0.5) * orig_h / mask_h).
 * @throws std::invalid_argument For malformed tensors or non-integer strides.
 */
cv::Mat decode_seg_mask(const cv::Mat &seg_probs, const LetterboxInfo &lb,
                        const SegDecodeConfig &cfg, int orig_w, int orig_h,
                        bool gpu_rotated_180);

/** @brief Extract the upper envelope of all field components touching the bottom.
 * @param upright_seg_mask CV_8UC1 label mask from decode_seg_mask() (upright).
 * @param min_area_ratio Minimum kept field fraction for valid == true.
 */
FieldBoundary extract_field_boundary(const cv::Mat &upright_seg_mask,
                                     float min_area_ratio = 0.02F);

/** @brief Drop ground-bound detections whose bottom edge lies above the field.
 * Classes 0 (ball), 3/4/5 (L/T/X), and 6 (penalty) are tested; all other classes
 * (goalpost 1, robot 2, unknown ids) pass. Fails open when !boundary.valid or
 * the column has no boundary.
 * @param upright_dets Detections in upright original-image pixels.
 * @param is_roi_source Relaxes the size-dependent margin to 1.5 x box height for
 *        Pass-2 ROI detections.
 */
std::vector<Detection2D> filter_detections_by_field(
    const std::vector<Detection2D> &upright_dets, const FieldBoundary &boundary,
    int orig_w, int orig_h, float base_margin_px = 24.0F,
    bool is_roi_source = false);

}  // namespace humanoid_vision
