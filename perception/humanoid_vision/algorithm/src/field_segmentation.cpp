/** @file field_segmentation.cpp
 * @brief Seg-mask unpadding/classification, field boundary, and field filter.
 */
#include "humanoid_vision/field_segmentation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

namespace humanoid_vision {

namespace {

/** @brief Apply the 3-class rule to one (bg, field, line) probability triple.
 * line wins when confident and not dominated by bg; otherwise field+line is
 * treated as one "on-turf" union so soft far-field grass/line mixes stay turf.
 */
unsigned char classify(float p_bg, float p_field, float p_line,
                       const SegDecodeConfig &cfg) {
  if (p_line >= cfg.line_threshold && p_line >= p_bg) {
    return kSegLine;
  }
  if (p_field + p_line >= std::max(p_bg, cfg.field_threshold)) {
    return kSegField;
  }
  return kSegBackground;
}

/** @brief Precomputed linear-interpolation taps along one axis. */
struct Taps {
  std::vector<int> i0;
  std::vector<int> i1;
  std::vector<float> w1;
};

/** @brief Map output cells to fractional seg-grid coordinates along one axis.
 * Output cell o is centred at upright pixel (o + 0.5) * orig / out, i.e. at
 * resized pixel (o + 0.5) * resized / out; its seg-grid coordinate follows
 * s = (resized_px + pad) / stride - 0.5 (cell centres at integer s).
 */
Taps make_taps(int out, int resized, int pad, int stride, int grid) {
  Taps taps;
  taps.i0.resize(out);
  taps.i1.resize(out);
  taps.w1.resize(out);
  const double step = static_cast<double>(resized) / out;
  for (int o = 0; o < out; ++o) {
    const double s = ((o + 0.5) * step + pad) / stride - 0.5;
    const double clamped = std::clamp(s, 0.0, static_cast<double>(grid - 1));
    const int lo = static_cast<int>(std::floor(clamped));
    taps.i0[o] = lo;
    taps.i1[o] = std::min(lo + 1, grid - 1);
    taps.w1[o] = static_cast<float>(clamped - lo);
  }
  return taps;
}

/** @brief Ceil(a / b) for positive integers. */
int ceil_div(int a, int b) { return (a + b - 1) / b; }

}  // namespace

cv::Mat decode_seg_mask(const cv::Mat &seg_probs, const LetterboxInfo &lb,
                        const SegDecodeConfig &cfg, int orig_w, int orig_h,
                        bool gpu_rotated_180) {
  if (seg_probs.dims != 4 || seg_probs.type() != CV_32F || !seg_probs.isContinuous() ||
      seg_probs.size[0] != 1 || seg_probs.size[1] < 3 || seg_probs.size[2] <= 0 ||
      seg_probs.size[3] <= 0) {
    throw std::invalid_argument(
        "decode_seg_mask: expected contiguous CV_32F [1, S>=3, H_s, W_s]");
  }
  if (orig_w <= 0 || orig_h <= 0) {
    throw std::invalid_argument("decode_seg_mask: original image size must be positive");
  }
  const int grid_h = seg_probs.size[2];
  const int grid_w = seg_probs.size[3];
  if (lb.input_width <= 0 || lb.input_height <= 0 ||
      lb.input_width % grid_w != 0 || lb.input_height % grid_h != 0) {
    throw std::invalid_argument(
        "decode_seg_mask: model input " + std::to_string(lb.input_width) + "x" +
        std::to_string(lb.input_height) + " is not an integer multiple of seg grid " +
        std::to_string(grid_w) + "x" + std::to_string(grid_h));
  }
  const int stride_x = lb.input_width / grid_w;
  const int stride_y = lb.input_height / grid_h;
  const int resized_w = lb.input_width - lb.pad_left - lb.pad_right;
  const int resized_h = lb.input_height - lb.pad_top - lb.pad_bottom;
  if (resized_w <= 0 || resized_h <= 0 || lb.pad_left < 0 || lb.pad_right < 0 ||
      lb.pad_top < 0 || lb.pad_bottom < 0) {
    throw std::invalid_argument("decode_seg_mask: invalid letterbox padding");
  }
  // The engine rotates the already-letterboxed input, so its upright output has
  // the right/bottom pads leading.
  const int pad_x = gpu_rotated_180 ? lb.pad_right : lb.pad_left;
  const int pad_y = gpu_rotated_180 ? lb.pad_bottom : lb.pad_top;

  // Fixed output grid: one cell per stride of resized content. The effective
  // scale resized/orig equals lb.scale up to the letterbox's integer truncation.
  const int out_w = ceil_div(resized_w, stride_x);
  const int out_h = ceil_div(resized_h, stride_y);

  const size_t plane = static_cast<size_t>(grid_h) * grid_w;
  const float *bg = seg_probs.ptr<float>();
  const float *field = bg + plane;
  const float *line = field + plane;

  cv::Mat mask(out_h, out_w, CV_8UC1);
  const bool aligned = pad_x % stride_x == 0 && pad_y % stride_y == 0 &&
                       resized_w % stride_x == 0 && resized_h % stride_y == 0;
  if (aligned) {
    // Cell centres coincide with seg-grid centres: a pure integer slice.
    const int x0 = pad_x / stride_x;
    const int y0 = pad_y / stride_y;
    for (int my = 0; my < out_h; ++my) {
      unsigned char *dst = mask.ptr<unsigned char>(my);
      const size_t row = static_cast<size_t>(y0 + my) * grid_w + x0;
      for (int mx = 0; mx < out_w; ++mx) {
        const size_t k = row + mx;
        dst[mx] = classify(bg[k], field[k], line[k], cfg);
      }
    }
    return mask;
  }

  // Non-aligned pads (e.g. 848x480 -> pad 139, Booster 544x488 -> pad 33):
  // exact affine bilinear resampling of the probabilities, then classify.
  const Taps tx = make_taps(out_w, resized_w, pad_x, stride_x, grid_w);
  const Taps ty = make_taps(out_h, resized_h, pad_y, stride_y, grid_h);
  auto sample = [&](const float *p, size_t r0, size_t r1, float wy, int mx) {
    const float a = p[r0 + tx.i0[mx]] * (1.0F - tx.w1[mx]) + p[r0 + tx.i1[mx]] * tx.w1[mx];
    const float b = p[r1 + tx.i0[mx]] * (1.0F - tx.w1[mx]) + p[r1 + tx.i1[mx]] * tx.w1[mx];
    return a * (1.0F - wy) + b * wy;
  };
  for (int my = 0; my < out_h; ++my) {
    unsigned char *dst = mask.ptr<unsigned char>(my);
    const size_t r0 = static_cast<size_t>(ty.i0[my]) * grid_w;
    const size_t r1 = static_cast<size_t>(ty.i1[my]) * grid_w;
    const float wy = ty.w1[my];
    for (int mx = 0; mx < out_w; ++mx) {
      dst[mx] = classify(sample(bg, r0, r1, wy, mx), sample(field, r0, r1, wy, mx),
                         sample(line, r0, r1, wy, mx), cfg);
    }
  }
  return mask;
}

FieldBoundary extract_field_boundary(const cv::Mat &upright_seg_mask,
                                     float min_area_ratio) {
  FieldBoundary boundary;
  if (upright_seg_mask.empty() || upright_seg_mask.type() != CV_8UC1) {
    return boundary;
  }
  const int rows = upright_seg_mask.rows;
  const int cols = upright_seg_mask.cols;
  boundary.mask_width = cols;
  boundary.mask_height = rows;
  boundary.top_y.assign(cols, -1);

  // field_or_line: closing bridges thin gaps (seams, line edges), opening drops
  // isolated specks and 1-2 cell wide attachments.
  cv::Mat turf = upright_seg_mask > 0;
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(turf, turf, cv::MORPH_CLOSE, kernel);
  cv::morphologyEx(turf, turf, cv::MORPH_OPEN, kernel);

  cv::Mat labels, stats, centroids;
  const int count = cv::connectedComponentsWithStats(turf, labels, stats, centroids, 4, CV_32S);

  // Keep every sizeable component that reaches the bottom 15% band, so a leg
  // splitting the turf keeps both halves while elevated green clutter is dropped.
  const int band_rows = std::max(1, static_cast<int>(std::ceil(0.15 * rows)));
  const int band_start = rows - band_rows;
  const int min_comp_pixels =
      std::max(16, static_cast<int>(0.005 * static_cast<double>(upright_seg_mask.total())));
  std::vector<unsigned char> keep(static_cast<size_t>(count), 0);
  for (int label = 1; label < count; ++label) {
    const int top = stats.at<int>(label, cv::CC_STAT_TOP);
    const int height = stats.at<int>(label, cv::CC_STAT_HEIGHT);
    const int area = stats.at<int>(label, cv::CC_STAT_AREA);
    keep[label] = (top + height - 1 >= band_start && area >= min_comp_pixels) ? 1 : 0;
  }

  // Upper envelope: first kept row per column (scan top-down once).
  size_t kept_pixels = 0;
  for (int y = 0; y < rows; ++y) {
    const int *row = labels.ptr<int>(y);
    for (int x = 0; x < cols; ++x) {
      if (keep[row[x]]) {
        ++kept_pixels;
        if (boundary.top_y[x] < 0) {
          boundary.top_y[x] = y;
        }
      }
    }
  }

  // Radius-2 median across valid neighbouring columns; invalid columns stay -1.
  constexpr int kRadius = 2;
  std::vector<int> smoothed = boundary.top_y;
  std::vector<int> window;
  window.reserve(2 * kRadius + 1);
  for (int x = 0; x < cols; ++x) {
    if (boundary.top_y[x] < 0) {
      continue;
    }
    window.clear();
    for (int k = std::max(0, x - kRadius); k <= std::min(cols - 1, x + kRadius); ++k) {
      if (boundary.top_y[k] >= 0) {
        window.push_back(boundary.top_y[k]);
      }
    }
    std::nth_element(window.begin(), window.begin() + window.size() / 2, window.end());
    smoothed[x] = window[window.size() / 2];
  }
  boundary.top_y = std::move(smoothed);
  boundary.valid = static_cast<double>(kept_pixels) >=
                   static_cast<double>(min_area_ratio) *
                       static_cast<double>(upright_seg_mask.total());
  return boundary;
}

std::vector<Detection2D> filter_detections_by_field(
    const std::vector<Detection2D> &upright_dets, const FieldBoundary &boundary,
    int orig_w, int orig_h, float base_margin_px, bool is_roi_source) {
  if (!boundary.valid || boundary.mask_width <= 0 || boundary.mask_height <= 0 ||
      static_cast<int>(boundary.top_y.size()) != boundary.mask_width ||
      orig_w <= 0 || orig_h <= 0) {
    return upright_dets;
  }
  const float mask_row_raw = static_cast<float>(orig_h) / static_cast<float>(boundary.mask_height);
  const float col_scale = static_cast<float>(boundary.mask_width) / static_cast<float>(orig_w);
  const float height_factor = is_roi_source ? 1.5F : 1.0F;

  std::vector<Detection2D> kept;
  kept.reserve(upright_dets.size());
  for (const Detection2D &det : upright_dets) {
    const bool ground_bound = det.class_id == 0 ||
        (det.class_id >= 3 && det.class_id <= 6);
    if (!ground_bound) {
      kept.push_back(det);
      continue;
    }
    const float cx = det.box.x + det.box.width * 0.5F;
    const int col = std::clamp(static_cast<int>(std::floor(cx * col_scale)), 0,
                               boundary.mask_width - 1);
    const int top = boundary.top_y[col];
    if (top < 0) {
      kept.push_back(det);  // Per-column fail-open.
      continue;
    }
    const float boundary_y_raw = static_cast<float>(top) * mask_row_raw;
    const float margin =
        std::max(base_margin_px, det.box.height * height_factor) + mask_row_raw;
    if (det.box.y + det.box.height >= boundary_y_raw - margin) {
      kept.push_back(det);
    }
  }
  return kept;
}

}  // namespace humanoid_vision
