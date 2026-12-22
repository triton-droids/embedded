/** @file test_field_segmentation.cpp
 * @brief Unit tests for seg-mask decoding, field boundary extraction, the field
 * detection filter, and an end-to-end OpenCV DNN dual-output YoloDetector run.
 *
 * Usage: test_field_segmentation <smoke_onnx_output_path> [single_output_onnx]
 */
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "dual_head_smoke_onnx.hpp"
#include "humanoid_vision/detection_postprocess.hpp"
#include "humanoid_vision/field_segmentation.hpp"

using humanoid_vision::FieldBoundary;
using humanoid_vision::LetterboxInfo;
using humanoid_vision::SegDecodeConfig;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::cerr << "FAIL at line " << __LINE__ << ": " #cond << std::endl;        \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                     \
  do {                                                                            \
    if (std::fabs(static_cast<double>(a) - static_cast<double>(b)) > (tol)) {     \
      std::cerr << "FAIL at line " << __LINE__ << ": |" << (a) << " - " << (b)    \
                << "| > " << (tol) << std::endl;                                  \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

constexpr int kInput = 640;
constexpr int kStride = 4;
constexpr int kGrid = kInput / kStride;

/** @brief Exactly the arithmetic of YoloDetector::letterbox(). */
LetterboxInfo make_letterbox(int orig_w, int orig_h) {
  LetterboxInfo lb;
  lb.scale = std::min(static_cast<float>(kInput) / orig_w, static_cast<float>(kInput) / orig_h);
  const int rw = static_cast<int>(static_cast<float>(orig_w) * lb.scale);
  const int rh = static_cast<int>(static_cast<float>(orig_h) * lb.scale);
  lb.pad_left = (kInput - rw) / 2;
  lb.pad_right = kInput - rw - lb.pad_left;
  lb.pad_top = (kInput - rh) / 2;
  lb.pad_bottom = kInput - rh - lb.pad_top;
  lb.input_width = kInput;
  lb.input_height = kInput;
  return lb;
}

cv::Mat make_probs() {
  const int sizes[4] = {1, 3, kGrid, kGrid};
  return cv::Mat(4, sizes, CV_32F, cv::Scalar(0.0F));
}

float &prob(cv::Mat &probs, int ch, int y, int x) {
  return probs.ptr<float>()[(static_cast<size_t>(ch) * kGrid + y) * kGrid + x];
}

/** @brief Decode a linear field-probability ramp along one axis and count label
 * mismatches against the analytic label at each output cell centre.
 * Bilinear interpolation of an affine function is exact, so the correct pads
 * must give zero mismatches; the ramp crosses 0.5 within half a letterbox pixel
 * of one cell centre, so using the wrong pad (off by one) must flip that cell.
 * @param model_rot Pads used to build the tensor (true: right/bottom lead).
 * @param decode_rot Flag passed to decode_seg_mask().
 * @param sign +1: target cell just above threshold, -1: just below.
 */
int ramp_mismatches(int orig_w, int orig_h, bool model_rot, bool decode_rot,
                    bool vertical, float sign) {
  const LetterboxInfo lb = make_letterbox(orig_w, orig_h);
  const int resized_w = kInput - lb.pad_left - lb.pad_right;
  const int resized_h = kInput - lb.pad_top - lb.pad_bottom;
  const int out_w = (resized_w + kStride - 1) / kStride;
  const int out_h = (resized_h + kStride - 1) / kStride;

  const int orig = vertical ? orig_h : orig_w;
  const int resized = vertical ? resized_h : resized_w;
  const int n_out = vertical ? out_h : out_w;
  const int pad_true = vertical ? (model_rot ? lb.pad_bottom : lb.pad_top)
                                : (model_rot ? lb.pad_right : lb.pad_left);
  const double eff = static_cast<double>(resized) / orig;  // raw -> resized px
  const int target = n_out / 2;
  const double centre = (target + 0.5) * orig / n_out;
  const double u0 = centre - sign * 0.5 / eff;
  const double k = 0.3 / orig;
  auto ramp = [&](double u) { return 0.5 + k * (u - u0); };

  cv::Mat probs = make_probs();
  for (int j = 0; j < kGrid; ++j) {
    const double u = ((j + 0.5) * kStride - pad_true) / eff;
    const float pf = static_cast<float>(ramp(u));
    for (int i = 0; i < kGrid; ++i) {
      const int y = vertical ? j : i;
      const int x = vertical ? i : j;
      prob(probs, 0, y, x) = 1.0F - pf;
      prob(probs, 1, y, x) = pf;
      prob(probs, 2, y, x) = 0.0F;
    }
  }
  const cv::Mat mask = humanoid_vision::decode_seg_mask(probs, lb, SegDecodeConfig{}, orig_w,
                                                        orig_h, decode_rot);
  if (mask.type() != CV_8UC1 || !mask.isContinuous() || mask.cols != out_w ||
      mask.rows != out_h) {
    std::cerr << "unexpected mask " << mask.cols << "x" << mask.rows << " for " << orig_w
              << "x" << orig_h << " (expected " << out_w << "x" << out_h << ")\n";
    return 1000;
  }
  int mismatches = 0;
  for (int o = 0; o < n_out; ++o) {
    const double p = ramp((o + 0.5) * orig / n_out);
    if (std::fabs(p - 0.5) < 1e-5) continue;
    const unsigned char expected = p >= 0.5 ? humanoid_vision::kSegField
                                            : humanoid_vision::kSegBackground;
    const int other = (vertical ? out_w : out_h) / 2;
    const unsigned char got = vertical ? mask.at<unsigned char>(o, other)
                                       : mask.at<unsigned char>(other, o);
    if (got != expected) ++mismatches;
  }
  return mismatches;
}

void test_decode_geometry() {
  struct Case {
    int w, h;
  };
  // 16:9 aligned, 4:3 aligned, 848x480 (pad 139), Booster K1 544x488 (pad 33),
  // and two asymmetric-pad cases that make the rot180 pad swap observable.
  const Case cases[] = {{1280, 720}, {640, 480}, {848, 480}, {544, 488}, {850, 480}, {481, 640}};
  for (const Case &c : cases) {
    for (const bool rot : {false, true}) {
      for (const bool vertical : {true, false}) {
        for (const float sign : {1.0F, -1.0F}) {
          const int bad = ramp_mismatches(c.w, c.h, rot, rot, vertical, sign);
          if (bad != 0) {
            std::cerr << "decode " << c.w << "x" << c.h << " rot=" << rot << " vertical="
                      << vertical << " sign=" << sign << " mismatches=" << bad << "\n";
          }
          CHECK(bad == 0);
        }
      }
    }
  }

  // Exact geometry of the named resolutions.
  const LetterboxInfo hd = make_letterbox(1280, 720);
  CHECK(hd.pad_top == 140 && hd.pad_bottom == 140 && hd.pad_left == 0);
  const LetterboxInfo k1 = make_letterbox(544, 488);
  CHECK(k1.pad_top == 33 && k1.pad_bottom == 33);
  const LetterboxInfo wide = make_letterbox(848, 480);
  CHECK(wide.pad_top == 139 && wide.pad_bottom == 139);

  // The pad swap is real: decoding with the other orientation's pads must
  // misplace the threshold crossing for asymmetric letterboxes.
  CHECK(ramp_mismatches(850, 480, true, false, true, 1.0F) > 0);
  CHECK(ramp_mismatches(850, 480, false, true, true, -1.0F) > 0);
  CHECK(ramp_mismatches(481, 640, true, false, false, 1.0F) > 0);
  CHECK(ramp_mismatches(481, 640, false, true, false, -1.0F) > 0);

  // Output grid sizes: ceil(resized / stride).
  cv::Mat probs = make_probs();
  CHECK(humanoid_vision::decode_seg_mask(probs, hd, {}, 1280, 720, false).size() ==
        cv::Size(160, 90));
  CHECK(humanoid_vision::decode_seg_mask(probs, k1, {}, 544, 488, true).size() ==
        cv::Size(160, 144));
  CHECK(humanoid_vision::decode_seg_mask(probs, wide, {}, 848, 480, false).size() ==
        cv::Size(160, 91));
}

void test_decode_class_rule_and_errors() {
  const LetterboxInfo square = make_letterbox(640, 640);
  auto label_for = [&](float bg, float field, float line) {
    cv::Mat probs = make_probs();
    for (int y = 0; y < kGrid; ++y) {
      for (int x = 0; x < kGrid; ++x) {
        prob(probs, 0, y, x) = bg;
        prob(probs, 1, y, x) = field;
        prob(probs, 2, y, x) = line;
      }
    }
    const cv::Mat mask = humanoid_vision::decode_seg_mask(probs, square, {}, 640, 640, false);
    return static_cast<int>(mask.at<unsigned char>(80, 80));
  };
  CHECK(label_for(0.10F, 0.85F, 0.05F) == humanoid_vision::kSegField);
  CHECK(label_for(0.30F, 0.25F, 0.45F) == humanoid_vision::kSegLine);
  // Soft far-field grass+line mix: neither alone wins, the union stays turf.
  CHECK(label_for(0.40F, 0.30F, 0.30F) == humanoid_vision::kSegField);
  CHECK(label_for(0.35F, 0.30F, 0.35F) == humanoid_vision::kSegField);
  // Confident line but bg dominates -> not line; union (0.45) < bg (0.55) -> bg.
  CHECK(label_for(0.55F, 0.03F, 0.42F) == humanoid_vision::kSegBackground);
  CHECK(label_for(0.80F, 0.10F, 0.10F) == humanoid_vision::kSegBackground);
  // Union below the absolute field threshold stays bg even if it beats p_bg.
  SegDecodeConfig strict;
  strict.field_threshold = 0.9F;
  {
    cv::Mat probs = make_probs();
    for (int y = 0; y < kGrid; ++y) {
      for (int x = 0; x < kGrid; ++x) {
        prob(probs, 0, y, x) = 0.2F;
        prob(probs, 1, y, x) = 0.7F;
        prob(probs, 2, y, x) = 0.1F;
      }
    }
    CHECK(humanoid_vision::decode_seg_mask(probs, square, strict, 640, 640, false)
              .at<unsigned char>(0, 0) == humanoid_vision::kSegBackground);
  }

  bool threw = false;
  try {
    const int sizes[4] = {1, 3, 150, 150};  // 640 / 150 is not an integer stride.
    cv::Mat bad(4, sizes, CV_32F, cv::Scalar(0.0F));
    humanoid_vision::decode_seg_mask(bad, square, {}, 640, 640, false);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    const int sizes[4] = {1, 2, kGrid, kGrid};  // Needs bg/field/line.
    cv::Mat bad(4, sizes, CV_32F, cv::Scalar(0.0F));
    humanoid_vision::decode_seg_mask(bad, square, {}, 640, 640, false);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

constexpr int kMaskW = 160;
constexpr int kMaskH = 120;

void test_boundary_split_turf() {
  cv::Mat mask(kMaskH, kMaskW, CV_8UC1, cv::Scalar(0));
  mask.rowRange(60, kMaskH).setTo(1);
  mask.rowRange(90, 92).setTo(2);  // A field line inside the turf.
  // Robot leg (6 cells wide) splits the turf all the way to the bottom edge.
  mask(cv::Rect(78, 50, 6, kMaskH - 50)).setTo(0);
  const FieldBoundary b = humanoid_vision::extract_field_boundary(mask);
  CHECK(b.valid);
  CHECK(b.mask_width == kMaskW && b.mask_height == kMaskH);
  CHECK(static_cast<int>(b.top_y.size()) == kMaskW);
  for (int c : {0, 10, 40, 77, 84, 120, 159}) {
    CHECK(b.top_y[c] == 60);
  }
  for (int c = 78; c <= 83; ++c) {
    CHECK(b.top_y[c] == -1);  // Leg columns fail open.
  }
}

void test_boundary_chair_clutter() {
  cv::Mat mask(kMaskH, kMaskW, CV_8UC1, cv::Scalar(0));
  mask.rowRange(70, kMaskH).setTo(1);
  mask(cv::Rect(30, 20, 31, 16)).setTo(1);   // Detached green chair above horizon.
  mask(cv::Rect(100, 40, 2, 30)).setTo(1);   // Thin green pole attached to turf.
  const FieldBoundary b = humanoid_vision::extract_field_boundary(mask);
  CHECK(b.valid);
  for (int c = 25; c <= 65; ++c) {
    CHECK(b.top_y[c] == 70);
  }
  CHECK(b.top_y[100] == 70);
  CHECK(b.top_y[101] == 70);
}

void test_boundary_tilted(double degrees) {
  cv::Mat mask(kMaskH, kMaskW, CV_8UC1, cv::Scalar(0));
  const double slope = std::tan(degrees * CV_PI / 180.0);
  std::vector<int> expected(kMaskW);
  for (int c = 0; c < kMaskW; ++c) {
    expected[c] = static_cast<int>(std::lround(60.0 + slope * (c - kMaskW / 2)));
    mask(cv::Rect(c, expected[c], 1, kMaskH - expected[c])).setTo(1);
  }
  const FieldBoundary b = humanoid_vision::extract_field_boundary(mask);
  CHECK(b.valid);
  int worst = 0;
  for (int c = 0; c < kMaskW; ++c) {
    worst = std::max(worst, std::abs(b.top_y[c] - expected[c]));
  }
  if (worst > 1) std::cerr << "tilt " << degrees << " worst error " << worst << "\n";
  CHECK(worst <= 1);
}

void test_boundary_fail_open() {
  // Per-column: no turf right of column 100.
  cv::Mat mask(kMaskH, kMaskW, CV_8UC1, cv::Scalar(0));
  mask(cv::Rect(0, 60, 100, kMaskH - 60)).setTo(1);
  FieldBoundary b = humanoid_vision::extract_field_boundary(mask);
  CHECK(b.valid);
  CHECK(b.top_y[50] == 60);
  CHECK(b.top_y[99] == 60);
  for (int c = 100; c < kMaskW; ++c) {
    CHECK(b.top_y[c] == -1);
  }

  // Global: a 10x10 patch (0.52% of the mask) is below min_area_ratio = 2%.
  cv::Mat tiny(kMaskH, kMaskW, CV_8UC1, cv::Scalar(0));
  tiny(cv::Rect(70, 110, 10, 10)).setTo(1);
  b = humanoid_vision::extract_field_boundary(tiny);
  CHECK(!b.valid);
  // Same patch passes with a looser ratio.
  b = humanoid_vision::extract_field_boundary(tiny, 0.001F);
  CHECK(b.valid);

  b = humanoid_vision::extract_field_boundary(cv::Mat());
  CHECK(!b.valid);
  b = humanoid_vision::extract_field_boundary(cv::Mat(kMaskH, kMaskW, CV_8UC1, cv::Scalar(0)));
  CHECK(!b.valid);
}

bool contains(const std::vector<Detection2D> &dets, float x, float y) {
  return std::any_of(dets.begin(), dets.end(), [&](const Detection2D &d) {
    return std::fabs(d.box.x - x) < 1e-3F && std::fabs(d.box.y - y) < 1e-3F;
  });
}

void test_filter_detections() {
  // 640x480 image, 160x120 mask: one mask row is 4 raw px; turf starts at y=240.
  FieldBoundary b;
  b.mask_width = kMaskW;
  b.mask_height = kMaskH;
  b.top_y.assign(kMaskW, 60);
  for (int c = 150; c < kMaskW; ++c) b.top_y[c] = -1;
  b.valid = true;

  const std::vector<Detection2D> dets{
      {0, 0.9F, cv::Rect2f(300, 200, 20, 20)},   // Touchline ball: bottom 220 >= 240-28.
      {0, 0.9F, cv::Rect2f(100, 150, 60, 60)},   // Big near ball: margin grows with height.
      {0, 0.9F, cv::Rect2f(300, 100, 20, 20)},   // Elevated off-field ball: rejected.
      {0, 0.9F, cv::Rect2f(400, 170, 30, 30)},   // Pass-1 rejects; ROI 1.5x keeps.
      {1, 0.9F, cv::Rect2f(200, 10, 20, 100)},   // Goalpost: never filtered.
      {2, 0.9F, cv::Rect2f(500, 0, 40, 40)},     // Robot: never filtered.
      {4, 0.9F, cv::Rect2f(250, 50, 20, 20)},    // Elevated T-intersection: rejected.
      {0, 0.9F, cv::Rect2f(610, 50, 20, 20)},    // Column without boundary: fail open.
  };
  const auto pass1 = humanoid_vision::filter_detections_by_field(dets, b, 640, 480, 24.0F, false);
  CHECK(contains(pass1, 300, 200));
  CHECK(contains(pass1, 100, 150));
  CHECK(!contains(pass1, 300, 100));
  CHECK(!contains(pass1, 400, 170));
  CHECK(contains(pass1, 200, 10));
  CHECK(contains(pass1, 500, 0));
  CHECK(!contains(pass1, 250, 50));
  CHECK(contains(pass1, 610, 50));
  CHECK(pass1.size() == 5);

  const auto roi = humanoid_vision::filter_detections_by_field(dets, b, 640, 480, 24.0F, true);
  CHECK(contains(roi, 400, 170));
  CHECK(!contains(roi, 300, 100));

  FieldBoundary invalid = b;
  invalid.valid = false;
  CHECK(humanoid_vision::filter_detections_by_field(dets, invalid, 640, 480).size() == dets.size());
  CHECK(humanoid_vision::filter_detections_by_field(dets, FieldBoundary{}, 640, 480).size() ==
        dets.size());
}

/** @brief Synthetic scene: grey sky, green turf from y_turf, white line, red ball
 * aligned to a 32x32 detection cell (letterbox rows/cols 384..447).
 */
cv::Mat make_scene(int w, int h, const LetterboxInfo &lb, int y_turf, int line_y) {
  cv::Mat img(h, w, CV_8UC3, cv::Scalar(114, 114, 114));
  img.rowRange(y_turf, h).setTo(cv::Scalar(0, 255, 0));
  img.rowRange(line_y, line_y + 8).setTo(cv::Scalar(255, 255, 255));
  const int x0 = static_cast<int>(std::lround((384 - lb.pad_left) / lb.scale));
  const int y0 = static_cast<int>(std::lround((384 - lb.pad_top) / lb.scale));
  const int side = static_cast<int>(std::lround(64 / lb.scale));
  img(cv::Rect(x0, y0, side, side)).setTo(cv::Scalar(0, 0, 255));
  return img;
}

void test_end_to_end(const std::string &smoke_path, const std::string &single_output_path) {
  if (!dual_head_smoke::write_model(smoke_path)) {
    std::cerr << "cannot write " << smoke_path << "\n";
    ++g_failures;
    return;
  }
  YoloDetector detector(smoke_path);
  CHECK(detector.has_segmentation());

  // 640x480: scale 1, pad 80/80 (stride-aligned slice path).
  {
    const LetterboxInfo lb = make_letterbox(640, 480);
    const cv::Mat img = make_scene(640, 480, lb, 240, 420);
    const auto res = detector.detect_with_seg(img, SegDecodeConfig{}, false, true);
    CHECK(res.detections.size() == 1);
    if (!res.detections.empty()) {
      const Detection2D &d = res.detections.front();
      CHECK(d.class_id == 0);
      CHECK(d.confidence > 0.9F);
      // Bias box (320, 400, 40, 40) in letterbox space -> (300, 300) after unpadding.
      CHECK_NEAR(d.box.x, 300.0, 1e-3);
      CHECK_NEAR(d.box.y, 300.0, 1e-3);
      CHECK_NEAR(d.box.width, 40.0, 1e-3);
      CHECK_NEAR(d.box.height, 40.0, 1e-3);
    }
    CHECK(res.seg_mask.type() == CV_8UC1);
    CHECK(res.seg_mask.size() == cv::Size(160, 120));
    if (res.seg_mask.size() == cv::Size(160, 120)) {
      const cv::Mat &m = res.seg_mask;
      CHECK(cv::countNonZero(m.rowRange(0, 60)) == 0);            // Grey sky: bg.
      CHECK(m.at<unsigned char>(60, 10) == humanoid_vision::kSegField);
      CHECK(m.at<unsigned char>(100, 150) == humanoid_vision::kSegField);
      CHECK(m.at<unsigned char>(105, 20) == humanoid_vision::kSegLine);
      CHECK(m.at<unsigned char>(106, 140) == humanoid_vision::kSegLine);
      CHECK(m.at<unsigned char>(80, 100) == humanoid_vision::kSegBackground);  // Red ball.

      const FieldBoundary b = humanoid_vision::extract_field_boundary(m);
      CHECK(b.valid);
      CHECK(b.top_y[10] == 60);
    }
    const auto plain = detector.detect(img);
    CHECK(plain.size() == res.detections.size());
    const auto no_seg = detector.detect_with_seg(img, SegDecodeConfig{}, false, false);
    CHECK(no_seg.seg_mask.empty());
    CHECK(no_seg.detections.size() == 1);
  }

  // 640x481: pads 79/80. The rot180 flag must select pad_bottom for boxes too.
  {
    const LetterboxInfo lb = make_letterbox(640, 481);
    CHECK(lb.pad_top == 79 && lb.pad_bottom == 80);
    const cv::Mat img = make_scene(640, 481, lb, 240, 420);
    const auto upright = detector.detect_with_seg(img, SegDecodeConfig{}, false, true);
    const auto rotated = detector.detect_with_seg(img, SegDecodeConfig{}, true, true);
    CHECK(upright.detections.size() == 1 && rotated.detections.size() == 1);
    if (upright.detections.size() == 1 && rotated.detections.size() == 1) {
      CHECK_NEAR(upright.detections[0].box.y, 301.0, 1e-3);  // (400 - 79) - 20
      CHECK_NEAR(rotated.detections[0].box.y, 300.0, 1e-3);  // (400 - 80) - 20
    }
    CHECK(upright.seg_mask.size() == cv::Size(160, 121));
    CHECK(rotated.seg_mask.size() == cv::Size(160, 121));
    const auto plain_rot = detector.detect(img, true);
    CHECK(plain_rot.size() == 1 && std::fabs(plain_rot[0].box.y - 300.0F) < 1e-3F);
  }

  // Booster K1 544x488: pads 33/33 (non-aligned bilinear path).
  {
    const LetterboxInfo lb = make_letterbox(544, 488);
    const cv::Mat img = make_scene(544, 488, lb, 244, 430);
    const auto res = detector.detect_with_seg(img, SegDecodeConfig{}, false, true);
    CHECK(res.seg_mask.size() == cv::Size(160, 144));
    if (res.seg_mask.size() == cv::Size(160, 144)) {
      CHECK(res.seg_mask.at<unsigned char>(10, 80) == humanoid_vision::kSegBackground);
      CHECK(res.seg_mask.at<unsigned char>(100, 10) == humanoid_vision::kSegField);
    }
    CHECK(res.detections.size() == 1);
  }

  if (!single_output_path.empty()) {
    YoloDetector single(single_output_path);
    CHECK(!single.has_segmentation());
    const cv::Mat img(480, 640, CV_8UC3, cv::Scalar(90, 120, 150));
    const auto res = single.detect_with_seg(img, SegDecodeConfig{}, false, true);
    CHECK(res.seg_mask.empty());
  }
}

}  // namespace

int main(int argc, char **argv) {
  test_decode_geometry();
  test_decode_class_rule_and_errors();
  test_boundary_split_turf();
  test_boundary_chair_clutter();
  test_boundary_tilted(15.0);
  test_boundary_tilted(-15.0);
  test_boundary_fail_open();
  test_filter_detections();
  if (argc >= 2) {
    try {
      test_end_to_end(argv[1], argc >= 3 ? argv[2] : "");
    } catch (const std::exception &e) {
      std::cerr << "end-to-end exception: " << e.what() << "\n";
      ++g_failures;
    }
  } else {
    std::cerr << "FAIL: missing smoke ONNX output path argument\n";
    ++g_failures;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "field_segmentation: all checks passed\n";
  return 0;
}
