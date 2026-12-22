/** @file detection_postprocess.hpp
 * @brief YOLO preprocessing, backend dispatch, and box decoding API.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/dnn/dnn.hpp>

#include <sensor_msgs/msg/image.hpp>

#include "humanoid_vision/field_segmentation.hpp"
#include "humanoid_vision/types.hpp"

class TensorRtInference;

/** @brief Batch-one YOLO detector returning boxes in original image pixels.
 * Supports YOLO-style center-x/center-y/width/height plus class scores; separate
 * objectness and landmark output formats are not decoded. An instance owns
 * mutable inference buffers and should be called serially.
 */
class YoloDetector {
public:
  /** @brief Model dimensions and thresholds; CUDA selects a TensorRT engine file. */
  struct Config {
    int input_width = 640;
    int input_height = 640;
    float confidence_threshold = 0.25F;
    float nms_threshold = 0.45F;
    bool use_cuda = false;
  };

  /** @brief Release backend resources; defined out of line for the opaque backend. */
  ~YoloDetector();
  /** @brief Load an ONNX model with default CPU settings. */
  explicit YoloDetector(const std::string &model_path);
  /** @brief Load ONNX (CPU) or a serialized engine (CUDA) using explicit settings.
   * @throws std::invalid_argument For invalid input dimensions.
   * @throws std::runtime_error If the selected backend/model is unavailable.
   */
  YoloDetector(const std::string &model_path, const Config &config);

  /** @brief Detections plus the optional upright seg label mask (CV_8UC1). */
  struct DetectAndSegResult {
    std::vector<Detection2D> detections;
    cv::Mat seg_mask;  ///< Empty when the model has no seg output or decode_seg is false.
  };

  /** @brief Infer a BGR image; return confidence-filtered, NMS-selected pixel boxes.
   * @param gpu_rotated_180 True when the engine rotates its letterboxed input by
   * 180 degrees in-graph; boxes are then upright and unpadded with the
   * right/bottom pads. The default keeps the historical single-argument call.
   * @return Empty detections for an empty input or an empty backend output.
   */
  std::vector<Detection2D> detect(const cv::Mat &bgr_image, bool gpu_rotated_180 = false);
  /** @brief Detect and, for dual-head models, decode the field/line seg mask with
   * the same letterbox geometry. Detections and mask are in upright pixels.
   * @param decode_seg False skips the seg D2H copy (TensorRT) and decoding.
   * @throws std::invalid_argument If a seg output exists but cannot be decoded.
   */
  DetectAndSegResult detect_with_seg(const cv::Mat &bgr_image,
                                     const humanoid_vision::SegDecodeConfig &seg_cfg,
                                     bool gpu_rotated_180 = false, bool decode_seg = true);
  /** @brief True when the loaded model has a 4D segmentation output. */
  bool has_segmentation() const;
  /** @brief Convert/share a ROS image as BGR8 and invoke the image overload.
   * A null message produces no detections; conversion errors propagate.
   */
  std::vector<Detection2D>
  detect(const sensor_msgs::msg::Image::ConstSharedPtr &image_msg);

private:
  /** @brief Padded model input plus the inverse transform shared by box and
   * seg decoding (one letterbox geometry for both heads).
   */
  struct LetterboxResult {
    cv::Mat image;
    humanoid_vision::LetterboxInfo info;
  };

  /** @brief Resize without changing aspect ratio, then pad with YOLO gray (114).
   * info.scale maps original pixels to resized pixels; all four pads are kept.
   */
  LetterboxResult letterbox(const cv::Mat &image) const;
  /** @brief Decode one detection tensor ([1,C,A], [1,A,C], or [A,C]) with NMS. */
  std::vector<Detection2D> decode_detections(const cv::Mat &output,
                                             const humanoid_vision::LetterboxInfo &lb,
                                             bool gpu_rotated_180, int image_width,
                                             int image_height) const;
  /** @brief Infer, from static shapes, whether the CPU network has a 4D seg output. */
  bool probe_cpu_segmentation();

  std::unique_ptr<TensorRtInference> tensorrt_;
  cv::dnn::Net net_;
  Config config_;
  bool cpu_has_segmentation_ = false;
};
