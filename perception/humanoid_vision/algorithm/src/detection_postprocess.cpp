/** @file detection_postprocess.cpp
 * @brief Letterbox BGR input, run YOLO, and decode clipped boxes with NMS.
 * Model-space coordinates are converted back to original image pixels before
 * publication. CPU and TensorRT backends share the same preprocessing/decoder.
 */
#include "humanoid_vision/detection_postprocess.hpp"
#include "humanoid_vision/tensorrt_inference.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include "humanoid_vision/cv_bridge_compat.hpp"
#include <sensor_msgs/image_encodings.hpp>

/** @brief Delegate to the configurable constructor using default CPU settings. */
YoloDetector::YoloDetector(const std::string &model_path)
    : YoloDetector(model_path, Config{}) {}

/** @brief Initialize exactly one backend and reject invalid input dimensions. */
YoloDetector::YoloDetector(const std::string &model_path, const Config &config)
    : config_(config) {
  if (config_.input_width <= 0 || config_.input_height <= 0) {
    throw std::invalid_argument("YOLO input dimensions must be positive");
  }
  if (config_.use_cuda) {
#ifdef HUMANOID_VISION_HAS_TENSORRT
    tensorrt_ = std::make_unique<TensorRtInference>(
        model_path, config_.input_width, config_.input_height);
#else
    throw std::runtime_error("CUDA requested but this package was built without TensorRT");
#endif
  } else {
    net_ = cv::dnn::readNetFromONNX(model_path);
    if (net_.empty()) throw std::runtime_error("Failed to load YOLO ONNX model: " + model_path);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    cpu_has_segmentation_ = probe_cpu_segmentation();
  }
}

/** @brief Destroy the opaque backend only where its complete type is visible. */
YoloDetector::~YoloDetector() = default;

/** @brief Match the TensorRT rule: a 4D [1,S>=2,H>=32,W>=32] output is seg.
 * Static shape inference avoids a dummy forward; on failure assume detect-only
 * (detect_with_seg() still picks a seg output up from the first real forward).
 */
bool YoloDetector::probe_cpu_segmentation() {
  try {
    const cv::dnn::MatShape input_shape{1, 3, config_.input_height, config_.input_width};
    for (const std::string &name : net_.getUnconnectedOutLayersNames()) {
      std::vector<cv::dnn::MatShape> in_shapes, out_shapes;
      net_.getLayerShapes(input_shape, net_.getLayerId(name), in_shapes, out_shapes);
      for (const cv::dnn::MatShape &shape : out_shapes) {
        if (shape.size() == 4 && shape[0] == 1 && shape[1] >= 2 && shape[2] >= 32 &&
            shape[3] >= 32) {
          return true;
        }
      }
    }
  } catch (const cv::Exception &) {
  }
  return false;
}

/** @brief Report whether the active backend exposes a segmentation output. */
bool YoloDetector::has_segmentation() const {
  return tensorrt_ ? tensorrt_->has_segmentation() : cpu_has_segmentation_;
}

/** @brief Fit the input into model dimensions while preserving aspect ratio. */
YoloDetector::LetterboxResult
YoloDetector::letterbox(const cv::Mat &image) const {
  const float scale =
      std::min(static_cast<float>(config_.input_width) / image.cols,
               static_cast<float>(config_.input_height) / image.rows);

  const int resized_width =
      static_cast<int>(static_cast<float>(image.cols) * scale);
  const int resized_height =
      static_cast<int>(static_cast<float>(image.rows) * scale);

  cv::Mat resized;
  cv::resize(image, resized, cv::Size(resized_width, resized_height));

  // Split odd padding asymmetrically by one pixel and retain the exact left/top
  // offsets so decoding uses the same transform that preprocessing applied.
  const int remaining_width = config_.input_width - resized_width;
  const int remaining_height = config_.input_height - resized_height;
  const int pad_left = remaining_width / 2;
  const int pad_right = remaining_width - pad_left;
  const int pad_top = remaining_height / 2;
  const int pad_bottom = remaining_height - pad_top;

  cv::Mat padded;
  cv::copyMakeBorder(resized, padded, pad_top, pad_bottom, pad_left, pad_right,
                     cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

  humanoid_vision::LetterboxInfo info;
  info.scale = scale;
  info.pad_left = pad_left;
  info.pad_right = pad_right;
  info.pad_top = pad_top;
  info.pad_bottom = pad_bottom;
  info.input_width = config_.input_width;
  info.input_height = config_.input_height;
  return LetterboxResult{std::move(padded), info};
}

/** @brief Detection-only inference; never copies or decodes a seg output. */
std::vector<Detection2D> YoloDetector::detect(const cv::Mat &bgr_image,
                                              bool gpu_rotated_180) {
  return detect_with_seg(bgr_image, humanoid_vision::SegDecodeConfig{}, gpu_rotated_180,
                         false)
      .detections;
}

/** @brief Run one image through RGB normalization, inference, and both decoders. */
YoloDetector::DetectAndSegResult
YoloDetector::detect_with_seg(const cv::Mat &bgr_image,
                              const humanoid_vision::SegDecodeConfig &seg_cfg,
                              bool gpu_rotated_180, bool decode_seg) {
  DetectAndSegResult result;
  if (bgr_image.empty()) {
    return result;
  }

  const LetterboxResult input = letterbox(bgr_image);

  cv::Mat det_output;
  cv::Mat seg_output;
  if (tensorrt_) {
    const bool copy_seg = decode_seg && tensorrt_->has_segmentation();
    TensorRtInference::ForwardOutputs outputs;
    if (tensorrt_->takes_bgr_u8()) {
      // The engine normalizes on the GPU (BGR->RGB, /255, HWC->CHW); copyMakeBorder
      // already produced one continuous input-sized image, so it is passed as is.
      outputs = tensorrt_->forward_all(input.image, copy_seg);
    } else {
      // swapRB=true converts BGR to RGB; blobFromImage produces normalized NCHW FP32.
      const cv::Mat blob = cv::dnn::blobFromImage(
          input.image, 1.0 / 255.0,
          cv::Size(config_.input_width, config_.input_height), cv::Scalar(), true,
          false);
      outputs = tensorrt_->forward_all(blob, copy_seg);
    }
    det_output = outputs.detections;
    seg_output = outputs.segmentation;
  } else {
    const cv::Mat blob = cv::dnn::blobFromImage(
        input.image, 1.0 / 255.0,
        cv::Size(config_.input_width, config_.input_height), cv::Scalar(), true,
        false);
    std::vector<cv::Mat> outputs;
    net_.setInput(blob);
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());
    if (outputs.empty()) {
      return result;
    }
    // Identify heads by rank, never by output name or order.
    for (const cv::Mat &output : outputs) {
      if (output.dims == 4 && output.size[0] == 1 && output.size[1] >= 2 &&
          output.size[2] >= 32 && output.size[3] >= 32) {
        if (seg_output.empty()) seg_output = output;
      } else if ((output.dims == 3 || output.dims == 2) && det_output.empty()) {
        det_output = output;
      }
    }
    cpu_has_segmentation_ = !seg_output.empty();
    if (det_output.empty()) {
      throw std::runtime_error("Unsupported YOLO output tensor dimensions");
    }
  }

  if (det_output.empty()) {
    return result;
  }
  result.detections = decode_detections(det_output, input.info, gpu_rotated_180,
                                        bgr_image.cols, bgr_image.rows);
  if (decode_seg && !seg_output.empty()) {
    result.seg_mask = humanoid_vision::decode_seg_mask(
        seg_output, input.info, seg_cfg, bgr_image.cols, bgr_image.rows, gpu_rotated_180);
  }
  return result;
}

/** @brief Confidence filter, unpad/unscale, clip, and class-aware NMS. */
std::vector<Detection2D> YoloDetector::decode_detections(
    const cv::Mat &output, const humanoid_vision::LetterboxInfo &lb,
    bool gpu_rotated_180, int image_width, int image_height) const {
  // An in-graph 180-degree rotation of the letterboxed input moves the
  // right/bottom pads to the leading edges of the (upright) model output.
  const float pad_x = static_cast<float>(gpu_rotated_180 ? lb.pad_right : lb.pad_left);
  const float pad_y = static_cast<float>(gpu_rotated_180 ? lb.pad_bottom : lb.pad_top);
  cv::Mat predictions;

  if (output.dims == 3) {
    const int first_dimension = output.size[1];
    const int second_dimension = output.size[2];
    const cv::Mat raw(first_dimension, second_dimension, CV_32F,
                      const_cast<float *>(output.ptr<float>()));

    // Ultralytics exports commonly use [1, 4 + classes, anchors].
    // Some exporters transpose it to [1, anchors, 4 + classes].
    if (first_dimension < second_dimension) {
      cv::transpose(raw, predictions);
    } else {
      predictions = raw;
    }
  } else if (output.dims == 2) {
    predictions = output;
  } else {
    throw std::runtime_error("Unsupported YOLO output tensor dimensions");
  }

  if (predictions.cols < 5) {
    throw std::runtime_error("Unsupported YOLO output tensor shape");
  }

  std::vector<cv::Rect> boxes;
  std::vector<float> confidences;
  std::vector<int> class_ids;

  for (int row_index = 0; row_index < predictions.rows; ++row_index) {
    const float *row = predictions.ptr<float>(row_index);

    // This decoder expects class scores directly after four box coordinates.
    // It does not multiply by a separate YOLOv5-style objectness channel.
    const cv::Mat class_scores(1, predictions.cols - 4, CV_32F,
                               const_cast<float *>(row + 4));
    cv::Point best_class;
    double best_score = 0.0;
    cv::minMaxLoc(class_scores, nullptr, &best_score, nullptr, &best_class);

    const float confidence = static_cast<float>(best_score);
    if (confidence < config_.confidence_threshold) {
      continue;
    }

    // Undo model padding before undoing resize, then clip to source boundaries.
    const float center_x = (row[0] - pad_x) / lb.scale;
    const float center_y = (row[1] - pad_y) / lb.scale;
    const float width = row[2] / lb.scale;
    const float height = row[3] / lb.scale;

    const int left = std::clamp(static_cast<int>(center_x - width * 0.5F), 0,
                                image_width - 1);
    const int top = std::clamp(static_cast<int>(center_y - height * 0.5F), 0,
                               image_height - 1);
    const int right = std::clamp(static_cast<int>(center_x + width * 0.5F), 0,
                                 image_width);
    const int bottom = std::clamp(static_cast<int>(center_y + height * 0.5F), 0,
                                  image_height);

    if (right <= left || bottom <= top) {
      continue;
    }

    boxes.emplace_back(left, top, right - left, bottom - top);
    confidences.push_back(confidence);
    class_ids.push_back(best_class.x);
  }

  // Class-aware NMS (OpenCV 4.5+ compatible) so a high-confidence robot box
  // cannot suppress an overlapping ball box.
  std::vector<Detection2D> detections;
  std::vector<int> unique_classes = class_ids;
  std::sort(unique_classes.begin(), unique_classes.end());
  unique_classes.erase(std::unique(unique_classes.begin(), unique_classes.end()),
                       unique_classes.end());

  for (const int cls : unique_classes) {
    std::vector<cv::Rect> cls_boxes;
    std::vector<float> cls_confidences;
    for (std::size_t i = 0; i < class_ids.size(); ++i) {
      if (class_ids[i] == cls) {
        cls_boxes.push_back(boxes[i]);
        cls_confidences.push_back(confidences[i]);
      }
    }
    std::vector<int> kept_indices;
    cv::dnn::NMSBoxes(cls_boxes, cls_confidences, config_.confidence_threshold,
                      config_.nms_threshold, kept_indices);
    for (const int index : kept_indices) {
      detections.push_back(
          Detection2D{cls, cls_confidences[index], cv::Rect2f(cls_boxes[index])});
    }
  }

  std::sort(detections.begin(), detections.end(),
            [](const Detection2D &a, const Detection2D &b) {
              return a.confidence > b.confidence;
            });

  return detections;
}

/** @brief Share/convert a ROS image to BGR8 without an unconditional image clone. */
std::vector<Detection2D>
YoloDetector::detect(const sensor_msgs::msg::Image::ConstSharedPtr &image_msg) {
  if (!image_msg) {
    return {};
  }

  const cv_bridge::CvImageConstPtr image_cv =
      cv_bridge::toCvShare(image_msg, sensor_msgs::image_encodings::BGR8);

  return detect(image_cv->image);
}
