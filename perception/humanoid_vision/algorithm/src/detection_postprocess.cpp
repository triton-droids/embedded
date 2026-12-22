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
  }
}

/** @brief Destroy the opaque backend only where its complete type is visible. */
YoloDetector::~YoloDetector() = default;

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

  return LetterboxResult{std::move(padded), scale, pad_left, pad_top};
}

/** @brief Run one image through RGB normalization, inference, decoding, and NMS. */
std::vector<Detection2D> YoloDetector::detect(const cv::Mat &bgr_image) {
  if (bgr_image.empty()) {
    return {};
  }

  const LetterboxResult input = letterbox(bgr_image);

  std::vector<cv::Mat> outputs;
  if (tensorrt_ && tensorrt_->takes_bgr_u8()) {
    // The engine normalizes on the GPU (BGR->RGB, /255, HWC->CHW); copyMakeBorder
    // already produced one continuous input-sized image, so it is passed as is.
    outputs.push_back(tensorrt_->forward(input.image));
  } else {
    // swapRB=true converts BGR to RGB; blobFromImage produces normalized NCHW FP32.
    const cv::Mat blob = cv::dnn::blobFromImage(
        input.image, 1.0 / 255.0,
        cv::Size(config_.input_width, config_.input_height), cv::Scalar(), true,
        false);
    if (tensorrt_) {
      outputs.push_back(tensorrt_->forward(blob));
    } else {
      net_.setInput(blob);
      net_.forward(outputs, net_.getUnconnectedOutLayersNames());
    }
  }

  if (outputs.empty()) {
    return {};
  }

  const cv::Mat &output = outputs.front();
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
    const float center_x = (row[0] - input.pad_x) / input.scale;
    const float center_y = (row[1] - input.pad_y) / input.scale;
    const float width = row[2] / input.scale;
    const float height = row[3] / input.scale;

    const int left = std::clamp(static_cast<int>(center_x - width * 0.5F), 0,
                                bgr_image.cols - 1);
    const int top = std::clamp(static_cast<int>(center_y - height * 0.5F), 0,
                               bgr_image.rows - 1);
    const int right = std::clamp(static_cast<int>(center_x + width * 0.5F), 0,
                                 bgr_image.cols);
    const int bottom = std::clamp(static_cast<int>(center_y + height * 0.5F), 0,
                                  bgr_image.rows);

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
