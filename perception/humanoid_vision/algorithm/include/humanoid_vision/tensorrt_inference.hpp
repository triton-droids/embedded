/** @file tensorrt_inference.hpp
 * @brief Opaque TensorRT 10 backend with reusable CUDA input/output buffers.
 */
#pragma once

#include <memory>
#include <string>
#include <opencv2/core.hpp>

/** @brief Fixed-shape, batch-one engine with one device input, one FP32 detection
 * output, and an optional FP32 segmentation output.
 * The input is either an FP32 NCHW blob [1,3,height,width] or, for engines whose
 * ONNX carries its own preprocessing (scripts/make_u8_input_onnx.py), a uint8
 * letterboxed BGR image [1,height,width,3] that is normalized on the GPU.
 * Outputs are identified by rank, not by tensor name: a 3D [1,C,A] tensor
 * (C >= 5, C < A) is the YOLO detection output; a 4D [1,S,H_s,W_s] tensor
 * (S >= 2, H_s >= 32, W_s >= 32) is the optional segmentation output.
 * CUDA details stay in Impl so CPU builds can include this header. Engines are
 * platform-dependent artifacts and should be generated on the deployment device.
 * This object owns mutable buffers and is not intended for concurrent inference.
 */
class TensorRtInference {
public:
  /** @brief Host views of one inference; both alias reusable pinned buffers. */
  struct ForwardOutputs {
    cv::Mat detections;    ///< [1,C,A] FP32 detection output.
    cv::Mat segmentation;  ///< [1,S,H_s,W_s] FP32, or empty when not copied/absent.
  };

  /** @brief Deserialize an engine whose input is [1,3,height,width] FP32 or
   * [1,height,width,3] uint8, with 1 (detect) or 2 (detect + seg) outputs.
   * @throws std::runtime_error For incompatible tensors, CUDA errors, bad engine
   * files, or a build without TensorRT support.
   */
  TensorRtInference(const std::string &engine_path, int width, int height);
  /** @brief Wait for pending stream work, then release context and owned storage. */
  ~TensorRtInference();
  /** @brief True when the engine takes the letterboxed BGR uint8 image directly. */
  bool takes_bgr_u8() const;
  /** @brief True when the engine has the optional 4D segmentation output. */
  bool has_segmentation() const;
  /** @brief Execute one input and synchronize before returning.
   * @param input A contiguous FP32 NCHW blob, or a CV_8UC3 height x width BGR image
   * when takes_bgr_u8() is true.
   * @return A shallow cv::Mat view of the reusable pinned detection output; the
   * next call overwrites it and it must not outlive this object. Clone it if the
   * output must survive another inference call. Never copies segmentation.
   */
  cv::Mat forward(const cv::Mat &input);
  /** @brief Like forward(), additionally copying segmentation when it exists and
   * copy_segmentation is true. Uses a single stream synchronization.
   */
  ForwardOutputs forward_all(const cv::Mat &input, bool copy_segmentation = true);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
