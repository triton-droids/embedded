/** @file tensorrt_inference.cpp
 * @brief TensorRT 10 resource ownership, fixed-shape tensor binding, and inference.
 * The CPU-only branch deliberately throws if this optional backend is requested.
 */
#include "humanoid_vision/tensorrt_inference.hpp"

#ifdef HUMANOID_VISION_HAS_TENSORRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

static_assert(NV_TENSORRT_MAJOR >= 10, "TensorRT 10 or newer is required");

namespace {
/** @brief Turn CUDA API failures into readable exceptions at their call site. */
void checkCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
  }
}
/** @brief Forward TensorRT warnings/errors to stderr without throwing in callbacks. */
struct Logger : nvinfer1::ILogger {
  /** @brief Ignore verbose/info diagnostics to keep routine inference quiet. */
  void log(Severity severity, const char *message) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::cerr << "TensorRT: " << message << '\n';
    }
  }
};
/** @brief Own one CUDA allocation; free even when initialization throws midway. */
struct DeviceBuffer {
  void *data = nullptr;
  ~DeviceBuffer() { if (data) cudaFree(data); }
};
/** @brief Own one page-locked host allocation for truly asynchronous D2H copies. */
struct PinnedBuffer {
  void *data = nullptr;
  ~PinnedBuffer() { if (data) cudaFreeHost(data); }
};
/** @brief Own the CUDA stream used for ordered copies and inference. */
struct Stream {
  cudaStream_t handle = nullptr;
  ~Stream() { if (handle) cudaStreamDestroy(handle); }
};
/** @brief Allocate pinned storage and wrap it in a non-owning FP32 cv::Mat. */
cv::Mat make_pinned_mat(PinnedBuffer &buffer, const std::vector<int> &dims, size_t &bytes) {
  size_t elements = 1;
  for (const int d : dims) elements *= static_cast<size_t>(d);
  bytes = elements * sizeof(float);
  checkCuda(cudaHostAlloc(&buffer.data, bytes, cudaHostAllocDefault));
  return cv::Mat(static_cast<int>(dims.size()), dims.data(), CV_32F, buffer.data);
}
}

/** @brief Backend state, declared in lifetime-safe destruction order.
 * Members are destroyed in reverse declaration order: context before the stream
 * and buffers, then engine/runtime. Synchronization precedes all destruction.
 */
struct TensorRtInference::Impl {
  ~Impl() { if (stream.handle) cudaStreamSynchronize(stream.handle); }
  Logger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  // Keep device/pinned storage and the stream alive until the context is destroyed.
  DeviceBuffer input, det_output, seg_output;
  PinnedBuffer det_host, seg_host;
  Stream stream;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::vector<int> input_shape;
  bool input_u8 = false;
  bool has_seg = false;
  cv::Mat host_det;  // Non-owning views of det_host / seg_host.
  cv::Mat host_seg;
  size_t input_bytes = 0;
  size_t det_bytes = 0;
  size_t seg_bytes = 0;
};

/** @brief Load an engine, validate its static IO contract, and allocate once. */
TensorRtInference::TensorRtInference(const std::string &engine_path,
                                   int width, int height)
    : impl_(std::make_unique<Impl>()) {
  auto &state = *impl_;
  std::ifstream file(engine_path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open TensorRT engine: " + engine_path);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  if (bytes.empty()) throw std::runtime_error("Empty TensorRT engine");
  state.runtime.reset(nvinfer1::createInferRuntime(state.logger));
  if (!state.runtime) throw std::runtime_error("Cannot create TensorRT runtime");
  state.engine.reset(state.runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!state.engine) throw std::runtime_error("Cannot load TensorRT engine; rebuild it on this Jetson");
  const int io_count = state.engine->getNbIOTensors();
  if (io_count != 2 && io_count != 3) {
    throw std::runtime_error(
        "Expected one TensorRT input plus a detection output and an optional segmentation output");
  }
  state.context.reset(state.engine->createExecutionContext());
  if (!state.context) throw std::runtime_error("Cannot create TensorRT context");
  checkCuda(cudaStreamCreate(&state.stream.handle));
  bool found_input = false, found_det = false, found_seg = false;
  for (int i = 0; i < io_count; ++i) {
    const char *name = state.engine->getIOTensorName(i);
    const auto shape = state.engine->getTensorShape(name);
    // Internal engine layers may use FP16. Output buffers are FP32; the input is
    // FP32 NCHW or, with in-graph preprocessing, uint8 NHWC BGR.
    const auto type = state.engine->getTensorDataType(name);
    const bool is_input =
        state.engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
    if (state.engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
        !(type == nvinfer1::DataType::kFLOAT ||
          (is_input && type == nvinfer1::DataType::kUINT8))) {
      throw std::runtime_error("TensorRT IO must be FP32 (or uint8 input) device tensors");
    }
    std::vector<int> dims;
    for (int j = 0; j < shape.nbDims; ++j) {
      if (shape.d[j] <= 0) throw std::runtime_error("Dynamic TensorRT shapes are unsupported");
      dims.push_back(static_cast<int>(shape.d[j]));
    }
    if (is_input) {
      const bool u8 = type == nvinfer1::DataType::kUINT8;
      const std::vector<int> expected = u8 ? std::vector<int>{1, height, width, 3}
                                           : std::vector<int>{1, 3, height, width};
      if (found_input || dims != expected) {
        throw std::runtime_error(u8 ? "TensorRT uint8 input must match [1,height,width,3]"
                                    : "TensorRT input must match [1,3,height,width]");
      }
      found_input = true;
      state.input_u8 = u8;
      state.input_shape = dims;
      state.input_bytes = static_cast<size_t>(3) * height * width *
                          (u8 ? sizeof(uint8_t) : sizeof(float));
      checkCuda(cudaMalloc(&state.input.data, state.input_bytes));
      if (!state.context->setTensorAddress(name, state.input.data)) {
        throw std::runtime_error("Cannot bind TensorRT input");
      }
    } else if (dims.size() == 3) {
      // Detection output identified by rank: [1, 4 + classes, anchors].
      if (found_det || dims[0] != 1 || dims[1] < 5 || dims[1] >= dims[2]) {
        throw std::runtime_error("Expected TensorRT YOLO output [1,4+classes,anchors]");
      }
      found_det = true;
      // Retain pinned host output across frames; callers receive a shallow view.
      state.host_det = make_pinned_mat(state.det_host, dims, state.det_bytes);
      checkCuda(cudaMalloc(&state.det_output.data, state.det_bytes));
      if (!state.context->setTensorAddress(name, state.det_output.data)) {
        throw std::runtime_error("Cannot bind TensorRT detection output");
      }
    } else if (dims.size() == 4) {
      // Segmentation output identified by rank: [1, classes, H_s, W_s].
      if (found_seg || dims[0] != 1 || dims[1] < 2 || dims[2] < 32 || dims[3] < 32) {
        throw std::runtime_error("Expected TensorRT segmentation output [1,S>=2,H>=32,W>=32]");
      }
      found_seg = true;
      state.host_seg = make_pinned_mat(state.seg_host, dims, state.seg_bytes);
      // Always bound: the engine writes it every enqueue even if never copied back.
      checkCuda(cudaMalloc(&state.seg_output.data, state.seg_bytes));
      if (!state.context->setTensorAddress(name, state.seg_output.data)) {
        throw std::runtime_error("Cannot bind TensorRT segmentation output");
      }
    } else {
      throw std::runtime_error("Unsupported TensorRT output rank (expected 3D detect or 4D seg)");
    }
  }
  if (!found_input || !found_det || (io_count == 3 && !found_seg)) {
    throw std::runtime_error("Incomplete TensorRT IO");
  }
  state.has_seg = found_seg;
}

/** @brief Let Impl synchronize and release resources via RAII. */
TensorRtInference::~TensorRtInference() = default;

/** @brief Report whether forward() expects the letterboxed BGR uint8 image. */
bool TensorRtInference::takes_bgr_u8() const { return impl_->input_u8; }

/** @brief Report whether the engine has the optional segmentation output. */
bool TensorRtInference::has_segmentation() const { return impl_->has_seg; }

/** @brief Detection-only inference kept for existing single-output callers. */
cv::Mat TensorRtInference::forward(const cv::Mat &blob) {
  return forward_all(blob, false).detections;
}

/** @brief Copy input, enqueue inference, copy outputs, and wait on the same stream. */
TensorRtInference::ForwardOutputs
TensorRtInference::forward_all(const cv::Mat &blob, bool copy_segmentation) {
  auto &state = *impl_;
  if (state.input_u8) {
    // [1,H,W,3] uint8 is exactly one continuous H x W CV_8UC3 image.
    if (blob.type() != CV_8UC3 || !blob.isContinuous() ||
        blob.rows != state.input_shape[1] || blob.cols != state.input_shape[2]) {
      throw std::runtime_error("Invalid TensorRT uint8 input image");
    }
  } else if (blob.type() != CV_32F || !blob.isContinuous() || blob.dims != 4 ||
             std::vector<int>(blob.size.p, blob.size.p + blob.dims) != state.input_shape) {
    throw std::runtime_error("Invalid TensorRT input blob");
  }
  const bool copy_seg = state.has_seg && copy_segmentation;
  // Stream ordering guarantees that inference sees the input and the CPU sees
  // completed outputs. The single final synchronize makes this API synchronous.
  checkCuda(cudaMemcpyAsync(state.input.data, blob.data, state.input_bytes,
                            cudaMemcpyHostToDevice, state.stream.handle));
  if (!state.context->enqueueV3(state.stream.handle)) {
    cudaStreamSynchronize(state.stream.handle);
    throw std::runtime_error("TensorRT CUDA inference failed");
  }
  checkCuda(cudaMemcpyAsync(state.det_host.data, state.det_output.data,
                            state.det_bytes, cudaMemcpyDeviceToHost,
                            state.stream.handle));
  if (copy_seg) {
    checkCuda(cudaMemcpyAsync(state.seg_host.data, state.seg_output.data,
                              state.seg_bytes, cudaMemcpyDeviceToHost,
                              state.stream.handle));
  }
  checkCuda(cudaStreamSynchronize(state.stream.handle));
  return ForwardOutputs{state.host_det, copy_seg ? state.host_seg : cv::Mat()};
}

#else
#include <stdexcept>
// Linkable stubs keep the public API consistent on hosts without a CUDA SDK;
// they never silently substitute CPU inference for an explicitly requested engine.
struct TensorRtInference::Impl {};
TensorRtInference::TensorRtInference(const std::string &, int, int) {
  throw std::runtime_error("TensorRT support is unavailable");
}
TensorRtInference::~TensorRtInference() = default;
bool TensorRtInference::takes_bgr_u8() const { return false; }
bool TensorRtInference::has_segmentation() const { return false; }
cv::Mat TensorRtInference::forward(const cv::Mat &) {
  throw std::runtime_error("TensorRT support is unavailable");
}
TensorRtInference::ForwardOutputs TensorRtInference::forward_all(const cv::Mat &, bool) {
  throw std::runtime_error("TensorRT support is unavailable");
}
#endif
