/** @file dual_head_smoke_onnx.hpp
 * @brief Write a tiny Conv-only dual-output ONNX model for OpenCV 4.6 DNN tests.
 *
 * Mirrors the `--smoke-dummy-cpu` contract of the dual-head spec without needing
 * Python/onnx at test time: a minimal protobuf encoder serializes
 *   images [1,3,640,640] (RGB, /255)
 *     -> Conv(k=32,s=32) -> Reshape -> output0 [1, 11, 400]   (YOLO detect layout)
 *     -> Conv(k=4, s=4)  -> Softmax(axis=1) -> output1 [1, 3, 160, 160]
 * Detection: every anchor predicts the fixed box (cx, cy, w, h) from the conv
 * bias; the class-0 score is mean(R - G - B) over the 32x32 cell, so only fully
 * red cells exceed the usual 0.25 threshold. Segmentation logits are mean-pooled
 * colour scores: green -> field, white -> line, everything else -> background.
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace dual_head_smoke {

/** @brief Minimal protobuf wire-format writer (varint, fixed32, bytes). */
class Pb {
public:
  void varint(int field, uint64_t value) {
    key(field, 0);
    raw_varint(value);
  }
  void bytes(int field, const std::string &payload) {
    key(field, 2);
    raw_varint(payload.size());
    buf_ += payload;
  }
  const std::string &str() const { return buf_; }

private:
  void key(int field, int wire) { raw_varint((static_cast<uint64_t>(field) << 3) | wire); }
  void raw_varint(uint64_t v) {
    while (v >= 0x80) {
      buf_.push_back(static_cast<char>((v & 0x7F) | 0x80));
      v >>= 7;
    }
    buf_.push_back(static_cast<char>(v));
  }
  std::string buf_;
};

template <typename T>
std::string raw_le(const std::vector<T> &values) {
  // Little-endian hosts only (x86_64 / aarch64), as required by ONNX raw_data.
  std::string out(values.size() * sizeof(T), '\0');
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

inline std::string tensor(const std::string &name, const std::vector<int64_t> &dims,
                          int data_type, const std::string &raw) {
  Pb t;
  for (const int64_t d : dims) t.varint(1, static_cast<uint64_t>(d));  // dims
  t.varint(2, static_cast<uint64_t>(data_type));                        // data_type
  t.bytes(8, name);                                                     // name
  t.bytes(9, raw);                                                      // raw_data
  return t.str();
}

inline std::string attr_ints(const std::string &name, const std::vector<int64_t> &values) {
  Pb a;
  a.bytes(1, name);
  for (const int64_t v : values) a.varint(8, static_cast<uint64_t>(v));  // ints
  a.varint(20, 7);                                                       // INTS
  return a.str();
}

inline std::string attr_int(const std::string &name, int64_t value) {
  Pb a;
  a.bytes(1, name);
  a.varint(3, static_cast<uint64_t>(value));  // i
  a.varint(20, 2);                            // INT
  return a.str();
}

inline std::string node(const std::vector<std::string> &inputs, const std::string &output,
                        const std::string &op_type, const std::vector<std::string> &attrs) {
  Pb n;
  for (const auto &in : inputs) n.bytes(1, in);
  n.bytes(2, output);
  n.bytes(3, output + "_node");
  n.bytes(4, op_type);
  for (const auto &a : attrs) n.bytes(5, a);
  return n.str();
}

inline std::string value_info(const std::string &name, const std::vector<int64_t> &dims) {
  Pb shape;
  for (const int64_t d : dims) {
    Pb dim;
    dim.varint(1, static_cast<uint64_t>(d));  // dim_value
    shape.bytes(1, dim.str());
  }
  Pb tensor_type;
  tensor_type.varint(1, 1);  // elem_type FLOAT
  tensor_type.bytes(2, shape.str());
  Pb type;
  type.bytes(1, tensor_type.str());
  Pb vi;
  vi.bytes(1, name);
  vi.bytes(2, type.str());
  return vi.str();
}

/** @brief Fixed box predicted by every detection anchor, in letterbox pixels. */
struct SmokeBox {
  float cx = 320.0F;
  float cy = 400.0F;
  float w = 40.0F;
  float h = 40.0F;
};

/** @brief Serialize the smoke model to @p path; returns false on I/O failure. */
inline bool write_model(const std::string &path, const SmokeBox &box = SmokeBox{}) {
  constexpr int kDetCh = 11;
  constexpr int kDetK = 32;
  constexpr int kSegCh = 3;
  constexpr int kSegK = 4;

  // Detection conv [11,3,32,32]: box channels are pure bias; class 0 = mean(R-G-B).
  std::vector<float> det_w(static_cast<size_t>(kDetCh) * 3 * kDetK * kDetK, 0.0F);
  std::vector<float> det_b(kDetCh, 0.0F);
  det_b[0] = box.cx;
  det_b[1] = box.cy;
  det_b[2] = box.w;
  det_b[3] = box.h;
  const float det_cell = 1.0F / (kDetK * kDetK);
  const float ball_sign[3] = {1.0F, -1.0F, -1.0F};  // R, G, B after swapRB.
  for (int c = 0; c < 3; ++c) {
    for (int k = 0; k < kDetK * kDetK; ++k) {
      det_w[(static_cast<size_t>(4) * 3 + c) * kDetK * kDetK + k] = ball_sign[c] * det_cell;
    }
  }

  // Seg conv [3,3,4,4] logits: bg = 2; field = 10*(G-R-B); line = 10*(R+G+B) - 24.
  std::vector<float> seg_w(static_cast<size_t>(kSegCh) * 3 * kSegK * kSegK, 0.0F);
  const std::vector<float> seg_b{2.0F, 0.0F, -24.0F};
  const float seg_cell = 10.0F / (kSegK * kSegK);
  const float field_sign[3] = {-1.0F, 1.0F, -1.0F};
  for (int c = 0; c < 3; ++c) {
    for (int k = 0; k < kSegK * kSegK; ++k) {
      seg_w[(static_cast<size_t>(1) * 3 + c) * kSegK * kSegK + k] = field_sign[c] * seg_cell;
      seg_w[(static_cast<size_t>(2) * 3 + c) * kSegK * kSegK + k] = seg_cell;
    }
  }

  Pb graph;
  graph.bytes(1, node({"images", "det_w", "det_b"}, "det_conv", "Conv",
                      {attr_ints("kernel_shape", {kDetK, kDetK}),
                       attr_ints("strides", {kDetK, kDetK})}));
  graph.bytes(1, node({"det_conv", "det_shape"}, "output0", "Reshape", {}));
  graph.bytes(1, node({"images", "seg_w", "seg_b"}, "seg_logits", "Conv",
                      {attr_ints("kernel_shape", {kSegK, kSegK}),
                       attr_ints("strides", {kSegK, kSegK})}));
  graph.bytes(1, node({"seg_logits"}, "output1", "Softmax", {attr_int("axis", 1)}));
  graph.bytes(2, "dual_head_smoke_cpu");
  graph.bytes(5, tensor("det_w", {kDetCh, 3, kDetK, kDetK}, 1, raw_le(det_w)));
  graph.bytes(5, tensor("det_b", {kDetCh}, 1, raw_le(det_b)));
  graph.bytes(5, tensor("det_shape", {3}, 7, raw_le(std::vector<int64_t>{1, kDetCh, 400})));
  graph.bytes(5, tensor("seg_w", {kSegCh, 3, kSegK, kSegK}, 1, raw_le(seg_w)));
  graph.bytes(5, tensor("seg_b", {kSegCh}, 1, raw_le(seg_b)));
  graph.bytes(11, value_info("images", {1, 3, 640, 640}));
  graph.bytes(12, value_info("output0", {1, kDetCh, 400}));
  graph.bytes(12, value_info("output1", {1, kSegCh, 160, 160}));

  Pb opset;
  opset.bytes(1, "");
  opset.varint(2, 13);

  Pb model;
  model.varint(1, 7);  // ir_version
  model.bytes(2, "humanoid_vision_smoke");
  model.bytes(7, graph.str());
  model.bytes(8, opset.str());

  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file) return false;
  file.write(model.str().data(), static_cast<std::streamsize>(model.str().size()));
  return static_cast<bool>(file);
}

}  // namespace dual_head_smoke
