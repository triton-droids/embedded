// RobStride SET_MECHANICAL_ZERO transaction as a pure state machine (no ROS, no
// sockets, no sleeps). C++ twin of motor_control_hybrid/zero_transaction.py:
// the TX owner of robstride_can_node calls step() every pass with what RX has
// observed and performs the returned actions itself.
//
//   precheck  host-disabled joint; fresh raw type-2 received after the request:
//             status mode 0, |velocity| <= settled, no fault bits
//   run_mode  type-17 read of run_mode (0x7005); only 0 (motion/MIT) or 5 (CSP)
//   verify    type-6 sent exactly once; fresh post-write type-2 near zero,
//             status mode 0, no fault bits
//   mech_pos  type-17 read of mechPos (0x7019) also near zero
// Anything before the write ends kRejected (no zero frame sent); anything after
// it that does not verify ends kFailed (coordinate state unknown, never retried).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "motor_control_hybrid/robstride_codec.hpp"

namespace robstride {

constexpr uint8_t kSetMechanicalZero = 6;
constexpr uint16_t kParamRunMode = 0x7005;  // int8
constexpr uint16_t kParamMechPos = 0x7019;  // float, load-side rad
constexpr double kZeroPollIntervalS = 0.05;

// Type 6: (6 << 24) | (host << 8) | device, data 01 00 00 00 00 00 00 00.
inline Frame set_zero_frame(int host, int device) {
  Frame f;
  f.id = arbitration_id(kSetMechanicalZero, host, device);
  f.data[0] = 1;
  return f;
}

inline bool admitted_run_mode(int mode) { return mode == 0 || mode == 5; }

inline const char* run_mode_name(int mode) {
  switch (mode) {
    case 0: return "motion/MIT";
    case 1: return "PP position";
    case 2: return "velocity";
    case 3: return "current";
    case 5: return "CSP";
    default: return "unknown";
  }
}

struct ZeroLimits {
  double settled_velocity{0.02};    // raw motor rad/s
  double position_tolerance{0.01};  // raw motor rad (type-2 and mechPos)
  double fresh_s{0.1};
  double precheck_s{0.3};
  double parameter_s{0.2};
  double verify_s{0.5};

  void validate() const {
    for (const double v : {settled_velocity, position_tolerance, fresh_s, precheck_s, parameter_s,
                           verify_s}) {
      if (!std::isfinite(v) || v <= 0) {
        throw std::invalid_argument("Zero transaction limits must be finite and positive");
      }
    }
    if (position_tolerance > 0.1 || settled_velocity > 0.5) {
      throw std::invalid_argument(
          "Zero tolerance must stay <= 0.1 rad and settled velocity <= 0.5 rad/s");
    }
  }
};

struct ZeroSample {
  double position{0}, velocity{0};
  int mode{0}, fault_bits{0};
  double received_at{-std::numeric_limits<double>::infinity()};
};

// RX/TX observations for one TX pass (host monotonic seconds).
struct ZeroContext {
  bool host_disabled{false};
  std::optional<ZeroSample> sample;
  std::map<uint16_t, std::pair<uint32_t, double>> params;  // index -> (LE value, receipt)
  std::string blocked;                                     // estop / transport fault
};

enum class ZeroAction { kDisable, kRead, kZero };
struct ZeroStep {
  ZeroAction action;
  uint16_t index{0};
};

enum class ZeroResult { kPending, kRejected, kCompleted, kFailed };

inline std::string fmt(const char* format, double a, double b = 0, double c = 0) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), format, a, b, c);
  return buf;
}

class ZeroTransaction {
 public:
  enum class Phase { kPrecheck, kRunMode, kVerify, kMechPos, kDone };

  ZeroTransaction(std::string request_id, std::string joint, double started_at,
                  ZeroLimits limits = {})
      : request_id_(std::move(request_id)),
        joint_(std::move(joint)),
        limits_(limits),
        started_at_(started_at),
        deadline_(started_at + limits.precheck_s) {}

  const std::string& request_id() const { return request_id_; }
  const std::string& joint() const { return joint_; }
  const ZeroLimits& limits() const { return limits_; }
  Phase phase() const { return phase_; }
  bool done() const { return result_ != ZeroResult::kPending; }
  bool write_sent() const { return written_at_.has_value(); }
  ZeroResult result() const { return result_; }
  const std::string& message() const { return message_; }
  bool anchored() const { return anchored_; }
  std::optional<int> run_mode() const { return run_mode_; }

  void finish(ZeroResult r, const std::string& message) {
    if (done()) return;
    result_ = r;
    message_ = message;
    phase_ = Phase::kDone;
  }
  void abandon(const std::string& reason) {
    abandoned_ = true;
    finish(write_sent() ? ZeroResult::kFailed : ZeroResult::kRejected, reason);
  }
  // CAN I/O raised while performing a step's actions.
  void io_failed(const std::string& error) {
    finish(write_sent() ? ZeroResult::kFailed : ZeroResult::kRejected,
           std::string(write_sent() ? "CAN I/O failed during zero verification: "
                                    : "CAN I/O failed before the zero write: ") +
               error);
  }

  // True once: the first post-write raw sample near zero re-anchors the
  // feedback-jump baseline of this joint during this authorized transaction.
  bool may_reanchor(double received_at, double position) const {
    return !done() && written_at_ && !anchored_ && received_at > *written_at_ &&
           std::isfinite(position) && std::abs(position) <= limits_.position_tolerance;
  }
  void mark_anchored() { anchored_ = true; }

  std::vector<ZeroStep> step(double now, const ZeroContext& ctx) {
    if (done()) return {};
    if (abandoned_) {
      finish(write_sent() ? ZeroResult::kFailed : ZeroResult::kRejected, "Abandoned by caller");
      return {};
    }
    if (!ctx.blocked.empty()) {
      if (write_sent()) {
        finish(ZeroResult::kFailed, ctx.blocked + " after the type-6 zero write; outcome unknown");
      } else {
        finish(ZeroResult::kRejected, ctx.blocked + "; no zero frame sent");
      }
      return {};
    }
    switch (phase_) {
      case Phase::kPrecheck: {
        const std::string reason =
            ctx.host_disabled ? stopped(now, ctx, started_at_) : "joint is not host-disabled";
        if (reason.empty()) {
          phase_ = Phase::kRunMode;
          deadline_ = now + limits_.parameter_s;
          return read(now, kParamRunMode);
        }
        if (now >= deadline_) {
          finish(ZeroResult::kRejected, "Precheck failed: " + reason + "; no zero frame sent");
          return {};
        }
        return poll(now, ctx, {});
      }
      case Phase::kRunMode: {
        const auto value = reply(ctx, kParamRunMode);
        if (!value) {
          if (now >= deadline_) {
            finish(ZeroResult::kRejected, "run_mode (0x7005) read timed out; no zero frame sent");
            return {};
          }
          return poll(now, ctx, now - *read_at_ >= kZeroPollIntervalS ? read(now, kParamRunMode)
                                                                      : std::vector<ZeroStep>{});
        }
        run_mode_ = static_cast<int8_t>(*value & 0xFF);
        if (!admitted_run_mode(*run_mode_)) {
          finish(ZeroResult::kRejected,
                 "run_mode " + std::to_string(*run_mode_) + " (" + run_mode_name(*run_mode_) +
                     ") is not admitted; only 0 (motion/MIT) or 5 (CSP); no zero frame sent");
          return {};
        }
        const std::string reason =
            ctx.host_disabled ? stopped(now, ctx, started_at_) : "joint is not host-disabled";
        if (!reason.empty()) {
          finish(ZeroResult::kRejected,
                 "State changed before the write: " + reason + "; no zero frame sent");
          return {};
        }
        phase_ = Phase::kVerify;
        written_at_ = now;
        deadline_ = now + limits_.verify_s;
        return {ZeroStep{ZeroAction::kZero}};
      }
      case Phase::kVerify: {
        if (ctx.sample && ctx.sample->received_at > *written_at_) {
          const auto& s = *ctx.sample;
          if (s.fault_bits) {
            finish(ZeroResult::kFailed, "Post-zero feedback reports fault bits");
            return {};
          }
          if (stopped(now, ctx, *written_at_).empty() && std::isfinite(s.position) &&
              std::abs(s.position) <= limits_.position_tolerance) {
            phase_ = Phase::kMechPos;
            deadline_ = now + limits_.parameter_s;
            return read(now, kParamMechPos);
          }
        }
        if (now >= deadline_) {
          std::string last = "none";
          if (ctx.sample && ctx.sample->received_at > *written_at_) {
            last = fmt("position %+.4f rad, status mode %.0f, velocity %+.4f", ctx.sample->position,
                       ctx.sample->mode, ctx.sample->velocity);
          }
          finish(ZeroResult::kFailed,
                 "No fresh post-zero raw feedback within " +
                     fmt("%.4g", limits_.position_tolerance) + " rad of zero (last: " + last +
                     "); coordinate state unknown, not retried");
          return {};
        }
        return poll(now, ctx, {});
      }
      case Phase::kMechPos: {
        const auto value = reply(ctx, kParamMechPos);
        if (!value) {
          if (now >= deadline_) {
            finish(ZeroResult::kFailed,
                   "mechPos (0x7019) readback timed out after the zero write; coordinate state "
                   "unknown, not retried");
            return {};
          }
          return poll(now, ctx, now - *read_at_ >= kZeroPollIntervalS ? read(now, kParamMechPos)
                                                                      : std::vector<ZeroStep>{});
        }
        float mech = 0.0f;
        const uint32_t bits = *value;
        std::memcpy(&mech, &bits, sizeof(mech));
        mech_pos_ = mech;
        if (!std::isfinite(mech) || std::abs(mech) > limits_.position_tolerance) {
          finish(ZeroResult::kFailed, fmt("mechPos readback %+.4f rad is not within %.4g rad of "
                                          "zero; not retried",
                                          mech, limits_.position_tolerance));
          return {};
        }
        const std::string reason = stopped(now, ctx, *written_at_);
        if (!reason.empty() || !std::isfinite(ctx.sample->position) ||
            std::abs(ctx.sample->position) > limits_.position_tolerance) {
          finish(ZeroResult::kFailed, "Post-zero raw feedback no longer valid: " +
                                          (reason.empty() ? std::string("position left the zero "
                                                                        "tolerance")
                                                          : reason));
          return {};
        }
        finish(ZeroResult::kCompleted,
               "Zero verified: run_mode " + std::to_string(*run_mode_) +
                   fmt(", raw position %+.4f rad, mechPos %+.4f rad", ctx.sample->position, mech));
        return {};
      }
      case Phase::kDone:
        return {};
    }
    return {};
  }

 private:
  std::string stopped(double now, const ZeroContext& ctx, double after) const {
    if (!ctx.sample || !(ctx.sample->received_at > after) ||
        now - ctx.sample->received_at > limits_.fresh_s) {
      return "no fresh raw type-2 feedback received after the request";
    }
    const auto& s = *ctx.sample;
    if (s.fault_bits) return "raw feedback reports fault bits";
    if (s.mode != 0) return "raw status mode " + std::to_string(s.mode) + " is not 0 (reset/disabled)";
    if (!std::isfinite(s.velocity) || std::abs(s.velocity) > limits_.settled_velocity) {
      return fmt("raw velocity %+.4f rad/s exceeds %.4g", s.velocity, limits_.settled_velocity);
    }
    return "";
  }
  std::optional<uint32_t> reply(const ZeroContext& ctx, uint16_t index) const {
    const auto it = ctx.params.find(index);
    if (it == ctx.params.end() || !read_at_ || it->second.second < *read_at_) return std::nullopt;
    return it->second.first;
  }
  std::vector<ZeroStep> read(double now, uint16_t index) {
    read_at_ = now;
    return {ZeroStep{ZeroAction::kRead, index}};
  }
  // Solicit a status reply with a plain disable of a host-disabled joint.
  std::vector<ZeroStep> poll(double now, const ZeroContext& ctx, std::vector<ZeroStep> steps) {
    if (ctx.host_disabled && now - last_poll_ >= kZeroPollIntervalS) {
      last_poll_ = now;
      steps.push_back(ZeroStep{ZeroAction::kDisable});
    }
    return steps;
  }

  std::string request_id_, joint_;
  ZeroLimits limits_;
  double started_at_;
  double deadline_;
  Phase phase_{Phase::kPrecheck};
  std::optional<double> written_at_, read_at_;
  double last_poll_{-std::numeric_limits<double>::infinity()};
  bool anchored_{false}, abandoned_{false};
  ZeroResult result_{ZeroResult::kPending};
  std::string message_;
  std::optional<int> run_mode_;
  std::optional<float> mech_pos_;
};

}  // namespace robstride
