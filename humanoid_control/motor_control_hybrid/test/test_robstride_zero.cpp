// robstride_zero.hpp: the SET_MECHANICAL_ZERO transaction of robstride_can_node,
// without sockets (C++ twin of test_zero_transaction.py), plus the type-6
// frame and the hardware_verified registry flag.
#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <cstring>

#include "motor_control_hybrid/robstride_registry.hpp"
#include "motor_control_hybrid/robstride_zero.hpp"

using namespace robstride;

namespace {
uint32_t float_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

struct Driver {
  double now{100.0};
  ZeroTransaction txn{"zero-1", "knee", 100.0};
  ZeroContext ctx;
  std::vector<ZeroStep> actions;
  Driver() { ctx.host_disabled = true; }
  void feed(double position = 0.5, double velocity = 0, int mode = 0, int faults = 0,
            double dt = 0.005) {
    now += dt;
    ctx.sample = ZeroSample{position, velocity, mode, faults, now};
  }
  void reply(uint16_t index, uint32_t value, double dt = 0.002) {
    now += dt;
    ctx.params[index] = {value, now};
  }
  std::vector<ZeroStep> step(double dt = 0.001) {
    now += dt;
    auto out = txn.step(now, ctx);
    actions.insert(actions.end(), out.begin(), out.end());
    return out;
  }
  int zeros() const {
    int n = 0;
    for (const auto& a : actions) n += a.action == ZeroAction::kZero;
    return n;
  }
  std::vector<ZeroStep> to_write(uint32_t run_mode = 0) {
    feed();
    auto first = step();
    EXPECT_EQ(first.size(), 1u);
    EXPECT_EQ(first[0].action, ZeroAction::kRead);
    EXPECT_EQ(first[0].index, kParamRunMode);
    reply(kParamRunMode, run_mode);
    return step();
  }
};
}  // namespace

TEST(RobstrideZero, Type6FrameIdentifierAndPayload) {
  const Frame f = set_zero_frame(255, 7);
  EXPECT_EQ(f.id, (6u << 24) | (255u << 8) | 7u);
  const std::array<uint8_t, 8> expected{1, 0, 0, 0, 0, 0, 0, 0};
  EXPECT_EQ(f.data, expected);
}

TEST(RobstrideZero, HappyPathWritesOnceAndVerifiesMechPos) {
  Driver d;
  auto write = d.to_write(0);
  ASSERT_EQ(write.size(), 1u);
  EXPECT_EQ(write[0].action, ZeroAction::kZero);
  EXPECT_TRUE(d.txn.write_sent());
  d.feed(0.0003);
  auto read = d.step();
  ASSERT_EQ(read.size(), 1u);
  EXPECT_EQ(read[0].index, kParamMechPos);
  d.reply(kParamMechPos, float_bits(0.0002f));
  d.step();
  EXPECT_EQ(d.txn.result(), ZeroResult::kCompleted) << d.txn.message();
  EXPECT_EQ(d.zeros(), 1);
}

TEST(RobstrideZero, CspAdmittedPpAndUnknownRejectedWithoutWrite) {
  {
    Driver d;
    EXPECT_EQ(d.to_write(5).at(0).action, ZeroAction::kZero);
  }
  for (const uint32_t mode : {1u, 2u, 3u, 7u, 0xFFu}) {
    Driver d;
    EXPECT_TRUE(d.to_write(mode).empty());
    EXPECT_EQ(d.txn.result(), ZeroResult::kRejected);
    EXPECT_NE(d.txn.message().find("not admitted"), std::string::npos);
    EXPECT_EQ(d.zeros(), 0);
  }
}

TEST(RobstrideZero, RunModeTimeoutRejects) {
  Driver d;
  d.feed();
  d.step();
  for (int i = 0; i < 50; ++i) {
    d.feed(0.5, 0, 0, 0, 0.01);
    d.step();
  }
  EXPECT_EQ(d.txn.result(), ZeroResult::kRejected);
  EXPECT_NE(d.txn.message().find("timed out"), std::string::npos);
  EXPECT_EQ(d.zeros(), 0);
}

TEST(RobstrideZero, PrecheckNeedsDisabledStoppedFaultFreeFreshFeedback) {
  struct Case { int mode; double velocity; int faults; const char* reason; };
  for (const Case c : {Case{2, 0, 0, "status mode 2"}, Case{0, 0.05, 0, "velocity"},
                       Case{0, 0, 4, "fault bits"}}) {
    Driver d;
    for (int i = 0; i < 40; ++i) {
      d.feed(0.5, c.velocity, c.mode, c.faults, 0.01);
      d.step();
    }
    EXPECT_EQ(d.txn.result(), ZeroResult::kRejected);
    EXPECT_NE(d.txn.message().find(c.reason), std::string::npos) << d.txn.message();
    EXPECT_EQ(d.zeros(), 0);
  }
  Driver d;
  d.ctx.host_disabled = false;
  for (int i = 0; i < 40; ++i) {
    d.feed(0.5, 0, 0, 0, 0.01);
    d.step();
  }
  EXPECT_NE(d.txn.message().find("host-disabled"), std::string::npos);
  EXPECT_TRUE(d.actions.empty());  // no status solicitation of a host-enabled joint
}

TEST(RobstrideZero, BlockedBeforeWriteRejectsAfterWriteFails) {
  Driver a;
  a.ctx.blocked = "Safety estop";
  a.step();
  EXPECT_EQ(a.txn.result(), ZeroResult::kRejected);
  Driver b;
  b.to_write();
  b.ctx.blocked = "CAN transport fault";
  b.step();
  EXPECT_EQ(b.txn.result(), ZeroResult::kFailed);
}

TEST(RobstrideZero, VerificationFailuresNeverRewrite) {
  Driver ignored;  // motor did not zero
  ignored.to_write();
  for (int i = 0; i < 80; ++i) {
    ignored.feed(0.5, 0, 0, 0, 0.01);
    ignored.step();
  }
  EXPECT_EQ(ignored.txn.result(), ZeroResult::kFailed);
  EXPECT_EQ(ignored.zeros(), 1);

  Driver mismatch;
  mismatch.to_write();
  mismatch.feed(0.0);
  mismatch.step();
  mismatch.reply(kParamMechPos, float_bits(0.3f));
  mismatch.step();
  EXPECT_EQ(mismatch.txn.result(), ZeroResult::kFailed);
  EXPECT_NE(mismatch.txn.message().find("mechPos readback"), std::string::npos);

  Driver silent;
  silent.to_write();
  silent.feed(0.0);
  silent.step();
  for (int i = 0; i < 40; ++i) {
    silent.feed(0.0, 0, 0, 0, 0.01);
    silent.step();
  }
  EXPECT_EQ(silent.txn.result(), ZeroResult::kFailed);
  EXPECT_NE(silent.txn.message().find("timed out"), std::string::npos);
  EXPECT_EQ(silent.zeros(), 1);
}

TEST(RobstrideZero, ReanchorIsSingleShotPostWriteNearZeroOnly) {
  Driver d;
  EXPECT_FALSE(d.txn.may_reanchor(d.now + 1, 0.0));
  d.to_write();
  const double t = d.now;  // write time
  EXPECT_FALSE(d.txn.may_reanchor(t - 0.001, 0.0));
  EXPECT_FALSE(d.txn.may_reanchor(t + 0.001, 0.5));
  EXPECT_TRUE(d.txn.may_reanchor(t + 0.002, 0.004));
  d.txn.mark_anchored();
  EXPECT_FALSE(d.txn.may_reanchor(t + 0.003, 0.0));
}

TEST(RobstrideZero, AbandonAndIoFailure) {
  Driver d;
  d.feed();
  d.step();
  d.txn.abandon("deadline");
  d.reply(kParamRunMode, 0);
  EXPECT_TRUE(d.step().empty());
  EXPECT_EQ(d.txn.result(), ZeroResult::kRejected);
  Driver e;
  e.to_write();
  e.txn.io_failed("ENOBUFS");
  EXPECT_EQ(e.txn.result(), ZeroResult::kFailed);
}

TEST(RobstrideZero, LimitsValidated) {
  ZeroLimits l;
  l.position_tolerance = 0.5;
  EXPECT_THROW(l.validate(), std::invalid_argument);
}

TEST(RobstrideZero, RegistryHardwareVerifiedFlagIsExplicitTrueOnly) {
  const auto doc = [](const std::string& flag) {
    return YAML::Load("motor_control_node:\n  ros__parameters:\n" + flag +
                      "    motors:\n      a: {motor_id: 1, model: rs-03, can_interface: vcan0}\n");
  };
  EXPECT_TRUE(parse_registry(doc("    hardware_verified: true\n")).hardware_verified);
  EXPECT_FALSE(parse_registry(doc("")).hardware_verified);
  EXPECT_FALSE(parse_registry(doc("    hardware_verified: \"true\"\n")).hardware_verified);
  EXPECT_THROW(parse_registry(doc("    hardware_verified: false\n")), std::invalid_argument);
}
