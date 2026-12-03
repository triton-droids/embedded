// Exercise real control-node callbacks without any CAN or motor backend.
#define MOTOR_CONTROL_HYBRID_NO_MAIN
#include "../src/cpp_control_node.cpp"
#include <gtest/gtest.h>
#include <limits>
#include <thread>

// A narrow test peer keeps production callbacks private while testing their
// state transition and watchdog behavior directly, without timing sleeps.
struct CppControlNodeTestPeer {
  static void publication_failure_checks(CppControlNode& node) {
    observe(node, {"a", "b"});
    command(node, "a", 0.0);
    command(node, "b", 0.0);
    EXPECT_NO_THROW(node.control_loop());
    EXPECT_FALSE(node.has_cmd_);
    EXPECT_TRUE(node.command_times_.empty());
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::FAILED);
    EXPECT_EQ(node.action_status().request_id, "cpp_control_transport_fault");
    command(node, "a", 0.0);  // A fresh upstream target cannot clear the latch.
    EXPECT_FALSE(node.has_cmd_);
    auto estop = std::make_shared<std_msgs::msg::Bool>();
    estop->data = false;
    node.safety_estop_callback(estop);
    EXPECT_NO_THROW(node.control_loop());
    CppControlNode::Action action;
    action.header.stamp = node.now();
    action.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    action.operation = CppControlNode::Action::ENABLE;
    action.joint_name = "*";
    std::string reason;
    EXPECT_FALSE(node.submit_action(action, reason));
  }
  static void observe(CppControlNode& node, const std::vector<std::string>& names) {
    auto msg = std::make_shared<sensor_msgs::msg::JointState>();
    msg->header.stamp = node.now();
    msg->name = names;
    msg->position.assign(names.size(), 0.1);
    msg->velocity.assign(names.size(), 0.0);
    msg->effort.assign(names.size(), 0.0);
    node.state_callback(msg);
  }
  static void home_checks(CppControlNode& node) {
    observe(node, {"a", "b"});
    node.home_lower_ = {-1, -1}; node.home_upper_ = {1, 1};
    node.safety_estop_active_.store(false);
    auto heartbeat = std::make_shared<diagnostic_msgs::msg::DiagnosticArray>();
    heartbeat->header.stamp = node.now();
    diagnostic_msgs::msg::DiagnosticStatus summary;
    summary.name = "humanoid_safety/supervisor"; summary.hardware_id = "humanoid";
    summary.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
    heartbeat->status.push_back(summary); node.supervisor_callback(heartbeat);
    CppControlNode::Action action;
    action.request_id = "home-test"; action.joint_name = "a"; action.operation = CppControlNode::Action::HOME;
    action.header.stamp = node.now();
    action.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    std::string reason;
    node.home_lower_[0] = 0.01;
    EXPECT_FALSE(node.submit_action(action, reason));
    node.home_lower_[0] = -1;
    node.safety_estop_active_.store(true);
    EXPECT_FALSE(node.submit_action(action, reason));
    node.safety_estop_active_.store(false);

    const auto expiry = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    node.enabled_evidence_["a"] = {false, expiry};
    EXPECT_FALSE(node.submit_action(action, reason));
    EXPECT_EQ(reason, "Selected joint must be enabled before Home");
    node.enabled_evidence_["a"] = {true, expiry};
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    EXPECT_TRUE(node.home_active_);
    EXPECT_FALSE(node.action_status().zero_may_have_changed);
    EXPECT_FALSE(node.submit_action(action, reason));
    command(node, "b", 0.0);
    EXPECT_FALSE(node.has_cmd_);  // Competing targets cannot steal Home ownership.
    node.home_tick_ -= std::chrono::milliseconds(20);
    node.step_home(node.latest_state_map_);
    EXPECT_LT(node.home_targets_.at("a"), 0.1);
    EXPECT_GT(node.home_targets_.at("a"), 0.09);  // Bounded target step, no jump to zero.
    EXPECT_LT(node.home_feedforward_velocity_.at("a"), 0.0);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::RESUMING);
    node.home_targets_.at("a") = 0;
    node.latest_state_map_.at("a").pos = 0;
    node.step_home(node.latest_state_map_);
    EXPECT_TRUE(node.home_active_);
    EXPECT_DOUBLE_EQ(node.home_feedforward_velocity_.at("a"), 0.0);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::SETTLING);
    node.home_settle_ -= std::chrono::seconds(1);
    node.step_home(node.latest_state_map_);
    EXPECT_FALSE(node.home_active_);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::COMPLETED);
    EXPECT_FALSE(node.has_cmd_);

    // Negative positions must ramp upward with positive feedforward velocity.
    node.latest_state_map_.at("a").pos = -0.1;
    action.request_id = "home-negative"; action.header.stamp = node.now();
    action.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    node.home_tick_ -= std::chrono::milliseconds(20);
    node.step_home(node.latest_state_map_);
    EXPECT_GT(node.home_targets_.at("a"), -0.1);
    EXPECT_GT(node.home_feedforward_velocity_.at("a"), 0.0);

    CppControlNode::Action recover = action;
    recover.operation = CppControlNode::Action::CANCEL;
    recover.header.stamp = node.now(); recover.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    ASSERT_TRUE(node.submit_action(recover, reason)) << reason;
    EXPECT_FALSE(node.home_active_);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::CANCELLED);
    EXPECT_EQ(node.action_status().message, "Home cancelled; outputs disabled");
    recover.operation = CppControlNode::Action::RESET; recover.header.stamp = node.now();
    recover.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    ASSERT_TRUE(node.submit_action(recover, reason)) << reason;
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::IDLE);
    EXPECT_EQ(node.action_status().message, "Home reset; remain disabled");

    // Optional completion policy keeps only selected joints in zero-gain motion mode.
    node.home_disable_on_complete_ = false;
    node.latest_state_map_.at("a").pos = 0.0;
    action.request_id = "home-stay-enabled"; action.header.stamp = node.now();
    action.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    node.home_targets_.at("a") = 0.0; node.home_settle_ -= std::chrono::seconds(1);
    node.step_home(node.latest_state_map_);
    EXPECT_FALSE(node.home_active_);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::COMPLETED);
    EXPECT_EQ(node.idle_enabled_.count("a"), 1u);
    EXPECT_EQ(node.idle_enabled_.count("b"), 0u);
    node.home_disable_on_complete_ = true;

    action.request_id = "home-fault"; action.header.stamp = node.now();
    action.valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    expire(node, "b"); node.control_loop();
    EXPECT_FALSE(node.home_active_);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::FAILED);
  }
  static void lifecycle_checks(CppControlNode& node) {
    observe(node, {"a", "b"}); node.safety_estop_active_.store(false);
    auto heartbeat = std::make_shared<diagnostic_msgs::msg::DiagnosticArray>(); heartbeat->header.stamp = node.now();
    diagnostic_msgs::msg::DiagnosticStatus summary; summary.name = "humanoid_safety/supervisor";
    summary.hardware_id = "humanoid"; summary.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
    heartbeat->status.push_back(summary); node.supervisor_callback(heartbeat);
    CppControlNode::Action action; action.header.stamp = node.now();
    action.valid_until = node.now() + rclcpp::Duration::from_seconds(0.2);
    action.request_id = "enable-all"; action.joint_name = "*"; action.operation = CppControlNode::Action::ENABLE;
    std::string reason;
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    EXPECT_EQ(node.idle_enabled_.size(), 2u); EXPECT_TRUE(node.lifecycle_active_);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::WAITING_BACKEND);
    auto expiry = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    node.enabled_evidence_["a"] = {true, expiry}; node.enabled_evidence_["b"] = {true, expiry};
    node.lifecycle_step(); EXPECT_FALSE(node.lifecycle_active_);
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::COMPLETED);
    action.header.stamp = node.now(); action.request_id = "disable-a"; action.joint_name = "a";
    action.operation = CppControlNode::Action::DISABLE;
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    EXPECT_EQ(node.idle_enabled_.count("a"), 0u); EXPECT_EQ(node.idle_enabled_.count("b"), 1u);
    node.enabled_evidence_["a"] = {false, expiry}; node.lifecycle_step();
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::COMPLETED);
    node.latest_state_map_.clear(); node.safety_estop_active_.store(true);
    action.header.stamp = node.now(); action.request_id = "disable-offline"; action.joint_name = "*";
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    EXPECT_TRUE(node.idle_enabled_.empty());
    action.operation = CppControlNode::Action::ENABLE; action.request_id = "enable-unsafe";
    EXPECT_FALSE(node.submit_action(action, reason));
    node.lifecycle_deadline_ -= std::chrono::seconds(3); node.lifecycle_step();
    EXPECT_EQ(node.action_status().stage, CppControlNode::ActionStatus::FAILED);
  }
  static bool fresh(const CppControlNode& node) {
    return node.state_is_fresh(node.joint_order_, node.latest_state_map_);
  }
  static void expire(CppControlNode& node, const std::string& name) {
    node.latest_state_map_.at(name).received_at -= std::chrono::seconds(1);
  }
  static void shift_stamp(CppControlNode& node, double delta) {
    for (auto& entry : node.latest_state_map_) entry.second.source_stamp += delta;
  }
  static void zero_stamps(CppControlNode& node) {
    for (auto& entry : node.latest_state_map_) entry.second.source_stamp = 0;
  }
  static void invalidate(CppControlNode& node, int kind) {
    auto msg = std::make_shared<sensor_msgs::msg::JointState>();
    msg->header.stamp = node.now();
    msg->name = {"a", "b"};
    msg->position = {0.0, 0.0};
    msg->velocity = {0.0, 0.0};
    if (kind == 0) msg->velocity.clear();
    if (kind == 1) msg->position[0] = std::numeric_limits<double>::quiet_NaN();
    if (kind == 2) msg->name = {"a", "a"};
    node.state_callback(msg);
  }
  static void check_fault_clears_enable(CppControlNode& node) {
    auto cmd = std::make_shared<motor_control_interfaces::msg::MotorCommand>();
    cmd->header.stamp = node.now();
    cmd->joint_name = {"a", "b"};
    cmd->mode = {motor_control_interfaces::msg::MotorCommand::MODE_ENABLE};
    node.desired_motor_callback(cmd);
    ASSERT_TRUE(node.has_cmd_);
    node.control_loop();  // Expired b must disable and discard this cached enable.
    EXPECT_FALSE(node.has_cmd_);
    EXPECT_TRUE(node.desired_subset_.empty());
  }
  static void command(CppControlNode& node, const std::string& name, double age,
    double remaining = 0.05) {
    auto msg = std::make_shared<motor_control_interfaces::msg::MotorCommand>();
    msg->header.stamp = node.now() - rclcpp::Duration::from_seconds(age);
    msg->valid_until = node.now() + rclcpp::Duration::from_seconds(remaining);
    msg->joint_name = {name};
    msg->mode = {motor_control_interfaces::msg::MotorCommand::MODE_MOTION};
    node.desired_motor_callback(msg);
  }
  static void check_envelope(CppControlNode& node) {
    command(node, "a", 0.01);
    ASSERT_TRUE(node.has_cmd_);
    const auto original = node.command_times_.at("a");
    EXPECT_NEAR(original.source, node.now().seconds() - 0.01, 0.01);
    EXPECT_LT(original.expiry - original.source, 0.07);
    command(node, "b", 0.0);
    EXPECT_EQ(node.command_times_.at("a").deadline, original.deadline);
    // Even with fresh receipt/source traffic on b, expired held a stops output.
    node.command_times_.at("a").deadline -= std::chrono::seconds(1);
    node.control_loop();
    EXPECT_FALSE(node.has_cmd_);
    EXPECT_TRUE(node.command_times_.empty());
  }
  static void check_rejected(CppControlNode& node) {
    command(node, "a", 1.0);
    EXPECT_FALSE(node.has_cmd_);
    command(node, "a", 0.01, -0.001);
    EXPECT_FALSE(node.has_cmd_);
    command(node, "a", -1.0);
    EXPECT_FALSE(node.has_cmd_);
  }

  static void enable_test_actions(CppControlNode& node) {
    node.actions_enabled_ = true; node.operation_limits_.settle_s = .04;
  }
  static void start_zero(CppControlNode& node) {
    observe(node, {"a", "b"});
    CppControlNode::Action action; action.header.stamp = node.now();
    action.request_id = "mock-zero"; action.joint_name = "a";
    action.operation = CppControlNode::Action::SET_MECHANICAL_ZERO;
    std::string reason;
    ASSERT_TRUE(node.submit_action(action, reason)) << reason;
    command(node, "a", 0); EXPECT_FALSE(node.has_cmd_); // Paused targets are discarded.
  }
  static bool backend_ready(CppControlNode& node) {
    return node.backend_client_->service_is_ready() && node.enabled_evidence_.size() == 2;
  }
  static bool zero_failed(CppControlNode& node) {return node.zero_.status().stage == control_core::OperationStage::Failed;}
  static const control_core::OperationStatus& zero_status(CppControlNode& node) {return node.zero_.status();}
  static bool recover(CppControlNode& node, uint8_t operation, std::string& reason) {
    CppControlNode::Action action; action.header.stamp = node.now();
    action.request_id = "mock-zero"; action.joint_name = "a"; action.operation = operation;
    return node.submit_action(action, reason);
  }
  static bool has_cmd(CppControlNode& node) {return node.has_cmd_;}
  static void set_settle(CppControlNode& node, double seconds) {node.operation_limits_.settle_s = seconds;}
  static bool command_cleared(CppControlNode& node) {
    return !node.has_cmd_ && node.desired_subset_.empty() && node.minimum_command_source_ > 0;
  }
  static std::string zero_reason(CppControlNode& node) {return node.zero_.status().message;}
  static void check_default_action_gate(CppControlNode& node) {
    CppControlNode::Action action; action.header.stamp = node.now();
    action.request_id = "default-off"; action.joint_name = "a";
    action.operation = CppControlNode::Action::SET_MECHANICAL_ZERO;
    std::string reason; EXPECT_FALSE(node.submit_action(action, reason));
    EXPECT_NE(reason.find("Hardware Set Zero unavailable"), std::string::npos);
  }

  static void check_supervisor_advisory(CppControlNode& node) {
    observe(node, {"a", "b"});
    command(node, "a", 0.0);
    command(node, "b", 0.0);
    EXPECT_TRUE(node.supervisor_warning_reason().empty()); // Startup grace.
    node.supervisor_started_ -= std::chrono::seconds(4);
    EXPECT_NE(node.supervisor_warning_reason().find("no supervisor"), std::string::npos);
    node.control_loop();
    EXPECT_TRUE(node.has_cmd_);  // Missing supervisor must not disable/freeze commands.

    auto heartbeat = std::make_shared<diagnostic_msgs::msg::DiagnosticArray>();
    heartbeat->header.stamp = node.now();
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = "humanoid_safety/supervisor";
    status.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
    heartbeat->status.push_back(status);
    node.supervisor_callback(heartbeat);
    EXPECT_TRUE(node.supervisor_warning_reason().empty());
    node.supervisor_received_ -= std::chrono::seconds(3);
    EXPECT_NE(node.supervisor_warning_reason().find("expired"), std::string::npos);
    const auto original_receipt = node.supervisor_received_;
    node.supervisor_callback(heartbeat); // Replaying a stamp cannot renew liveness.
    EXPECT_EQ(node.supervisor_received_, original_receipt);
    node.control_loop();
    EXPECT_TRUE(node.has_cmd_);

    heartbeat->header.stamp = node.now();
    heartbeat->status[0].level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
    heartbeat->status[0].message = "test unhealthy";
    node.supervisor_callback(heartbeat);
    EXPECT_NE(node.supervisor_warning_reason().find("test unhealthy"), std::string::npos);
    node.control_loop();
    EXPECT_TRUE(node.has_cmd_);
    // Explicit estop remains independent and authoritative.
    auto estop = std::make_shared<std_msgs::msg::Bool>();
    estop->data = true;
    node.safety_estop_callback(estop);
    node.control_loop();
    EXPECT_FALSE(node.has_cmd_);
  }

  static CppControlNode::SelectSourceService::Response::SharedPtr select_source(CppControlNode& node,
    const std::string& source) {
    auto req = std::make_shared<CppControlNode::SelectSourceService::Request>(); req->source = source;
    auto res = std::make_shared<CppControlNode::SelectSourceService::Response>(); node.select_source(req, res); return res;
  }
  static CppControlNode::DampService::Response::SharedPtr damp(CppControlNode& node, double duration, double kd) {
    auto req = std::make_shared<CppControlNode::DampService::Request>(); req->duration_s = duration; req->kd = kd;
    auto res = std::make_shared<CppControlNode::DampService::Response>(); node.damp(req, res); return res;
  }
  static void source_command(CppControlNode& node, const std::string& source,
    const std::string& name = "a") {
    auto msg = std::make_shared<motor_control_interfaces::msg::MotorCommand>();
    msg->header.stamp = node.now();
    msg->valid_until = node.now() + rclcpp::Duration::from_seconds(0.1);
    msg->joint_name = {name}; msg->mode = {motor_control_interfaces::msg::MotorCommand::MODE_MOTION};
    node.desired_motor_callback_for_source(msg, source);
  }
  static void select_source_checks(CppControlNode& node) {
    observe(node, {"a", "b"}); command(node, "a", 0.0);
    ASSERT_TRUE(node.has_cmd_);
    node.idle_enabled_.insert("b");
    auto selected = select_source(node, "policy");
    ASSERT_TRUE(selected->success); EXPECT_EQ(selected->active_source, "policy");
    EXPECT_EQ(selected->available_sources.size(), 5u);
    EXPECT_FALSE(node.has_cmd_); EXPECT_TRUE(node.desired_subset_.empty());
    EXPECT_EQ(node.idle_enabled_.count("b"), 1u);  // Switching owners must not disable held motors.
    command(node, "a", 0.0); EXPECT_FALSE(node.has_cmd_);  // Legacy path is default-only.
    source_command(node, "walk"); EXPECT_FALSE(node.has_cmd_);
    source_command(node, "policy"); EXPECT_TRUE(node.has_cmd_);
    selected = select_source(node, "none"); ASSERT_TRUE(selected->success);
    source_command(node, "policy"); command(node, "a", 0.0); EXPECT_FALSE(node.has_cmd_);
    auto unknown = select_source(node, "bogus");
    EXPECT_FALSE(unknown->success); EXPECT_EQ(unknown->active_source, "none");
    node.command_publish_fault_ = true;
    auto faulted = select_source(node, "default");
    EXPECT_FALSE(faulted->success); EXPECT_EQ(faulted->active_source, "none");
  }
  static void damp_admission_checks(CppControlNode& node) {
    observe(node, {"a", "b"}); node.safety_estop_active_.store(false);
    EXPECT_FALSE(damp(node, 0.0, 1.0)->accepted);
    EXPECT_FALSE(damp(node, std::numeric_limits<double>::quiet_NaN(), 1.0)->accepted);
    EXPECT_FALSE(damp(node, node.damp_max_duration_s_ + 0.1, 1.0)->accepted);
    EXPECT_FALSE(damp(node, 0.1, std::numeric_limits<double>::quiet_NaN())->accepted);
    EXPECT_FALSE(damp(node, 0.1, 50.1)->accepted);
    command(node, "a", 0.0); node.idle_enabled_.insert("b");
    auto accepted = damp(node, 0.1, 0.0);
    ASSERT_TRUE(accepted->accepted) << accepted->message;
    EXPECT_TRUE(node.damp_active_); EXPECT_DOUBLE_EQ(node.damp_current_kd_, node.damp_kd_);
    EXPECT_TRUE(node.idle_enabled_.empty()); EXPECT_FALSE(node.has_cmd_);
    EXPECT_TRUE(node.desired_subset_.empty()); EXPECT_TRUE(node.command_times_.empty());
  }
  static bool damp_active(const CppControlNode& node) {return node.damp_active_;}
  static void expire_damp(CppControlNode& node) {node.damp_deadline_ = CppControlNode::Steady::now();}
  static void run_loop(CppControlNode& node) {node.control_loop();}
  static void set_estop(CppControlNode& node, bool active) {
    auto msg = std::make_shared<std_msgs::msg::Bool>(); msg->data = active;
    node.safety_estop_callback(msg);
  }

};

class CppStateWatchdogTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    const char* argv[] = {"watchdog_test", "--ros-args", "-p", "joint_names:=[a,b]"};
    rclcpp::init(4, argv);
  }
  static void TearDownTestSuite() {rclcpp::shutdown();}
};

class FailingPublisherNode : public CppControlNode {
public:
  int failures_remaining = 2;
  std::vector<motor_control_interfaces::msg::MotorCommand> attempts;
protected:
  void write_motor_command(const motor_control_interfaces::msg::MotorCommand& msg) override {
    attempts.push_back(msg);
    if (failures_remaining-- > 0) {
      RCL_SET_ERROR_MSG("injected DDS publication failure");
      rclcpp::exceptions::throw_from_rcl_error(RCL_RET_ERROR, "publish failed");
    }
  }
};

TEST_F(CppStateWatchdogTest, PublishFailureLatchesAndRetriesDisableWithoutReplayingMotion) {
  FailingPublisherNode node;
  CppControlNodeTestPeer::publication_failure_checks(node);
  ASSERT_GE(node.attempts.size(), 3u);
  for (size_t i=1; i<node.attempts.size(); ++i) {
    ASSERT_FALSE(node.attempts[i].mode.empty());
    for (auto mode : node.attempts[i].mode)
      EXPECT_EQ(mode, motor_control_interfaces::msg::MotorCommand::MODE_DISABLE);
  }
}

TEST_F(CppStateWatchdogTest, PartialFirstFrameDoesNotShrinkExpectedRobot) {
  CppControlNode node;
  CppControlNodeTestPeer::observe(node, {"a"});
  EXPECT_FALSE(CppControlNodeTestPeer::fresh(node));
  CppControlNodeTestPeer::observe(node, {"b"});
  EXPECT_TRUE(CppControlNodeTestPeer::fresh(node));
}

TEST_F(CppStateWatchdogTest, OtherJointTrafficDoesNotRenewExpiredJoint) {
  CppControlNode node;
  CppControlNodeTestPeer::observe(node, {"a", "b"});
  CppControlNodeTestPeer::expire(node, "b");
  CppControlNodeTestPeer::observe(node, {"a"});
  EXPECT_FALSE(CppControlNodeTestPeer::fresh(node));
  CppControlNodeTestPeer::check_fault_clears_enable(node);
  CppControlNodeTestPeer::observe(node, {"b"});
  EXPECT_TRUE(CppControlNodeTestPeer::fresh(node));
}

TEST_F(CppStateWatchdogTest, RejectsStaleFutureAndZeroSourceStamps) {
  CppControlNode node;
  for (double delta : {-1.0, 1.0}) {
    CppControlNodeTestPeer::observe(node, {"a", "b"});
    CppControlNodeTestPeer::shift_stamp(node, delta);
    EXPECT_FALSE(CppControlNodeTestPeer::fresh(node));
  }
  CppControlNodeTestPeer::zero_stamps(node);
  EXPECT_FALSE(CppControlNodeTestPeer::fresh(node));
}

TEST_F(CppStateWatchdogTest, MalformedFramesInvalidateCachedState) {
  CppControlNode node;
  for (int kind = 0; kind < 3; ++kind) {
    CppControlNodeTestPeer::observe(node, {"a", "b"});
    ASSERT_TRUE(CppControlNodeTestPeer::fresh(node));
    CppControlNodeTestPeer::invalidate(node, kind);
    EXPECT_FALSE(CppControlNodeTestPeer::fresh(node));
  }
}

TEST_F(CppStateWatchdogTest, HeldCommandsRetainTheirOwnDeadline) {
  CppControlNode node;
  CppControlNodeTestPeer::observe(node, {"a", "b"});
  CppControlNodeTestPeer::check_envelope(node);
}

TEST_F(CppStateWatchdogTest, RejectsExpiredSourceAndExplicitExpiry) {
  CppControlNode node;
  CppControlNodeTestPeer::check_rejected(node);
}

TEST_F(CppStateWatchdogTest, SupervisorFailureIsWarningOnlyAndEstopStillStops) {
  CppControlNode node;
  CppControlNodeTestPeer::check_supervisor_advisory(node);
}

// These are test doubles only; production still registers zero SafetyFeatures.
class FailingAdvisoryFeature : public control_core::SafetyFeature {
public:
  explicit FailingAdvisoryFeature(bool throws = false) : throws_(throws) {}
  bool check(const control_core::State&, std::string* reason) override {
    if (throws_) throw std::runtime_error("test exception");
    *reason = "test check failure";
    return false;
  }
private:
  bool throws_;
};

TEST(ControlCoreAdvisoryTest, FailedFeaturesDoNotFreezeOrReplaceDesiredAction) {
  control_core::Controller core;
  core.configure({"a"});
  control_core::Command command;
  command.mode = control_core::Mode::Motion;
  command.position = 0.1;
  auto first = core.step({}, {{"a", command}}, .02);
  ASSERT_TRUE(first.warnings.empty()); // No features registered by default.
  core.add_safety(std::make_shared<FailingAdvisoryFeature>());
  command.position = 0.2;
  auto failed = core.step({}, {{"a", command}}, .02);
  ASSERT_EQ(failed.warnings.size(), 1u);
  EXPECT_EQ(failed.warnings[0], "test check failure");
  EXPECT_DOUBLE_EQ(failed.commands[0].position, 0.2);
  core.add_safety(std::make_shared<FailingAdvisoryFeature>(true));
  command.position = 0.3;
  auto throwing = core.step({}, {{"a", command}}, .02);
  ASSERT_EQ(throwing.warnings.size(), 2u);
  EXPECT_NE(throwing.warnings[1].find("test exception"), std::string::npos);
  EXPECT_DOUBLE_EQ(throwing.commands[0].position, 0.3);
}

TEST_F(CppStateWatchdogTest, AbstractActionsDefaultOff) {
  CppControlNode node; CppControlNodeTestPeer::check_default_action_gate(node);
}

TEST_F(CppStateWatchdogTest, AsyncMockBackendRejectionKeepsCorePaused) {
  auto node = std::make_shared<CppControlNode>();
  auto backend = std::make_shared<rclcpp::Node>("mock_zero_backend");
  using Service = motor_control_interfaces::srv::ExecuteMotorOperation;
  size_t calls = 0;
  auto service = backend->create_service<Service>("/motor_backend/execute_operation",
    [&calls](const Service::Request::SharedPtr req, Service::Response::SharedPtr res) {
      ++calls; res->request_id = req->request_id; res->accepted = false;
      res->state = Service::Response::REJECTED; res->message = "mock unsupported profile";
    });
  using Feedback = motor_control_interfaces::srv::GetMotorFeedback;
  auto feedback_service = backend->create_service<Feedback>("/motor_backend/get_feedback",
    [clock = backend->get_clock()](const Feedback::Request::SharedPtr req, Feedback::Response::SharedPtr res) {
      res->success = true; res->feedback.joint_name = req->joint_name;
      res->feedback.available = res->feedback.fresh = true;
      res->feedback.stamp = clock->now(); res->feedback.age_s = 0;
      res->feedback.status_mode = req->joint_name == "a" ? 2 : 0;
    });
  CppControlNodeTestPeer::enable_test_actions(*node);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node); executor.add_node(backend);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!CppControlNodeTestPeer::backend_ready(*node) && std::chrono::steady_clock::now() < deadline) {
    executor.spin_some(); std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(CppControlNodeTestPeer::backend_ready(*node));
  CppControlNodeTestPeer::start_zero(*node);
  while (!CppControlNodeTestPeer::zero_failed(*node) && std::chrono::steady_clock::now() < deadline) {
    CppControlNodeTestPeer::observe(*node, {"a", "b"});
    executor.spin_some(); std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(CppControlNodeTestPeer::zero_failed(*node)); EXPECT_EQ(calls, 1u);
  EXPECT_NE(CppControlNodeTestPeer::zero_reason(*node).find("mock unsupported profile"), std::string::npos);
  executor.remove_node(node); executor.remove_node(backend);
}

namespace {
// Real (non-simulation) backend double: replies `state` to the zero request and
// serves raw feedback at raw zero, disabled, stopped and freshly stamped.
struct MockRealBackend {
  using Service = motor_control_interfaces::srv::ExecuteMotorOperation;
  using Feedback = motor_control_interfaces::srv::GetMotorFeedback;
  rclcpp::Node::SharedPtr node;
  rclcpp::Service<Service>::SharedPtr zero;
  rclcpp::Service<Feedback>::SharedPtr feedback;
  size_t calls{0};
  double raw_position{0.0};
  explicit MockRealBackend(uint8_t state) : node(std::make_shared<rclcpp::Node>("mock_real_backend")) {
    zero = node->create_service<Service>("/motor_backend/execute_operation",
      [this, state](const Service::Request::SharedPtr req, Service::Response::SharedPtr res) {
        ++calls; res->request_id = req->request_id; res->accepted = true; res->state = state;
        res->message = state == Service::Response::COMPLETED ? "mock verified" : "mock mechPos mismatch";
      });
    feedback = node->create_service<Feedback>("/motor_backend/get_feedback",
      [this](const Feedback::Request::SharedPtr req, Feedback::Response::SharedPtr res) {
        res->success = true; res->feedback.joint_name = req->joint_name;
        res->feedback.available = res->feedback.fresh = true;
        res->feedback.stamp = node->get_clock()->now(); res->feedback.age_s = 0;
        res->feedback.status_mode = 0; res->feedback.position_rad = raw_position;
      });
  }
};

template <typename Predicate>
bool spin_until(rclcpp::executors::SingleThreadedExecutor& executor, CppControlNode& node,
                Predicate done, double seconds = 3.0) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
  while (!done() && std::chrono::steady_clock::now() < deadline) {
    CppControlNodeTestPeer::observe(node, {"a", "b"});
    executor.spin_some(); std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return done();
}
}  // namespace

TEST_F(CppStateWatchdogTest, RealBackendCompletedZeroRebindsOnlyOnPostReplyRawEvidence) {
  auto node = std::make_shared<CppControlNode>();
  MockRealBackend backend(MockRealBackend::Service::Response::COMPLETED);
  backend.raw_position = 0.05;  // not at zero yet: rebind must wait
  CppControlNodeTestPeer::enable_test_actions(*node);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node); executor.add_node(backend.node);
  ASSERT_TRUE(spin_until(executor, *node, [&] {return CppControlNodeTestPeer::backend_ready(*node);}));
  CppControlNodeTestPeer::start_zero(*node);
  using Stage = control_core::OperationStage;
  ASSERT_TRUE(spin_until(executor, *node, [&] {
    return CppControlNodeTestPeer::zero_status(*node).stage == Stage::WaitingRebind;}));
  EXPECT_EQ(backend.calls, 1u);
  EXPECT_FALSE(spin_until(executor, *node, [&] {
    return CppControlNodeTestPeer::zero_status(*node).stage == Stage::Completed;}, 0.3));
  EXPECT_TRUE(CppControlNodeTestPeer::zero_status(*node).zero_may_have_changed);
  backend.raw_position = 0.0004;
  ASSERT_TRUE(spin_until(executor, *node, [&] {
    return CppControlNodeTestPeer::zero_status(*node).stage == Stage::Completed;}))
    << CppControlNodeTestPeer::zero_reason(*node);
  const auto& status = CppControlNodeTestPeer::zero_status(*node);
  EXPECT_EQ(status.calibration_epoch, 1u);
  EXPECT_FALSE(status.zero_may_have_changed);
  EXPECT_EQ(backend.calls, 1u);  // never re-sent
  EXPECT_TRUE(CppControlNodeTestPeer::command_cleared(*node));
  CppControlNodeTestPeer::command(*node, "a", 0.3);  // a pre-zero (old-coordinate) target
  EXPECT_FALSE(CppControlNodeTestPeer::has_cmd(*node));
  executor.remove_node(node); executor.remove_node(backend.node);
}

TEST_F(CppStateWatchdogTest, RealBackendFailedZeroKeepsUnknownOutcomeLatched) {
  auto node = std::make_shared<CppControlNode>();
  MockRealBackend backend(MockRealBackend::Service::Response::FAILED);
  CppControlNodeTestPeer::enable_test_actions(*node);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node); executor.add_node(backend.node);
  ASSERT_TRUE(spin_until(executor, *node, [&] {return CppControlNodeTestPeer::backend_ready(*node);}));
  CppControlNodeTestPeer::start_zero(*node);
  ASSERT_TRUE(spin_until(executor, *node, [&] {return CppControlNodeTestPeer::zero_failed(*node);}));
  const auto& status = CppControlNodeTestPeer::zero_status(*node);
  EXPECT_TRUE(status.zero_may_have_changed);
  EXPECT_NE(status.message.find("mock mechPos mismatch"), std::string::npos);
  EXPECT_EQ(status.calibration_epoch, 0u);
  std::string reason;
  EXPECT_FALSE(CppControlNodeTestPeer::recover(*node, motor_control_interfaces::msg::AbstractCommand::RESET, reason));
  EXPECT_NE(reason.find("reconciliation"), std::string::npos) << reason;
  EXPECT_EQ(backend.calls, 1u);
  executor.remove_node(node); executor.remove_node(backend.node);
}

TEST_F(CppStateWatchdogTest, CancelThenResetRecoversBeforeBackendWrite) {
  auto node = std::make_shared<CppControlNode>();
  MockRealBackend backend(MockRealBackend::Service::Response::COMPLETED);
  CppControlNodeTestPeer::enable_test_actions(*node);
  CppControlNodeTestPeer::set_settle(*node, 5.0);  // stays in Settling: nothing sent to the backend
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node); executor.add_node(backend.node);
  ASSERT_TRUE(spin_until(executor, *node, [&] {return CppControlNodeTestPeer::backend_ready(*node);}));
  CppControlNodeTestPeer::start_zero(*node);
  spin_until(executor, *node, [] {return false;}, 0.1);
  std::string reason;
  ASSERT_TRUE(CppControlNodeTestPeer::recover(*node, motor_control_interfaces::msg::AbstractCommand::CANCEL, reason)) << reason;
  EXPECT_EQ(CppControlNodeTestPeer::zero_status(*node).stage, control_core::OperationStage::Cancelled);
  EXPECT_FALSE(CppControlNodeTestPeer::zero_status(*node).zero_may_have_changed);
  ASSERT_TRUE(CppControlNodeTestPeer::recover(*node, motor_control_interfaces::msg::AbstractCommand::RESET, reason)) << reason;
  EXPECT_EQ(CppControlNodeTestPeer::zero_status(*node).stage, control_core::OperationStage::Idle);
  EXPECT_EQ(backend.calls, 0u);
  executor.remove_node(node); executor.remove_node(backend.node);
}

TEST_F(CppStateWatchdogTest, HomeUsesCurrentZeroAndHonorsOwnershipLimitsAndWatchdog) {
  auto node = std::make_shared<CppControlNode>();
  CppControlNodeTestPeer::home_checks(*node);
}

TEST_F(CppStateWatchdogTest, LifecycleVerifiesFeedbackAndDisableWorksOffline) {
  auto node = std::make_shared<CppControlNode>();
  CppControlNodeTestPeer::lifecycle_checks(*node);
}


class RecordingPublisherNode : public CppControlNode {
public:
  std::vector<motor_control_interfaces::msg::MotorCommand> attempts;
protected:
  void write_motor_command(const motor_control_interfaces::msg::MotorCommand& msg) override {
    attempts.push_back(msg);
  }
};

TEST_F(CppStateWatchdogTest, SelectSourceFiltersInputsAndPreservesIdleEnable) {
  CppControlNode node;
  CppControlNodeTestPeer::select_source_checks(node);
}

TEST_F(CppStateWatchdogTest, DampValidatesRequestsPublishesDampingAndDisablesAtDeadline) {
  RecordingPublisherNode node;
  CppControlNodeTestPeer::damp_admission_checks(node);
  CppControlNodeTestPeer::run_loop(node);
  ASSERT_FALSE(node.attempts.empty());
  const auto& damping = node.attempts.back();
  EXPECT_EQ(damping.mode.size(), 2u);
  EXPECT_TRUE(std::all_of(damping.mode.begin(), damping.mode.end(), [](uint8_t mode) {
    return mode == motor_control_interfaces::msg::MotorCommand::MODE_MOTION;
  }));
  EXPECT_EQ(damping.kp, std::vector<double>({0.0, 0.0}));
  EXPECT_EQ(damping.kd, std::vector<double>({2.0, 2.0}));
  CppControlNodeTestPeer::expire_damp(node); CppControlNodeTestPeer::run_loop(node);
  EXPECT_FALSE(CppControlNodeTestPeer::damp_active(node));
  ASSERT_FALSE(node.attempts.back().mode.empty());
  EXPECT_EQ(node.attempts.back().mode[0], motor_control_interfaces::msg::MotorCommand::MODE_DISABLE);
}

TEST_F(CppStateWatchdogTest, DampYieldsImmediatelyToEstopAndStaleFeedback) {
  RecordingPublisherNode node;
  CppControlNodeTestPeer::damp_admission_checks(node);
  CppControlNodeTestPeer::set_estop(node, true); CppControlNodeTestPeer::run_loop(node);
  EXPECT_FALSE(CppControlNodeTestPeer::damp_active(node));
  ASSERT_FALSE(node.attempts.empty());
  EXPECT_EQ(node.attempts.back().mode[0], motor_control_interfaces::msg::MotorCommand::MODE_DISABLE);

  CppControlNodeTestPeer::set_estop(node, false);
  CppControlNodeTestPeer::observe(node, {"a", "b"});
  ASSERT_TRUE(CppControlNodeTestPeer::damp(node, 0.1, 3.0)->accepted);
  CppControlNodeTestPeer::expire(node, "a"); CppControlNodeTestPeer::run_loop(node);
  EXPECT_FALSE(CppControlNodeTestPeer::damp_active(node));
  EXPECT_EQ(node.attempts.back().mode[0], motor_control_interfaces::msg::MotorCommand::MODE_DISABLE);
}
