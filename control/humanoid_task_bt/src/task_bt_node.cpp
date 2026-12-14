#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <behaviortree_cpp/contrib/json.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2/exceptions.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "humanoid_task_bt/soccer_bt.hpp"

namespace humanoid_task_bt
{

class TaskBtNode : public rclcpp::Node
{
public:
  TaskBtNode()
  : Node("task_bt_node")
  {
    const std::string share_dir =
        ament_index_cpp::get_package_share_directory("humanoid_task_bt");

    declare_parameter<std::string>("tree_xml", share_dir + "/config/soccer_bt.xml");
    declare_parameter<double>("tick_hz", 20.0);
    declare_parameter<std::string>("base_frame", "base_footprint");
    declare_parameter<double>("ball_status_timeout_s", 1.0);
    declare_parameter<double>("mode_state_timeout_s", 2.0);
    declare_parameter<double>("walk_status_timeout_s", 2.0);
    declare_parameter<bool>("require_mode_manager", false);
    declare_parameter<bool>("enable_groot2", false);
    declare_parameter<int>("groot2_port", 1667);

    // Topic parameters (shadow outputs by default to avoid second-writer conflicts)
    declare_parameter<std::string>("cmd_vel_topic", "/task_bt/cmd_vel");
    declare_parameter<std::string>("head_yaw_topic", "/task_bt/head_yaw_rad");
    declare_parameter<std::string>("mode_request_topic", "/mode_manager/request");
    declare_parameter<std::string>("walk_kick_topic", "/walk/kick");
    declare_parameter<std::string>("status_topic", "/task_bt/state");
    // Read-only monitoring stream for the bt_web_monitor workbench.
    declare_parameter<std::string>("tree_snapshot_topic", "/task_bt/tree_snapshot");
    declare_parameter<bool>("publish_tree_snapshot", true);
    declare_parameter<bool>("publish_mode_requests", false);
    declare_parameter<bool>("publish_walk_kick", false);
    declare_parameter<double>("sim_status_timeout_s", 2.0);
    declare_parameter<bool>("allow_test_override", false);
    declare_parameter<std::string>("test_override_topic", "/task_bt/test_override");

    // Optional static goal parameters (or overridden by /ball_chase/goal)
    declare_parameter<bool>("has_goal", false);
    declare_parameter<std::string>("goal_frame", "world");
    declare_parameter<double>("goal_x_m", 0.35);
    declare_parameter<double>("goal_y_m", 1.8);

    // Behavior Tree thresholds
    SoccerBTConfig cfg;
    cfg.kick_enabled = declare_parameter<bool>("kick_enabled", cfg.kick_enabled);
    cfg.dribble_enabled = declare_parameter<bool>("dribble_enabled", cfg.dribble_enabled);
    cfg.kick_enter_m = declare_parameter<double>("kick_enter_m", cfg.kick_enter_m);
    cfg.kick_exit_m = declare_parameter<double>("kick_exit_m", cfg.kick_exit_m);
    cfg.shoot_range_m = declare_parameter<double>("shoot_range_m", cfg.shoot_range_m);
    cfg.dribble_enter_m = declare_parameter<double>("dribble_enter_m", cfg.dribble_enter_m);
    cfg.dribble_exit_m = declare_parameter<double>("dribble_exit_m", cfg.dribble_exit_m);
    cfg.dribble_speed = declare_parameter<double>("dribble_speed", cfg.dribble_speed);
    cfg.chase_max_speed = declare_parameter<double>("chase_max_speed", cfg.chase_max_speed);
    cfg.search_sweep_s = declare_parameter<double>("search_sweep_s", cfg.search_sweep_s);
    cfg.search_turn_s = declare_parameter<double>("search_turn_s", cfg.search_turn_s);
    cfg.orbit_enabled = declare_parameter<bool>("orbit_enabled", cfg.orbit_enabled);
    cfg.orbit_enter_rad = declare_parameter<double>("orbit_enter_rad", cfg.orbit_enter_rad);
    cfg.orbit_exit_rad = declare_parameter<double>("orbit_exit_rad", cfg.orbit_exit_rad);
    cfg.orbit_radius_m = declare_parameter<double>("orbit_radius_m", cfg.orbit_radius_m);
    cfg.orbit_vy_speed = declare_parameter<double>("orbit_vy_speed", cfg.orbit_vy_speed);
    cfg.field_guard_enabled = declare_parameter<bool>(
        "field_guard_enabled", cfg.field_guard_enabled);
    cfg.field_half_length_m = declare_parameter<double>(
        "field_half_length_m", cfg.field_half_length_m);
    cfg.field_half_width_m = declare_parameter<double>(
        "field_half_width_m", cfg.field_half_width_m);
    cfg.field_margin_m = declare_parameter<double>("field_margin_m", cfg.field_margin_m);
    cfg.active_glance_enabled = declare_parameter<bool>(
        "active_glance_enabled", cfg.active_glance_enabled);
    cfg.glance_sigma_xy_m = declare_parameter<double>(
        "glance_sigma_xy_m", cfg.glance_sigma_xy_m);
    global_pose_timeout_s_ = declare_parameter<double>("global_pose_timeout_s", 2.0);

    base_frame_ = get_parameter("base_frame").as_string();
    ball_timeout_s_ = get_parameter("ball_status_timeout_s").as_double();
    mode_timeout_s_ = get_parameter("mode_state_timeout_s").as_double();
    walk_timeout_s_ = get_parameter("walk_status_timeout_s").as_double();
    require_mode_manager_ = get_parameter("require_mode_manager").as_bool();
    publish_mode_requests_ = get_parameter("publish_mode_requests").as_bool();
    publish_walk_kick_ = get_parameter("publish_walk_kick").as_bool();
    sim_status_timeout_s_ = get_parameter("sim_status_timeout_s").as_double();
    allow_test_override_ = get_parameter("allow_test_override").as_bool();

    cmd_vel_topic_ = get_parameter("cmd_vel_topic").as_string();
    head_yaw_topic_ = get_parameter("head_yaw_topic").as_string();
    mode_request_topic_ = get_parameter("mode_request_topic").as_string();
    walk_kick_topic_ = get_parameter("walk_kick_topic").as_string();
    status_topic_ = get_parameter("status_topic").as_string();
    snapshot_topic_ = get_parameter("tree_snapshot_topic").as_string();

    if (get_parameter("has_goal").as_bool()) {
      geometry_msgs::msg::PointStamped g;
      g.header.frame_id = get_parameter("goal_frame").as_string();
      g.point.x = get_parameter("goal_x_m").as_double();
      g.point.y = get_parameter("goal_y_m").as_double();
      goal_world_ = g;
    }

    const std::string xml_path = get_parameter("tree_xml").as_string();
    tree_xml_path_ = xml_path;
    const bool enable_groot2 = get_parameter("enable_groot2").as_bool();
    const unsigned groot2_port = static_cast<unsigned>(get_parameter("groot2_port").as_int());
    bt_ = std::make_unique<SoccerBehaviorTree>(xml_path, cfg, enable_groot2, groot2_port);
    nodes_model_xml_ = SoccerBehaviorTree::nodesModelXml();
    publish_tree_snapshot_ = get_parameter("publish_tree_snapshot").as_bool();

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    auto latched_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
    estop_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/safety/estop", latched_qos,
        [this](const std_msgs::msg::Bool::SharedPtr msg) {
          estop_ = msg->data;
        });

    mode_sub_ = create_subscription<std_msgs::msg::String>(
        "/mode_manager/state", latched_qos,
        [this](const std_msgs::msg::String::SharedPtr msg) {
          onModeState(msg->data);
        });

    walk_sub_ = create_subscription<std_msgs::msg::String>(
        "/walk/status", 5,
        [this](const std_msgs::msg::String::SharedPtr msg) {
          onWalkStatus(msg->data);
        });

    ball_sub_ = create_subscription<std_msgs::msg::String>(
        "/ball_chase/status", 5,
        [this](const std_msgs::msg::String::SharedPtr msg) {
          onBallStatus(msg->data);
        });

    sim_sub_ = create_subscription<std_msgs::msg::String>(
        "/sim/status", 5,
        [this](const std_msgs::msg::String::SharedPtr msg) {
          onSimStatus(msg->data);
        });

    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "/ball_chase/goal", 2,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
          geometry_msgs::msg::PointStamped g;
          g.header = msg->header;
          g.point = msg->pose.position;
          goal_world_ = g;
        });

    global_pose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/localization/global_pose", 5,
        [this](const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) {
          onGlobalPose(*msg);
        });

    global_status_sub_ = create_subscription<std_msgs::msg::String>(
        "/localization/global_status", 5,
        [this](const std_msgs::msg::String::SharedPtr msg) {
          onGlobalStatus(msg->data);
        });

    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic_, 2);
    head_yaw_pub_ = create_publisher<std_msgs::msg::Float32>(head_yaw_topic_, 2);
    mode_req_pub_ = create_publisher<std_msgs::msg::String>(mode_request_topic_, 2);
    walk_kick_pub_ = create_publisher<std_msgs::msg::String>(walk_kick_topic_, 2);
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, 2);
    snapshot_pub_ = create_publisher<std_msgs::msg::String>(snapshot_topic_, 2);

    if (allow_test_override_) {
      test_override_sub_ = create_subscription<std_msgs::msg::String>(
          get_parameter("test_override_topic").as_string(), 5,
          [this](const std_msgs::msg::String::SharedPtr msg) {
            onTestOverride(msg->data);
          });
    }

    // Task-layer hot reload only: swaps the BT XML after validation inside
    // SoccerBehaviorTree::reloadFromFile (temporary tree + SafetyBodyGuard
    // invariants). It never touches /safety/estop or motor commands.
    reload_srv_ = create_service<std_srvs::srv::Trigger>(
        "/task_bt/reload_tree",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          onReloadTree(*res);
        });

    const double tick_hz = std::max(1.0, get_parameter("tick_hz").as_double());
    timer_ = rclcpp::create_timer(
        this, get_clock(),
        rclcpp::Duration::from_seconds(1.0 / tick_hz),
        [this]() { onTick(); });

    RCLCPP_INFO(get_logger(), "humanoid_task_bt started (xml=%s, %.1f Hz, publish_mode_requests=%s)",
                xml_path.c_str(), tick_hz, publish_mode_requests_ ? "true" : "false");
  }

private:
  double nowSec() const
  {
    return get_clock()->now().seconds();
  }

  void onReloadTree(std_srvs::srv::Trigger::Response& res)
  {
    std::string err;
    bool ok = false;
    unsigned count = 0;
    {
      std::lock_guard<std::mutex> lock(bt_mutex_);
      ok = bt_->reloadFromFile(tree_xml_path_, &err);
      count = bt_->reloadCount();
    }
    res.success = ok;
    if (ok) {
      res.message = "reloaded " + tree_xml_path_ + " (reload_count=" + std::to_string(count) + ")";
      if (!err.empty()) {
        res.message += "; " + err;
      }
      RCLCPP_INFO(get_logger(), "%s", res.message.c_str());
    } else {
      res.message = err.empty() ? std::string("reload failed") : err;
      RCLCPP_WARN(get_logger(), "tree reload rejected, active tree kept: %s",
                  res.message.c_str());
    }
  }

  static nlohmann::json ageOf(const std::optional<double>& last_rx, double now)
  {
    if (!last_rx.has_value()) {
      return nullptr;
    }
    return now - *last_rx;
  }

  void onModeState(const std::string& raw)
  {
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      return;
    }
    if (j.contains("mode") && j["mode"].is_string()) {
      robot_mode_ = j["mode"].get<std::string>();
    }
    if (j.contains("nav") && j["nav"].is_string()) {
      nav_mode_ = j["nav"].get<std::string>();
    }
    last_mode_rx_ = nowSec();
  }

  void onWalkStatus(const std::string& raw)
  {
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      return;
    }
    if (j.contains("standing") && j["standing"].is_boolean()) {
      standing_ = j["standing"].get<bool>();
    }
    if (j.contains("kick") && j["kick"].is_string()) {
      walk_kick_ = j["kick"].get<std::string>();
    } else {
      walk_kick_.clear();
    }
    if (j.contains("kicks") && j["kicks"].is_number_integer()) {
      walk_kicks_ = j["kicks"].get<int>();
    }
    last_walk_rx_ = nowSec();
  }

  void onBallStatus(const std::string& raw)
  {
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      return;
    }
    if (!j.contains("world_model") || !j["world_model"].is_object()) {
      return;
    }
    const auto& wm = j["world_model"];
    if (wm.contains("status") && wm["status"].is_string()) {
      ball_state_ = wm["status"].get<std::string>();
    }
    if (wm.contains("frame_id") && wm["frame_id"].is_string()) {
      ball_frame_ = wm["frame_id"].get<std::string>();
    }
    if (wm.contains("position") && wm["position"].is_array() && wm["position"].size() >= 2 &&
        wm["position"][0].is_number() && wm["position"][1].is_number()) {
      ball_world_xy_ = Point2D{wm["position"][0].get<double>(), wm["position"][1].get<double>()};
    } else {
      ball_world_xy_.reset();
    }
    if (wm.contains("velocity") && wm["velocity"].is_array() && wm["velocity"].size() >= 2 &&
        wm["velocity"][0].is_number() && wm["velocity"][1].is_number()) {
      ball_speed_ = std::hypot(wm["velocity"][0].get<double>(), wm["velocity"][1].get<double>());
    } else {
      ball_speed_ = 0.0;
    }
    if (wm.contains("position_std_m") && wm["position_std_m"].is_number()) {
      ball_pos_std_ = wm["position_std_m"].get<double>();
    } else {
      ball_pos_std_ = std::numeric_limits<double>::infinity();
    }
    last_ball_rx_ = nowSec();
  }

  void onSimStatus(const std::string& raw)
  {
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      return;
    }
    if (j.contains("base_held") && j["base_held"].is_boolean()) {
      sim_base_held_ = j["base_held"].get<bool>();
      last_sim_rx_ = nowSec();
    }
  }

  void onGlobalPose(const geometry_msgs::msg::PoseWithCovarianceStamped& msg)
  {
    const double px = msg.pose.pose.position.x;
    const double py = msg.pose.pose.position.y;
    const auto& q = msg.pose.pose.orientation;
    const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y),
                                  1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    if (std::isfinite(px) && std::isfinite(py) && std::isfinite(yaw)) {
      robot_field_xy_ = Point2D{px, py};
      robot_field_yaw_ = yaw;
      last_global_pose_rx_ = nowSec();
    }
  }

  void onGlobalStatus(const std::string& raw)
  {
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      return;
    }
    if (j.contains("sigma_xy") && j["sigma_xy"].is_number()) {
      loc_sigma_xy_ = j["sigma_xy"].get<double>();
      last_global_status_rx_ = nowSec();
    }
  }

  void onTestOverride(const std::string& raw)
  {
    auto j = nlohmann::json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      return;
    }
    TestOverrideState next;
    next.active = j.value("active", false);
    if (!next.active) {
      test_override_ = TestOverrideState{};
      return;
    }
    next.estop = j.value("estop", false);
    next.robot_mode = j.value("robot_mode", std::string("stand"));
    next.nav_mode = j.value("nav_mode", std::string("navigate"));
    next.ball_state = j.value("ball_state", std::string("lost"));
    if (j.contains("ball_x") && j.contains("ball_y") &&
        j["ball_x"].is_number() && j["ball_y"].is_number()) {
      next.ball_base_xy = Point2D{j["ball_x"].get<double>(), j["ball_y"].get<double>()};
    }
    next.ball_speed = j.value("ball_speed", 0.0);
    next.ball_pos_std = j.contains("ball_pos_std") && j["ball_pos_std"].is_number()
        ? j["ball_pos_std"].get<double>()
        : 0.03;
    next.standing = j.value("standing", true);
    next.walk_kick = j.contains("walk_kick") && j["walk_kick"].is_string()
        ? j["walk_kick"].get<std::string>()
        : std::string("");
    next.walk_kicks = j.value("walk_kicks", 0);
    if (j.contains("goal_x") && j.contains("goal_y") &&
        j["goal_x"].is_number() && j["goal_y"].is_number()) {
      next.goal_base_xy = Point2D{j["goal_x"].get<double>(), j["goal_y"].get<double>()};
    }
    test_override_ = next;
  }

  std::optional<Point2D> transformToBase(const std::string& src_frame, const Point2D& pt)
  {
    if (src_frame.empty() || !pt.isFinite()) {
      return std::nullopt;
    }
    if (src_frame == base_frame_) {
      return pt;
    }
    geometry_msgs::msg::PointStamped in_pt;
    in_pt.header.frame_id = src_frame;
    in_pt.header.stamp = rclcpp::Time(0, 0, get_clock()->get_clock_type());
    in_pt.point.x = pt.x;
    in_pt.point.y = pt.y;
    in_pt.point.z = 0.0;
    try {
      const auto out_pt = tf_buffer_->transform(in_pt, base_frame_, tf2::durationFromSec(0.02));
      return Point2D{out_pt.point.x, out_pt.point.y};
    } catch (const tf2::TransformException&) {
      return std::nullopt;
    }
  }

  void onTick()
  {
    const auto t0 = std::chrono::steady_clock::now();
    const double now = nowSec();

    Observation obs;
    obs.now = now;
    obs.estop = estop_.value_or(false);

    if (last_mode_rx_.has_value() && (now - *last_mode_rx_) <= mode_timeout_s_) {
      obs.robot_mode = robot_mode_;
      obs.nav_mode = nav_mode_;
    } else {
      const bool gantry_held = last_sim_rx_.has_value() &&
          (now - *last_sim_rx_) <= sim_status_timeout_s_ &&
          sim_base_held_.value_or(false);
      obs.robot_mode = require_mode_manager_ ? "boot" : (gantry_held ? "gantry" : "stand");
      obs.nav_mode = "navigate";
    }

    if (last_walk_rx_.has_value() && (now - *last_walk_rx_) <= walk_timeout_s_) {
      obs.standing = standing_;
      obs.walk_kick = walk_kick_;
      obs.walk_kicks = walk_kicks_;
    }

    if (last_ball_rx_.has_value() && (now - *last_ball_rx_) <= ball_timeout_s_ &&
        ball_world_xy_.has_value()) {
      obs.ball_base_xy = transformToBase(ball_frame_, *ball_world_xy_);
      obs.ball_state = obs.ball_base_xy.has_value() ? ball_state_ : "lost";
      obs.ball_speed = ball_speed_;
      obs.ball_pos_std = ball_pos_std_;
    } else {
      obs.ball_state = "lost";
    }

    if (goal_world_.has_value()) {
      obs.goal_base_xy = transformToBase(
          goal_world_->header.frame_id,
          Point2D{goal_world_->point.x, goal_world_->point.y});
    }

    if (last_global_pose_rx_.has_value() &&
        (now - *last_global_pose_rx_) <= global_pose_timeout_s_) {
      obs.robot_field_xy = robot_field_xy_;
      obs.robot_field_yaw = robot_field_yaw_;
    }
    if (last_global_status_rx_.has_value() &&
        (now - *last_global_status_rx_) <= global_pose_timeout_s_) {
      obs.loc_sigma_xy = loc_sigma_xy_;
    }

    if (allow_test_override_ && test_override_.active) {
      // Real latched estop remains fail-closed: override can trigger test estop
      // but never clear a real estop from humanoid_safety.
      obs.estop = obs.estop || test_override_.estop;
      obs.robot_mode = test_override_.robot_mode;
      obs.nav_mode = test_override_.nav_mode;
      obs.ball_state = test_override_.ball_state;
      obs.ball_base_xy = test_override_.ball_base_xy;
      obs.ball_speed = test_override_.ball_speed;
      obs.ball_pos_std = test_override_.ball_pos_std;
      obs.standing = test_override_.standing;
      obs.walk_kick = test_override_.walk_kick;
      obs.walk_kicks = test_override_.walk_kicks;
      if (test_override_.goal_base_xy.has_value()) {
        obs.goal_base_xy = test_override_.goal_base_xy;
      }
    }

    std::unique_lock<std::mutex> bt_lock(bt_mutex_);
    const Intent intent = bt_->tick(obs);
    const auto t1 = std::chrono::steady_clock::now();
    const double tick_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::string snapshot_raw;
    if (publish_tree_snapshot_) {
      snapshot_raw = bt_->exportTreeSnapshotJson(tick_us);
    }
    bt_lock.unlock();

    geometry_msgs::msg::TwistStamped cmd;
    cmd.header.stamp = get_clock()->now();
    cmd.header.frame_id = base_frame_;
    cmd.twist.linear.x = intent.vx;
    cmd.twist.linear.y = intent.vy;
    cmd.twist.angular.z = intent.wz;
    cmd_vel_pub_->publish(cmd);

    if (intent.head_yaw_offset_rad.has_value() && ball_state_ != "tentative") {
      std_msgs::msg::Float32 yaw_msg;
      yaw_msg.data = static_cast<float>(*intent.head_yaw_offset_rad);
      head_yaw_pub_->publish(yaw_msg);
    }

    if (publish_mode_requests_ && !intent.kick_foot.empty()) {
      std_msgs::msg::String req;
      req.data = (intent.kick_foot == "left_foot") ? "kick_left" : "kick_right";
      mode_req_pub_->publish(req);
    } else if (publish_walk_kick_ && !intent.kick_foot.empty()) {
      std_msgs::msg::String kick_msg;
      kick_msg.data = intent.kick_foot;
      walk_kick_pub_->publish(kick_msg);
    }

    nlohmann::json st = {
      {"high_level_state", intent.high_level_state},
      {"active_node", intent.active_node},
      {"vx", intent.vx},
      {"vy", intent.vy},
      {"wz", intent.wz},
      {"head_track_ball", intent.head_track_ball},
      {"kick_foot", intent.kick_foot},
      {"robot_mode", obs.robot_mode},
      {"nav_mode", obs.nav_mode},
      {"ball_state", obs.ball_state},
      {"tick_us", tick_us}
    };
    const nlohmann::json ages = {
      {"mode_age_s", ageOf(last_mode_rx_, now)},
      {"walk_age_s", ageOf(last_walk_rx_, now)},
      {"ball_age_s", ageOf(last_ball_rx_, now)},
      {"mode_timeout_s", mode_timeout_s_},
      {"walk_timeout_s", walk_timeout_s_},
      {"ball_timeout_s", ball_timeout_s_},
      {"estop_received", estop_.has_value()},
    };
    st["ages"] = ages;
    std_msgs::msg::String st_msg;
    st_msg.data = st.dump();
    status_pub_->publish(st_msg);

    if (publish_tree_snapshot_) {
      auto snap = nlohmann::json::parse(snapshot_raw, nullptr, false);
      if (!snap.is_discarded()) {
        snap["stamp"] = now;
        snap["ages"] = ages;
        snap["tree_xml_path"] = tree_xml_path_;
        snap["nodes_model_xml"] = nodes_model_xml_;
        snap["topics"] = {
          {"pub", {
            {"cmd_vel", cmd_vel_topic_},
            {"head_yaw", head_yaw_topic_},
            {"mode_request", mode_request_topic_},
            {"publish_mode_requests", publish_mode_requests_},
            {"walk_kick", walk_kick_topic_},
            {"publish_walk_kick", publish_walk_kick_},
            {"state", status_topic_},
            {"tree_snapshot", snapshot_topic_},
          }},
          {"sub", {
            {"estop", "/safety/estop"},
            {"mode_state", "/mode_manager/state"},
            {"walk_status", "/walk/status"},
            {"ball_status", "/ball_chase/status"},
            {"goal", "/ball_chase/goal"},
          }},
          {"allow_test_override", allow_test_override_},
          {"test_override_active", allow_test_override_ && test_override_.active},
        };
        std_msgs::msg::String snap_msg;
        snap_msg.data = snap.dump();
        snapshot_pub_->publish(snap_msg);
      }
    }
  }

  struct TestOverrideState
  {
    bool active{false};
    bool estop{false};
    std::string robot_mode{"stand"};
    std::string nav_mode{"navigate"};
    std::string ball_state{"lost"};
    std::optional<Point2D> ball_base_xy;
    double ball_speed{0.0};
    double ball_pos_std{0.03};
    bool standing{true};
    std::string walk_kick;
    int walk_kicks{0};
    std::optional<Point2D> goal_base_xy;
  };

  std::string base_frame_{"base_footprint"};
  double ball_timeout_s_{1.0};
  double mode_timeout_s_{2.0};
  double walk_timeout_s_{2.0};
  bool require_mode_manager_{false};
  bool publish_mode_requests_{false};
  bool publish_walk_kick_{false};
  bool publish_tree_snapshot_{true};
  bool allow_test_override_{false};
  double sim_status_timeout_s_{2.0};
  std::string tree_xml_path_;
  std::string nodes_model_xml_;
  std::string cmd_vel_topic_;
  std::string head_yaw_topic_;
  std::string mode_request_topic_;
  std::string walk_kick_topic_;
  std::string status_topic_;
  std::string snapshot_topic_;
  TestOverrideState test_override_;

  std::optional<bool> sim_base_held_;
  std::optional<double> last_sim_rx_;

  std::optional<bool> estop_;
  std::string robot_mode_{"stand"};
  std::string nav_mode_{"navigate"};
  std::optional<double> last_mode_rx_;

  bool standing_{false};
  std::string walk_kick_;
  int walk_kicks_{0};
  std::optional<double> last_walk_rx_;

  std::string ball_state_{"lost"};
  std::string ball_frame_{"odom"};
  std::optional<Point2D> ball_world_xy_;
  double ball_speed_{0.0};
  double ball_pos_std_{std::numeric_limits<double>::infinity()};
  std::optional<double> last_ball_rx_;

  std::optional<geometry_msgs::msg::PointStamped> goal_world_;
  double global_pose_timeout_s_{2.0};
  std::optional<Point2D> robot_field_xy_;
  std::optional<double> robot_field_yaw_;
  std::optional<double> last_global_pose_rx_;
  double loc_sigma_xy_{0.0};
  std::optional<double> last_global_status_rx_;

  std::mutex bt_mutex_;  // guards bt_ against reload vs tick (multi-threaded executors)
  std::unique_ptr<SoccerBehaviorTree> bt_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr mode_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr walk_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr ball_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr global_pose_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr global_status_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sim_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr test_override_sub_;

  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr head_yaw_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr mode_req_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr walk_kick_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr snapshot_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reload_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace humanoid_task_bt

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<humanoid_task_bt::TaskBtNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
