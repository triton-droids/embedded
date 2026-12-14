#include "humanoid_task_bt/soccer_bt.hpp"

#include <cmath>
#include <exception>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

#include <behaviortree_cpp/contrib/json.hpp>
#include <behaviortree_cpp/control_node.h>
#include <behaviortree_cpp/decorator_node.h>
#include <behaviortree_cpp/loggers/abstract_logger.h>
#include <behaviortree_cpp/xml_parsing.h>
#include <unordered_map>

#include "humanoid_task_bt/bt_nodes.hpp"

namespace humanoid_task_bt
{

class TickStatusTracker : public BT::StatusChangeLogger
{
public:
  explicit TickStatusTracker(BT::TreeNode* root)
  : BT::StatusChangeLogger(root)
  {}

  ~TickStatusTracker() override
  {
    unsubscribeFromTreeChanges();
  }

  void beginTick()
  {
    statuses_.clear();
  }

  BT::NodeStatus effectiveStatus(const BT::TreeNode* node) const
  {
    if (node->status() != BT::NodeStatus::IDLE) {
      return node->status();
    }
    const auto it = statuses_.find(node->UID());
    return (it != statuses_.end()) ? it->second : BT::NodeStatus::IDLE;
  }

  void callback(BT::Duration /*timestamp*/, const BT::TreeNode& node,
                BT::NodeStatus /*prev_status*/, BT::NodeStatus status) override
  {
    if (status != BT::NodeStatus::IDLE) {
      statuses_[node.UID()] = status;
    }
  }

  void flush() override {}

private:
  std::unordered_map<uint16_t, BT::NodeStatus> statuses_;
};

namespace
{

const char* nodeTypeLabel(BT::NodeType t)
{
  switch (t) {
    case BT::NodeType::CONTROL: return "Control";
    case BT::NodeType::DECORATOR: return "Decorator";
    case BT::NodeType::CONDITION: return "Condition";
    case BT::NodeType::ACTION: return "Action";
    case BT::NodeType::SUBTREE: return "SubTree";
    default: return "Undefined";
  }
}

const char* nodeStatusLabel(BT::NodeStatus s)
{
  switch (s) {
    case BT::NodeStatus::RUNNING: return "RUNNING";
    case BT::NodeStatus::SUCCESS: return "SUCCESS";
    case BT::NodeStatus::FAILURE: return "FAILURE";
    case BT::NodeStatus::SKIPPED: return "SKIPPED";
    default: return "IDLE";
  }
}

std::vector<const BT::TreeNode*> childrenOf(const BT::TreeNode* node)
{
  std::vector<const BT::TreeNode*> out;
  if (const auto* ctrl = dynamic_cast<const BT::ControlNode*>(node)) {
    for (const auto* c : ctrl->children()) {
      out.push_back(c);
    }
  } else if (const auto* deco = dynamic_cast<const BT::DecoratorNode*>(node)) {
    if (deco->child() != nullptr) {
      out.push_back(deco->child());
    }
  }
  return out;
}

void exportNode(const BT::TreeNode* node, int parent_uid,
                const TickStatusTracker* tracker, nlohmann::json& nodes)
{
  const auto children = childrenOf(node);
  nlohmann::json child_uids = nlohmann::json::array();
  for (const auto* c : children) {
    child_uids.push_back(c->UID());
  }
  nlohmann::json ports = nlohmann::json::object();
  for (const auto& [k, v] : node->config().input_ports) {
    ports[k] = v;
  }
  for (const auto& [k, v] : node->config().output_ports) {
    ports[k] = v;
  }
  const BT::NodeStatus st = tracker ? tracker->effectiveStatus(node) : node->status();
  nodes.push_back({
    {"uid", node->UID()},
    {"parent_uid", parent_uid},
    {"name", node->name()},
    {"registration_name", node->registrationName()},
    {"type", nodeTypeLabel(node->type())},
    {"status", nodeStatusLabel(st)},
    {"children_uids", child_uids},
    {"ports", ports},
  });
  for (const auto* c : children) {
    exportNode(c, static_cast<int>(node->UID()), tracker, nodes);
  }
}

nlohmann::json optPoint(const std::optional<Point2D>& p)
{
  if (!p.has_value()) {
    return nullptr;
  }
  return nlohmann::json{{"x", p->x}, {"y", p->y}};
}

template<typename T>
nlohmann::json optVal(const std::optional<T>& v)
{
  if (!v.has_value()) {
    return nullptr;
  }
  return nlohmann::json(*v);
}

// JSON has no inf/nan: map non-finite values to null explicitly.
nlohmann::json finiteOrNull(double v)
{
  if (!std::isfinite(v)) {
    return nullptr;
  }
  return v;
}

std::string remapOf(const BT::PortsRemapping& ports, const std::string& key)
{
  const auto it = ports.find(key);
  return it == ports.end() ? std::string() : it->second;
}

}  // namespace

SoccerBehaviorTree::SoccerBehaviorTree(const std::string& xml_path,
                                       const SoccerBTConfig& cfg,
                                       bool enable_groot2,
                                       unsigned groot2_port)
: ctx_(std::make_shared<RuntimeContext>()),
  enable_groot2_(enable_groot2),
  groot2_port_(groot2_port)
{
  ctx_->cfg = cfg;
  registerSoccerNodes(factory_, ctx_);
  tree_ = factory_.createTreeFromFile(xml_path);
  status_tracker_ = std::make_unique<TickStatusTracker>(tree_.rootNode());
  if (enable_groot2) {
    groot2_ = std::make_unique<BT::Groot2Publisher>(tree_, groot2_port, "127.0.0.1");
  }
}

SoccerBehaviorTree::~SoccerBehaviorTree() = default;

SoccerBehaviorTree::SoccerBehaviorTree(FromTextTag,
                                       const std::string& xml_text,
                                       const SoccerBTConfig& cfg)
: ctx_(std::make_shared<RuntimeContext>())
{
  ctx_->cfg = cfg;
  registerSoccerNodes(factory_, ctx_);
  tree_ = factory_.createTreeFromText(xml_text);
  status_tracker_ = std::make_unique<TickStatusTracker>(tree_.rootNode());
}

std::unique_ptr<SoccerBehaviorTree> SoccerBehaviorTree::fromXmlText(
    const std::string& xml_text,
    const SoccerBTConfig& cfg)
{
  return std::unique_ptr<SoccerBehaviorTree>(
      new SoccerBehaviorTree(FromTextTag{}, xml_text, cfg));
}

std::string SoccerBehaviorTree::nodesModelXml()
{
  auto ctx = std::make_shared<RuntimeContext>();
  BT::BehaviorTreeFactory factory;
  registerSoccerNodes(factory, ctx);
  return BT::writeTreeNodesModelXML(factory, false);
}

void SoccerBehaviorTree::syncBlackboardInputs()
{
  auto bb = tree_.rootBlackboard();
  const auto& obs = ctx_->obs;

  bb->set("now", obs.now);
  bb->set("estop", obs.estop);
  bb->set("robot_mode", obs.robot_mode);
  bb->set("nav_mode", obs.nav_mode);
  bb->set("walk_kick", obs.walk_kick);
  bb->set("walk_kicks", obs.walk_kicks);

  // Reset single-writer intent keys to safe defaults before ticking.
  bb->set("out_vx", 0.0);
  bb->set("out_vy", 0.0);
  bb->set("out_wz", 0.0);
  bb->set("out_track_ball", false);
  bb->set("out_has_head_yaw", false);
  bb->set("out_head_yaw", 0.0);
  bb->set("out_kick_foot", std::string(""));
  bb->set("high_level", std::string("safety"));
  bb->set("active_node", std::string(""));
}

void SoccerBehaviorTree::syncIntentFromBlackboard()
{
  auto bb = tree_.rootBlackboard();
  Intent out;
  out.vx = bb->get<double>("out_vx");
  out.vy = bb->get<double>("out_vy");
  out.wz = bb->get<double>("out_wz");
  out.head_track_ball = bb->get<bool>("out_track_ball");
  if (bb->get<bool>("out_has_head_yaw")) {
    out.head_yaw_offset_rad = bb->get<double>("out_head_yaw");
  }
  out.kick_foot = bb->get<std::string>("out_kick_foot");
  out.high_level_state = bb->get<std::string>("high_level");
  out.active_node = bb->get<std::string>("active_node");
  ctx_->intent = out;
}

Intent SoccerBehaviorTree::tick(const Observation& obs)
{
  ctx_->obs = obs;
  ctx_->resetIntent();
  syncBlackboardInputs();
  if (status_tracker_) {
    status_tracker_->beginTick();
  }
  tree_.tickOnce();
  syncIntentFromBlackboard();
  return ctx_->intent;
}

std::string SoccerBehaviorTree::exportTreeSnapshotJson(double tick_us) const
{
  nlohmann::json nodes = nlohmann::json::array();
  if (const auto* root = tree_.rootNode()) {
    exportNode(root, -1, status_tracker_.get(), nodes);
  }

  const auto& c = *ctx_;
  const auto& obs = c.obs;
  const auto& in = c.intent;
  const auto& cfg = c.cfg;

  nlohmann::json hyst = nlohmann::json::object();
  for (const auto& [k, v] : c.hysteresis) {
    hyst[k] = v;
  }

  nlohmann::json j;
  j["schema"] = "humanoid_task_bt/tree_snapshot/v1";
  j["tick_us"] = finiteOrNull(tick_us);
  j["reload_count"] = reload_count_;
  j["root_uid"] = nodes.empty() ? nlohmann::json(nullptr) : nodes[0]["uid"];
  j["node_count"] = nodes.size();
  j["nodes"] = std::move(nodes);
  j["obs"] = {
    {"now", obs.now},
    {"estop", obs.estop},
    {"robot_mode", obs.robot_mode},
    {"nav_mode", obs.nav_mode},
    {"ball_state", obs.ball_state},
    {"ball_base_xy", optPoint(obs.ball_base_xy)},
    {"ball_speed", finiteOrNull(obs.ball_speed)},
    {"ball_pos_std", finiteOrNull(obs.ball_pos_std)},
    {"goal_base_xy", optPoint(obs.goal_base_xy)},
    {"robot_field_xy", optPoint(obs.robot_field_xy)},
    {"robot_field_yaw", optVal(obs.robot_field_yaw)},
    {"loc_sigma_xy", finiteOrNull(obs.loc_sigma_xy)},
    {"standing", obs.standing},
    {"walk_kick", obs.walk_kick},
    {"walk_kicks", obs.walk_kicks},
  };
  j["memory"] = {
    {"chosen_foot", c.chosen_foot},
    {"kick_sent_at", optVal(c.kick_sent_at)},
    {"kicks_at_request", c.kicks_at_request},
    {"cooldown_until", optVal(c.cooldown_until)},
    {"standing_since", optVal(c.standing_since)},
    {"last_ball_bearing_rad", finiteOrNull(c.last_ball_bearing_rad)},
    {"orbit_dir", c.orbit_dir},
    {"orbit_target_base_xy", optPoint(c.orbit_target_base_xy)},
    {"active_glance_now", c.active_glance_now},
    {"hysteresis", hyst},
    {"reject_reason", c.reject_reason},
  };
  j["intent"] = {
    {"vx", in.vx},
    {"vy", in.vy},
    {"wz", in.wz},
    {"head_track_ball", in.head_track_ball},
    {"head_yaw_offset_rad", optVal(in.head_yaw_offset_rad)},
    {"kick_foot", in.kick_foot},
    {"high_level_state", in.high_level_state},
    {"active_node", in.active_node},
  };
  j["cfg"] = {
    {"left_foot_y", cfg.left_foot_y},
    {"right_foot_y", cfg.right_foot_y},
    {"kick_target_x", cfg.kick_target_x},
    {"kick_window_x", cfg.kick_window_x},
    {"kick_window_y", cfg.kick_window_y},
    {"kick_enter_m", cfg.kick_enter_m},
    {"kick_exit_m", cfg.kick_exit_m},
    {"dribble_enter_m", cfg.dribble_enter_m},
    {"dribble_exit_m", cfg.dribble_exit_m},
    {"shoot_range_m", cfg.shoot_range_m},
    {"kick_enabled", cfg.kick_enabled},
    {"dribble_enabled", cfg.dribble_enabled},
    {"orbit_enabled", cfg.orbit_enabled},
    {"orbit_radius_m", cfg.orbit_radius_m},
    {"field_guard_enabled", cfg.field_guard_enabled},
    {"field_half_length_m", cfg.field_half_length_m},
    {"field_half_width_m", cfg.field_half_width_m},
    {"field_margin_m", cfg.field_margin_m},
    {"active_glance_enabled", cfg.active_glance_enabled},
  };
  return j.dump();
}

std::string SoccerBehaviorTree::checkSafetyInvariants(const BT::Tree& tree)
{
  const BT::TreeNode* root = tree.rootNode();
  if (root == nullptr) {
    return "tree has no root node";
  }
  if (root->registrationName() != "ReactiveFallback") {
    return "root node must be a ReactiveFallback (got '" + root->registrationName() + "')";
  }
  const auto top = childrenOf(root);
  if (top.empty()) {
    return "root ReactiveFallback has no children";
  }
  const BT::TreeNode* guard = top.front();
  if (guard->registrationName() != "ReactiveSequence" || guard->name() != "SafetyBodyGuard") {
    return "first child of root must be ReactiveSequence name=\"SafetyBodyGuard\" (got " +
           guard->registrationName() + " '" + guard->name() + "')";
  }
  const auto gc = childrenOf(guard);
  if (gc.size() != 2 || gc[0]->registrationName() != "IsBodyNotControllable" ||
      gc[1]->registrationName() != "HaltAndClearMemory") {
    return "SafetyBodyGuard must contain exactly IsBodyNotControllable then HaltAndClearMemory";
  }
  const auto& in_ports = gc[0]->config().input_ports;
  if (remapOf(in_ports, "estop") != "{estop}" ||
      remapOf(in_ports, "robot_mode") != "{robot_mode}") {
    return "IsBodyNotControllable must bind estop=\"{estop}\" robot_mode=\"{robot_mode}\"";
  }
  return {};
}

bool SoccerBehaviorTree::reloadFromXmlText(const std::string& xml_text, std::string* error_out)
{
  auto fail = [error_out](const std::string& msg) {
    if (error_out != nullptr) {
      *error_out = msg;
    }
    return false;
  };

  // 1) Build into a temporary tree. Parse errors / unknown node IDs / bad ports
  //    throw here, before the active tree is touched.
  BT::Tree candidate;
  try {
    candidate = factory_.createTreeFromText(xml_text);
  } catch (const std::exception& e) {
    return fail(std::string("XML rejected: ") + e.what());
  }

  // 2) Safety invariants: the hot path must never be able to remove or
  //    reorder SafetyBodyGuard.
  const std::string violation = checkSafetyInvariants(candidate);
  if (!violation.empty()) {
    return fail("safety invariant violated: " + violation);
  }

  // 3) Commit. Groot2/logger hooks reference the old tree's nodes: drop them first.
  groot2_.reset();
  status_tracker_.reset();
  tree_.haltTree();
  tree_ = std::move(candidate);
  status_tracker_ = std::make_unique<TickStatusTracker>(tree_.rootNode());
  // Volatile per-tick intent is recomputed next tick; kick lock / cooldown /
  // hysteresis memory in ctx_ is intentionally preserved so a reload can never
  // release an in-flight kick lock early.
  ctx_->resetIntent();
  ++reload_count_;

  if (enable_groot2_) {
    try {
      groot2_ = std::make_unique<BT::Groot2Publisher>(tree_, groot2_port_, "127.0.0.1");
    } catch (const std::exception& e) {
      groot2_.reset();
      if (error_out != nullptr) {
        *error_out = std::string("reloaded, but Groot2 publisher restart failed: ") + e.what();
      }
      return true;
    }
  }
  if (error_out != nullptr) {
    error_out->clear();
  }
  return true;
}

bool SoccerBehaviorTree::reloadFromFile(const std::string& xml_path, std::string* error_out)
{
  std::ifstream ifs(xml_path);
  if (!ifs.is_open()) {
    if (error_out != nullptr) {
      *error_out = "cannot open tree XML: " + xml_path;
    }
    return false;
  }
  std::ostringstream buf;
  buf << ifs.rdbuf();
  return reloadFromXmlText(buf.str(), error_out);
}

}  // namespace humanoid_task_bt
