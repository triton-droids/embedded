#pragma once

#include <memory>
#include <string>

#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/loggers/groot2_publisher.h>

#include "humanoid_task_bt/types.hpp"

namespace humanoid_task_bt
{

class TickStatusTracker;

class SoccerBehaviorTree
{
public:
  SoccerBehaviorTree(const std::string& xml_path,
                     const SoccerBTConfig& cfg = SoccerBTConfig{},
                     bool enable_groot2 = false,
                     unsigned groot2_port = 1667);
  ~SoccerBehaviorTree();

  SoccerBehaviorTree(const SoccerBehaviorTree&) = delete;
  SoccerBehaviorTree& operator=(const SoccerBehaviorTree&) = delete;
  SoccerBehaviorTree(SoccerBehaviorTree&&) = delete;
  SoccerBehaviorTree& operator=(SoccerBehaviorTree&&) = delete;

  static std::unique_ptr<SoccerBehaviorTree> fromXmlText(
      const std::string& xml_text,
      const SoccerBTConfig& cfg = SoccerBTConfig{});

  // Generate <TreeNodesModel> XML manifest for Groot 2 compatibility.
  static std::string nodesModelXml();

  // Tick once with a new read-only Observation snapshot; returns the single-writer Intent.
  Intent tick(const Observation& obs);

  // Read-only JSON snapshot of every tree node (uid, parent, name, registration
  // name, type, status, children) plus obs / memory / intent / key cfg geometry.
  // Pure monitoring: never mutates the tree or the runtime context.
  std::string exportTreeSnapshotJson(double tick_us = 0.0) const;
  // Why the kick branch did not send a kick on the last tick ("" if it did or never ran).
  const std::string& kickBlock() const { return ctx_->kick_block; }

  // Hot-reload the active tree. The candidate is first instantiated into a
  // temporary BT::Tree and checked against the safety invariants (see
  // checkSafetyInvariants). On any failure the active tree_ is left untouched,
  // false is returned and *error_out (if given) holds the diagnostic.
  // On success the old tree is halted and swapped out; RuntimeContext
  // thresholds and kick-lock memory are preserved (the context is shared).
  bool reloadFromXmlText(const std::string& xml_text, std::string* error_out = nullptr);
  bool reloadFromFile(const std::string& xml_path, std::string* error_out = nullptr);

  // Structural safety invariants every reloaded tree must satisfy:
  //  - root node is a ReactiveFallback (re-evaluates safety every tick);
  //  - its first child is a ReactiveSequence named "SafetyBodyGuard" whose
  //    children are exactly IsBodyNotControllable(estop="{estop}",
  //    robot_mode="{robot_mode}") followed by HaltAndClearMemory.
  // Returns an empty string when satisfied, otherwise the violation.
  static std::string checkSafetyInvariants(const BT::Tree& tree);

  // Number of successful hot reloads since construction (0 = initial tree).
  unsigned reloadCount() const { return reload_count_; }

  const RuntimeContext& context() const { return *ctx_; }
  BT::Tree& rawTree() { return tree_; }

private:
  struct FromTextTag {};
  SoccerBehaviorTree(FromTextTag, const std::string& xml_text, const SoccerBTConfig& cfg);

  void syncBlackboardInputs();
  void syncIntentFromBlackboard();

  std::shared_ptr<RuntimeContext> ctx_;
  BT::BehaviorTreeFactory factory_;
  BT::Tree tree_;
  std::unique_ptr<TickStatusTracker> status_tracker_;
  std::unique_ptr<BT::Groot2Publisher> groot2_;
  bool enable_groot2_{false};
  unsigned groot2_port_{1667};
  unsigned reload_count_{0};
};

}  // namespace humanoid_task_bt
