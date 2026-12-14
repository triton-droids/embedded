#pragma once

#include <memory>
#include <string>

#include <behaviortree_cpp/action_node.h>
#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/condition_node.h>

#include "humanoid_task_bt/types.hpp"

namespace humanoid_task_bt
{

// Register all 5-state soccer Condition/Action nodes onto the BT.CPP v4 factory.
void registerSoccerNodes(BT::BehaviorTreeFactory& factory,
                         std::shared_ptr<RuntimeContext> ctx);

// ---- 1. Safety State Nodes ----
class IsBodyNotControllable : public BT::ConditionNode
{
public:
  IsBodyNotControllable(const std::string& name, const BT::NodeConfig& config,
                        std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class HaltAndClearMemory : public BT::SyncActionNode
{
public:
  HaltAndClearMemory(const std::string& name, const BT::NodeConfig& config,
                     std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class IsNavHold : public BT::ConditionNode
{
public:
  IsNavHold(const std::string& name, const BT::NodeConfig& config,
            std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class HoldAndScanFeatures : public BT::SyncActionNode
{
public:
  HoldAndScanFeatures(const std::string& name, const BT::NodeConfig& config,
                      std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class IsNearFieldBoundary : public BT::ConditionNode
{
public:
  IsNearFieldBoundary(const std::string& name, const BT::NodeConfig& config,
                      std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class RecoverInsideField : public BT::SyncActionNode
{
public:
  RecoverInsideField(const std::string& name, const BT::NodeConfig& config,
                     std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

// ---- 2. Kick State Nodes ----
class IsKickInFlightOrCooldown : public BT::ConditionNode
{
public:
  IsKickInFlightOrCooldown(const std::string& name, const BT::NodeConfig& config,
                           std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class HoldZeroForKick : public BT::SyncActionNode
{
public:
  HoldZeroForKick(const std::string& name, const BT::NodeConfig& config,
                  std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class CanAttemptKick : public BT::ConditionNode
{
public:
  CanAttemptKick(const std::string& name, const BT::NodeConfig& config,
                 std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class InKickWindow : public BT::ConditionNode
{
public:
  InKickWindow(const std::string& name, const BT::NodeConfig& config,
               std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class IsGoalAligned : public BT::ConditionNode
{
public:
  IsGoalAligned(const std::string& name, const BT::NodeConfig& config,
                std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class StandingSettled : public BT::ConditionNode
{
public:
  StandingSettled(const std::string& name, const BT::NodeConfig& config,
                  std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class FootBearingOK : public BT::ConditionNode
{
public:
  FootBearingOK(const std::string& name, const BT::NodeConfig& config,
                std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class SendKickRequest : public BT::SyncActionNode
{
public:
  SendKickRequest(const std::string& name, const BT::NodeConfig& config,
                  std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class HoldZeroForSettle : public BT::SyncActionNode
{
public:
  HoldZeroForSettle(const std::string& name, const BT::NodeConfig& config,
                    std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class SlowLineUpApproach : public BT::SyncActionNode
{
public:
  SlowLineUpApproach(const std::string& name, const BT::NodeConfig& config,
                     std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class TurnToLineUpFoot : public BT::SyncActionNode
{
public:
  TurnToLineUpFoot(const std::string& name, const BT::NodeConfig& config,
                   std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class NeedsOrbitBehindBall : public BT::ConditionNode
{
public:
  NeedsOrbitBehindBall(const std::string& name, const BT::NodeConfig& config,
                       std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class OrbitBehindBall : public BT::SyncActionNode
{
public:
  OrbitBehindBall(const std::string& name, const BT::NodeConfig& config,
                  std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

// ---- 3. Dribble State Nodes ----
class CanDribble : public BT::ConditionNode
{
public:
  CanDribble(const std::string& name, const BT::NodeConfig& config,
             std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class DribblePush : public BT::SyncActionNode
{
public:
  DribblePush(const std::string& name, const BT::NodeConfig& config,
              std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

// ---- 4. Chase State Nodes ----
class HasBallTrack : public BT::ConditionNode
{
public:
  HasBallTrack(const std::string& name, const BT::NodeConfig& config,
               std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class AimHeadAtBall : public BT::SyncActionNode
{
public:
  AimHeadAtBall(const std::string& name, const BT::NodeConfig& config,
                std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

class WalkTowardBall : public BT::SyncActionNode
{
public:
  WalkTowardBall(const std::string& name, const BT::NodeConfig& config,
                 std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus tick() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

// ---- 5. Search State Nodes (StatefulActionNode for timed sequence + halt reset) ----
class SweepHeadLastKnown : public BT::StatefulActionNode
{
public:
  SweepHeadLastKnown(const std::string& name, const BT::NodeConfig& config,
                     std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
  double started_at_{0.0};
};

class TurnInPlaceSearch : public BT::StatefulActionNode
{
public:
  TurnInPlaceSearch(const std::string& name, const BT::NodeConfig& config,
                    std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
  double started_at_{0.0};
};

class SearchIdleHold : public BT::StatefulActionNode
{
public:
  SearchIdleHold(const std::string& name, const BT::NodeConfig& config,
                 std::shared_ptr<RuntimeContext> ctx);
  static BT::PortsList providedPorts();
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

private:
  std::shared_ptr<RuntimeContext> ctx_;
};

}  // namespace humanoid_task_bt
