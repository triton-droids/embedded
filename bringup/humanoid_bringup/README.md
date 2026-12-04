# humanoid_bringup

Real-robot launch package for the CAN backend, `cpp_control_node`, tracking
policy, mode manager, deterministic safety supervisor and optional head stack.

The default launch never enables motors. The tracked motor registry remains
`hardware_verified: false`; commissioning must provide a separately verified
registry. `cpp_control_node` remains the only motor-command writer, policy
commands retain their bounded lifetime, and the safety supervisor keeps all
freshness timeouts active.

```bash
ros2 launch humanoid_bringup robot.launch.py --show-args
ros2 launch humanoid_bringup robot.launch.py can_backend:=none mode_manager:=true
```

Use `can_backend:=none` whenever a CAN backend is already running. With the
mode manager enabled, call `/mode_manager/release` only after the robot is
physically supported and the operator has completed the bringup checklist.

`policy_wait_for_release:=auto` waits for the retained `/mode_manager/state`
`stand` state only when `mode_manager:=true` and the tuned PD profile is
selected. It resolves false when the mode manager is not started.
