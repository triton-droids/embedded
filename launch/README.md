# Real-Robot Launch Entry Points

Run from the repository root after building and sourcing `install/setup.bash`.

## Recommended: JSON Profile Launcher

All common launch arguments are centralized in [`config/launch_profiles.json`](../config/launch_profiles.json).
Edit that JSON file to adjust defaults instead of passing long CLI argument lists.

| Task | Command |
|---|---|
| List all profiles | `python3 scripts/launch_profile.py --list` |
| Inspect resolved args | `python3 scripts/launch_profile.py --show soccer_real` |
| Print command without running | `python3 scripts/launch_profile.py soccer_dry_run --dry-run` |
| Launch via ROS 2 (default profile) | `ros2 launch launch/run.launch.py` |
| Launch full real-robot soccer stack | `ros2 launch launch/run.launch.py profile:=soccer_real` |
| Launch hardware-free dry-run | `ros2 launch launch/run.launch.py profile:=soccer_dry_run` |
| Launch base control + safety only | `ros2 launch launch/run.launch.py profile:=robot_base` |
| Launch vcan bench verification | `ros2 launch launch/run.launch.py profile:=robot_vcan` |
| Launch standalone VOR head tracker | `ros2 launch launch/run.launch.py profile:=head_tracking` |

### Overriding Args Temporarily

Precedence is **CLI override > `override` JSON > child profile > parent profile (`extends`) > launch file default**:

```bash
# Override via JSON object:
ros2 launch launch/run.launch.py profile:=soccer_dry_run override:='{"avoidance":"off","head_vor_gain":0.0}'

# Or via helper script with key=value:
python3 scripts/launch_profile.py soccer_dry_run avoidance=off head_vor_gain=0.0

# Or point to a custom JSON file:
ros2 launch launch/run.launch.py config:=/path/to/my_profiles.json profile:=soccer_real
```

## Direct Package Launch Entry Points

| Command | Target |
|---|---|
| `ros2 launch launch/run.launch.py profile:=<name>` | **Primary unified entry** (`config/launch_profiles.json`) |
| `ros2 launch humanoid_bringup robot.launch.py` | Base control + safety + head tracking |
| `ros2 launch humanoid_ball_chase ball_chase.launch.py` | Full soccer stack (control + BT + perception + avoidance) |
| `ros2 launch humanoid_vision head_tracking.launch.py` | Standalone head tracker/detector |
| `ros2 launch humanoid_leg_description display.launch.py` | URDF + RViz leg display |

For the Jetson Isaac ROS perception container (`D435 + cuVSLAM + YOLO11n TRT + optional STVL`), run:

```bash
scripts/run_real_perception.sh check
scripts/run_real_perception.sh with_stvl:=true
```
