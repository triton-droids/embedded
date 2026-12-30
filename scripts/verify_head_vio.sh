#!/usr/bin/env bash
# Interactive bench verification for D435 + Pico LSM6DSO cuVSLAM VIO (torque OFF).
# Starts robot_state_publisher, pico_head_bridge, and Isaac ROS cuVSLAM (imu_fusion:=true),
# then prints live 1 Hz IMU + VIO position/RPY readouts until Ctrl-C.
#
# Usage:
#   scripts/verify_head_vio.sh
#   IMU_AXES_MAP="[1,0,2]" IMU_AXES_SIGN="[-1.0,1.0,1.0]" scripts/verify_head_vio.sh
set -eo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

source /opt/ros/jazzy/setup.bash
[[ -f "$REPO_DIR/install/setup.bash" ]] && source "$REPO_DIR/install/setup.bash"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$REPO_DIR/config/dds/cyclonedds_local.xml"
export PYTHONPATH="$REPO_DIR/humanoid_universal/bringup/humanoid_bringup:${PYTHONPATH:-}"

PICO_PORT="${PICO_PORT:-}"
if [[ -z "$PICO_PORT" ]]; then
  PICO_PORT="$(ls /dev/serial/by-id/usb-MicroPython_Board* 2>/dev/null | head -n 1 || true)"
fi
PICO_PORT="${PICO_PORT:-/dev/ttyACM0}"
if [[ ! -e "$PICO_PORT" ]]; then
  echo "[ERROR] Pico serial device not found ($PICO_PORT). Check USB connection." >&2
  exit 1
fi

IMU_AXES_MAP="${IMU_AXES_MAP:-[0,1,2]}"
IMU_AXES_SIGN="${IMU_AXES_SIGN:-[1.0,1.0,1.0]}"
CONTAINER_NAME="${ISAAC_CONTAINER_NAME:-humanoid_real_perception}"
LOG_DIR="${LOG_DIR:-/tmp/verify_head_vio_logs}"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR"/*.log

cleanup() {
  echo ""
  echo "[verify_head_vio] Stopping gracefully (SIGINT to D435 container)..."
  docker kill --signal=SIGINT "$CONTAINER_NAME" >/dev/null 2>&1 || true
  sleep 3
  docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
  kill "${PICO_PID:-}" "${RSP_PID:-}" "${JS_PID:-}" 2>/dev/null || true
  wait "${PICO_PID:-}" "${RSP_PID:-}" "${JS_PID:-}" 2>/dev/null || true
  echo "[verify_head_vio] Done. Logs in $LOG_DIR"
}
trap cleanup EXIT INT TERM

echo "[verify_head_vio] Pico: $PICO_PORT | axes_map=$IMU_AXES_MAP | axes_sign=$IMU_AXES_SIGN"
echo "[verify_head_vio] Logs: $LOG_DIR"

# 1) robot_state_publisher (URDF with camera_link & head_imu_link)
python3 - "$REPO_DIR" "$LOG_DIR/rsp_params.yaml" <<'YAML_EOF'
import os, sys, yaml
urdf_path = os.path.join(
    sys.argv[1], "description", "humanoid_leg_description", "urdf",
    "human_offset_corrected_with_head.urdf",
)
with open(urdf_path, "r", encoding="utf-8") as f:
    urdf = f.read()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    yaml.safe_dump({"robot_state_publisher": {"ros__parameters": {"robot_description": urdf}}}, f)
YAML_EOF

ros2 run robot_state_publisher robot_state_publisher \
  --ros-args --params-file "$LOG_DIR/rsp_params.yaml" \
  -r /joint_states:=/head/joint_states \
  > "$LOG_DIR/rsp.log" 2>&1 &
RSP_PID=$!

# 2) Neutral head joint states (20 Hz) for dynamic neck TF
python3 - <<'JS_EOF' > "$LOG_DIR/js.log" 2>&1 &
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
rclpy.init()
n = Node('verify_head_js')
pub = n.create_publisher(JointState, '/head/joint_states', 10)
def tick():
    m = JointState()
    m.header.stamp = n.get_clock().now().to_msg()
    m.name = ['neck_yaw_joint', 'neck_pitch_joint']
    m.position = [0.0, 0.0]
    pub.publish(m)
n.create_timer(0.05, tick)
try:
    rclpy.spin(n)
except KeyboardInterrupt:
    pass
JS_EOF
JS_PID=$!

# 3) pico_head_bridge (read-only IMU, torque OFF)
python3 -m humanoid_bringup.pico_head_bridge \
  --ros-args \
  -p "serial_port:=$PICO_PORT" \
  -p enable_torque:=false \
  -p auto_boot_repl:=true \
  -p "imu_axes_map:=$IMU_AXES_MAP" \
  -p "imu_axes_sign:=$IMU_AXES_SIGN" \
  > "$LOG_DIR/pico.log" 2>&1 &
PICO_PID=$!

sleep 2.0

# 4) Isaac ROS cuVSLAM container with IMU fusion enabled
ISAAC_CONTAINER_NAME="$CONTAINER_NAME" \
  "$REPO_DIR/scripts/run_real_perception.sh" imu_fusion:=true \
  > "$LOG_DIR/cuvslam.log" 2>&1 &

echo "[verify_head_vio] Waiting ~15s for D435 + cuVSLAM to initialize. Press Ctrl-C to stop."
echo "[verify_head_vio] Expected ROS camera_link frame: +X forward, +Y left, +Z up; +yaw=CCW(left), +pitch=nose-down."

# 5) Live 1 Hz terminal readout
python3 - <<'MON_EOF'
import math, time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry

def quat_to_rpy_deg(x, y, z, w):
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)

rclpy.init()
class LiveMon(Node):
    def __init__(self):
        super().__init__('verify_head_vio_monitor')
        self.imu_n = 0
        self.odom_n = 0
        self.last_imu = None
        self.last_odom = None
        self.t_start = time.monotonic()
        self.t_prev = self.t_start
        self.create_subscription(Imu, '/head/imu', self.on_imu, 50)
        self.create_subscription(Odometry, '/visual_slam/tracking/odometry', self.on_odom, 20)
        self.create_timer(1.0, self.report)

    def on_imu(self, m):
        self.imu_n += 1
        self.last_imu = m

    def on_odom(self, m):
        self.odom_n += 1
        self.last_odom = m

    def report(self):
        now = time.monotonic()
        dt = max(1e-3, now - self.t_prev)
        imu_hz = self.imu_n / dt
        odom_hz = self.odom_n / dt
        self.imu_n = 0
        self.odom_n = 0
        self.t_prev = now
        elapsed = now - self.t_start

        if self.last_imu is not None:
            a = self.last_imu.linear_acceleration
            g = self.last_imu.angular_velocity
            imu_str = f"IMU {imu_hz:5.1f}Hz a=({a.x:+5.2f},{a.y:+5.2f},{a.z:+5.2f}) g=({g.x:+5.2f},{g.y:+5.2f},{g.z:+5.2f})"
        else:
            imu_str = "IMU waiting..."

        if self.last_odom is not None:
            p = self.last_odom.pose.pose.position
            q = self.last_odom.pose.pose.orientation
            r, pi, y = quat_to_rpy_deg(q.x, q.y, q.z, q.w)
            vio_str = f"VIO {odom_hz:4.1f}Hz pos=({p.x:+6.3f},{p.y:+6.3f},{p.z:+6.3f})m rpy=({r:+6.1f},{pi:+6.1f},{y:+6.1f})deg"
        else:
            vio_str = "VIO initializing..."

        print(f"[t={elapsed:5.1f}s] {imu_str} | {vio_str}", flush=True)

node = LiveMon()
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
MON_EOF
