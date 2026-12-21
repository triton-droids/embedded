# Platform-independent head/gaze target (Generic Layer -> Platform Adapter).
# Source observation or generation time.
std_msgs/Header header
# Absolute ROS expiry time (matches cpp_control_node valid_until contract).
# Zero means fall back to receiver default timeout.
builtin_interfaces/Time valid_until

uint8 MODE_NONE=0
uint8 MODE_ANGLES=1
uint8 MODE_POINT_3D=2
uint8 mode

# Used when mode == MODE_ANGLES (radians, relative to base_link REP-103 frame):
#   gaze_yaw_rad:   +Z CCW (+ left, - right)
#   gaze_pitch_rad: +Y right-hand rule (+ look down, - look up)
float32 gaze_yaw_rad
float32 gaze_pitch_rad

# Optional angular speed caps in rad/s (0.0 uses platform_caps.yaml default).
float32 max_yaw_speed_rad_s
float32 max_pitch_speed_rad_s

# Used when mode == MODE_POINT_3D (meters in target_point.header.frame_id, typically "odom").
geometry_msgs/PointStamped target_point
