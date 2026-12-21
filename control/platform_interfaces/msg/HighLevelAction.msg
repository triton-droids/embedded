# Unified high-level command from Generic Layer -> Platform Adapter.
# Source observation or decision time.
std_msgs/Header header
# Absolute ROS expiry time (mirrors MotorCommand.valid_until contract):
# intermediate hops may shorten valid_until, never extend it.
# Zero falls back to the adapter's conservative command timeout.
builtin_interfaces/Time valid_until

# --- Locomotion velocity in body frame (base_footprint / base_link, REP-103) ---
# vx: forward (+X, m/s), vy: lateral left (+Y, m/s), wz: yaw rate (+Z CCW, rad/s)
bool velocity_valid
float32 vx
float32 vy
float32 wz

# --- Gaze / head target ---
bool gaze_valid
platform_interfaces/GazeTarget gaze

# --- Kick request ---
uint8 KICK_NONE=0
uint8 KICK_KICK=1
uint8 KICK_PASS=2
uint8 kick_type

uint8 FOOT_AUTO=0
uint8 FOOT_LEFT=1
uint8 FOOT_RIGHT=2
uint8 kick_foot

# Desired kick direction relative to base_link +X (rad, +CCW) and target ball speed (m/s).
float32 kick_direction_rad
float32 kick_ball_speed_m_s

# --- Mode request (maps to mode_manager / platform SDK ChangeMode & GetUp) ---
uint8 MODE_NONE=0
uint8 MODE_DAMPING=1
uint8 MODE_PREPARE=2
uint8 MODE_STAND=3
uint8 MODE_WALK=4
uint8 MODE_GETUP=5
uint8 MODE_DISABLE=6
uint8 mode_request
