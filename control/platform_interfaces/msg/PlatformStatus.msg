# Unified platform health & operating state (Platform Adapter -> Generic Layer).
std_msgs/Header header

# Platform identifier (e.g. "triton", "booster_k1", "booster_t1", "unitree_g1").
string platform_name

# High-level platform operating state.
uint8 STATE_UNKNOWN=0
uint8 STATE_DAMPING=1
uint8 STATE_PREPARE=2
uint8 STATE_STAND=3
uint8 STATE_WALK=4
uint8 STATE_KICK=5
uint8 STATE_FALLING=6
uint8 STATE_FALLEN=7
uint8 STATE_GETUP=8
uint8 STATE_FAULT=9
uint8 STATE_ESTOP=10
uint8 state

# True when the robot is fallen or unable to remain upright.
bool fallen
# True when the platform can currently accept HighLevelAction motion commands.
bool ready_for_commands
# True when hardware or software emergency stop is latched.
bool estop_active

# Battery state: percentage in [0.0, 100.0] (-1.0 if unknown); voltage in V (0.0 if unknown).
float32 battery_percentage
float32 battery_voltage_v

# Optional human-readable fault or status detail (empty when nominal).
string fault_reason
