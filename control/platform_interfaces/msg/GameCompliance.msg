# ROS time deadline. Downstream consumers may only shorten it.
std_msgs/Header header
builtin_interfaces/Time valid_until
bool gc_connected

uint8 STATE_INITIAL=0
uint8 STATE_READY=1
uint8 STATE_SET=2
uint8 STATE_PLAYING=3
uint8 STATE_FINISHED=4
uint8 STATE_UNKNOWN=255
uint8 game_state

uint8 PHASE_NORMAL=0
uint8 PHASE_PENALTY_SHOOT_OUT=1
uint8 PHASE_EXTRA_TIME=2
uint8 PHASE_TIMEOUT=3
uint8 game_phase

uint8 SET_PLAY_NONE=0
uint8 SET_PLAY_DIRECT_FREE_KICK=1
uint8 SET_PLAY_INDIRECT_FREE_KICK=2
uint8 SET_PLAY_PENALTY_KICK=3
uint8 SET_PLAY_THROW_IN=4
uint8 SET_PLAY_GOAL_KICK=5
uint8 SET_PLAY_CORNER_KICK=6
uint8 set_play
bool stopped
bool penalized
uint8 penalty_code
uint8 secs_till_unpenalised
bool kicking_team_known
bool our_kick
int16 secs_remaining
int16 secondary_time
bool is_goalkeeper
uint16 message_budget

uint8 PLAY_MODE_STANDBY=0
uint8 PLAY_MODE_READY_POSITIONING=1
uint8 PLAY_MODE_SET_HOLD=2
uint8 PLAY_MODE_PLAYING=3
uint8 PLAY_MODE_DEFEND_KICKOFF=4
uint8 PLAY_MODE_DEFEND_SETPLAY=5
uint8 PLAY_MODE_TAKE_SETPLAY=6
uint8 PLAY_MODE_PENALIZED=7
uint8 PLAY_MODE_STOPPED=8
uint8 PLAY_MODE_FINISHED=9
uint8 PLAY_MODE_PENALTY_SHOOTOUT=10
uint8 play_mode
bool motion_allowed
bool head_allowed
bool kick_allowed
bool getup_allowed
bool allow_team_tx
float32 ball_standoff_radius_m
bool center_circle_forbidden

uint8 LOC_RESET_NONE=0
uint8 LOC_RESET_INITIAL=1
uint8 LOC_RESET_PENALTY_REENTRY=2
uint8 loc_reset_event
