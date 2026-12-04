#!/usr/bin/env bash
# Round 3 on the Jetson: system xacro / python3-can, the policy command lifetime counted
# from publication (output_lifetime_s) and the launch's own realtime:=true option.
#   evaluation/bt_jetson/run_round3.sh [sim] [real] [trials]   (default: all three)
#
#   sim     MuJoCo, simulated time: shoot / clean / hard scenes, 600 s wall each
#   real    robot role on vcan + camera replay: kick 420 s, shoot 420 s, endurance 900 s
#   trials  75 s start-up trials, 10 with the default scheduling and 10 with RT=1
#   lt15    10 more start-up trials with policy_output_lifetime_s:=0.15
#   probe   20 trials with the idle-feedback-probe CAN backend (set REALPORT_WS)
#   probe200  10 trials, 0.1 s lifetime, probe at 200 Hz (set REALPORT_WS)
#   lock    30 trials with the policy phase-locked to /joint_states
#   dpoll   30 trials with the CAN backend that also polls disabled motors (REALPORT_WS)
#   matrix  default / CPU_PIN / RT / CPU_PIN+RT: a 300 s run and 10 start-up trials each
#           (MATRIX_CFGS="base pin rt pinrt", MATRIX_PREFIX=r17, MATRIX_TRIALS=10)
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
bag="${CAMERA_BAG:-$HOME/bt-verify/camera_bag}"
R=evaluation/bt_jetson/results
parts=("$@"); [[ ${#parts[@]} == 0 ]] && parts=(sim real trials)

trial_line() {  # one line per start-up trial: CAN deadline hits and policy faults
  local d=$R/real/$1
  echo "$1 can_timeout=$(grep -c 'Command timeout' "$d/robstride_can_node.log")" \
       "jointstate_timeout=$(grep -c 'JointState timeout' "$d/launch.log")" \
       "inference_expired=$(grep -c 'Inference result expired' "$d/launch.log")" \
       "enable_interrupted=$(grep -c 'Lifecycle operation interrupted' "$d/operator.log")"
}

for part in "${parts[@]}"; do
  case "$part" in
    sim)
      export ROS_DOMAIN_ID=187
      evaluation/bt_jetson/run_sim.sh r3_sim1_shoot 600 kick:=true shoot:=true scene:=shoot; sleep 15
      evaluation/bt_jetson/run_sim.sh r3_sim2_clean 600 kick:=true scene:=clean; sleep 15
      evaluation/bt_jetson/run_sim.sh r3_sim3_hard 600 kick:=true scene:=hard; sleep 15
      for r in r3_sim1_shoot r3_sim2_clean r3_sim3_hard; do
        python3 evaluation/bt_jetson/tools/analyze.py $R/sim/$r > /dev/null
      done
      echo SIMDONE ;;
    real)
      export ROS_DOMAIN_ID=188
      evaluation/bt_jetson/run_real.sh r3_real1_kick 420 "$bag" kick:=true; sleep 15
      evaluation/bt_jetson/run_real.sh r3_real2_shoot 420 "$bag" kick:=true shoot:=true; sleep 15
      CPP_DIAG=1 evaluation/bt_jetson/run_real.sh r3_real3_endurance 900 "$bag" kick:=true; sleep 15
      for r in r3_real1_kick r3_real2_shoot r3_real3_endurance; do
        python3 evaluation/bt_jetson/tools/analyze.py $R/real/$r > /dev/null
        trial_line $r
      done
      echo REALDONE ;;
    trials)
      export ROS_DOMAIN_ID=188
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
        BASELINE_S=0 CPP_DIAG=1 evaluation/bt_jetson/run_real.sh r3_lt_$i 75 "$bag" kick:=true > /dev/null 2>&1
        trial_line r3_lt_$i; sleep 5
      done
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
        BASELINE_S=0 CPP_DIAG=1 RT=1 evaluation/bt_jetson/run_real.sh r3_rt_$i 75 "$bag" kick:=true > /dev/null 2>&1
        trial_line r3_rt_$i; sleep 5
      done
      echo TRIALSDONE ;;
    lt15)  # same start-up trials, default scheduling, 0.15 s command lifetime
      export ROS_DOMAIN_ID=188
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
        BASELINE_S=0 CPP_DIAG=1 evaluation/bt_jetson/run_real.sh r3_lt15_$i 75 "$bag" kick:=true \
          policy_output_lifetime_s:=0.15 > /dev/null 2>&1
        trial_line r3_lt15_$i; sleep 5
      done
      echo LT15DONE ;;
    probe)  # CAN backend with the idle feedback probe (REALPORT_WS=<its workspace>):
            # 0.1 s lifetime isolates the start-up lockup, then the 0.15 s default
      export ROS_DOMAIN_ID=188
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
        BASELINE_S=0 CPP_DIAG=1 evaluation/bt_jetson/run_real.sh r4_probe_lt10_$i 75 "$bag" kick:=true \
          policy_output_lifetime_s:=0.1 > /dev/null 2>&1
        trial_line r4_probe_lt10_$i; sleep 5
      done
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
        BASELINE_S=0 CPP_DIAG=1 evaluation/bt_jetson/run_real.sh r4_probe_lt15_$i 75 "$bag" kick:=true \
          > /dev/null 2>&1
        trial_line r4_probe_lt15_$i; sleep 5
      done
      echo PROBEDONE ;;
    probe200)  # as probe, 0.1 s lifetime, probe at the C++ scheduler's 200 Hz
      export ROS_DOMAIN_ID=188
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
        BASELINE_S=0 CPP_DIAG=1 ROBSTRIDE_ARGS='-p feedback_poll_hz:=200.0' \
          evaluation/bt_jetson/run_real.sh r4_probe200_lt10_$i 75 "$bag" kick:=true \
          policy_output_lifetime_s:=0.1 > /dev/null 2>&1
        trial_line r4_probe200_lt10_$i; sleep 5
      done
      echo PROBE200DONE ;;
    lock)  # the policy phase-locked to /joint_states (on by default for real time)
      export ROS_DOMAIN_ID=188
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do   # 0.1 s lifetime, original CAN backend
        BASELINE_S=0 CPP_DIAG=1 REALPORT_WS="$HOME/bt-verify/realport" \
          evaluation/bt_jetson/run_real.sh r5_lock_lt10_$i 75 "$bag" kick:=true \
          policy_output_lifetime_s:=0.1 > /dev/null 2>&1
        trial_line r5_lock_lt10_$i; sleep 5
      done
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do   # 0.1 s lifetime, CAN backend with the 200 Hz idle probe
        BASELINE_S=0 CPP_DIAG=1 REALPORT_WS="$HOME/bt-verify/realport_poll" \
          ROBSTRIDE_ARGS='-p feedback_poll_hz:=200.0' \
          evaluation/bt_jetson/run_real.sh r5_lock_probe200_lt10_$i 75 "$bag" kick:=true \
          policy_output_lifetime_s:=0.1 > /dev/null 2>&1
        trial_line r5_lock_probe200_lt10_$i; sleep 5
      done
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do   # defaults: 0.15 s lifetime, original CAN backend
        BASELINE_S=0 CPP_DIAG=1 REALPORT_WS="$HOME/bt-verify/realport" \
          evaluation/bt_jetson/run_real.sh r5_lock_lt15_$i 75 "$bag" kick:=true > /dev/null 2>&1
        trial_line r5_lock_lt15_$i; sleep 5
      done
      echo LOCKDONE ;;
    dpoll)  # CAN backend polling disabled motors too (REALPORT_WS, default realport_poll)
      export ROS_DOMAIN_ID=188
      ws="${REALPORT_WS:-$HOME/bt-verify/realport_poll}"
      for i in $(seq -w 1 20); do   # verifying operator: count interrupted enables (r9: 2 of 20)
        BASELINE_S=0 CPP_DIAG=1 TRACE=1 REALPORT_WS="$ws" \
          evaluation/bt_jetson/run_real.sh r10_dpoll_op_$i 75 "$bag" kick:=true > /dev/null 2>&1
        trial_line r10_dpoll_op_$i; sleep 5
      done
      for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do   # the first rounds' operator: start-up lockups (r5_lock_lt15: 1 of 10)
        BASELINE_S=0 CPP_DIAG=1 TRACE=1 REALPORT_WS="$ws" \
          OPERATOR_ARGS='-p wait_for_ready:=false -p verify_enable:=false' \
          evaluation/bt_jetson/run_real.sh r10_dpoll_old_$i 75 "$bag" kick:=true > /dev/null 2>&1
        trial_line r10_dpoll_old_$i; sleep 5
      done
      echo DPOLLDONE ;;
    matrix)  # emulated motors at SCHED_FIFO 35 throughout (motor firmware has its own CPU)
      export ROS_DOMAIN_ID=188 REALPORT_WS="${REALPORT_WS:-$HOME/bt-verify/realport_poll}"
      mp="${MATRIX_PREFIX:-r17}"
      for cfg in ${MATRIX_CFGS:-base pin rt pinrt}; do
        env_cfg=(FAKE_RT=1)
        [[ $cfg == pin || $cfg == pinrt ]] && env_cfg+=(CPU_PIN=1)
        [[ $cfg == rt || $cfg == pinrt ]] && env_cfg+=(RT=1)
        env BASELINE_S=0 CPP_DIAG=1 "${env_cfg[@]}" \
          evaluation/bt_jetson/run_real.sh ${mp}_${cfg}_long 300 "$bag" kick:=true > /dev/null 2>&1
        python3 evaluation/bt_jetson/tools/analyze.py $R/real/${mp}_${cfg}_long > /dev/null 2>&1
        trial_line ${mp}_${cfg}_long; sleep 10
        for i in $(seq -w 1 "${MATRIX_TRIALS:-10}"); do
          env BASELINE_S=0 CPP_DIAG=1 "${env_cfg[@]}" \
            evaluation/bt_jetson/run_real.sh ${mp}_${cfg}_$i 75 "$bag" kick:=true > /dev/null 2>&1
          trial_line ${mp}_${cfg}_$i; sleep 5
        done
      done
      echo MATRIXDONE ;;
  esac
done
echo ALLDONE
