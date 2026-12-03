"""Launch helpers for real-time scheduling, CPU pinning and numpy threads.

Shared by hybrid_control.launch.py and tracking_policy.launch.py. Measured on a
Jetson Orin Nano Super with the full stack (Humanoid_ros2 evaluation/bt_jetson,
rounds 9-10):

- OPENBLAS_NUM_THREADS=1: numpy's OpenBLAS pool otherwise busy-waits after BLAS
  calls and kept one core near 100%.
- Real-time scheduling of the control chain is what keeps it on time; CPU
  pinning without it let the lightly loaded control cluster (CPUs 4-5) clock
  down to ~800 MHz and one 300 s run lost /joint_states for >150 ms.
- CycloneDDS threads at the node's priority lowered the control loop's worst
  gap to ~5.3 ms (200 Hz) and the age of received commands.
"""
import os

from launch.actions import LogInfo, SetEnvironmentVariable, SetLaunchConfiguration
from launch.substitutions import EnvironmentVariable, LaunchConfiguration

# CycloneDDS 0.10 threads that carry a node's incoming data: the receive thread
# (one for all sockets once MultipleReceiveThreads is off; recvUC itself cannot
# be configured, and naming it fails the domain), the user-data delivery queue
# and the timed-event thread (heartbeats, acknowledgements, retransmits).
DDS_RT_THREADS = ('recv', 'dq.user', 'tev')


def flag(context, name):
    return LaunchConfiguration(name).perform(context).lower() == 'true'


def blas_threads():
    """OPENBLAS_NUM_THREADS for every node of the launch: the caller's value if set, else 1."""
    return SetEnvironmentVariable('OPENBLAS_NUM_THREADS',
                                  EnvironmentVariable('OPENBLAS_NUM_THREADS', default_value='1'))


def dds_rt_env(context, enabled, priority):
    """dds_realtime:=true and ``enabled``: a node's CycloneDDS data threads at
    SCHED_FIFO ``priority``, through a fragment appended to CYCLONEDDS_URI.
    Returns (additional_env, [LogInfo warning]).

    CycloneDDS refuses to create the domain (the node exits) when it cannot set
    the scheduling class, so without an RLIMIT_RTPRIO that allows the priority
    the threads stay on normal scheduling and a warning is logged instead.
    """
    if not (enabled and flag(context, 'dds_realtime')):
        return {}, []
    import resource
    soft, _hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    if os.geteuid() != 0 and soft != resource.RLIM_INFINITY and soft < priority:
        return {}, [LogInfo(msg=f'WARNING: dds_realtime: RLIMIT_RTPRIO {soft} < {priority}; '
                                'CycloneDDS threads stay on normal scheduling')]
    threads = ''.join(f'<Thread Name="{name}"><Scheduling><Class>realtime</Class>'
                      f'<Priority>{priority}</Priority></Scheduling></Thread>' for name in DDS_RT_THREADS)
    fragment = ('<CycloneDDS><Domain Id="any"><Internal><MultipleReceiveThreads>false</MultipleReceiveThreads>'
                f'</Internal><Threads>{threads}</Threads></Domain></CycloneDDS>')
    environment = getattr(context, 'environment', None) or os.environ
    base = environment.get('CYCLONEDDS_URI', '')
    return {'CYCLONEDDS_URI': f'{base},{fragment}' if base else fragment}, []


def control_prefix(context):
    """cpu_pinning:=true: taskset prefix for a control-chain node; None leaves the default."""
    if not flag(context, 'cpu_pinning'):
        return None
    return f"taskset -c {LaunchConfiguration('control_cpus').perform(context)}"


def app_pinning(context, realtime):
    """cpu_pinning:=true: every other node of the launch on app_cpus, through the
    launch-wide launch-prefix that a node's own prefix overrides. Warns when the
    control chain is pinned without real-time scheduling (``realtime`` False)."""
    if not flag(context, 'cpu_pinning'):
        return []
    actions = [SetLaunchConfiguration('launch-prefix',
                                      f"taskset -c {LaunchConfiguration('app_cpus').perform(context)}")]
    if not realtime:
        actions.append(LogInfo(msg='WARNING: cpu_pinning without real-time scheduling is not recommended '
                                   '(the control CPUs clock down; a Jetson run lost /joint_states)'))
    return actions


def pinning_arguments():
    """(name, default, description) of the pinning arguments."""
    return [
        ('cpu_pinning', 'false', 'Pin the control chain (CAN backend, cpp_control_node, safety_node, '
                                 'tracking policy) to control_cpus and every other node to app_cpus (taskset). '
                                 'Use with real-time scheduling and fixed clocks (jetson_clocks)'),
        ('control_cpus', '4,5', 'With cpu_pinning: CPUs of the control chain'),
        ('app_cpus', '0-3', 'With cpu_pinning: CPUs of every other node'),
    ]
