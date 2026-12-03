"""IMU -> ONNX tracking -> monitor topics, with an optional isolated C++ bench."""
from pathlib import Path
from typing import List
import yaml

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from motor_control_hybrid.realtime_launch import (
    app_pinning, blas_threads, control_prefix, dds_rt_env, flag, pinning_arguments)


def generate_launch_description():
    registry_path = Path(get_package_share_directory('motor_control_hybrid')) / 'config/motors.yaml'
    registry = yaml.safe_load(registry_path.read_text())['motor_control_node']['ros__parameters']
    contract = registry['model_contract']
    defaults = {
        'model_path': str(Path(get_package_share_directory('motor_control_hybrid')) /
                          'models/20260914_170827/20260914_170827.onnx'),
        # YAML list of extra models to preload for /policy/switch_model.
        'model_paths': '[]',
        'port': '/dev/ttyACM0', 'baud': '460800', 'input_format': 'json',
        'start_imu_reader': 'false', 'imu_topic': '/imu/data_raw',
        'joint_states_topic': '/policy/joint_states',
        'joint_feedback_mode': 'zero', 'calibration_seconds': '2.0',
        'orientation_source': 'message',
        'hold_first_frame': 'false',
        'max_input_skew_s': '0.02', 'max_inference_s': '0.02',
        'use_fake_joint_states': 'false', 'run_cpp_control': 'false',
        # Command lifetime counted from publication; 0.1 s left no room for 4-5
        # skipped 50 Hz ticks on a Jetson (the CAN deadline expired).
        'output_lifetime_s': '0.15',
        # Policy executor and inference threads at SCHED_FIFO policy_rt_priority
        # (below cpp_control_node 18 and the CAN threads 20/21); needs rtprio.
        'realtime': 'false', 'policy_rt_priority': '15',
        # With realtime: its CycloneDDS receive/delivery/timed-event threads too.
        'dds_realtime': 'true',
        # Lock the 50 Hz clock to /joint_states arrivals; auto = on with
        # joint_feedback_mode:=joint_states (a CAN backend's 50 Hz timer).
        'joint_phase_lock': 'auto',
    }
    args = [DeclareLaunchArgument(name, default_value=value)
            for name, value in defaults.items()]
    cfg = LaunchConfiguration
    names = contract['joint_order']
    reader = Node(
        package='attitude_sensing_pkg', executable='imu_reader_node', output='screen',
        condition=IfCondition(cfg('start_imu_reader')),
        parameters=[{
            'port': cfg('port'), 'baud': ParameterValue(cfg('baud'), value_type=int),
            'frame_id': 'imu_link', 'input_format': cfg('input_format'),
            'acc_units': 'm/s^2', 'gyro_units': 'rad/s',
            'use_rk4_orientation': False, 'use_sensor_orientation': False,
            'publish_odom': False,
        }], remappings=[('/imu/data_raw', cfg('imu_topic'))])

    def make_policy(context):
        realtime = flag(context, 'realtime')
        priority = int(cfg('policy_rt_priority').perform(context))
        dds_env, warnings = dds_rt_env(context, realtime, priority)
        phase_lock = cfg('joint_phase_lock').perform(context)
        phase_lock = (cfg('joint_feedback_mode').perform(context) == 'joint_states' if phase_lock == 'auto'
                      else phase_lock.lower() == 'true')
        return warnings + [policy_node(context, dds_env, priority if realtime else 0, phase_lock)]

    def policy_node(context, dds_env, rt_priority, phase_lock):
        return Node(
            package='motor_control_hybrid', executable='tracking_policy_node', output='screen',
            prefix=control_prefix(context), additional_env=dds_env,
            parameters=[{
                'output_lifetime_s': ParameterValue(cfg('output_lifetime_s'), value_type=float),
                'rt_priority': rt_priority, 'joint_phase_lock': phase_lock,
                'model_path': cfg('model_path'),
                'model_paths': ParameterValue(cfg('model_paths'), value_type=List[str]),
                'control_rate_hz': contract['control_hz'],
                'motor_config_file': str(registry_path),
                'imu_topic': cfg('imu_topic'), 'joint_states_topic': cfg('joint_states_topic'),
                'joint_feedback_mode': cfg('joint_feedback_mode'),
                'orientation_source': cfg('orientation_source'),
                'hold_first_frame': ParameterValue(cfg('hold_first_frame'), value_type=bool),
                'calibration_seconds': ParameterValue(cfg('calibration_seconds'), value_type=float),
                'max_input_skew_s': ParameterValue(cfg('max_input_skew_s'), value_type=float),
                'max_inference_s': ParameterValue(cfg('max_inference_s'), value_type=float),
            }])
    policy = OpaqueFunction(function=make_policy)
    fake = Node(
        package='motor_control_hybrid', executable='fake_motor_node', namespace='policy',
        output='screen', condition=IfCondition(cfg('use_fake_joint_states')),
        parameters=[{'joint_names': names, 'publish_rate_hz': 50.0}],
        remappings=[('joint_states', cfg('joint_states_topic'))])
    control = Node(
        package='motor_control_hybrid', executable='cpp_control_node', output='screen',
        condition=IfCondition(cfg('run_cpp_control')),
        parameters=[{'control_rate_hz': 50.0, 'joint_names': names}],
        remappings=[('/joint_states', cfg('joint_states_topic')),
                    ('/desired_motor_subset', '/policy/desired_motor_subset'),
                    ('/desired_velocity_subset', '/policy/desired_velocity_subset'),
                    ('/motor_commands', '/policy/motor_commands')])
    # No CAN, SDK gateway, websocket or automatic MODE_ENABLE is launched here.
    pinning = [DeclareLaunchArgument(name, default_value=value, description=description)
               for name, value, description in pinning_arguments()]
    return LaunchDescription(args + pinning + [
        blas_threads(),
        OpaqueFunction(function=lambda context: app_pinning(context, flag(context, 'realtime'))),
        reader, policy, fake, control])
