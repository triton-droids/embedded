"""Launch the camera, detector, single-axis tracker, and serial micro-ROS Agent.

Each component can be disabled when it is managed elsewhere. The default Agent
uses the locally compiled ROS package (``native``). The optional ``docker`` mode
runs a foreground container child so launch owns its lifetime. All enabled components share ROS_DOMAIN_ID.
No fixed startup delay is required: the MCU probes for its Agent, and the tracker
waits for calibrated, fresh detections before publishing any angle commands.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    """Resolve arguments and return only the requested process actions.

    Args:
        context: LaunchContext containing resolved CLI/default configurations.

    Returns:
        A list of Node/ExecuteProcess actions managed by this launch service.

    Raises:
        ValueError: A boolean, numeric argument, or Agent mode is malformed.

    Package lookup for a disabled component is avoided, allowing tracker-only
    development without a local camera driver or native Agent installation.
    """
    def value(name):
        """Return a launch configuration as text before explicit type conversion."""
        return LaunchConfiguration(name).perform(context)

    def boolean(name):
        """Parse strict true/false values rather than treating nonempty text as true."""
        text = value(name).lower()
        if text not in ('true', 'false'):
            raise ValueError(f'{name} must be true or false')
        return text == 'true'

    def stop_with(name):
        """Build an exit handler that shuts down all processes owned by this launch."""
        # Loss of any managed process stops the whole launch, including tracker.
        return [EmitEvent(event=Shutdown(reason=f'{name} exited'))]

    actions = []
    if boolean('start_agent'):
        mode = value('agent_mode')
        port = value('serial_port')
        baud = value('baud')
        if mode == 'docker':
            # Resolve symlinks (e.g. /dev/serial/by-id/...) before passing to
            # docker --device: ESP32-S3 native USB by-id paths contain MAC colons
            # that otherwise break docker's host:container device parser.
            device_path = os.path.realpath(port)
            cmd = ['docker', 'run', '--rm', '--init',
                   '--name', 'head-tracking-agent', '--network', 'host',
                   '--ipc', 'host', '--device', f'{device_path}:/dev/head_mcu',
                   '--env', f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "0")}']
            fastdds_profile = (os.environ.get('FASTDDS_DEFAULT_PROFILES_FILE')
                               or os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE', '')).strip()
            if fastdds_profile and os.path.isfile(fastdds_profile):
                cmd.extend([
                    '-v', f'{os.path.realpath(fastdds_profile)}:/tmp/DEFAULT_FASTRTPS_PROFILES.xml:ro',
                    '-w', '/tmp',
                    '--env', 'FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/DEFAULT_FASTRTPS_PROFILES.xml',
                    '--env', 'FASTDDS_DEFAULT_PROFILES_FILE=/tmp/DEFAULT_FASTRTPS_PROFILES.xml',
                ])
            cmd.extend([value('agent_image'), 'serial', '--dev', '/dev/head_mcu',
                        '-b', baud, '-v4'])
            actions.append(ExecuteProcess(
                cmd=cmd, output='screen', on_exit=stop_with('micro-ROS Agent')))
        elif mode == 'native':
            actions.append(Node(
                package='micro_ros_agent', executable='micro_ros_agent',
                ros_arguments=['--log-level', value('log_level')],
                arguments=['serial', '--dev', port, '-b', baud, '-v4'],
                output='screen', on_exit=stop_with('micro-ROS Agent')))
        else:
            raise ValueError('agent_mode must be docker or native')

    align_depth = boolean('align_depth')
    resolved_depth_topic = value('depth_topic').strip() or (
        '/camera/camera/aligned_depth_to_color/image_raw'
        if align_depth else '/camera/camera/depth/image_rect_raw'
    )

    if boolean('start_camera'):
        # Pixel tracking requires RGB and intrinsics only. Optional native depth
        # enables 3D projection without full-frame align_depth upsampling.
        depth = boolean('enable_depth')
        actions.append(Node(
            package='realsense2_camera', executable='realsense2_camera_node',
            namespace='camera', name='camera', output='screen',
            ros_arguments=['--log-level', value('log_level')],
            parameters=[{
                'enable_color': True, 'enable_depth': depth,
                'align_depth.enable': depth and align_depth,
                'enable_infra1': False, 'enable_infra2': False,
                'enable_gyro': False, 'enable_accel': False,
                'pointcloud.enable': False,
                'publish_tf': True,
                'depth_module.emitter_enabled': 0,
                'rgb_camera.color_profile': value('color_profile'),
                'depth_module.depth_profile': value('depth_profile'),
            }], on_exit=stop_with('camera')))

    if boolean('start_detector'):
        # Leave backend/model defaults to the compiled detector unless overridden.
        parameters = {
            'color_topic': value('color_topic'),
            'camera_info_topic': value('camera_info_topic'),
            'depth_topic': resolved_depth_topic,
            'depth_camera_info_topic': value('depth_camera_info_topic'),
            'align_depth': align_depth,
            'show_image': boolean('show_image'),
        }
        if value('model_path'):
            parameters['model_path'] = value('model_path')
        if value('use_cuda') != 'auto':
            parameters['use_cuda'] = boolean('use_cuda')
        parameters['target_class_id'] = int(value('target_class_id'))
        parameters['track_target'] = boolean('track_target')
        actions.append(Node(
            package='humanoid_vision', executable='ball_detection_node',
            ros_arguments=['--log-level', value('log_level')],
            parameters=[parameters], output='screen',
            remappings=[('/vision/target_center', value('target_topic'))],
            on_exit=stop_with('detector')))

    if boolean('start_tracker'):
        # launch configurations are strings; ROS double parameters require floats.
        parameters = {name: float(value(name)) for name in (
            'direction', 'kp', 'deadband_px', 'min_angle_rad', 'max_angle_rad',
            'initial_angle_rad', 'max_speed_rad_s', 'max_accel_rad_s2',
            'target_timeout_s', 'control_rate_hz', 'vor_gain', 'imu_timeout_s',
            'yaw_timeout_s')}
        parameters['allow_off_image'] = boolean('allow_off_image')
        parameters.update({name: value(name) for name in (
            'axis', 'camera_info_topic', 'target_topic', 'command_topic',
            'fallback_topic', 'imu_topic', 'yaw_angle_topic')})
        if value('vor_axis'):
            parameters['vor_axis'] = value('vor_axis')
        if value('vor_sign'):
            parameters['vor_sign'] = float(value('vor_sign'))
        actions.append(Node(
            package='humanoid_vision', executable='track_node',
            ros_arguments=['--log-level', value('log_level')],
            parameters=[parameters], output='screen',
            on_exit=stop_with('tracker')))
    return actions


def generate_launch_description():
    """Declare user-facing defaults and defer process construction to setup().

    Component switches are independent. A tracker-only build must disable the
    detector; external camera/Agent processes are never stopped by this launch.
    """
    arguments = [
        ('log_level', 'warn', 'ROS diagnostic severity'),
        ('start_camera', 'true', 'Start the RealSense color camera'),
        ('start_agent', 'true', 'Start Agent; false when one already owns serial'),
        ('start_detector', 'true', 'Start box detection'),
        ('start_tracker', 'true', 'Start angle controller'),
        ('agent_mode', 'native', 'native (locally compiled ROS Agent) or docker'),
        ('agent_image', 'microros/micro-ros-agent:jazzy', 'Docker Agent image'),
        ('serial_port', '/dev/ttyACM0', 'ESP32 device; /dev/serial/by-id path also works'),
        ('baud', '460800', 'Must match MCU firmware'),
        ('enable_depth', 'false', 'Enable native depth stream only if 3D is needed'),
        ('align_depth', 'false', 'Enable legacy align_depth_to_color (false uses native depth + extrinsic projection)'),
        ('color_profile', '1280,720,30', 'RealSense RGB width,height,fps'),
        ('depth_profile', '640,480,30', 'RealSense native depth width,height,fps'),
        ('color_topic', '/camera/camera/color/image_raw', 'Detection color input'),
        ('camera_info_topic', '/camera/camera/color/camera_info', 'Color intrinsics'),
        ('depth_topic', '', 'Optional depth topic override (empty: native or aligned per align_depth)'),
        ('depth_camera_info_topic', '/camera/camera/depth/camera_info', 'Native depth intrinsics'),
        ('target_topic', '/vision/target_center', 'Pixel center connecting detector/tracker'),
        ('command_topic', '/head/servo_target_rad', 'MCU target radians'),
        ('fallback_topic', '',
         'Optional lower-priority absolute angle (Float32), followed while no fresh target exists; '
         'keeps the tracker the only publisher on command_topic'),
        ('show_image', 'false', 'Display box and image centers (requires GUI)'),
        ('use_cuda', 'auto', 'auto uses detector build default; or true/false'),
        ('target_class_id', '-1', 'Only this class becomes the target; -1 any (face), 0 ball (td-perception)'),
        ('model_path', '', 'Optional override of detector model'),
        ('track_target', 'true',
         'Lock on to one target across frames (gating, smoothing, short coasting)'),
        ('axis', 'yaw', 'yaw or pitch; one servo only'),
        ('direction', '-1.0', 'Reverse to 1.0 if error grows'),
        ('kp', '1.0', 'Visual P gain'),
        ('deadband_px', '8.0', 'Image-center deadband'),
        ('min_angle_rad', '-0.6', 'Lower command limit'),
        ('max_angle_rad', '0.6', 'Upper command limit'),
        ('initial_angle_rad', '0.0', 'Initial joint command estimate'),
        ('max_speed_rad_s', '0.3', 'Maximum command velocity'),
        ('max_accel_rad_s2', '0.8', 'Maximum command acceleration'),
        ('target_timeout_s', '0.15', 'Detection freshness limit'),
        ('control_rate_hz', '50.0', 'MCU command refresh rate'),
        ('allow_off_image', 'false', 'Accept off-image predicted pixels (e.g. world-model coasting)'),
        ('imu_topic', '/imu/data_raw', 'Body IMU topic for optional VOR stabilization feedforward'),
        ('vor_gain', '0.0', 'IMU angular-rate VOR feedforward gain (0.0 disables VOR)'),
        ('vor_axis', '', 'IMU gyro axis for VOR (x/y/z; empty picks z for yaw, x for pitch)'),
        ('vor_sign', '', 'VOR sign (-1.0 or 1.0; empty picks -1.0 for yaw, 1.0 for pitch)'),
        ('imu_timeout_s', '0.15', 'IMU sample freshness limit for VOR feedforward'),
        ('yaw_angle_topic', '', 'Optional Float32 head yaw topic for pitch VOR cos/sin projection'),
        ('yaw_timeout_s', '0.5', 'Head yaw freshness limit before pitch VOR falls back to yaw=0'),
    ]
    return LaunchDescription([
        DeclareLaunchArgument(name, default_value=default, description=description)
        for name, default, description in arguments
    ] + [OpaqueFunction(function=setup)])
