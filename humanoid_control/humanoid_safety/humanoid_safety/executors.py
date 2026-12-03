"""rclpy executor choice shared by the humanoid_safety nodes."""
import os


def make_executor():
    """rclpy executor for this node's main loop.

    The default SingleThreadedExecutor rebuilds its wait set in Python on every
    wake-up; on a Jetson Orin Nano that costs about 1 ms of CPU per callback,
    with empty callbacks (Humanoid_ros2 evaluation/bt_jetson, round 7). rclpy.experimental.EventsExecutor
    dispatches from a native event queue at about a quarter of that.
    HUMANOID_ROS_EXECUTOR=single selects the SingleThreadedExecutor.
    """
    if os.environ.get('HUMANOID_ROS_EXECUTOR', 'events') != 'single':
        try:
            from rclpy.experimental import EventsExecutor
            return EventsExecutor()
        except ImportError:
            pass
    from rclpy.executors import SingleThreadedExecutor
    return SingleThreadedExecutor()
