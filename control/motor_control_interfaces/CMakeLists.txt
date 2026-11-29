cmake_minimum_required(VERSION 3.8)
project(motor_control_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

# Generate interfaces
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MotorCommand.msg"
  "msg/MotorFeedback.msg"
  "msg/AbstractCommand.msg"
  "msg/AbstractCommandStatus.msg"
  "srv/GetMotorFeedback.srv"
  "srv/ExecuteMotorOperation.srv"
  "srv/SubmitAbstractCommand.srv"
  "srv/SwitchPolicyModel.srv"
  "srv/SelectControlSource.srv"
  "srv/DampControl.srv"
  DEPENDENCIES std_msgs builtin_interfaces
)

# Export dependencies
ament_export_dependencies(rosidl_default_runtime)

ament_package()
