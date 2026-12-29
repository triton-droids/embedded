cmake_minimum_required(VERSION 3.8)
project(platform_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/GazeTarget.msg"
  "msg/HighLevelAction.msg"
  "msg/GameCompliance.msg"
  "msg/PlatformStatus.msg"
  DEPENDENCIES std_msgs builtin_interfaces geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_platform_interfaces test/test_platform_interfaces.cpp)
  if(TARGET test_platform_interfaces)
    if(COMMAND rosidl_get_typesupport_target)
      rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)
      target_link_libraries(test_platform_interfaces "${cpp_typesupport_target}")
    else()
      rosidl_target_interfaces(test_platform_interfaces ${PROJECT_NAME} "rosidl_typesupport_cpp")
    endif()
  endif()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_platform_interfaces_py test/test_platform_interfaces_py.py)
endif()

ament_package()
