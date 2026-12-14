cmake_minimum_required(VERSION 3.18)
project(humanoid_task_bt)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Pure C++ BehaviorTree.CPP core (no rclcpp dependency for fast unit testing)
add_library(humanoid_task_bt_core SHARED
  src/bt_nodes.cpp
  src/soccer_bt.cpp
)
target_include_directories(humanoid_task_bt_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(humanoid_task_bt_core
  behaviortree_cpp
)

# ROS 2 task BT runner node
add_executable(task_bt_node
  src/task_bt_node.cpp
)
set_target_properties(task_bt_node PROPERTIES
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
target_link_libraries(task_bt_node
  humanoid_task_bt_core
)
ament_target_dependencies(task_bt_node
  rclcpp
  behaviortree_cpp
  geometry_msgs
  std_msgs
  std_srvs
  tf2
  tf2_ros
  tf2_geometry_msgs
  ament_index_cpp
)

# Deterministic closed-loop BT tactical benchmark CLI (zero rclcpp dependency)
add_executable(soccer_bt_bench
  src/soccer_bt_bench.cpp
)
set_target_properties(soccer_bt_bench PROPERTIES
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
target_link_libraries(soccer_bt_bench
  humanoid_task_bt_core
)
ament_target_dependencies(soccer_bt_bench
  behaviortree_cpp
)

install(TARGETS
  humanoid_task_bt_core
  EXPORT export_${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS
  task_bt_node
  soccer_bt_bench
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY config launch web_ui
  DESTINATION share/${PROJECT_NAME}
)

# Read-only BT live monitor + XML workbench (stdlib HTTP + rclpy).
install(PROGRAMS scripts/bt_web_monitor.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME bt_web_monitor
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_soccer_bt test/test_soccer_bt.cpp)
  if(TARGET test_soccer_bt)
    target_link_libraries(test_soccer_bt humanoid_task_bt_core)
    ament_target_dependencies(test_soccer_bt behaviortree_cpp)
  endif()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_bt_web_monitor test/test_bt_web_monitor.py
    TIMEOUT 60
  )
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(behaviortree_cpp)
ament_package()
