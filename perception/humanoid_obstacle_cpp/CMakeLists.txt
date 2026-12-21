cmake_minimum_required(VERSION 3.8)
project(humanoid_obstacle_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
  add_compile_options($<$<CONFIG:Release>:-O3>)
endif()

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(vision_msgs REQUIRED)

add_library(humanoid_obstacle_core
  src/depth_projection.cpp
  src/obstacle_avoidance.cpp
  src/ground_plane.cpp)
target_compile_features(humanoid_obstacle_core PUBLIC cxx_std_17)
target_include_directories(humanoid_obstacle_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(humanoid_obstacle_core PUBLIC sensor_msgs)

add_executable(depth_obstacle_node src/depth_obstacle_node.cpp)
target_link_libraries(depth_obstacle_node humanoid_obstacle_core)
ament_target_dependencies(depth_obstacle_node
  geometry_msgs nav_msgs rclcpp sensor_msgs std_msgs tf2 tf2_ros vision_msgs)

add_executable(avoidance_node src/avoidance_node.cpp)
target_link_libraries(avoidance_node humanoid_obstacle_core)
ament_target_dependencies(avoidance_node
  geometry_msgs nav_msgs rclcpp sensor_msgs tf2 tf2_ros vision_msgs)

install(TARGETS humanoid_obstacle_core depth_obstacle_node avoidance_node
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_obstacle_avoidance test/test_obstacle_avoidance.cpp)
  target_link_libraries(test_obstacle_avoidance humanoid_obstacle_core)
  ament_add_gtest(test_ground_plane test/test_ground_plane.cpp)
  target_link_libraries(test_ground_plane humanoid_obstacle_core)
  ament_add_gtest(test_depth_projection test/test_depth_projection.cpp)
  target_link_libraries(test_depth_projection humanoid_obstacle_core)
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(sensor_msgs)
ament_package()
