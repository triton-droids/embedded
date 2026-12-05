cmake_minimum_required(VERSION 3.18)
project(humanoid_localization_cpp)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(urdf REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(humanoid_localization_core
  src/vio_fusion.cpp
  src/leg_odometry.cpp
)
target_include_directories(humanoid_localization_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(humanoid_localization_core urdf)
target_link_libraries(humanoid_localization_core yaml-cpp)

add_executable(vio_localizer src/vio_localizer_node.cpp)
target_link_libraries(vio_localizer humanoid_localization_core)
ament_target_dependencies(vio_localizer
  geometry_msgs nav_msgs rclcpp sensor_msgs std_msgs std_srvs tf2 tf2_ros)

add_executable(leg_odometry src/leg_odometry_node.cpp)
target_link_libraries(leg_odometry humanoid_localization_core)
ament_target_dependencies(leg_odometry
  ament_index_cpp geometry_msgs nav_msgs rclcpp sensor_msgs std_msgs tf2_ros)

install(TARGETS
  humanoid_localization_core vio_localizer leg_odometry
  EXPORT export_humanoid_localization_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_localization_cpp test/test_localization_cpp.cpp)
  target_link_libraries(test_localization_cpp humanoid_localization_core)
  target_compile_definitions(test_localization_cpp PRIVATE
    TEST_URDF_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../description/humanoid_leg_description/urdf/human_offset_corrected.urdf")
endif()

ament_export_targets(export_humanoid_localization_core HAS_LIBRARY_TARGET)
ament_export_dependencies(urdf yaml-cpp)
ament_package()
