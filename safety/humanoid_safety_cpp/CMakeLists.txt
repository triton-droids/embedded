cmake_minimum_required(VERSION 3.8)
project(humanoid_safety_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

# The checks and the latch: no ROS, so they can be compared with the Python ones.
add_library(humanoid_safety_checks STATIC src/checks.cpp)
target_include_directories(humanoid_safety_checks PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(safety_node src/safety_node.cpp)
target_link_libraries(safety_node humanoid_safety_checks yaml-cpp Threads::Threads)
ament_target_dependencies(safety_node
  ament_index_cpp diagnostic_msgs rclcpp sensor_msgs std_msgs std_srvs)

install(TARGETS safety_node DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  add_executable(checks_replay test/checks_replay.cpp)
  target_link_libraries(checks_replay humanoid_safety_checks)
  ament_add_pytest_test(test_parity test/test_parity.py
    ENV CHECKS_REPLAY=$<TARGET_FILE:checks_replay>)
  ament_add_pytest_test(test_safety_node test/test_safety_node.py
    ENV SAFETY_NODE=$<TARGET_FILE:safety_node> TIMEOUT 120)
endif()

ament_package()
