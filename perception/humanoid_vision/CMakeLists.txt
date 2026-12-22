# Build the ROS visual-servo tracker independently from optional inference SDKs.
# The default full build additionally provides detection, projection, and viewing.
cmake_minimum_required(VERSION 3.8)
project(humanoid_vision)

# Set explicitly so -std lands in compile_commands.json: GCC 11 already defaults
# to C++17, so CMake would otherwise omit it and clangd would assume C++14.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Common ROS dependencies are sufficient for the TRACK_ONLY configuration.
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(platform_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(track_node src/track_node.cpp)
target_compile_features(track_node PRIVATE cxx_std_17)
ament_target_dependencies(track_node geometry_msgs rclcpp sensor_msgs std_msgs)
add_executable(gaze_tracker_node src/gaze_tracker_node.cpp)
target_compile_features(gaze_tracker_node PRIVATE cxx_std_17)
ament_target_dependencies(gaze_tracker_node geometry_msgs platform_interfaces rclcpp sensor_msgs std_msgs)
add_executable(head_state_node src/head_state_node.cpp)
target_compile_features(head_state_node PRIVATE cxx_std_17)
ament_target_dependencies(head_state_node rclcpp sensor_msgs std_msgs)
install(TARGETS track_node gaze_tracker_node head_state_node DESTINATION lib/${PROJECT_NAME})
# Install launch/docs in both build modes; disable start_detector in tracker-only.
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(FILES TRACKING.md DESTINATION share/${PROJECT_NAME})

# Visual servoing consumes ROS messages only; it can run on a host without the
# detector's OpenCV 4.5/TensorRT SDKs. The default still builds the whole package.
option(TRACK_ONLY "Build only the ROS visual-servo tracker" OFF)
if(TRACK_ONLY)
  ament_package()
  return()
endif()

# Prefer the project-local Ubuntu SDK (scripts/setup_opencv45.sh) when available:
# 4.5 on Ubuntu 22.04, 4.6 on 24.04. Select it before cv_bridge, whose dependency
# lookup also calls find_package(OpenCV).
foreach(_sdk opencv45 opencv46)
  set(_opencv_config "${CMAKE_CURRENT_SOURCE_DIR}/../../.deps/${_sdk}/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/cmake/opencv4")
  if(EXISTS "${_opencv_config}/OpenCVConfig.cmake")
    set(OpenCV_DIR "${_opencv_config}" CACHE PATH "Ubuntu OpenCV SDK" FORCE)
    break()
  endif()
endforeach()
find_package(OpenCV 4.5 REQUIRED COMPONENTS core dnn highgui imgcodecs imgproc)
# 4.5.x (Humble / JetPack 6) or 4.6.x (Ubuntu 24.04 system OpenCV on Jazzy / JetPack 7).
if(NOT OpenCV_VERSION VERSION_LESS "4.7")
  message(FATAL_ERROR "humanoid_vision requires OpenCV 4.5.x or 4.6.x (found ${OpenCV_VERSION}). Run scripts/setup_opencv45.sh or set OpenCV_DIR.")
endif()

find_package(ament_index_cpp REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(realsense2 QUIET)

# Shared library keeps inference and projection reusable outside the detector node.
add_library(${PROJECT_NAME}_algorithm SHARED
  algorithm/src/tensorrt_inference.cpp
  algorithm/src/detection_postprocess.cpp
  algorithm/src/field_segmentation.cpp
  algorithm/src/roi_zoom.cpp
  algorithm/src/target_3d_estimator.cpp
  algorithm/src/target_filter.cpp
  algorithm/src/target_tracker.cpp
)

target_compile_features(${PROJECT_NAME}_algorithm PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME}_algorithm PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/algorithm/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME}_algorithm PUBLIC
  Eigen3::Eigen
  ${OpenCV_LIBS}
)
ament_target_dependencies(${PROJECT_NAME}_algorithm PUBLIC
  cv_bridge
  sensor_msgs
)

# CUDA/TensorRT are optional at configure time. Runtime selection still fails
# explicitly if a caller requests a backend that was not compiled in.
option(ENABLE_TENSORRT "Enable CUDA inference with TensorRT 10" ON)
if(ENABLE_TENSORRT)
  find_package(CUDAToolkit QUIET)
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATH_SUFFIXES aarch64-linux-gnu)
  find_library(TENSORRT_LIBRARY nvinfer)
  if(CUDAToolkit_FOUND AND TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY)
    target_compile_definitions(${PROJECT_NAME}_algorithm PUBLIC HUMANOID_VISION_HAS_TENSORRT=1)
    target_include_directories(${PROJECT_NAME}_algorithm PRIVATE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(${PROJECT_NAME}_algorithm PRIVATE CUDA::cudart ${TENSORRT_LIBRARY})
    message(STATUS "CUDA inference: TensorRT enabled")
  else()
    message(STATUS "CUDA inference: TensorRT/CUDA not found; CPU only")
  endif()
endif()

# The SDK-specific deprojection overload is optional; the ROS image overload is
# always available in full builds and does not open a second camera pipeline.
if(realsense2_FOUND)
  target_compile_definitions(${PROJECT_NAME}_algorithm
    PUBLIC HUMANOID_VISION_HAS_REALSENSE=1
  )

  if(TARGET realsense2::realsense2)
    target_link_libraries(${PROJECT_NAME}_algorithm PUBLIC realsense2::realsense2)
  else()
    target_include_directories(${PROJECT_NAME}_algorithm
      PUBLIC ${realsense2_INCLUDE_DIR}
    )
    target_link_libraries(${PROJECT_NAME}_algorithm PUBLIC ${realsense2_LIBRARY})
  endif()
else()
  message(STATUS
    "librealsense2 not found: building only the ROS 2 depth-image overload")
endif()

add_executable(ball_detection_node src/ball_detection_node.cpp)
target_compile_features(ball_detection_node PRIVATE cxx_std_17)
target_link_libraries(ball_detection_node
  ${PROJECT_NAME}_algorithm
  ${OpenCV_LIBS}
)
ament_target_dependencies(ball_detection_node
  ament_index_cpp
  cv_bridge
  geometry_msgs
  rclcpp
  sensor_msgs
  tf2
  tf2_ros
  vision_msgs
)

add_executable(image_viewer_node src/image_viewer_node.cpp)
target_compile_features(image_viewer_node PRIVATE cxx_std_17)
target_include_directories(image_viewer_node PRIVATE algorithm/include)
target_link_libraries(image_viewer_node ${OpenCV_LIBS})
ament_target_dependencies(image_viewer_node
  cv_bridge
  rclcpp
  sensor_msgs
)


install(
  TARGETS
    ${PROJECT_NAME}_algorithm
    ball_detection_node
    image_viewer_node
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY algorithm/include/
  DESTINATION include
)

install(
  FILES models/yolov8n-face-lindevs-opencv45.onnx
  DESTINATION share/${PROJECT_NAME}/models
)

install(FILES ../../.deps/tensorrt/yolov8n-face-fp16.engine
  DESTINATION share/${PROJECT_NAME}/models OPTIONAL)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(cv_bridge Eigen3 OpenCV sensor_msgs)

# Deterministic CPU fixture check; live camera/servo tests are deliberately separate.
if(BUILD_TESTING)
  enable_testing()
  add_executable(test_yolo_face algorithm/test/test_yolo_face.cpp)
  target_link_libraries(test_yolo_face ${PROJECT_NAME}_algorithm ${OpenCV_LIBS})
  add_test(NAME yolo_face_cpu COMMAND test_yolo_face
    ${CMAKE_CURRENT_SOURCE_DIR}/models/yolov8n-face-lindevs-opencv45.onnx
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithm/test/data/lena.jpg
    ${CMAKE_CURRENT_BINARY_DIR}/face_test_result.jpg
    --reference-face
  )
  add_executable(test_target_tracker algorithm/test/test_target_tracker.cpp)
  target_link_libraries(test_target_tracker ${PROJECT_NAME}_algorithm)
  add_test(NAME target_tracker COMMAND test_target_tracker)
  add_executable(test_depth_and_roi algorithm/test/test_depth_and_roi.cpp)
  target_link_libraries(test_depth_and_roi ${PROJECT_NAME}_algorithm)
  ament_target_dependencies(test_depth_and_roi sensor_msgs)
  add_test(NAME depth_and_roi COMMAND test_depth_and_roi)
  # Seg decode/boundary/filter units plus an end-to-end OpenCV DNN dual-output
  # check; the Conv-only smoke ONNX is generated by the test itself.
  add_executable(test_field_segmentation algorithm/test/test_field_segmentation.cpp)
  target_link_libraries(test_field_segmentation ${PROJECT_NAME}_algorithm ${OpenCV_LIBS})
  add_test(NAME field_segmentation COMMAND test_field_segmentation
    ${CMAKE_CURRENT_BINARY_DIR}/dual_head_smoke_cpu.onnx
    ${CMAKE_CURRENT_SOURCE_DIR}/models/yolov8n-face-lindevs-opencv45.onnx
  )
endif()

ament_package()
