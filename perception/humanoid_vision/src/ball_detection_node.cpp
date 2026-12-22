/**
 * @file ball_detection_node.cpp
 * @brief Detect one image target and publish its 2D center and optional 3D point.
 *
 * The default model detects faces as a bench substitute for a football model.
 * Pixel centers always retain the source color-image stamp for tracker freshness
 * checks. Depth is optional and never gates the visual-servo center publisher.
 *
 * Outputs, all stamped with the color image that produced them:
 *  - /vision/target_center (PointStamped): target center, pixels; z unused.
 *  - /vision/target_track (vision_msgs/Detection2D): center and width/height in
 *    pixels, id = track id, results[0] = class id and score. score is 0 when the
 *    target was not detected in this frame and the box is a short prediction.
 *  - /vision/target_velocity (Vector3Stamped): center velocity, pixels/second,
 *    in the image plane (includes head rotation); z unused.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include "humanoid_vision/cv_bridge_compat.hpp"
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#if __has_include(<tf2/exceptions.hpp>)
#include <tf2/exceptions.hpp>
#else
#include <tf2/exceptions.h>
#endif
#if __has_include(<tf2/time.hpp>)
#include <tf2/time.hpp>
#else
#include <tf2/time.h>
#endif
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "humanoid_vision/detection_postprocess.hpp"
#include "humanoid_vision/roi_zoom.hpp"
#include "humanoid_vision/target_3d_estimator.hpp"
#include "humanoid_vision/target_tracker.hpp"
#include "humanoid_vision/types.hpp"

namespace humanoid_vision {

/** @brief Host-side inference node with single-target lock-on.
 * Color callbacks perform inference synchronously. The latest depth/intrinsics
 * are cached independently; there is currently no timestamp synchronizer for
 * 3D output, so callers must not assume exact color/depth temporal alignment.
 * With track_target (default) a TargetTracker associates detections across
 * frames, smooths the box, and bridges short gaps; with it disabled each frame
 * independently publishes its highest-confidence detection, unfiltered.
 */
class BallDetectionNode : public rclcpp::Node {
public:
  /** @brief Load the configured model and create camera subscriptions/outputs.
   * TensorRT builds default to a serialized engine; CPU builds use ONNX.
   * Exceptions from model loading propagate to fail startup visibly.
   */
  BallDetectionNode()
      : Node("ball_detection_node"),
        tf_buffer_(get_clock()),
        tf_listener_(tf_buffer_) {
    const std::string package_share =
        ament_index_cpp::get_package_share_directory("humanoid_vision");

    const std::string color_topic = declare_parameter<std::string>(
        "color_topic", "/camera/camera/color/image_raw");
    align_depth_ = declare_parameter<bool>("align_depth", false);
    std::string depth_topic = declare_parameter<std::string>("depth_topic", "");
    if (depth_topic.empty()) {
      depth_topic = align_depth_
          ? "/camera/camera/aligned_depth_to_color/image_raw"
          : "/camera/camera/depth/image_rect_raw";
    }
    const std::string camera_info_topic = declare_parameter<std::string>(
        "camera_info_topic", "/camera/camera/color/camera_info");
    const std::string depth_camera_info_topic = declare_parameter<std::string>(
        "depth_camera_info_topic", "/camera/camera/depth/camera_info");
#ifdef HUMANOID_VISION_HAS_TENSORRT
    constexpr bool default_use_cuda = true;
#else
    constexpr bool default_use_cuda = false;
#endif
    const bool use_cuda = declare_parameter<bool>("use_cuda", default_use_cuda);
    const std::string model_path = declare_parameter<std::string>(
        "model_path", package_share + (use_cuda ?
        "/models/yolov8n-face-fp16.engine" :
        "/models/yolov8n-face-lindevs-opencv45.onnx"));

    show_image_ = declare_parameter<bool>("show_image", false);
    rotate_180_ = declare_parameter<bool>("rotate_180", false);
    engine_rotates_180_ = declare_parameter<bool>("engine_rotates_180", false);
    roi_zoom_enable_ = declare_parameter<bool>("roi_zoom_enable", true);
    roi_always_run_ = declare_parameter<bool>("roi_always_run", true);
    roi_zoom_scale_ = declare_parameter<double>("roi_zoom_scale", 1.6);
    roi_crop_width_ = declare_parameter<int>("roi_crop_width", 0);
    roi_crop_height_ = declare_parameter<int>("roi_crop_height", 0);
    roi_horizon_u_ratio_ = static_cast<float>(declare_parameter<double>("roi_horizon_u_ratio", 0.50));
    roi_horizon_v_ratio_ = static_cast<float>(declare_parameter<double>("roi_horizon_v_ratio", 0.42));
    roi_nms_iou_ = static_cast<float>(declare_parameter<double>("roi_nms_iou", 0.45));
    roi_hint_timeout_s_ = declare_parameter<double>("roi_hint_timeout_s", 1.5);
    roi_probe_stride_ = std::max(1, static_cast<int>(declare_parameter<int>("roi_probe_stride", 2)));
    const std::string roi_hint_topic = declare_parameter<std::string>(
        "roi_hint_topic", "/vision/ball_roi_hint");

    YoloDetector::Config config;
    config.input_width = declare_parameter<int>("input_width", 640);
    config.input_height = declare_parameter<int>("input_height", 640);
    config.confidence_threshold = static_cast<float>(
        declare_parameter<double>("confidence_threshold", 0.25));
    config.nms_threshold =
        static_cast<float>(declare_parameter<double>("nms_threshold", 0.45));
    config.use_cuda = use_cuda;
    // -1 keeps any class (single-class face test model); 0 selects only the
    // ball class of the multi-class td-perception model.
    target_class_id_ = static_cast<int>(declare_parameter<int>("target_class_id", -1));

    // Use the face model to test the ball-position pipeline for now.
    detector_ = std::make_unique<YoloDetector>(model_path, config);

    if (declare_parameter<bool>("track_target", true)) {
      TrackerConfig tracking;
      tracking.alpha = static_cast<float>(declare_parameter<double>("tracker.alpha", tracking.alpha));
      tracking.beta = static_cast<float>(declare_parameter<double>("tracker.beta", tracking.beta));
      tracking.size_alpha = static_cast<float>(
          declare_parameter<double>("tracker.size_alpha", tracking.size_alpha));
      tracking.gate_min_px = static_cast<float>(
          declare_parameter<double>("tracker.gate_min_px", tracking.gate_min_px));
      tracking.gate_size_factor = static_cast<float>(
          declare_parameter<double>("tracker.gate_size_factor", tracking.gate_size_factor));
      tracking.confirm_frames = static_cast<int>(
          declare_parameter<int>("tracker.confirm_frames", tracking.confirm_frames));
      tracking.max_coast_s = declare_parameter<double>("tracker.max_coast_s", tracking.max_coast_s);
      tracker_ = std::make_unique<TargetTracker>(tracking);
    }

    // Depth-two sensor QoS favors the freshest frame over an inference backlog.
    color_subscription_ = create_subscription<sensor_msgs::msg::Image>(
        color_topic, rclcpp::SensorDataQoS().keep_last(2),
        std::bind(&BallDetectionNode::image_callback, this,
                  std::placeholders::_1));

    // Keep the latest aligned depth frame and camera intrinsics.
    depth_subscription_ = create_subscription<sensor_msgs::msg::Image>(
        depth_topic, rclcpp::SensorDataQoS().keep_last(2),
        [this](const sensor_msgs::msg::Image::ConstSharedPtr message) {
          latest_depth_ = message;
        });

    camera_info_subscription_ =
        create_subscription<sensor_msgs::msg::CameraInfo>(
            camera_info_topic, rclcpp::SensorDataQoS().keep_last(2),
            [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
              latest_camera_info_ = message;
            });

    depth_camera_info_subscription_ =
        create_subscription<sensor_msgs::msg::CameraInfo>(
            depth_camera_info_topic, rclcpp::SensorDataQoS().keep_last(2),
            [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
              latest_depth_camera_info_ = message;
            });

    // The 3D point is in the camera optical frame (meters), never body coordinates.
    position_publisher_ = create_publisher<geometry_msgs::msg::PointStamped>(
        "/vision/ball_3d_position", 2);
    center_publisher_ = create_publisher<geometry_msgs::msg::PointStamped>(
        "/vision/target_center", rclcpp::SensorDataQoS().keep_last(2));
    track_publisher_ = create_publisher<vision_msgs::msg::Detection2D>(
        "/vision/target_track", rclcpp::SensorDataQoS().keep_last(2));
    velocity_publisher_ = create_publisher<geometry_msgs::msg::Vector3Stamped>(
        "/vision/target_velocity", rclcpp::SensorDataQoS().keep_last(2));
    scene_publisher_ = create_publisher<vision_msgs::msg::Detection2DArray>(
        "/vision/scene_objects", rclcpp::SensorDataQoS().keep_last(2));
    ball_detections_publisher_ = create_publisher<vision_msgs::msg::Detection2DArray>(
        "/vision/ball_detections", rclcpp::SensorDataQoS().keep_last(2));
    roi_hint_subscription_ = create_subscription<geometry_msgs::msg::PointStamped>(
        roi_hint_topic, rclcpp::SensorDataQoS().keep_last(1),
        [this](const geometry_msgs::msg::PointStamped::ConstSharedPtr message) {
          latest_roi_hint_ = message;
          latest_roi_hint_time_ = std::chrono::steady_clock::now();
        });

    // Report throughput independently of target visibility; no detection is not
    // the same failure as no incoming camera frames.
    last_image_time_ = now();
    metrics_time_ = std::chrono::steady_clock::now();
    image_watchdog_ = create_wall_timer(std::chrono::seconds(5), [this, color_topic]() {
      const auto current = std::chrono::steady_clock::now();
      const double seconds = std::chrono::duration<double>(current - metrics_time_).count();
      if (processed_frames_ > 0) {
        RCLCPP_INFO(get_logger(), "Processing %.1f FPS; detection %.1f ms/frame; last balls: %zu; "
                    "track id: %d (-1 = none); roi_hits: %zu",
                    processed_frames_ / seconds, detection_ms_ / processed_frames_,
                    last_ball_count_, last_track_id_, roi_zoom_hits_);
      }
      metrics_time_ = current;
      processed_frames_ = 0;
      detection_ms_ = 0;
      roi_zoom_hits_ = 0;
      if ((now() - last_image_time_).seconds() > 5.0) {
        RCLCPP_WARN(get_logger(), "No recent color image on %s; check camera driver", color_topic.c_str());
      }
    });
    RCLCPP_INFO(get_logger(), "Ball-position test node started; backend: %s; color topic: %s; "
                "target class: %d (-1 = any); frame-to-frame tracking: %s; rotate_180: %s (gpu: %s); roi_zoom: %s",
                use_cuda ? "TensorRT CUDA FP16" : "OpenCV CPU", color_topic.c_str(),
                target_class_id_, tracker_ ? "on" : "off", rotate_180_ ? "on" : "off",
                (rotate_180_ && engine_rotates_180_) ? "on" : "off",
                roi_zoom_enable_ ? "on" : "off");
  }

  /** @brief Release the optional OpenCV GUI window when the node exits. */
  ~BallDetectionNode() override {
    if (show_image_) {
      cv::destroyWindow(window_name_);
    }
  }

private:
  /** @brief Infer one color frame, select a box, and publish/annotate the result.
   * @param message Color image with acquisition timestamp and optical frame ID.
   * No detection means no center message: the downstream freshness watchdog
   * expires naturally. A missing/invalid depth only suppresses the 3D output.
   */
  void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr message) {
    last_image_time_ = now();
    const auto started = std::chrono::steady_clock::now();
    const auto image_cv =
        cv_bridge::toCvShare(message, sensor_msgs::image_encodings::BGR8);
    const cv::Mat &raw_bgr = image_cv->image;
    const float img_w = static_cast<float>(raw_bgr.cols);
    const float img_h = static_cast<float>(raw_bgr.rows);
    const bool gpu_rot = rotate_180_ && engine_rotates_180_;
    cv::Mat infer_img;
    if (rotate_180_ && !engine_rotates_180_) {
      cv::rotate(raw_bgr, infer_img, cv::ROTATE_180);
    } else {
      infer_img = raw_bgr;
    }

    auto to_raw_coords = [this, img_w, img_h](std::vector<Detection2D> &dets) {
      if (!rotate_180_) {
        return;
      }
      for (auto &d : dets) {
        d.box.x = img_w - (d.box.x + d.box.width);
        d.box.y = img_h - (d.box.y + d.box.height);
      }
    };

    std::vector<Detection2D> detections = detector_->detect(infer_img);
    to_raw_coords(detections);

    // Publish scene context objects (class 1 goalpost, class 2 robot) at zero extra GPU cost.
    if (scene_publisher_->get_subscription_count() > 0) {
      vision_msgs::msg::Detection2DArray scene_msg;
      scene_msg.header = message->header;
      for (const auto &d : detections) {
        if (d.class_id == 1 || d.class_id == 2) {
          vision_msgs::msg::Detection2D item;
          item.header = message->header;
          item.bbox.center.position.x = d.box.x + d.box.width * 0.5F;
          item.bbox.center.position.y = d.box.y + d.box.height * 0.5F;
          item.bbox.size_x = d.box.width;
          item.bbox.size_y = d.box.height;
          vision_msgs::msg::ObjectHypothesisWithPose hyp;
          hyp.hypothesis.class_id = std::to_string(d.class_id);
          hyp.hypothesis.score = d.confidence;
          item.results.push_back(hyp);
          scene_msg.detections.push_back(item);
        }
      }
      scene_publisher_->publish(scene_msg);
    }

    auto filter_target = [this](std::vector<Detection2D> &dets) {
      if (target_class_id_ < 0) {
        return;
      }
      dets.erase(
          std::remove_if(dets.begin(), dets.end(),
                         [this](const Detection2D &d) {
                           return d.class_id != target_class_id_;
                         }),
          dets.end());
    };
    filter_target(detections);

    // P0-2 / Dual-pass far-ball ROI crop-and-zoom (reusing e7589c8a 3D-prior + horizon fallback).
    const bool should_run_roi = roi_zoom_enable_ && img_w >= 160.0F && img_h >= 120.0F &&
        (roi_always_run_ || detections.empty());
    if (should_run_roi) {
      std::optional<cv::Point2f> prior_raw;
      std::optional<cv::Point2f> last_raw;

      const double hint_age_s = latest_roi_hint_
          ? std::chrono::duration<double>(started - latest_roi_hint_time_).count()
          : 1e9;
      const double last_age_s = has_last_ball_raw_
          ? std::chrono::duration<double>(started - last_ball_raw_time_).count()
          : 1e9;

      if (hint_age_s <= roi_hint_timeout_s_) {
        prior_raw = cv::Point2f(
            static_cast<float>(latest_roi_hint_->point.x),
            static_cast<float>(latest_roi_hint_->point.y));
      }
      if (last_age_s <= roi_hint_timeout_s_) {
        last_raw = last_ball_raw_center_;
      }

      const bool has_prior = prior_raw.has_value() || last_raw.has_value();
      const bool probe_now = has_prior || roi_always_run_ ||
          ((++missed_frames_ % static_cast<size_t>(roi_probe_stride_)) == 0);

      if (probe_now && (roi_crop_width_ > 0 || roi_zoom_scale_ > 1.05)) {
        const RoiPlan plan = plan_roi_window(
            raw_bgr.cols, raw_bgr.rows, prior_raw, last_raw,
            roi_zoom_scale_, roi_crop_width_, roi_crop_height_,
            roi_horizon_u_ratio_, roi_horizon_v_ratio_, rotate_180_);
        cv::Mat crop = gpu_rot ? raw_bgr(plan.raw_rect) : infer_img(plan.infer_rect);
        std::vector<Detection2D> roi_dets = detector_->detect(crop);
        filter_target(roi_dets);
        map_roi_detections_to_raw(roi_dets, plan, raw_bgr.cols, raw_bgr.rows, rotate_180_);
        if (!roi_dets.empty()) {
          detections = merge_detections_nms(detections, roi_dets, roi_nms_iou_);
          ++roi_zoom_hits_;
        }
      }
    }

    if (!detections.empty()) {
      missed_frames_ = 0;
      const auto best = std::max_element(
          detections.begin(), detections.end(),
          [](const Detection2D &a, const Detection2D &b) { return a.confidence < b.confidence; });
      last_ball_raw_center_ = cv::Point2f(
          best->box.x + best->box.width * 0.5F,
          best->box.y + best->box.height * 0.5F);
      last_ball_raw_time_ = started;
      has_last_ball_raw_ = true;
    }

    // P0-3: Publish raw (pre-TargetTracker) multi-candidate ball detections in raw optical pixels
    // so downstream 3D world-frame EKF does single-stage 3D Mahalanobis association with zero 2D lag.
    if (ball_detections_publisher_->get_subscription_count() > 0) {
      vision_msgs::msg::Detection2DArray raw_msg;
      raw_msg.header = message->header;
      for (const auto &d : detections) {
        vision_msgs::msg::Detection2D item;
        item.header = message->header;
        item.bbox.center.position.x = d.box.x + d.box.width * 0.5F;
        item.bbox.center.position.y = d.box.y + d.box.height * 0.5F;
        item.bbox.size_x = d.box.width;
        item.bbox.size_y = d.box.height;
        vision_msgs::msg::ObjectHypothesisWithPose hyp;
        hyp.hypothesis.class_id = std::to_string(d.class_id);
        hyp.hypothesis.score = d.confidence;
        item.results.push_back(hyp);
        raw_msg.detections.push_back(item);
      }
      ball_detections_publisher_->publish(raw_msg);
    }
    detection_ms_ += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    ++processed_frames_;
    last_ball_count_ = detections.size();

    const std::optional<Target> target = select_target(detections, *message);
    last_track_id_ = target ? target->track_id : -1;

    if (!target) {
      if (show_image_) {
        cv::Mat annotated = raw_bgr.clone();
        cv::putText(annotated, "No ball detected", cv::Point(10, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
        cv::imshow(window_name_, annotated);
        cv::waitKey(1);
      }
      return;
    }

    // Pixel center for visual servoing. Publish even when depth is unavailable.
    geometry_msgs::msg::PointStamped center;
    center.header = message->header;
    center.point.x = target->center.x;
    center.point.y = target->center.y;
    center_publisher_->publish(center);

    vision_msgs::msg::Detection2D track;
    track.header = message->header;
    track.id = std::to_string(target->track_id);
    track.bbox.center.position.x = target->center.x;
    track.bbox.center.position.y = target->center.y;
    track.bbox.size_x = target->box.width;
    track.bbox.size_y = target->box.height;
    vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
    hypothesis.hypothesis.class_id = std::to_string(target->class_id);
    hypothesis.hypothesis.score = target->measured ? target->confidence : 0.0;
    track.results.push_back(hypothesis);
    track_publisher_->publish(track);

    geometry_msgs::msg::Vector3Stamped velocity;
    velocity.header = message->header;
    velocity.vector.x = target->velocity.x;
    velocity.vector.y = target->velocity.y;
    velocity_publisher_->publish(velocity);

    // Support both aligned depth (same frame & size as color) and native depth
    // projected locally into the color optical frame via TF2 depth->color extrinsics.
    if (target->measured && latest_depth_ && latest_camera_info_) {
      std::optional<Eigen::Vector3f> position;
      const std::string color_frame = latest_camera_info_->header.frame_id.empty()
          ? message->header.frame_id : latest_camera_info_->header.frame_id;
      const std::string depth_frame = latest_depth_->header.frame_id;
      const bool aligned_stream =
          (depth_frame.empty() || depth_frame == color_frame) &&
          latest_depth_->width == latest_camera_info_->width &&
          latest_depth_->height == latest_camera_info_->height;
      if (aligned_stream) {
        position = project_2d_to_3d(target->box, latest_depth_, latest_camera_info_);
      } else if (latest_depth_camera_info_ && !color_frame.empty() && !depth_frame.empty()) {
        try {
          const auto tf = tf_buffer_.lookupTransform(
              color_frame, depth_frame, tf2::TimePointZero, tf2::durationFromSec(0.0));
          const Eigen::Quaternionf q(
              static_cast<float>(tf.transform.rotation.w),
              static_cast<float>(tf.transform.rotation.x),
              static_cast<float>(tf.transform.rotation.y),
              static_cast<float>(tf.transform.rotation.z));
          const Eigen::Vector3f t(
              static_cast<float>(tf.transform.translation.x),
              static_cast<float>(tf.transform.translation.y),
              static_cast<float>(tf.transform.translation.z));
          position = project_2d_to_3d(
              target->box, latest_depth_, latest_camera_info_,
              latest_depth_camera_info_, q.normalized().toRotationMatrix(), t);
        } catch (const tf2::TransformException &) {
          // Extrinsic TF not yet available; skip 3D point until TF arrives.
        }
      }

      if (position) {
        geometry_msgs::msg::PointStamped point_message;
        point_message.header.stamp = message->header.stamp;
        point_message.header.frame_id = color_frame;
        point_message.point.x = position->x();
        point_message.point.y = position->y();
        point_message.point.z = position->z();
        position_publisher_->publish(point_message);
      }
    }

    if (!show_image_) {
      return;
    }

    cv::Mat annotated = raw_bgr.clone();

    cv::rectangle(annotated, target->box, cv::Scalar(0, 255, 0), 2);
    const cv::Point target_pixel(static_cast<int>(center.point.x),
                                 static_cast<int>(center.point.y));
    const cv::Point image_center(annotated.cols / 2, annotated.rows / 2);
    cv::drawMarker(annotated, image_center, cv::Scalar(255, 255, 0));
    cv::circle(annotated, target_pixel, 4, cv::Scalar(0, 0, 255), -1);
    cv::line(annotated, image_center, target_pixel, cv::Scalar(0, 255, 255));

    std::ostringstream label;
    label << "id " << target->track_id << ' ';
    if (target->measured) {
      label << std::fixed << std::setprecision(2) << target->confidence;
    } else {
      label << "predicted";
    }

    const int text_y = std::max(18, static_cast<int>(target->box.y) - 6);
    cv::putText(annotated, label.str(),
                cv::Point(static_cast<int>(target->box.x), text_y),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);

    cv::imshow(window_name_, annotated);
    cv::waitKey(1);
  }

  /** @brief One published target in original color-image pixels. */
  struct Target {
    cv::Rect2f box;
    cv::Point2f center;
    cv::Point2f velocity;  ///< Pixels/second; zero when tracking is disabled.
    int track_id;          ///< -1 when tracking is disabled.
    int class_id;
    float confidence;
    bool measured;         ///< False for a coasting prediction.
  };

  /** @brief Choose this frame's target: tracker state, or the best detection.
   * The tracker runs on the image acquisition stamp so inference jitter does not
   * enter its dt. A coasting prediction may leave the image; its center is
   * clamped inside so consumers that range-check pixels still accept it.
   */
  std::optional<Target> select_target(const std::vector<Detection2D> &detections,
                                      const sensor_msgs::msg::Image &image) {
    if (!tracker_) {
      if (detections.empty()) return std::nullopt;
      const auto best = std::max_element(
          detections.begin(), detections.end(),
          [](const Detection2D &a, const Detection2D &b) { return a.confidence < b.confidence; });
      return Target{best->box,
                    {best->box.x + best->box.width * 0.5F, best->box.y + best->box.height * 0.5F},
                    {0.0F, 0.0F}, -1, best->class_id, best->confidence, true};
    }
    const rclcpp::Time stamp(image.header.stamp, get_clock()->get_clock_type());
    const double time_s = stamp.nanoseconds() != 0 ? stamp.seconds() : now().seconds();
    const std::optional<TrackOutput> track = tracker_->update(detections, time_s);
    if (!track) return std::nullopt;
    const TargetState &state = track->state;
    const cv::Point2f center(
        std::clamp(state.center.x, 0.0F, std::max(0.0F, static_cast<float>(image.width) - 1.0F)),
        std::clamp(state.center.y, 0.0F, std::max(0.0F, static_cast<float>(image.height) - 1.0F)));
    const cv::Rect2f box(center.x - state.size.width * 0.5F, center.y - state.size.height * 0.5F,
                         state.size.width, state.size.height);
    return Target{box, center, state.velocity, track->track_id, track->class_id,
                  track->confidence, track->measured};
  }

  static constexpr const char *window_name_ = "3D Target Test";

  // Monotonic metrics timing is separate from ROS image-age diagnostics.
  std::chrono::steady_clock::time_point metrics_time_;
  size_t processed_frames_ = 0;
  size_t last_ball_count_ = 0;
  int target_class_id_ = -1;
  int last_track_id_ = -1;
  std::unique_ptr<TargetTracker> tracker_;
  double detection_ms_ = 0;
  rclcpp::Time last_image_time_{0, 0, RCL_ROS_TIME};
  rclcpp::TimerBase::SharedPtr image_watchdog_;
  bool show_image_ = false;
  bool align_depth_ = false;
  bool rotate_180_ = false;
  bool engine_rotates_180_ = false;
  bool roi_zoom_enable_ = true;
  bool roi_always_run_ = true;
  double roi_zoom_scale_ = 1.6;
  int roi_crop_width_ = 0;
  int roi_crop_height_ = 0;
  float roi_horizon_u_ratio_ = 0.50F;
  float roi_horizon_v_ratio_ = 0.42F;
  float roi_nms_iou_ = 0.45F;
  double roi_hint_timeout_s_ = 1.5;
  int roi_probe_stride_ = 2;
  size_t roi_zoom_hits_ = 0;
  size_t missed_frames_ = 0;
  bool has_last_ball_raw_ = false;
  cv::Point2f last_ball_raw_center_{0.0F, 0.0F};
  std::chrono::steady_clock::time_point last_ball_raw_time_{};
  geometry_msgs::msg::PointStamped::ConstSharedPtr latest_roi_hint_;
  std::chrono::steady_clock::time_point latest_roi_hint_time_{};
  std::unique_ptr<YoloDetector> detector_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  sensor_msgs::msg::Image::ConstSharedPtr latest_depth_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr latest_camera_info_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr latest_depth_camera_info_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr
      camera_info_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr
      depth_camera_info_subscription_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr
      position_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr
      center_publisher_;
  rclcpp::Publisher<vision_msgs::msg::Detection2D>::SharedPtr track_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr velocity_publisher_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr scene_publisher_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr ball_detections_publisher_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr roi_hint_subscription_;
};

} // namespace humanoid_vision

/** @brief Run detection with serialized callbacks so cached camera state is safe. */
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<humanoid_vision::BallDetectionNode>());
  rclcpp::shutdown();
  return 0;
}
