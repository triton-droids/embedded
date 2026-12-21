#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>

#include <Eigen/Dense>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "humanoid_vision/roi_zoom.hpp"
#include "humanoid_vision/target_3d_estimator.hpp"

#define EXPECT_TRUE(cond) \
  do { \
    if (!(cond)) { \
      std::cerr << "FAIL at line " << __LINE__ << ": " #cond << std::endl; \
      return 1; \
    } \
  } while (0)

#define EXPECT_NEAR(a, b, tol) \
  do { \
    if (std::fabs((a) - (b)) > (tol)) { \
      std::cerr << "FAIL at line " << __LINE__ << ": |" << (a) << " - " << (b) \
                << "| > " << (tol) << std::endl; \
      return 1; \
    } \
  } while (0)

int main() {
  using namespace humanoid_vision;

  // 1. Native depth-to-color projection matches align_depth within 1 depth pixel.
  auto color_info = std::make_shared<sensor_msgs::msg::CameraInfo>();
  color_info->width = 1280;
  color_info->height = 720;
  color_info->k = {920.0, 0.0, 640.0, 0.0, 920.0, 360.0, 0.0, 0.0, 1.0};

  auto depth_info = std::make_shared<sensor_msgs::msg::CameraInfo>();
  depth_info->width = 640;
  depth_info->height = 480;
  depth_info->k = {384.0, 0.0, 320.0, 0.0, 384.0, 240.0, 0.0, 0.0, 1.0};

  const float yaw = 0.012F;
  Eigen::Matrix3f r_cd;
  r_cd << std::cos(yaw), 0.0F, std::sin(yaw),
          0.0F, 1.0F, 0.0F,
          -std::sin(yaw), 0.0F, std::cos(yaw);
  const Eigen::Vector3f t_cd(0.015F, 0.002F, -0.001F);

  const Eigen::Vector3f ball_c(0.30F, -0.08F, 2.20F);
  const Eigen::Vector3f ball_d = r_cd.transpose() * (ball_c - t_cd);
  const float uc = 920.0F * ball_c.x() / ball_c.z() + 640.0F;
  const float vc = 920.0F * ball_c.y() / ball_c.z() + 360.0F;
  const float ud = 384.0F * ball_d.x() / ball_d.z() + 320.0F;
  const float vd = 384.0F * ball_d.y() / ball_d.z() + 240.0F;

  auto depth_msg = std::make_shared<sensor_msgs::msg::Image>();
  depth_msg->width = 640;
  depth_msg->height = 480;
  depth_msg->encoding = sensor_msgs::image_encodings::TYPE_16UC1;
  depth_msg->step = 640 * 2;
  depth_msg->data.resize(640 * 480 * 2);
  auto *depth_u16 = reinterpret_cast<std::uint16_t *>(depth_msg->data.data());
  std::fill(depth_u16, depth_u16 + 640 * 480, static_cast<std::uint16_t>(5000));
  for (int y = static_cast<int>(vd) - 10; y <= static_cast<int>(vd) + 10; ++y) {
    for (int x = static_cast<int>(ud) - 10; x <= static_cast<int>(ud) + 10; ++x) {
      depth_u16[y * 640 + x] = static_cast<std::uint16_t>(std::lround(ball_d.z() * 1000.0F));
    }
  }

  const cv::Rect2f box(uc - 30.0F, vc - 30.0F, 60.0F, 60.0F);
  const auto est = project_2d_to_3d(box, depth_msg, color_info, depth_info, r_cd, t_cd);
  EXPECT_TRUE(est.has_value());
  EXPECT_NEAR(est->x(), ball_c.x(), 0.005F);
  EXPECT_NEAR(est->y(), ball_c.y(), 0.005F);
  EXPECT_NEAR(est->z(), ball_c.z(), 0.005F);

  // 2. ROI planning: 3D prior -> last ball -> horizon fallback + rot180 round-trip.
  const RoiPlan prior_plan = plan_roi_window(
      1280, 720, cv::Point2f(900.0F, 260.0F), std::nullopt, 2.0, 640, 360, 0.50F, 0.42F, true);
  EXPECT_TRUE(prior_plan.source == RoiSource::Prior3D);
  EXPECT_TRUE(prior_plan.infer_rect.width == 640 && prior_plan.infer_rect.height == 360);
  // In rot180 infer space, (900, 260) becomes (380, 460) -> rx = 60, ry = 280.
  EXPECT_TRUE(prior_plan.infer_rect.x == 60 && prior_plan.infer_rect.y == 280);
  EXPECT_TRUE(prior_plan.raw_rect.x == 1280 - (60 + 640));
  EXPECT_TRUE(prior_plan.raw_rect.y == 720 - (280 + 360));

  // A detection centered in the ROI crop must map right back to raw (900, 260).
  std::vector<Detection2D> roi_dets{
      Detection2D{0, 0.85F, cv::Rect2f(310.0F, 170.0F, 20.0F, 20.0F)}};
  map_roi_detections_to_raw(roi_dets, prior_plan, 1280, 720, true);
  EXPECT_NEAR(roi_dets[0].box.x + roi_dets[0].box.width * 0.5F, 900.0F, 1e-3F);
  EXPECT_NEAR(roi_dets[0].box.y + roi_dets[0].box.height * 0.5F, 260.0F, 1e-3F);

  // Horizon fallback when no prior or last ball exists.
  const RoiPlan horizon_plan = plan_roi_window(
      1280, 720, std::nullopt, std::nullopt, 2.0, 640, 360, 0.50F, 0.42F, false);
  EXPECT_TRUE(horizon_plan.source == RoiSource::Horizon);
  EXPECT_TRUE(horizon_plan.infer_rect.x == 320);

  // 3. Global + ROI NMS deduplication: overlapping same-class keeps higher score,
  //    different class or non-overlapping kept.
  std::vector<Detection2D> global_dets{
      Detection2D{0, 0.40F, cv::Rect2f(890.0F, 250.0F, 20.0F, 20.0F)},
      Detection2D{2, 0.70F, cv::Rect2f(100.0F, 200.0F, 80.0F, 120.0F)},
  };
  const auto merged = merge_detections_nms(global_dets, roi_dets, 0.45F);
  EXPECT_TRUE(merged.size() == 2U);
  EXPECT_TRUE(merged[0].class_id == 0 && merged[0].confidence > 0.80F);
  EXPECT_TRUE(merged[1].class_id == 2);

  std::cout << "test_depth_and_roi PASSED" << std::endl;
  return 0;
}
