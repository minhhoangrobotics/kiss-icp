// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

// KISS-ICP
#include "kiss_icp/pipeline/KissICP.hpp"
#include "kiss_icp/core/InertialPrediction.hpp"
#include "kiss_icp/core/ContactDisplacement.hpp"
#include "robot_sensor_common/scan_kinematics.hpp"

// ROS 2
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_srvs/srv/empty.hpp>
#include <optional>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <Eigen/Geometry>
#include <string>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

namespace kiss_icp_ros {

class OdometryServer : public rclcpp::Node {
public:
    /// OdometryServer constructor
    OdometryServer() = delete;
    explicit OdometryServer(const rclcpp::NodeOptions &options);

private:
    /// Declare ROS parameters and set the associated variables (in this class and in the provided
    /// config object)
    void initializeParameters(kiss_icp::pipeline::KISSConfig &config);

    /// Register new frame
    void RegisterFrame(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg);

    /// Stream the estimated pose to ROS
    void PublishOdometry(const Sophus::SE3d &kiss_pose, const std_msgs::msg::Header &header,
                         const Sophus::SE3d &base_to_lidar,
                         const std::optional<Eigen::Quaterniond>& imu_orientation);
    std::optional<Sophus::SE3d> LegPoseAt(const rclcpp::Time &stamp) const;
    std::optional<Eigen::Quaterniond> ImuBaseOrientationAt(const rclcpp::Time &stamp);

    /// Stream the debugging point clouds for visualization (if required)
    void PublishClouds(const std::vector<Eigen::Vector3d> &frame,
                       const std::vector<Eigen::Vector3d> &keypoints,
                       const std_msgs::msg::Header &header);
    void ResetService(const std::shared_ptr<std_srvs::srv::Empty::Request> request,
                      std::shared_ptr<std_srvs::srv::Empty::Response> response);

private:
    /// Tools for broadcasting TFs.
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    std::unique_ptr<tf2_ros::Buffer> tf2_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf2_listener_;
    std::unique_ptr<robot_sensor_common::ScanKinematics> scan_kinematics_;
    bool invert_odom_tf_;
    bool publish_odom_tf_;
    bool publish_debug_clouds_;
    int debug_map_max_points_;

    /// Data subscribers.
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr pointcloud_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr leg_odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::CallbackGroup::SharedPtr sensor_callback_group_;
    mutable std::mutex sensor_queue_mutex_;
    std::condition_variable imu_arrived_;
    double imu_wait_timeout_ = 0.06;
    double extrinsics_tf_wait_timeout_ = 0.12;
    bool use_imu_attitude_covariance_=false;
    double imu_attitude_model_noise_=0.001;
    std::optional<Eigen::Matrix3d> scan_imu_world_covariance_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr timing_publisher_;
    std::deque<nav_msgs::msg::Odometry::ConstSharedPtr> recent_leg_poses_;
    std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> recent_imu_;
    std::optional<Sophus::SE3d> previous_leg_pose_;
    std::optional<Sophus::SE3d> previous_base_to_lidar_;
    std::optional<Sophus::SE3d> previous_base_pose_;
    Sophus::SE3d previous_base_delta_;
    double previous_scan_interval_ = 0.0;
    std::optional<Eigen::Quaterniond> previous_imu_base_orientation_;
    std::optional<Eigen::Quaterniond> odom_from_imu_orientation_;
    std::optional<double> odom_base_height_at_leg_anchor_;
    std::optional<double> leg_height_anchor_;
    std::optional<Eigen::Quaterniond> base_to_imu_rotation_;
    std::string cached_imu_frame_;
    rclcpp::Time previous_scan_stamp_{0, 0, RCL_ROS_TIME};
    bool use_leg_displacement_ = false;
    kiss_icp::ContactDisplacementAid contact_aid_;
    size_t contact_updates_=0;
    std::string contact_frame_, contact_child_frame_;
    bool use_leg_prediction_ = false;
    bool use_leg_height_constraint_ = false;
    double reseed_after_rejection_seconds_ = 1.5;
    bool use_imu_prediction_ = false;
    bool use_inertial_translation_ = false;
    double gravity_magnitude_ = 9.806;
    Eigen::Vector3d base_to_imu_translation_ = Eigen::Vector3d::Zero();
    kiss_icp::InertialPrediction inertial_prediction_;
    int last_observable_rank_ = -1;

    /// Data publishers.
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_publisher_, lidar_likelihood_publisher_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr registration_status_publisher_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr quality_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr frame_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr kpoints_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_publisher_;

    /// Service servers.
    rclcpp::Service<std_srvs::srv::Empty>::SharedPtr reset_service_;

    /// KISS-ICP
    std::unique_ptr<kiss_icp::pipeline::KissICP> kiss_icp_;

    /// Global/map coordinate frame.
    std::string lidar_odom_frame_{"odom_lidar"};
    std::string base_frame_{};
    std::optional<Sophus::SE3d> output_from_internal_;
    bool gravity_align_output_ = false;

    /// Covariance diagonal
    double position_covariance_;
    double orientation_covariance_;
};

}  // namespace kiss_icp_ros
