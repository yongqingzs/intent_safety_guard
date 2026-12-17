#include "intent_safety_guard/cluster_tracker.hpp"
#include "intent_safety_guard/intent_predictor.hpp"
#include "intent_safety_guard/risk_evaluator.hpp"
#include "intent_safety_guard/semantic_fuser.hpp"

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace intent_safety_guard
{

namespace
{

double steadyNowSec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double yawFromQuaternion(double x, double y, double z, double w)
{
    const double siny_cosp = 2.0 * (w * z + x * y);
    const double cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    return std::atan2(siny_cosp, cosy_cosp);
}

double wrapAngle(double a)
{
    return std::atan2(std::sin(a), std::cos(a));
}

bool hasXYZFields(const sensor_msgs::msg::PointCloud2 &msg)
{
    bool has_x = false;
    bool has_y = false;
    bool has_z = false;
    for (const auto &f : msg.fields)
    {
        if (f.name == "x")
            has_x = true;
        else if (f.name == "y")
            has_y = true;
        else if (f.name == "z")
            has_z = true;
    }
    return has_x && has_y && has_z;
}

std::string formatDouble(double v, int precision = 3)
{
    if (!std::isfinite(v))
        return "inf";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

std_msgs::msg::ColorRGBA intentColor(IntentType intent, float alpha)
{
    std_msgs::msg::ColorRGBA color;
    color.a = alpha;
    switch (intent)
    {
        case IntentType::FORWARD:
            color.r = 1.0f;
            color.g = 0.2f;
            color.b = 0.2f;
            break;
        case IntentType::LEFT:
            color.r = 0.2f;
            color.g = 1.0f;
            color.b = 0.2f;
            break;
        case IntentType::RIGHT:
            color.r = 0.2f;
            color.g = 0.5f;
            color.b = 1.0f;
            break;
        case IntentType::STOP:
            color.r = 0.8f;
            color.g = 0.8f;
            color.b = 0.2f;
            break;
    }
    return color;
}

std::vector<geometry_msgs::msg::Point> circlePoints(double radius)
{
    constexpr int segments = 32;
    constexpr double full_turn = 6.283185307179586;
    std::vector<geometry_msgs::msg::Point> points;
    points.reserve(segments + 1);
    for (int i = 0; i < segments; ++i)
    {
        const double angle = full_turn * i / segments;
        geometry_msgs::msg::Point point;
        point.x = radius * std::cos(angle);
        point.y = radius * std::sin(angle);
        points.push_back(point);
    }
    points.push_back(points.front());
    return points;
}

} // namespace

class SafetyGuardNode : public rclcpp::Node
{
  public:
    SafetyGuardNode() : Node("intent_safety_guard")
    {
        loadParameters();
        createInterfaces();
        RCLCPP_INFO(get_logger(),
                    "intent_safety_guard started (cloud=%s, odom=%s, path=%s, cloud_in_body_frame=%s, "
                    "allow_stationary_without_odom=%s, semantic_fusion=%s)",
                    cloud_topic_.c_str(), odom_topic_.c_str(), path_topic_.c_str(),
                    cloud_in_body_frame_ ? "true" : "false",
                    allow_stationary_without_odom_ ? "true" : "false",
                    semantic_fuser_.config().enabled ? "true" : "false");
    }

  private:
    struct OdomSample
    {
        double stamp_sec = 0.0;
        double x = 0.0;
        double y = 0.0;
        double yaw = 0.0;
        double speed = 0.0;
        double yaw_rate = 0.0;
    };

    void loadParameters()
    {
        cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/lidar/airy");
        odom_topic_ = declare_parameter<std::string>("odom_topic", "/odometry_horizon");
        path_topic_ = declare_parameter<std::string>("path_topic", "/local_path");
        cloud_in_body_frame_ = declare_parameter<bool>("cloud_in_body_frame", true);
        path_in_body_frame_ = declare_parameter<bool>("path_in_body_frame", true);
        allow_stationary_without_odom_ = declare_parameter<bool>("allow_stationary_without_odom", true);
        odom_timeout_ = declare_parameter<double>("odom_timeout", 0.5);
        path_timeout_ = declare_parameter<double>("path_timeout", 0.5);
        publish_markers_ = declare_parameter<bool>("publish_markers", true);
        default_marker_frame_ = declare_parameter<std::string>("default_marker_frame", "body");

        ClusterTrackerConfig tc;
        tc.z_min = declare_parameter<double>("tracker.z_min", tc.z_min);
        tc.z_max = declare_parameter<double>("tracker.z_max", tc.z_max);
        tc.max_range = declare_parameter<double>("tracker.max_range", tc.max_range);
        tc.ego_x_min = declare_parameter<double>("tracker.ego_x_min", tc.ego_x_min);
        tc.ego_x_max = declare_parameter<double>("tracker.ego_x_max", tc.ego_x_max);
        tc.ego_y_min = declare_parameter<double>("tracker.ego_y_min", tc.ego_y_min);
        tc.ego_y_max = declare_parameter<double>("tracker.ego_y_max", tc.ego_y_max);
        tc.voxel_leaf_size = declare_parameter<double>("tracker.voxel_leaf_size", tc.voxel_leaf_size);
        tc.cluster_eps = declare_parameter<double>("tracker.cluster_eps", tc.cluster_eps);
        tc.cluster_min_points = declare_parameter<int>("tracker.cluster_min_points", tc.cluster_min_points);
        tc.max_cluster_size = declare_parameter<double>("tracker.max_cluster_size", tc.max_cluster_size);
        tc.min_cluster_radius = declare_parameter<double>("tracker.min_cluster_radius", tc.min_cluster_radius);
        tc.max_association_dist = declare_parameter<double>("tracker.max_association_dist", tc.max_association_dist);
        tc.max_size_diff = declare_parameter<double>("tracker.max_size_diff", tc.max_size_diff);
        tc.process_noise_pos = declare_parameter<double>("tracker.process_noise_pos", tc.process_noise_pos);
        tc.process_noise_vel = declare_parameter<double>("tracker.process_noise_vel", tc.process_noise_vel);
        tc.meas_noise_pos = declare_parameter<double>("tracker.meas_noise_pos", tc.meas_noise_pos);
        tc.history_length = declare_parameter<int>("tracker.history_length", tc.history_length);
        tc.min_track_frames = declare_parameter<int>("tracker.min_track_frames", tc.min_track_frames);
        tc.dynamic_speed_thresh = declare_parameter<double>("tracker.dynamic_speed_thresh", tc.dynamic_speed_thresh);
        tc.max_plausible_speed = declare_parameter<double>("tracker.max_plausible_speed", tc.max_plausible_speed);
        tc.min_displacement_for_dynamic =
            declare_parameter<double>("tracker.min_displacement_for_dynamic", tc.min_displacement_for_dynamic);
        tc.max_missed_frames = declare_parameter<int>("tracker.max_missed_frames", tc.max_missed_frames);
        tc.max_size_change_for_dynamic = declare_parameter<double>(
            "tracker.max_size_change_for_dynamic", tc.max_size_change_for_dynamic);
        tc.size_change_ego_speed_gain = declare_parameter<double>(
            "tracker.size_change_ego_speed_gain", tc.size_change_ego_speed_gain);
        tc.size_change_prediction_tolerance = declare_parameter<double>(
            "tracker.size_change_prediction_tolerance", tc.size_change_prediction_tolerance);
        tc.yaw_rate_decay_sec =
            declare_parameter<double>("tracker.yaw_rate_decay_sec", tc.yaw_rate_decay_sec);
        tc.yaw_rate_speed_gain =
            declare_parameter<double>("tracker.yaw_rate_speed_gain", tc.yaw_rate_speed_gain);
        tc.yaw_rate_disp_gain =
            declare_parameter<double>("tracker.yaw_rate_disp_gain", tc.yaw_rate_disp_gain);
        tc.edge_gate_margin =
            declare_parameter<double>("tracker.edge_gate_margin", tc.edge_gate_margin);
        tc.edge_ego_vel_tol =
            declare_parameter<double>("tracker.edge_ego_vel_tol", tc.edge_ego_vel_tol);
        tc.max_odom_gap =
            declare_parameter<double>("tracker.max_odom_gap", tc.max_odom_gap);
        tc.point_vote_enabled =
            declare_parameter<bool>("tracker.point_vote_enabled", tc.point_vote_enabled);
        tc.point_vote_bidirectional =
            declare_parameter<bool>("tracker.point_vote_bidirectional", tc.point_vote_bidirectional);
        tc.point_vote_frame_gap =
            declare_parameter<int>("tracker.point_vote_frame_gap", tc.point_vote_frame_gap);
        tc.point_vote_vel_thresh =
            declare_parameter<double>("tracker.point_vote_vel_thresh", tc.point_vote_vel_thresh);
        tc.point_vote_ratio_thresh =
            declare_parameter<double>("tracker.point_vote_ratio_thresh", tc.point_vote_ratio_thresh);
        tc.point_vote_min_valid_points =
            declare_parameter<int>("tracker.point_vote_min_valid_points", tc.point_vote_min_valid_points);
        tc.point_vote_min_median_speed =
            declare_parameter<double>("tracker.point_vote_min_median_speed", tc.point_vote_min_median_speed);
        tracker_.setConfig(tc);

        IntentPredictorConfig pc;
        pc.pred_steps = declare_parameter<int>("predictor.pred_steps", pc.pred_steps);
        pc.pred_dt = declare_parameter<double>("predictor.pred_dt", pc.pred_dt);
        pc.z_score = declare_parameter<double>("predictor.z_score", pc.z_score);
        pc.min_turning_time = declare_parameter<double>("predictor.min_turning_time", pc.min_turning_time);
        pc.max_turning_time = declare_parameter<double>("predictor.max_turning_time", pc.max_turning_time);
        pc.front_angle_deg = declare_parameter<double>("predictor.front_angle_deg", pc.front_angle_deg);
        pc.stop_velocity_thresh = declare_parameter<double>("predictor.stop_velocity_thresh", pc.stop_velocity_thresh);
        pc.max_front_prob = declare_parameter<double>("predictor.max_front_prob", pc.max_front_prob);
        pc.prob_scale = declare_parameter<double>("predictor.prob_scale", pc.prob_scale);
        pc.base_uncertainty_rate =
            declare_parameter<double>("predictor.base_uncertainty_rate", pc.base_uncertainty_rate);
        pc.person_uncertainty_scale =
            declare_parameter<double>("predictor.person_uncertainty_scale", pc.person_uncertainty_scale);
        pc.person_turning_time_scale =
            declare_parameter<double>("predictor.person_turning_time_scale", pc.person_turning_time_scale);
        pc.vehicle_uncertainty_scale =
            declare_parameter<double>("predictor.vehicle_uncertainty_scale", pc.vehicle_uncertainty_scale);
        pc.vehicle_forward_prob_boost =
            declare_parameter<double>("predictor.vehicle_forward_prob_boost", pc.vehicle_forward_prob_boost);
        pc.animal_uncertainty_scale =
            declare_parameter<double>("predictor.animal_uncertainty_scale", pc.animal_uncertainty_scale);
        predictor_.setConfig(pc);

        RiskEvaluatorConfig rc;
        rc.robot_half_width = declare_parameter<double>("risk.robot_half_width", rc.robot_half_width);
        rc.robot_half_length = declare_parameter<double>("risk.robot_half_length", rc.robot_half_length);
        rc.corridor_margin = declare_parameter<double>("risk.corridor_margin", rc.corridor_margin);
        rc.default_lookahead = declare_parameter<double>("risk.default_lookahead", rc.default_lookahead);
        rc.corridor_sample_step = declare_parameter<double>("risk.corridor_sample_step", rc.corridor_sample_step);
        rc.max_corridor_length = declare_parameter<double>("risk.max_corridor_length", rc.max_corridor_length);
        rc.robot_braking_decel = declare_parameter<double>("risk.robot_braking_decel", rc.robot_braking_decel);
        rc.robot_response_delay = declare_parameter<double>("risk.robot_response_delay", rc.robot_response_delay);
        rc.ttc_margin = declare_parameter<double>("risk.ttc_margin", rc.ttc_margin);
        rc.min_intent_prob = declare_parameter<double>("risk.min_intent_prob", rc.min_intent_prob);
        rc.min_closing_speed = declare_parameter<double>("risk.min_closing_speed", rc.min_closing_speed);
        rc.head_on_ttc_thresh = declare_parameter<double>("risk.head_on_ttc_thresh", rc.head_on_ttc_thresh);
        rc.head_on_max_lateral_offset =
            declare_parameter<double>("risk.head_on_max_lateral_offset", rc.head_on_max_lateral_offset);
        rc.head_on_min_inward_speed =
            declare_parameter<double>("risk.head_on_min_inward_speed", rc.head_on_min_inward_speed);
        rc.head_on_min_opposing_cos =
            declare_parameter<double>("risk.head_on_min_opposing_cos", rc.head_on_min_opposing_cos);
        rc.multi_crossing_count = declare_parameter<int>("risk.multi_crossing_count", rc.multi_crossing_count);
        rc.crossing_horizon = declare_parameter<double>("risk.crossing_horizon", rc.crossing_horizon);
        rc.imminent_crossing_ttc = declare_parameter<double>("risk.imminent_crossing_ttc", rc.imminent_crossing_ttc);
        rc.min_passable_width = declare_parameter<double>("risk.min_passable_width", rc.min_passable_width);
        rc.corridor_cross_section_half_width =
            declare_parameter<double>("risk.corridor_cross_section_half_width", rc.corridor_cross_section_half_width);
        rc.static_point_radius = declare_parameter<double>("risk.static_point_radius", rc.static_point_radius);
        rc.crowd_radius = declare_parameter<double>("risk.crowd_radius", rc.crowd_radius);
        rc.crowd_count_threshold = declare_parameter<int>("risk.crowd_count_threshold", rc.crowd_count_threshold);
        rc.trigger_confirm_frames = declare_parameter<int>("risk.trigger_confirm_frames", rc.trigger_confirm_frames);
        rc.imminent_ttc = declare_parameter<double>("risk.imminent_ttc", rc.imminent_ttc);
        rc.clear_hold_duration = declare_parameter<double>("risk.clear_hold_duration", rc.clear_hold_duration);
        rc.person_extra_radius = declare_parameter<double>("risk.person_extra_radius", rc.person_extra_radius);
        rc.person_ttc_scale = declare_parameter<double>("risk.person_ttc_scale", rc.person_ttc_scale);
        rc.person_near_corridor_dist =
            declare_parameter<double>("risk.person_near_corridor_dist", rc.person_near_corridor_dist);
        rc.person_confidence_thresh =
            declare_parameter<double>("risk.person_confidence_thresh", rc.person_confidence_thresh);
        rc.vehicle_extra_radius = declare_parameter<double>("risk.vehicle_extra_radius", rc.vehicle_extra_radius);
        rc.vehicle_ttc_scale = declare_parameter<double>("risk.vehicle_ttc_scale", rc.vehicle_ttc_scale);
        rc.animal_extra_radius = declare_parameter<double>("risk.animal_extra_radius", rc.animal_extra_radius);
        rc.animal_ttc_scale = declare_parameter<double>("risk.animal_ttc_scale", rc.animal_ttc_scale);
        evaluator_.setConfig(rc);

        SemanticFuserConfig sc;
        sc.enabled = declare_parameter<bool>("semantic_fusion.enabled", sc.enabled);
        detection_topic_ =
            declare_parameter<std::string>("semantic_fusion.detection_topic", "/perception/detections_2d");
        camera_info_topic_ =
            declare_parameter<std::string>("semantic_fusion.camera_info_topic", "/camera/camera_info");
        detection_timeout_ = declare_parameter<double>("semantic_fusion.detection_timeout", 0.5);
        sc.intrinsics.image_width =
            declare_parameter<int>("semantic_fusion.image_width", sc.intrinsics.image_width);
        sc.intrinsics.image_height =
            declare_parameter<int>("semantic_fusion.image_height", sc.intrinsics.image_height);
        sc.intrinsics.fx = declare_parameter<double>("semantic_fusion.fx", sc.intrinsics.fx);
        sc.intrinsics.fy = declare_parameter<double>("semantic_fusion.fy", sc.intrinsics.fy);
        sc.intrinsics.cx = declare_parameter<double>("semantic_fusion.cx", sc.intrinsics.cx);
        sc.intrinsics.cy = declare_parameter<double>("semantic_fusion.cy", sc.intrinsics.cy);
        sc.cam_x = declare_parameter<double>("semantic_fusion.cam_x", sc.cam_x);
        sc.cam_y = declare_parameter<double>("semantic_fusion.cam_y", sc.cam_y);
        sc.cam_z = declare_parameter<double>("semantic_fusion.cam_z", sc.cam_z);
        sc.cam_roll_deg = declare_parameter<double>("semantic_fusion.cam_roll_deg", sc.cam_roll_deg);
        sc.cam_pitch_deg = declare_parameter<double>("semantic_fusion.cam_pitch_deg", sc.cam_pitch_deg);
        sc.cam_yaw_deg = declare_parameter<double>("semantic_fusion.cam_yaw_deg", sc.cam_yaw_deg);
        sc.obj_z_min = declare_parameter<double>("semantic_fusion.obj_z_min", sc.obj_z_min);
        sc.obj_z_max = declare_parameter<double>("semantic_fusion.obj_z_max", sc.obj_z_max);
        sc.min_depth = declare_parameter<double>("semantic_fusion.min_depth", sc.min_depth);
        sc.min_detection_score =
            declare_parameter<double>("semantic_fusion.min_detection_score", sc.min_detection_score);
        sc.min_iou = declare_parameter<double>("semantic_fusion.min_iou", sc.min_iou);
        sc.bbox_expand_ratio =
            declare_parameter<double>("semantic_fusion.bbox_expand_ratio", sc.bbox_expand_ratio);
        sc.semantic_hold_duration =
            declare_parameter<double>("semantic_fusion.semantic_hold_duration", sc.semantic_hold_duration);
        sc.confidence_alpha =
            declare_parameter<double>("semantic_fusion.confidence_alpha", sc.confidence_alpha);
        sc.high_confidence_thresh =
            declare_parameter<double>("semantic_fusion.high_confidence_thresh", sc.high_confidence_thresh);
        sc.semantic_dynamic_speed_thresh = declare_parameter<double>(
            "semantic_fusion.semantic_dynamic_speed_thresh", sc.semantic_dynamic_speed_thresh);
        sc.semantic_min_track_frames =
            declare_parameter<int>("semantic_fusion.semantic_min_track_frames", sc.semantic_min_track_frames);
        sc.static_suppress_speed_thresh = declare_parameter<double>(
            "semantic_fusion.static_suppress_speed_thresh", sc.static_suppress_speed_thresh);
        semantic_fuser_.setConfig(sc);
    }

    void createInterfaces()
    {
        sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic_, rclcpp::SensorDataQoS().keep_last(5),
            std::bind(&SafetyGuardNode::cloudCallback, this, std::placeholders::_1));
        sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
            odom_topic_, rclcpp::SensorDataQoS().keep_last(5),
            std::bind(&SafetyGuardNode::odomCallback, this, std::placeholders::_1));
        sub_path_ = create_subscription<nav_msgs::msg::Path>(
            path_topic_, rclcpp::QoS(1),
            std::bind(&SafetyGuardNode::pathCallback, this, std::placeholders::_1));

        if (semantic_fuser_.config().enabled)
        {
            sub_detections_ = create_subscription<vision_msgs::msg::Detection2DArray>(
                detection_topic_, rclcpp::SensorDataQoS().keep_last(5),
                std::bind(&SafetyGuardNode::detectionsCallback, this, std::placeholders::_1));
            sub_camera_info_ = create_subscription<sensor_msgs::msg::CameraInfo>(
                camera_info_topic_, rclcpp::SensorDataQoS().keep_last(1),
                std::bind(&SafetyGuardNode::cameraInfoCallback, this, std::placeholders::_1));
        }

        pub_stop_ = create_publisher<std_msgs::msg::Bool>("/intent_safety_guard/stop_request", rclcpp::QoS(1));
        pub_status_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
            "/intent_safety_guard/status", rclcpp::QoS(1));
        pub_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>(
            "/intent_safety_guard/markers", rclcpp::QoS(1));
    }

    void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
    {
        robot_x_ = msg->pose.pose.position.x;
        robot_y_ = msg->pose.pose.position.y;
        const auto &q = msg->pose.pose.orientation;
        robot_yaw_ = yawFromQuaternion(q.x, q.y, q.z, q.w);
        robot_speed_ = std::hypot(msg->twist.twist.linear.x, msg->twist.twist.linear.y);
        double wz = msg->twist.twist.angular.z;

        const double now_steady = steadyNowSec();
        double stamp_sec = rclcpp::Time(msg->header.stamp).seconds();
        if (!std::isfinite(stamp_sec) || stamp_sec <= 0.0)
            stamp_sec = now_steady;

        if (std::abs(wz) < 1e-6 && !odom_buffer_.empty())
        {
            const auto &prev = odom_buffer_.back();
            const double dt = stamp_sec - prev.stamp_sec;
            if (dt > 1e-3 && dt < 0.5)
            {
                wz = wrapAngle(robot_yaw_ - prev.yaw) / dt;
            }
        }
        robot_yaw_rate_ = wz;

        const double max_gap = tracker_.config().max_odom_gap;
        if (!odom_buffer_.empty())
        {
            const double gap = stamp_sec - odom_buffer_.back().stamp_sec;
            if (gap < 0.0)
            {
                odom_buffer_.clear();
            }
            else if ((max_gap > 0.0 && gap > max_gap) || odom_was_stale_)
            {
                pending_odom_gap_sec_ = std::max(
                    pending_odom_gap_sec_,
                    std::max(gap, max_gap > 0.0 ? (max_gap + 0.01) : 0.0));
                odom_buffer_.clear();
            }
        }
        else if (odom_was_stale_ && max_gap > 0.0)
        {
            pending_odom_gap_sec_ = std::max(pending_odom_gap_sec_, max_gap + 0.01);
        }
        odom_was_stale_ = false;

        odom_buffer_.push_back(OdomSample{stamp_sec, robot_x_, robot_y_, robot_yaw_, robot_speed_, wz});
        while (odom_buffer_.size() > 64 ||
               (odom_buffer_.size() > 2 && (stamp_sec - odom_buffer_.front().stamp_sec) > 1.0))
        {
            odom_buffer_.pop_front();
        }

        if (!msg->header.frame_id.empty())
            odom_frame_id_ = msg->header.frame_id;
        last_odom_receive_ = now_steady;
        has_odom_ = true;
    }

    bool interpolateOdom(double query_stamp_sec, OdomSample &out, double &gap_sec) const
    {
        gap_sec = 0.0;
        if (odom_buffer_.empty())
            return false;
        if (!std::isfinite(query_stamp_sec) || query_stamp_sec <= 0.0 || odom_buffer_.size() == 1)
        {
            out = odom_buffer_.back();
            if (std::isfinite(query_stamp_sec) && query_stamp_sec > 0.0)
                gap_sec = std::abs(query_stamp_sec - out.stamp_sec);
            return true;
        }
        if (query_stamp_sec <= odom_buffer_.front().stamp_sec)
        {
            out = odom_buffer_.front();
            gap_sec = std::abs(query_stamp_sec - out.stamp_sec);
            return true;
        }
        if (query_stamp_sec >= odom_buffer_.back().stamp_sec)
        {
            out = odom_buffer_.back();
            gap_sec = std::abs(query_stamp_sec - out.stamp_sec);
            return true;
        }
        const double max_gap = tracker_.config().max_odom_gap;
        for (size_t i = 1; i < odom_buffer_.size(); ++i)
        {
            const auto &a = odom_buffer_[i - 1];
            const auto &b = odom_buffer_[i];
            if (query_stamp_sec <= b.stamp_sec)
            {
                const double span = b.stamp_sec - a.stamp_sec;
                gap_sec = span;
                if (max_gap > 0.0 && span > max_gap)
                {
                    out = ((query_stamp_sec - a.stamp_sec) <= (b.stamp_sec - query_stamp_sec)) ? a : b;
                    return true;
                }
                const double alpha = (span > 1e-6) ? std::clamp((query_stamp_sec - a.stamp_sec) / span, 0.0, 1.0) : 0.0;
                out.stamp_sec = query_stamp_sec;
                out.x = a.x + alpha * (b.x - a.x);
                out.y = a.y + alpha * (b.y - a.y);
                out.yaw = wrapAngle(a.yaw + alpha * wrapAngle(b.yaw - a.yaw));
                out.speed = a.speed + alpha * (b.speed - a.speed);
                out.yaw_rate = a.yaw_rate + alpha * (b.yaw_rate - a.yaw_rate);
                return true;
            }
        }
        out = odom_buffer_.back();
        return true;
    }

    void pathCallback(const nav_msgs::msg::Path::ConstSharedPtr msg)
    {
        latest_path_points_.clear();
        latest_path_points_.reserve(msg->poses.size());
        for (const auto &ps : msg->poses)
        {
            latest_path_points_.push_back(Point2D{ps.pose.position.x, ps.pose.position.y});
        }
        latest_path_frame_ = msg->header.frame_id;
        last_path_receive_ = steadyNowSec();
    }

    void detectionsCallback(const vision_msgs::msg::Detection2DArray::ConstSharedPtr msg)
    {
        latest_detections_.clear();
        latest_detections_.reserve(msg->detections.size());
        for (const auto &det : msg->detections)
        {
            if (det.results.empty())
                continue;
            double best_score = -1.0;
            std::string best_label;
            for (const auto &res : det.results)
            {
                if (res.hypothesis.score > best_score)
                {
                    best_score = res.hypothesis.score;
                    best_label = res.hypothesis.class_id;
                }
            }
            if (best_score < 0.0)
                continue;

            const double cx = det.bbox.center.position.x;
            const double cy = det.bbox.center.position.y;
            const double half_sx = 0.5 * det.bbox.size_x;
            const double half_sy = 0.5 * det.bbox.size_y;
            if (half_sx <= 0.0 || half_sy <= 0.0)
                continue;

            SemanticDetection2D sd;
            sd.u_min = cx - half_sx;
            sd.v_min = cy - half_sy;
            sd.u_max = cx + half_sx;
            sd.v_max = cy + half_sy;
            sd.raw_label = best_label;
            sd.semantic_class = parseSemanticClass(best_label);
            sd.score = best_score;
            latest_detections_.push_back(std::move(sd));
        }
        last_detection_receive_ = steadyNowSec();
        has_detections_ = true;
    }

    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg)
    {
        if (msg->width == 0 || msg->height == 0 || msg->k[0] <= 0.0 || msg->k[4] <= 0.0)
            return;
        CameraIntrinsics intr;
        intr.image_width = static_cast<int>(msg->width);
        intr.image_height = static_cast<int>(msg->height);
        intr.fx = msg->k[0];
        intr.fy = msg->k[4];
        intr.cx = msg->k[2];
        intr.cy = msg->k[5];
        semantic_fuser_.updateIntrinsics(intr);
    }

    void cloudCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
    {
        const double t_start = steadyNowSec();
        const bool odom_fresh = has_odom_ && ((t_start - last_odom_receive_) <= odom_timeout_);
        if (!odom_fresh && has_odom_)
        {
            odom_was_stale_ = true;
        }

        if (!odom_fresh && !allow_stationary_without_odom_)
        {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "Waiting for fresh odometry on %s (allow_stationary_without_odom=false).",
                                 odom_topic_.c_str());
            return;
        }

        const bool use_world_frame = odom_fresh && cloud_in_body_frame_;
        if (has_prev_frame_mode_ && use_world_frame != prev_use_world_frame_)
        {
            tracker_.reset();
            evaluator_.reset();
            last_cloud_time_ = -1.0;
        }
        prev_use_world_frame_ = use_world_frame;
        has_prev_frame_mode_ = true;

        if (!hasXYZFields(*msg))
        {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "PointCloud2 on %s missing x/y/z fields.", cloud_topic_.c_str());
            return;
        }

        // Read x, y, z cleanly via PointCloud2ConstIterator (layout-agnostic)
        std::vector<Point3D> raw_points;
        const size_t total_pts = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
        raw_points.reserve(total_pts);
        sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
        sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
        sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");
        for (size_t i = 0; i < total_pts; ++i, ++iter_x, ++iter_y, ++iter_z)
        {
            raw_points.push_back(Point3D{
                static_cast<double>(*iter_x),
                static_cast<double>(*iter_y),
                static_cast<double>(*iter_z)});
        }

        const auto filtered_2d = tracker_.filterPoints(raw_points);
        auto clusters = tracker_.clusterPoints(filtered_2d);

        OdomSample interp_odom{0.0, robot_x_, robot_y_, robot_yaw_, robot_speed_, robot_yaw_rate_};
        double interp_gap_sec = 0.0;
        if (odom_fresh)
        {
            const double cloud_stamp_sec = rclcpp::Time(msg->header.stamp).seconds();
            interpolateOdom(cloud_stamp_sec, interp_odom, interp_gap_sec);
        }

        const double eval_rx = use_world_frame ? interp_odom.x : 0.0;
        const double eval_ry = use_world_frame ? interp_odom.y : 0.0;
        const double eval_ryaw = use_world_frame ? interp_odom.yaw : 0.0;
        const double eval_rspeed = odom_fresh ? interp_odom.speed : 0.0;
        const double eval_yaw_rate = odom_fresh ? interp_odom.yaw_rate : 0.0;

        if (use_world_frame)
        {
            for (auto &c : clusters)
            {
                c = ClusterTracker::transformClusterToWorld(c, eval_rx, eval_ry, eval_ryaw);
            }
        }

        const double dt = (last_cloud_time_ > 0.0) ? (t_start - last_cloud_time_) : 0.1;
        last_cloud_time_ = t_start;
        EgoMotionContext ego;
        ego.valid = use_world_frame;
        ego.x = eval_rx;
        ego.y = eval_ry;
        ego.vx = eval_rspeed * std::cos(eval_ryaw);
        ego.vy = eval_rspeed * std::sin(eval_ryaw);
        ego.yaw_rate = eval_yaw_rate;
        ego.odom_gap_sec = std::max(interp_gap_sec, pending_odom_gap_sec_);
        pending_odom_gap_sec_ = 0.0;
        tracker_.update(clusters, dt, ego);

        auto all_tracks = tracker_.tracks();
        const bool semantic_enabled = semantic_fuser_.config().enabled;
        const bool semantic_active =
            semantic_enabled && has_detections_ && ((t_start - last_detection_receive_) <= detection_timeout_);
        if (semantic_enabled)
        {
            semantic_fuser_.fuse(all_tracks, latest_detections_, semantic_active,
                                 eval_rx, eval_ry, eval_ryaw, use_world_frame, t_start);
            tracker_.applySemanticUpdates(all_tracks);
        }

        std::vector<TrackedObstacle> dyn_tracks;
        std::vector<TrackedObstacle> eval_tracks;
        dyn_tracks.reserve(all_tracks.size());
        eval_tracks.reserve(all_tracks.size());
        for (const auto &tr : all_tracks)
        {
            if (tr.missed_frames > 0)
                continue;
            if (tr.is_dynamic)
                dyn_tracks.push_back(tr);
            if (tr.is_dynamic || tr.semantic_class != SemanticClass::UNKNOWN)
                eval_tracks.push_back(tr);
        }
        const auto predictions = predictor_.predictAll(eval_tracks);

        // Build static obstacle points in the evaluation frame (exclude points inside dynamic tracks)
        std::vector<Point2D> static_points;
        static_points.reserve(filtered_2d.size());
        for (const auto &pt : filtered_2d)
        {
            const Point2D eval_pt = use_world_frame
                                        ? ClusterTracker::transformPointToWorld(pt, eval_rx, eval_ry, eval_ryaw)
                                        : pt;
            bool inside_dynamic = false;
            for (const auto &dyn : dyn_tracks)
            {
                const double r = dyn.radius + 0.15;
                const double dx = eval_pt.x - dyn.x;
                const double dy = eval_pt.y - dyn.y;
                if (dx * dx + dy * dy <= r * r)
                {
                    inside_dynamic = true;
                    break;
                }
            }
            if (!inside_dynamic)
            {
                static_points.push_back(eval_pt);
            }
        }

        // Build reference corridor path in evaluation frame (empty -> straight-ahead fallback)
        std::vector<Point2D> ref_path;
        const bool path_fresh = (last_path_receive_ > 0.0) && ((t_start - last_path_receive_) <= path_timeout_);
        if (path_fresh && latest_path_points_.size() >= 2)
        {
            ref_path.reserve(latest_path_points_.size());
            const bool transform_path = use_world_frame && path_in_body_frame_ &&
                                        (latest_path_frame_.empty() || latest_path_frame_ != odom_frame_id_);
            for (const auto &p : latest_path_points_)
            {
                ref_path.push_back(transform_path
                                       ? ClusterTracker::transformPointToWorld(p, eval_rx, eval_ry, eval_ryaw)
                                       : p);
            }
        }

        const SafetyDecision decision = evaluator_.evaluate(
            eval_rx, eval_ry, eval_ryaw, eval_rspeed, ref_path, predictions, static_points, t_start);

        const double proc_ms = (steadyNowSec() - t_start) * 1000.0;

        // Publish stop request
        std_msgs::msg::Bool stop_msg;
        stop_msg.data = decision.should_stop;
        pub_stop_->publish(stop_msg);

        // Publish diagnostics status
        publishStatus(decision, filtered_2d.size(), proc_ms, odom_fresh, semantic_enabled, semantic_active);

        // Publish RViz markers
        if (publish_markers_ && pub_markers_->get_subscription_count() > 0)
        {
            const std::string marker_frame =
                use_world_frame ? (odom_frame_id_.empty() ? "odom" : odom_frame_id_)
                                : (msg->header.frame_id.empty() ? default_marker_frame_ : msg->header.frame_id);
            publishMarkers(marker_frame, eval_rx, eval_ry, all_tracks, predictions, decision);
        }
    }

    void publishStatus(const SafetyDecision &decision,
                       size_t cloud_points,
                       double proc_ms,
                       bool odom_fresh,
                       bool semantic_enabled,
                       bool semantic_active)
    {
        diagnostic_msgs::msg::DiagnosticArray arr;
        arr.header.stamp = now();

        diagnostic_msgs::msg::DiagnosticStatus st;
        st.name = "intent_safety_guard";
        st.hardware_id = "d1m_safety_guard";
        st.level = decision.should_stop ? diagnostic_msgs::msg::DiagnosticStatus::WARN
                                        : diagnostic_msgs::msg::DiagnosticStatus::OK;
        st.message = decision.should_stop ? ("HOLD: " + decision.reason) : "CLEAR";

        auto addKV = [&st](const std::string &k, const std::string &v)
        {
            diagnostic_msgs::msg::KeyValue kv;
            kv.key = k;
            kv.value = v;
            st.values.push_back(kv);
        };

        addKV("state", guardStateName(decision.state));
        addKV("reason", decision.reason);
        addKV("should_stop", decision.should_stop ? "true" : "false");
        addKV("dynamic_count", std::to_string(decision.dynamic_count));
        addKV("crossing_count", std::to_string(decision.crossing_count));
        addKV("min_ttc", formatDouble(decision.min_ttc, 3));
        addKV("passable_width", formatDouble(decision.passable_width, 3));
        addKV("cloud_points", std::to_string(cloud_points));
        addKV("processing_ms", formatDouble(proc_ms, 2));
        addKV("odom_fresh", odom_fresh ? "true" : "false");
        addKV("semantic_enabled", semantic_enabled ? "true" : "false");
        addKV("semantic_active", semantic_active ? "true" : "false");
        addKV("semantic_matched_count", std::to_string(decision.semantic_matched_count));
        addKV("person_count", std::to_string(decision.person_count));
        addKV("vehicle_count", std::to_string(decision.vehicle_count));

        arr.status.push_back(st);
        pub_status_->publish(arr);
    }

    void publishMarkers(const std::string &frame_id,
                        double ego_x, double ego_y,
                        const std::vector<TrackedObstacle> &tracks,
                        const std::vector<ObstaclePrediction> &predictions,
                        const SafetyDecision &decision)
    {
        visualization_msgs::msg::MarkerArray arr;
        const auto stamp = now();

        visualization_msgs::msg::Marker clear_marker;
        clear_marker.header.frame_id = frame_id;
        clear_marker.header.stamp = stamp;
        clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        arr.markers.push_back(clear_marker);

        int id = 1;
        for (const auto &tr : tracks)
        {
            if (tr.missed_frames > 0)
                continue;

            visualization_msgs::msg::Marker cyl;
            cyl.header.frame_id = frame_id;
            cyl.header.stamp = stamp;
            cyl.ns = "tracked_obstacles";
            cyl.id = id++;
            cyl.type = visualization_msgs::msg::Marker::CYLINDER;
            cyl.action = visualization_msgs::msg::Marker::ADD;
            cyl.pose.position.x = tr.x;
            cyl.pose.position.y = tr.y;
            cyl.pose.position.z = 0.5;
            cyl.pose.orientation.w = 1.0;
            cyl.scale.x = 2.0 * tr.radius;
            cyl.scale.y = 2.0 * tr.radius;
            cyl.scale.z = 1.0;
            if (tr.semantic_class == SemanticClass::PERSON)
            {
                cyl.color.r = 1.0f;
                cyl.color.g = 0.0f;
                cyl.color.b = 1.0f;
                cyl.color.a = 0.80f;
            }
            else if (tr.semantic_class == SemanticClass::VEHICLE)
            {
                cyl.color.r = 0.0f;
                cyl.color.g = 0.9f;
                cyl.color.b = 1.0f;
                cyl.color.a = 0.80f;
            }
            else if (tr.semantic_class == SemanticClass::ANIMAL)
            {
                cyl.color.r = 1.0f;
                cyl.color.g = 0.65f;
                cyl.color.b = 0.0f;
                cyl.color.a = 0.80f;
            }
            else if (tr.semantic_class == SemanticClass::STATIC_OBJECT)
            {
                cyl.color.r = 0.6f;
                cyl.color.g = 0.6f;
                cyl.color.b = 0.6f;
                cyl.color.a = 0.45f;
            }
            else if (tr.is_dynamic)
            {
                cyl.color.r = 1.0f;
                cyl.color.g = decision.should_stop ? 0.1f : 0.6f;
                cyl.color.b = 0.1f;
                cyl.color.a = 0.75f;
            }
            else
            {
                cyl.color.r = 0.4f;
                cyl.color.g = 0.7f;
                cyl.color.b = 1.0f;
                cyl.color.a = 0.35f;
            }
            arr.markers.push_back(cyl);

            if (tr.semantic_class != SemanticClass::UNKNOWN)
            {
                visualization_msgs::msg::Marker label;
                label.header.frame_id = frame_id;
                label.header.stamp = stamp;
                label.ns = "semantic_labels";
                label.id = id++;
                label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
                label.action = visualization_msgs::msg::Marker::ADD;
                label.pose.position.x = tr.x;
                label.pose.position.y = tr.y;
                label.pose.position.z = 1.3;
                label.pose.orientation.w = 1.0;
                label.scale.z = 0.25;
                label.color.r = 1.0f;
                label.color.g = 1.0f;
                label.color.b = 1.0f;
                label.color.a = 0.95f;
                label.text = std::string(semanticClassName(tr.semantic_class)) + " " +
                             formatDouble(tr.semantic_confidence, 2);
                arr.markers.push_back(label);
            }

            if (tr.is_dynamic && tr.speed > 0.05)
            {
                visualization_msgs::msg::Marker arrow;
                arrow.header.frame_id = frame_id;
                arrow.header.stamp = stamp;
                arrow.ns = "velocities";
                arrow.id = id++;
                arrow.type = visualization_msgs::msg::Marker::ARROW;
                arrow.action = visualization_msgs::msg::Marker::ADD;
                geometry_msgs::msg::Point p0, p1;
                p0.x = tr.x;
                p0.y = tr.y;
                p0.z = 0.6;
                p1.x = tr.x + tr.vx;
                p1.y = tr.y + tr.vy;
                p1.z = 0.6;
                arrow.points.push_back(p0);
                arrow.points.push_back(p1);
                arrow.scale.x = 0.05;
                arrow.scale.y = 0.10;
                arrow.scale.z = 0.15;
                arrow.color.r = 1.0f;
                arrow.color.g = 0.9f;
                arrow.color.b = 0.0f;
                arrow.color.a = 0.9f;
                arr.markers.push_back(arrow);
            }
        }

        for (const auto &pred : predictions)
        {
            if (pred.is_dynamic)
            {
                visualization_msgs::msg::Marker label;
                label.header = clear_marker.header;
                label.ns = "intent_probabilities";
                label.id = id++;
                label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
                label.action = visualization_msgs::msg::Marker::ADD;
                label.pose.position.x = pred.x;
                label.pose.position.y = pred.y;
                label.pose.position.z = pred.semantic_class == SemanticClass::UNKNOWN ? 1.35 : 1.65;
                label.pose.orientation.w = 1.0;
                label.scale.z = 0.22;
                label.color.r = 1.0f;
                label.color.g = 1.0f;
                label.color.b = 1.0f;
                label.color.a = 0.95f;
                const auto &probs = pred.intent_probs;
                label.text = "ID#" + std::to_string(pred.track_id) +
                             " F:" + formatDouble(probs[static_cast<int>(IntentType::FORWARD)], 2) +
                             " L:" + formatDouble(probs[static_cast<int>(IntentType::LEFT)], 2) +
                             " R:" + formatDouble(probs[static_cast<int>(IntentType::RIGHT)], 2) +
                             " S:" + formatDouble(probs[static_cast<int>(IntentType::STOP)], 2);
                arr.markers.push_back(label);
            }

            for (const auto &traj : pred.trajectories)
            {
                if (traj.probability < 0.10 || traj.steps.size() < 2)
                    continue;

                visualization_msgs::msg::Marker line;
                line.header.frame_id = frame_id;
                line.header.stamp = stamp;
                line.ns = "intent_trajectories";
                line.id = id++;
                line.type = visualization_msgs::msg::Marker::LINE_STRIP;
                line.action = visualization_msgs::msg::Marker::ADD;
                line.pose.orientation.w = 1.0;
                line.scale.x = 0.04;
                line.color = intentColor(traj.intent, static_cast<float>(std::clamp(traj.probability, 0.2, 1.0)));
                for (const auto &step : traj.steps)
                {
                    geometry_msgs::msg::Point p;
                    p.x = step.x;
                    p.y = step.y;
                    p.z = 0.35;
                    line.points.push_back(p);
                }
                arr.markers.push_back(line);

                if (traj.probability < 0.15)
                    continue;

                const size_t last = traj.steps.size() - 1;
                const std::array<size_t, 3> horizon_indices{last / 3, 2 * last / 3, last};
                size_t previous_index = traj.steps.size();
                for (const size_t index : horizon_indices)
                {
                    if (index == previous_index)
                        continue;
                    previous_index = index;
                    const auto &step = traj.steps[index];

                    visualization_msgs::msg::Marker ring;
                    ring.header = clear_marker.header;
                    ring.ns = "intent_uncertainty";
                    ring.id = id++;
                    ring.type = visualization_msgs::msg::Marker::LINE_STRIP;
                    ring.action = visualization_msgs::msg::Marker::ADD;
                    ring.pose.position.x = step.x;
                    ring.pose.position.y = step.y;
                    ring.pose.position.z = 0.25;
                    ring.pose.orientation.w = 1.0;
                    ring.scale.x = 0.025;
                    ring.color = intentColor(traj.intent, 0.45f);
                    ring.points = circlePoints(step.radius);
                    arr.markers.push_back(std::move(ring));
                }
            }
        }

        visualization_msgs::msg::Marker status;
        status.header = clear_marker.header;
        status.ns = "safety_status";
        status.id = id++;
        status.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        status.action = visualization_msgs::msg::Marker::ADD;
        status.pose.position.x = ego_x;
        status.pose.position.y = ego_y;
        status.pose.position.z = 2.2;
        status.pose.orientation.w = 1.0;
        status.scale.z = 0.35;
        status.color.r = decision.should_stop ? 1.0f : 0.2f;
        status.color.g = decision.should_stop ? 0.2f : 1.0f;
        status.color.b = 0.2f;
        status.color.a = 1.0f;
        const std::string dynamic_count = " dyn=" + std::to_string(decision.dynamic_count);
        if (decision.should_stop)
        {
            const std::string ttc =
                std::isfinite(decision.min_ttc) ? formatDouble(decision.min_ttc, 2) + "s" : "inf";
            status.text = "HOLD [" + decision.reason + "] TTC=" + ttc + dynamic_count;
        }
        else
        {
            status.text = "CLEAR" + dynamic_count;
        }
        arr.markers.push_back(status);

        visualization_msgs::msg::Marker ego_ring;
        ego_ring.header = status.header;
        ego_ring.ns = status.ns;
        ego_ring.id = id++;
        ego_ring.type = visualization_msgs::msg::Marker::LINE_STRIP;
        ego_ring.action = visualization_msgs::msg::Marker::ADD;
        ego_ring.pose = status.pose;
        ego_ring.pose.position.z = 0.1;
        ego_ring.scale.x = 0.05;
        ego_ring.color = status.color;
        ego_ring.points = circlePoints(0.35);
        arr.markers.push_back(std::move(ego_ring));

        pub_markers_->publish(arr);
    }

    // Parameters
    std::string cloud_topic_;
    std::string odom_topic_;
    std::string path_topic_;
    std::string detection_topic_;
    std::string camera_info_topic_;
    bool cloud_in_body_frame_ = true;
    bool path_in_body_frame_ = true;
    bool allow_stationary_without_odom_ = true;
    double odom_timeout_ = 0.5;
    double path_timeout_ = 0.5;
    double detection_timeout_ = 0.5;
    bool publish_markers_ = true;
    std::string default_marker_frame_ = "body";

    // State
    ClusterTracker tracker_;
    SemanticFuser semantic_fuser_;
    IntentPredictor predictor_;
    RiskEvaluator evaluator_;

    bool has_odom_ = false;
    bool odom_was_stale_ = false;
    double pending_odom_gap_sec_ = 0.0;
    double last_odom_receive_ = -1.0;
    double robot_x_ = 0.0;
    double robot_y_ = 0.0;
    double robot_yaw_ = 0.0;
    double robot_speed_ = 0.0;
    double robot_yaw_rate_ = 0.0;
    std::deque<OdomSample> odom_buffer_;
    std::string odom_frame_id_ = "odom";

    double last_path_receive_ = -1.0;
    std::vector<Point2D> latest_path_points_;
    std::string latest_path_frame_;

    bool has_detections_ = false;
    double last_detection_receive_ = -1.0;
    std::vector<SemanticDetection2D> latest_detections_;

    double last_cloud_time_ = -1.0;
    bool has_prev_frame_mode_ = false;
    bool prev_use_world_frame_ = false;

    // ROS interfaces
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr sub_path_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr sub_detections_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_camera_info_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_stop_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr pub_status_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_markers_;
};

} // namespace intent_safety_guard

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<intent_safety_guard::SafetyGuardNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
