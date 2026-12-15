#pragma once

#include "intent_safety_guard/types.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace intent_safety_guard
{

struct CameraIntrinsics
{
    int image_width = 640;
    int image_height = 480;
    double fx = 550.0;
    double fy = 550.0;
    double cx = 320.0;
    double cy = 240.0;
};

struct SemanticFuserConfig
{
    bool enabled = false;
    CameraIntrinsics intrinsics;

    // Camera pose in robot body frame (+X forward, +Y left, +Z up)
    double cam_x = 0.35;
    double cam_y = 0.0;
    double cam_z = 0.45;
    double cam_roll_deg = 0.0;
    double cam_pitch_deg = 0.0;
    double cam_yaw_deg = 0.0;

    // Projection height band for 3D track cylinder
    double obj_z_min = 0.15;
    double obj_z_max = 1.65;
    double min_depth = 0.25;

    // 2D-3D association thresholds
    double min_detection_score = 0.40;
    double min_iou = 0.08;
    double bbox_expand_ratio = 0.15;

    // Temporal fusion
    double semantic_hold_duration = 1.0;
    double confidence_alpha = 0.60;

    // Semantic-assisted dynamic voting
    double high_confidence_thresh = 0.55;
    double semantic_dynamic_speed_thresh = 0.18;
    int semantic_min_track_frames = 2;
    double static_suppress_speed_thresh = 0.55;
};

class SemanticFuser
{
  public:
    explicit SemanticFuser(const SemanticFuserConfig &cfg = SemanticFuserConfig())
    {
        setConfig(cfg);
    }

    const SemanticFuserConfig &config() const { return cfg_; }

    void setConfig(const SemanticFuserConfig &cfg)
    {
        cfg_ = cfg;
        cfg_.min_depth = std::max(0.05, cfg_.min_depth);
        cfg_.min_detection_score = std::clamp(cfg_.min_detection_score, 0.0, 1.0);
        cfg_.min_iou = std::clamp(cfg_.min_iou, 0.0, 1.0);
        cfg_.bbox_expand_ratio = std::max(0.0, cfg_.bbox_expand_ratio);
        cfg_.semantic_hold_duration = std::max(0.0, cfg_.semantic_hold_duration);
        cfg_.confidence_alpha = std::clamp(cfg_.confidence_alpha, 0.0, 1.0);
        cfg_.high_confidence_thresh = std::clamp(cfg_.high_confidence_thresh, 0.0, 1.0);
        cfg_.semantic_min_track_frames = std::max(1, cfg_.semantic_min_track_frames);
        rebuildExtrinsics();
    }

    void updateIntrinsics(const CameraIntrinsics &intr)
    {
        if (intr.image_width <= 0 || intr.image_height <= 0 || intr.fx <= 0.0 || intr.fy <= 0.0)
            return;
        cfg_.intrinsics = intr;
    }

    bool projectTrackToImage(const TrackedObstacle &track,
                             double robot_x,
                             double robot_y,
                             double robot_yaw,
                             bool tracks_in_world_frame,
                             double &u_min,
                             double &v_min,
                             double &u_max,
                             double &v_max) const
    {
        double bx = track.x;
        double by = track.y;
        if (tracks_in_world_frame)
        {
            const double dx = track.x - robot_x;
            const double dy = track.y - robot_y;
            const double cos_y = std::cos(robot_yaw);
            const double sin_y = std::sin(robot_yaw);
            bx = cos_y * dx + sin_y * dy;
            by = -sin_y * dx + cos_y * dy;
        }

        const double r = std::max(0.10, track.radius);
        const std::array<double, 2> z_vals{cfg_.obj_z_min, cfg_.obj_z_max};
        const std::array<std::pair<double, double>, 5> xy_offsets{{
            {-r, -r},
            {-r, r},
            {r, -r},
            {r, r},
            {0.0, 0.0},
        }};

        double raw_u_min = std::numeric_limits<double>::infinity();
        double raw_v_min = std::numeric_limits<double>::infinity();
        double raw_u_max = -std::numeric_limits<double>::infinity();
        double raw_v_max = -std::numeric_limits<double>::infinity();
        int valid_pts = 0;

        for (double z : z_vals)
        {
            for (const auto &off : xy_offsets)
            {
                const Eigen::Vector3d p_body(bx + off.first, by + off.second, z);
                const Eigen::Vector3d p_cam = R_body_to_cam_ * (p_body - t_cam_in_body_);
                // Camera optical frame: +Z forward, +X right, +Y down
                const double x_opt = -p_cam.y();
                const double y_opt = -p_cam.z();
                const double z_opt = p_cam.x();
                if (z_opt < cfg_.min_depth)
                    continue;

                const double u = cfg_.intrinsics.fx * (x_opt / z_opt) + cfg_.intrinsics.cx;
                const double v = cfg_.intrinsics.fy * (y_opt / z_opt) + cfg_.intrinsics.cy;
                raw_u_min = std::min(raw_u_min, u);
                raw_v_min = std::min(raw_v_min, v);
                raw_u_max = std::max(raw_u_max, u);
                raw_v_max = std::max(raw_v_max, v);
                valid_pts += 1;
            }
        }

        if (valid_pts == 0)
            return false;

        const double w = static_cast<double>(cfg_.intrinsics.image_width);
        const double h = static_cast<double>(cfg_.intrinsics.image_height);
        if (raw_u_max <= 0.0 || raw_u_min >= w || raw_v_max <= 0.0 || raw_v_min >= h)
            return false;

        u_min = std::clamp(raw_u_min, 0.0, w);
        v_min = std::clamp(raw_v_min, 0.0, h);
        u_max = std::clamp(raw_u_max, 0.0, w);
        v_max = std::clamp(raw_v_max, 0.0, h);
        return (u_max > u_min + 1e-3) && (v_max > v_min + 1e-3);
    }

    int fuse(std::vector<TrackedObstacle> &tracks,
             const std::vector<SemanticDetection2D> &detections,
             bool detections_fresh,
             double robot_x,
             double robot_y,
             double robot_yaw,
             bool tracks_in_world_frame,
             double now_sec) const
    {
        if (!cfg_.enabled)
            return 0;

        std::vector<uint8_t> track_matched(tracks.size(), 0);

        if (detections_fresh && !detections.empty())
        {
            struct MatchCandidate
            {
                size_t track_idx;
                size_t det_idx;
                double score;
            };
            std::vector<MatchCandidate> candidates;
            candidates.reserve(tracks.size() * detections.size());

            for (size_t ti = 0; ti < tracks.size(); ++ti)
            {
                if (tracks[ti].missed_frames > 0)
                    continue;
                double tu0 = 0.0, tv0 = 0.0, tu1 = 0.0, tv1 = 0.0;
                if (!projectTrackToImage(tracks[ti], robot_x, robot_y, robot_yaw, tracks_in_world_frame,
                                         tu0, tv0, tu1, tv1))
                    continue;

                const double tc_u = 0.5 * (tu0 + tu1);
                const double tc_v = 0.5 * (tv0 + tv1);

                for (size_t di = 0; di < detections.size(); ++di)
                {
                    const auto &det = detections[di];
                    if (det.score < cfg_.min_detection_score)
                        continue;
                    if (det.u_max <= det.u_min || det.v_max <= det.v_min)
                        continue;

                    const double iou = computeIoU(tu0, tv0, tu1, tv1, det.u_min, det.v_min, det.u_max, det.v_max);
                    const double dw = det.u_max - det.u_min;
                    const double dh = det.v_max - det.v_min;
                    const double ex_u0 = det.u_min - cfg_.bbox_expand_ratio * dw;
                    const double ex_u1 = det.u_max + cfg_.bbox_expand_ratio * dw;
                    const double ex_v0 = det.v_min - cfg_.bbox_expand_ratio * dh;
                    const double ex_v1 = det.v_max + cfg_.bbox_expand_ratio * dh;
                    const bool center_in =
                        (tc_u >= ex_u0 && tc_u <= ex_u1 && tc_v >= ex_v0 && tc_v <= ex_v1);

                    if (iou >= cfg_.min_iou || center_in)
                    {
                        const double match_score = iou + (center_in ? 0.25 : 0.0);
                        candidates.push_back(MatchCandidate{ti, di, match_score});
                    }
                }
            }

            std::sort(candidates.begin(), candidates.end(),
                      [](const MatchCandidate &a, const MatchCandidate &b) { return a.score > b.score; });

            std::vector<uint8_t> det_matched(detections.size(), 0);
            for (const auto &cand : candidates)
            {
                if (track_matched[cand.track_idx] || det_matched[cand.det_idx])
                    continue;
                track_matched[cand.track_idx] = 1;
                det_matched[cand.det_idx] = 1;

                auto &tr = tracks[cand.track_idx];
                const auto &det = detections[cand.det_idx];
                if (det.semantic_class != SemanticClass::UNKNOWN)
                {
                    if (tr.semantic_class == det.semantic_class)
                    {
                        tr.semantic_confidence =
                            cfg_.confidence_alpha * det.score +
                            (1.0 - cfg_.confidence_alpha) * tr.semantic_confidence;
                    }
                    else
                    {
                        tr.semantic_class = det.semantic_class;
                        tr.semantic_confidence = det.score;
                    }
                    tr.semantic_last_seen = now_sec;
                }
            }
        }

        int matched_count = 0;
        for (size_t ti = 0; ti < tracks.size(); ++ti)
        {
            auto &tr = tracks[ti];
            if (!track_matched[ti] && tr.semantic_class != SemanticClass::UNKNOWN)
            {
                if (tr.semantic_last_seen < 0.0 ||
                    (now_sec - tr.semantic_last_seen) > cfg_.semantic_hold_duration)
                {
                    tr.semantic_class = SemanticClass::UNKNOWN;
                    tr.semantic_confidence = 0.0;
                    tr.semantic_last_seen = -1.0;
                }
            }

            // Semantic-assisted dynamic promotion & static false-positive suppression
            const bool is_moving_agent_class =
                (tr.semantic_class == SemanticClass::PERSON ||
                 tr.semantic_class == SemanticClass::VEHICLE ||
                 tr.semantic_class == SemanticClass::ANIMAL);
            if (is_moving_agent_class &&
                tr.semantic_confidence >= cfg_.high_confidence_thresh &&
                tr.age_frames >= cfg_.semantic_min_track_frames &&
                tr.speed >= cfg_.semantic_dynamic_speed_thresh)
            {
                tr.is_dynamic = true;
            }
            else if (tr.semantic_class == SemanticClass::STATIC_OBJECT &&
                     tr.semantic_confidence >= cfg_.high_confidence_thresh &&
                     tr.speed < cfg_.static_suppress_speed_thresh)
            {
                tr.is_dynamic = false;
            }

            if (tr.semantic_class != SemanticClass::UNKNOWN)
            {
                matched_count += 1;
            }
        }

        return matched_count;
    }

  private:
    static double computeIoU(double ax0, double ay0, double ax1, double ay1,
                             double bx0, double by0, double bx1, double by1)
    {
        const double ix0 = std::max(ax0, bx0);
        const double iy0 = std::max(ay0, by0);
        const double ix1 = std::min(ax1, bx1);
        const double iy1 = std::min(ay1, by1);
        const double iw = std::max(0.0, ix1 - ix0);
        const double ih = std::max(0.0, iy1 - iy0);
        const double inter = iw * ih;
        if (inter <= 0.0)
            return 0.0;
        const double area_a = std::max(0.0, ax1 - ax0) * std::max(0.0, ay1 - ay0);
        const double area_b = std::max(0.0, bx1 - bx0) * std::max(0.0, by1 - by0);
        const double denom = area_a + area_b - inter;
        return denom > 1e-9 ? (inter / denom) : 0.0;
    }

    void rebuildExtrinsics()
    {
        t_cam_in_body_ = Eigen::Vector3d(cfg_.cam_x, cfg_.cam_y, cfg_.cam_z);
        const double r = cfg_.cam_roll_deg * M_PI / 180.0;
        const double p = cfg_.cam_pitch_deg * M_PI / 180.0;
        const double y = cfg_.cam_yaw_deg * M_PI / 180.0;
        const Eigen::Matrix3d R_cam_in_body =
            (Eigen::AngleAxisd(y, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(p, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(r, Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        R_body_to_cam_ = R_cam_in_body.transpose();
    }

    SemanticFuserConfig cfg_;
    Eigen::Vector3d t_cam_in_body_ = Eigen::Vector3d(0.35, 0.0, 0.45);
    Eigen::Matrix3d R_body_to_cam_ = Eigen::Matrix3d::Identity();
};

} // namespace intent_safety_guard
