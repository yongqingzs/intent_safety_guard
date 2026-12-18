#pragma once

#include "intent_safety_guard/types.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace intent_safety_guard
{

struct ClusterTrackerConfig
{
    // 3D -> 2D ROI filtering
    double z_min = 0.15;
    double z_max = 1.80;
    double max_range = 8.0;

    // Ego exclusion box (in sensor/body frame)
    double ego_x_min = -0.55;
    double ego_x_max = 0.55;
    double ego_y_min = -0.40;
    double ego_y_max = 0.40;

    // 2D grid downsampling before clustering (0 disables)
    double voxel_leaf_size = 0.08;

    // Spatial-hash DBSCAN / connected-component clustering
    double cluster_eps = 0.35;
    int cluster_min_points = 4;
    double max_cluster_size = 1.6;
    double min_cluster_radius = 0.18;

    // Association & Constant-Velocity Kalman Filter
    double max_association_dist = 0.90;
    double max_size_diff = 0.80;
    double process_noise_pos = 0.08;
    double process_noise_vel = 0.80;
    double meas_noise_pos = 0.05;
    int history_length = 12;

    // Multi-frame dynamic classification
    int min_track_frames = 3;
    double dynamic_speed_thresh = 0.30;
    double max_plausible_speed = 4.50;
    double min_displacement_for_dynamic = 0.15;
    int max_missed_frames = 4;

    // Ego yaw-rate adaptive thresholds & FOV-edge co-moving drift suppression
    double yaw_rate_speed_gain = 0.14;
    double yaw_rate_disp_gain = 0.08;
    double edge_gate_margin = 0.80;
    double edge_ego_vel_tol = 0.45;
    double max_odom_gap = 0.35;

    // Zero disables the size-change gate and yaw-rate memory for existing configurations.
    double max_size_change_for_dynamic = 0.0;
    double size_change_ego_speed_gain = 0.0;
    double size_change_prediction_tolerance = 0.0;
    double yaw_rate_decay_sec = 0.0;

    // Point-level velocity voting over matched observations.
    bool point_vote_enabled = false;
    int point_vote_frame_gap = 3;
    double point_vote_vel_thresh = 0.25;
    double point_vote_ratio_thresh = 0.75;
    int point_vote_min_valid_points = 4;
    double point_vote_min_median_speed = 0.25;
    bool point_vote_bidirectional = true;
};

struct EgoMotionContext
{
    bool valid = false;
    double x = 0.0;
    double y = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double yaw_rate = 0.0;
    double odom_gap_sec = 0.0;
};

class ClusterTracker
{
  public:
    explicit ClusterTracker(const ClusterTrackerConfig &cfg = ClusterTrackerConfig())
        : cfg_(cfg)
    {
    }

    const ClusterTrackerConfig &config() const { return cfg_; }
    void setConfig(const ClusterTrackerConfig &cfg) { cfg_ = cfg; }

    void reset()
    {
        tracks_.clear();
        next_id_ = 1;
        effective_abs_wz_ = 0.0;
        yaw_rate_decay_per_sec_ = 0.0;
        track_time_sec_ = 0.0;
    }

    // Filter 3D points (assumed in body/sensor frame) to 2D ROI points excluding ego box.
    std::vector<Point2D> filterPoints(const std::vector<Point3D> &raw_points) const
    {
        std::vector<Point2D> out;
        out.reserve(raw_points.size() / 4 + 16);

        const double max_range_sq = cfg_.max_range * cfg_.max_range;
        const bool use_voxel = cfg_.voxel_leaf_size > 1e-4;
        std::unordered_map<int64_t, bool> occupied_voxels;
        if (use_voxel)
        {
            occupied_voxels.reserve(raw_points.size() / 4 + 16);
        }

        for (const auto &pt : raw_points)
        {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                continue;
            if (pt.z < cfg_.z_min || pt.z > cfg_.z_max)
                continue;
            const double r2 = pt.x * pt.x + pt.y * pt.y;
            if (r2 > max_range_sq)
                continue;
            if (pt.x >= cfg_.ego_x_min && pt.x <= cfg_.ego_x_max &&
                pt.y >= cfg_.ego_y_min && pt.y <= cfg_.ego_y_max)
                continue;

            if (use_voxel)
            {
                const int32_t gx = static_cast<int32_t>(std::floor(pt.x / cfg_.voxel_leaf_size));
                const int32_t gy = static_cast<int32_t>(std::floor(pt.y / cfg_.voxel_leaf_size));
                const int64_t key = packKey(gx, gy);
                if (!occupied_voxels.emplace(key, true).second)
                    continue;
            }
            out.push_back(Point2D{pt.x, pt.y});
        }
        return out;
    }

    // Spatial-hash DBSCAN / connected-component clustering in 2D.
    std::vector<Cluster2D> clusterPoints(const std::vector<Point2D> &points) const
    {
        std::vector<Cluster2D> clusters;
        if (points.empty())
            return clusters;

        const double eps = std::max(0.05, cfg_.cluster_eps);
        const double eps_sq = eps * eps;
        const int min_pts = std::max(1, cfg_.cluster_min_points);

        std::unordered_map<int64_t, std::vector<size_t>> grid;
        grid.reserve(points.size());
        for (size_t i = 0; i < points.size(); ++i)
        {
            const int32_t gx = static_cast<int32_t>(std::floor(points[i].x / eps));
            const int32_t gy = static_cast<int32_t>(std::floor(points[i].y / eps));
            grid[packKey(gx, gy)].push_back(i);
        }

        std::vector<uint8_t> visited(points.size(), 0);
        std::vector<size_t> cluster_indices;
        std::queue<size_t> bfs;

        for (size_t i = 0; i < points.size(); ++i)
        {
            if (visited[i])
                continue;
            visited[i] = 1;
            cluster_indices.clear();
            bfs.push(i);

            while (!bfs.empty())
            {
                const size_t idx = bfs.front();
                bfs.pop();
                cluster_indices.push_back(idx);

                const Point2D &p = points[idx];
                const int32_t gx = static_cast<int32_t>(std::floor(p.x / eps));
                const int32_t gy = static_cast<int32_t>(std::floor(p.y / eps));

                for (int32_t dx = -1; dx <= 1; ++dx)
                {
                    for (int32_t dy = -1; dy <= 1; ++dy)
                    {
                        const auto it = grid.find(packKey(gx + dx, gy + dy));
                        if (it == grid.end())
                            continue;
                        for (size_t nb : it->second)
                        {
                            if (visited[nb])
                                continue;
                            const double ddx = points[nb].x - p.x;
                            const double ddy = points[nb].y - p.y;
                            if (ddx * ddx + ddy * ddy <= eps_sq)
                            {
                                visited[nb] = 1;
                                bfs.push(nb);
                            }
                        }
                    }
                }
            }

            if (static_cast<int>(cluster_indices.size()) < min_pts)
                continue;

            double min_x = std::numeric_limits<double>::infinity();
            double max_x = -std::numeric_limits<double>::infinity();
            double min_y = std::numeric_limits<double>::infinity();
            double max_y = -std::numeric_limits<double>::infinity();
            double sum_x = 0.0;
            double sum_y = 0.0;
            for (size_t idx : cluster_indices)
            {
                const Point2D &p = points[idx];
                min_x = std::min(min_x, p.x);
                max_x = std::max(max_x, p.x);
                min_y = std::min(min_y, p.y);
                max_y = std::max(max_y, p.y);
                sum_x += p.x;
                sum_y += p.y;
            }

            const double size_x = max_x - min_x;
            const double size_y = max_y - min_y;
            if (size_x > cfg_.max_cluster_size || size_y > cfg_.max_cluster_size)
                continue;

            Cluster2D c;
            c.cx = sum_x / static_cast<double>(cluster_indices.size());
            c.cy = sum_y / static_cast<double>(cluster_indices.size());
            c.size_x = size_x;
            c.size_y = size_y;
            c.radius = std::max(cfg_.min_cluster_radius, 0.5 * std::hypot(size_x, size_y));
            c.point_count = static_cast<int>(cluster_indices.size());
            c.points.reserve(cluster_indices.size());
            for (size_t idx : cluster_indices)
                c.points.push_back(points[idx]);
            clusters.push_back(std::move(c));
        }

        return clusters;
    }

    static Cluster2D transformClusterToWorld(const Cluster2D &c, double robot_x, double robot_y, double robot_yaw)
    {
        const double cos_y = std::cos(robot_yaw);
        const double sin_y = std::sin(robot_yaw);
        Cluster2D out = c;
        out.cx = robot_x + cos_y * c.cx - sin_y * c.cy;
        out.cy = robot_y + sin_y * c.cx + cos_y * c.cy;
        if (!out.points.empty())
        {
            double min_x = std::numeric_limits<double>::infinity();
            double max_x = -std::numeric_limits<double>::infinity();
            double min_y = std::numeric_limits<double>::infinity();
            double max_y = -std::numeric_limits<double>::infinity();
            for (auto &p : out.points)
            {
                p = Point2D{robot_x + cos_y * p.x - sin_y * p.y,
                            robot_y + sin_y * p.x + cos_y * p.y};
                min_x = std::min(min_x, p.x);
                max_x = std::max(max_x, p.x);
                min_y = std::min(min_y, p.y);
                max_y = std::max(max_y, p.y);
            }
            out.size_x = max_x - min_x;
            out.size_y = max_y - min_y;
            out.radius = 0.5 * std::hypot(out.size_x, out.size_y);
        }
        return out;
    }

    static Point2D transformPointToWorld(const Point2D &p, double robot_x, double robot_y, double robot_yaw)
    {
        const double cos_y = std::cos(robot_yaw);
        const double sin_y = std::sin(robot_yaw);
        return Point2D{
            robot_x + cos_y * p.x - sin_y * p.y,
            robot_y + sin_y * p.x + cos_y * p.y};
    }

    // Update Kalman-filtered tracks with current frame clusters (in tracking frame) and dt (seconds).
    void update(const std::vector<Cluster2D> &clusters,
                double dt,
                const EgoMotionContext &ego = EgoMotionContext())
    {
        // Guard against odom/cloud dropouts: reset stale tracks and seed fresh ones cleanly
        // so large frame jumps do not create spurious dynamic velocities.
        const bool dt_gap = std::isfinite(dt) && dt > cfg_.max_odom_gap;
        const bool odom_gap =
            ego.valid && std::isfinite(ego.odom_gap_sec) && ego.odom_gap_sec > cfg_.max_odom_gap;
        if (cfg_.max_odom_gap > 0.0 && (dt_gap || odom_gap))
        {
            reset();
            for (const auto &cl : clusters)
            {
                tracks_.push_back(spawnTrack(cl));
            }
            return;
        }

        const double safe_dt = std::clamp(std::isfinite(dt) ? dt : 0.1, 0.01, 0.5);
        track_time_sec_ += safe_dt;
        updateEffectiveYawRate(ego, safe_dt);

        // 1. Predict all existing tracks forward via Constant-Velocity KF.
        Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
        F(0, 2) = safe_dt;
        F(1, 3) = safe_dt;

        Eigen::Matrix4d Q = Eigen::Matrix4d::Zero();
        const double q_pos = cfg_.process_noise_pos * safe_dt;
        const double q_vel = cfg_.process_noise_vel * safe_dt;
        Q(0, 0) = q_pos * q_pos;
        Q(1, 1) = q_pos * q_pos;
        Q(2, 2) = q_vel * q_vel;
        Q(3, 3) = q_vel * q_vel;

        for (auto &tr : tracks_)
        {
            tr.state = F * tr.state;
            tr.cov = F * tr.cov * F.transpose() + Q;
            tr.obs.x = tr.state(0);
            tr.obs.y = tr.state(1);
            tr.obs.vx = tr.state(2);
            tr.obs.vy = tr.state(3);
            tr.obs.speed = std::hypot(tr.obs.vx, tr.obs.vy);
        }

        // 2. Greedy nearest-neighbor association with distance & bounding-box size gating.
        struct MatchCandidate
        {
            size_t track_idx;
            size_t cluster_idx;
            double dist;
        };
        std::vector<MatchCandidate> candidates;
        candidates.reserve(tracks_.size() * clusters.size());

        for (size_t ti = 0; ti < tracks_.size(); ++ti)
        {
            const auto &tr = tracks_[ti];
            const double gate = std::min(
                cfg_.max_association_dist + tr.obs.speed * safe_dt,
                cfg_.max_plausible_speed * safe_dt + cfg_.max_association_dist);
            for (size_t ci = 0; ci < clusters.size(); ++ci)
            {
                const auto &cl = clusters[ci];
                const double dist = std::hypot(cl.cx - tr.state(0), cl.cy - tr.state(1));
                if (dist > gate)
                    continue;
                const double size_diff =
                    std::abs(cl.size_x - tr.obs.size_x) + std::abs(cl.size_y - tr.obs.size_y);
                if (size_diff > 2.0 * cfg_.max_size_diff)
                    continue;
                candidates.push_back(MatchCandidate{ti, ci, dist});
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const MatchCandidate &a, const MatchCandidate &b) { return a.dist < b.dist; });

        std::vector<uint8_t> track_matched(tracks_.size(), 0);
        std::vector<uint8_t> cluster_matched(clusters.size(), 0);

        Eigen::Matrix<double, 2, 4> H = Eigen::Matrix<double, 2, 4>::Zero();
        H(0, 0) = 1.0;
        H(1, 1) = 1.0;
        Eigen::Matrix2d R = Eigen::Matrix2d::Identity() * (cfg_.meas_noise_pos * cfg_.meas_noise_pos);

        for (const auto &cand : candidates)
        {
            if (track_matched[cand.track_idx] || cluster_matched[cand.cluster_idx])
                continue;
            track_matched[cand.track_idx] = 1;
            cluster_matched[cand.cluster_idx] = 1;

            auto &tr = tracks_[cand.track_idx];
            const auto &cl = clusters[cand.cluster_idx];
            const bool crop_slip = isCropSlip(tr, cl, ego);
            tr.last_cluster = cl;

            const Eigen::Vector2d z(cl.cx, cl.cy);
            const Eigen::Vector2d innovation = z - H * tr.state;
            const Eigen::Matrix2d S = H * tr.cov * H.transpose() + R;
            const Eigen::Matrix<double, 4, 2> K = tr.cov * H.transpose() * S.inverse();
            tr.cov = (Eigen::Matrix4d::Identity() - K * H) * tr.cov;
            if (crop_slip)
            {
                // Re-anchor on the visible fragment and discard contaminated motion history.
                tr.state.head<2>() = z;
                tr.state.tail<2>().setZero();
                // Treat the new centroid and the retained velocity uncertainty as independent.
                tr.cov.topLeftCorner<2, 2>() = R;
                tr.cov.topRightCorner<2, 2>().setZero();
                tr.cov.bottomLeftCorner<2, 2>().setZero();
                tr.obs.pos_hist.clear();
                tr.obs.vel_hist.clear();
                tr.point_hist.clear();
                tr.obs.age_frames = 0;
                tr.obs.dynamic_votes = 0;
                tr.obs.is_dynamic = false;
            }
            else
            {
                tr.state += K * innovation;
            }

            // Clamp implausible velocity spikes
            const double spd = std::hypot(tr.state(2), tr.state(3));
            if (spd > cfg_.max_plausible_speed && spd > 1e-6)
            {
                const double scale = cfg_.max_plausible_speed / spd;
                tr.state(2) *= scale;
                tr.state(3) *= scale;
            }

            tr.obs.x = tr.state(0);
            tr.obs.y = tr.state(1);
            tr.obs.vx = tr.state(2);
            tr.obs.vy = tr.state(3);
            tr.obs.speed = std::hypot(tr.obs.vx, tr.obs.vy);
            tr.obs.size_x = 0.7 * tr.obs.size_x + 0.3 * cl.size_x;
            tr.obs.size_y = 0.7 * tr.obs.size_y + 0.3 * cl.size_y;
            tr.obs.radius = std::max(cfg_.min_cluster_radius, 0.5 * std::hypot(tr.obs.size_x, tr.obs.size_y));
            tr.obs.age_frames += 1;
            tr.obs.missed_frames = 0;

            appendHistory(tr, cl);
            if (!crop_slip)
                updateDynamicVote(tr, ego);
        }

        // 3. Handle unmatched existing tracks
        for (size_t ti = 0; ti < tracks_.size(); ++ti)
        {
            if (track_matched[ti])
                continue;
            auto &tr = tracks_[ti];
            tr.obs.missed_frames += 1;
            // Decay dynamic votes slowly if missed
            if (tr.obs.dynamic_votes > 0)
                tr.obs.dynamic_votes -= 1;
        }

        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(),
                           [this](const InternalTrack &tr) {
                               return tr.obs.missed_frames > cfg_.max_missed_frames;
                           }),
            tracks_.end());

        // 4. Spawn new tracks for unmatched clusters
        for (size_t ci = 0; ci < clusters.size(); ++ci)
        {
            if (cluster_matched[ci])
                continue;
            tracks_.push_back(spawnTrack(clusters[ci]));
        }
    }

    std::vector<TrackedObstacle> tracks() const
    {
        std::vector<TrackedObstacle> out;
        out.reserve(tracks_.size());
        for (const auto &tr : tracks_)
            out.push_back(tr.obs);
        return out;
    }

    std::vector<TrackedObstacle> dynamicTracks() const
    {
        std::vector<TrackedObstacle> out;
        out.reserve(tracks_.size());
        for (const auto &tr : tracks_)
        {
            if (tr.obs.is_dynamic && tr.obs.missed_frames == 0)
                out.push_back(tr.obs);
        }
        return out;
    }

    void applySemanticUpdates(const std::vector<TrackedObstacle> &updated_tracks)
    {
        for (const auto &upd : updated_tracks)
        {
            for (auto &tr : tracks_)
            {
                if (tr.obs.id == upd.id)
                {
                    tr.obs.semantic_class = upd.semantic_class;
                    tr.obs.semantic_confidence = upd.semantic_confidence;
                    tr.obs.semantic_last_seen = upd.semantic_last_seen;
                    tr.obs.is_dynamic = upd.is_dynamic;
                    break;
                }
            }
        }
    }

  private:
    struct TimedPointSet
    {
        double t_sec;
        double cx;
        double cy;
        std::vector<Point2D> pts;
    };

    struct InternalTrack
    {
        Eigen::Vector4d state = Eigen::Vector4d::Zero();
        Eigen::Matrix4d cov = Eigen::Matrix4d::Identity();
        TrackedObstacle obs;
        Cluster2D last_cluster;
        std::deque<TimedPointSet> point_hist;
    };

    bool isCropSlip(const InternalTrack &tr, const Cluster2D &current,
                    const EgoMotionContext &ego) const
    {
        const double max_change = cfg_.max_size_change_for_dynamic;
        if (max_change <= 0.0)
            return false;

        const auto &prev = tr.last_cluster;
        const double size_change = std::max(std::abs(current.size_x - prev.size_x),
                                            std::abs(current.size_y - prev.size_y));
        if (size_change > max_change)
            return true;

        const double extent = std::max({prev.size_x, prev.size_y, current.size_x, current.size_y});

        // Faster ego translation changes the visible portion of nearby structures more quickly.
        const double ego_speed = ego.valid ? std::hypot(ego.vx, ego.vy) : 0.0;
        const double limit = max_change / (1.0 + std::max(0.0, cfg_.size_change_ego_speed_gain) * ego_speed);
        const double shift = std::hypot(current.cx - prev.cx, current.cy - prev.cy);
        // A single clipped edge shifts a uniformly sampled centroid by half the extent change.
        const bool clipped_edge = extent >= 0.75 * cfg_.max_cluster_size && size_change >= 0.2 * limit &&
                                  shift >= 0.2 * size_change && shift <= 1.25 * size_change;
        // Apply the tighter threshold to motion that does not agree with a confirmed track.
        const double prediction_error = std::hypot(current.cx - tr.state(0), current.cy - tr.state(1));
        const bool consistent_motion = tr.obs.is_dynamic &&
            prediction_error < cfg_.size_change_prediction_tolerance;
        return clipped_edge || ((!cfg_.point_vote_enabled || extent >= 0.60 * cfg_.max_cluster_size) &&
                                size_change > limit && !consistent_motion);
    }

    void updateEffectiveYawRate(const EgoMotionContext &ego, double dt)
    {
        const double abs_wz = ego.valid && std::isfinite(ego.yaw_rate) ? std::abs(ego.yaw_rate) : 0.0;
        if (!ego.valid || cfg_.yaw_rate_decay_sec <= 0.0)
        {
            effective_abs_wz_ = abs_wz;
            yaw_rate_decay_per_sec_ = 0.0;
            return;
        }

        effective_abs_wz_ = std::max(0.0, effective_abs_wz_ - yaw_rate_decay_per_sec_ * dt);
        if (abs_wz >= effective_abs_wz_)
        {
            effective_abs_wz_ = abs_wz;
            yaw_rate_decay_per_sec_ = abs_wz / cfg_.yaw_rate_decay_sec;
        }
    }

    InternalTrack spawnTrack(const Cluster2D &cl)
    {
        InternalTrack tr;
        tr.state << cl.cx, cl.cy, 0.0, 0.0;
        tr.cov = Eigen::Matrix4d::Zero();
        tr.cov(0, 0) = 0.10;
        tr.cov(1, 1) = 0.10;
        tr.cov(2, 2) = 1.50;
        tr.cov(3, 3) = 1.50;

        tr.obs.id = next_id_++;
        tr.obs.x = cl.cx;
        tr.obs.y = cl.cy;
        tr.obs.vx = 0.0;
        tr.obs.vy = 0.0;
        tr.obs.speed = 0.0;
        tr.obs.size_x = cl.size_x;
        tr.obs.size_y = cl.size_y;
        tr.obs.radius = cl.points.empty() ? cl.radius : std::max(cfg_.min_cluster_radius, cl.radius);
        tr.obs.age_frames = 1;
        tr.obs.missed_frames = 0;
        tr.obs.dynamic_votes = 0;
        tr.obs.is_dynamic = false;
        tr.last_cluster = cl;
        appendHistory(tr, cl);
        return tr;
    }

    static int64_t packKey(int32_t gx, int32_t gy)
    {
        return (static_cast<int64_t>(gx) << 32) | static_cast<uint32_t>(gy);
    }

    void appendHistory(InternalTrack &tr, const Cluster2D &cl) const
    {
        auto &obs = tr.obs;
        obs.pos_hist.push_back(Point2D{obs.x, obs.y});
        obs.vel_hist.push_back(Point2D{obs.vx, obs.vy});
        const size_t max_len = static_cast<size_t>(std::max(3, cfg_.history_length));
        while (obs.pos_hist.size() > max_len)
            obs.pos_hist.pop_front();
        while (obs.vel_hist.size() > max_len)
            obs.vel_hist.pop_front();

        tr.point_hist.push_back(TimedPointSet{track_time_sec_, cl.cx, cl.cy, cl.points});
        const size_t max_point_history = static_cast<size_t>(std::max(0, cfg_.history_length));
        while (tr.point_hist.size() > max_point_history)
            tr.point_hist.pop_front();
    }

    bool passesPointVelocityVote(const InternalTrack &tr, double yaw_speed_margin = 0.0) const
    {
        if (!cfg_.point_vote_enabled)
            return true;
        if (tr.point_hist.size() < 3)
            return false;

        const size_t last = tr.point_hist.size() - 1;
        const size_t base_gap = std::min(last, static_cast<size_t>(std::max(1, cfg_.point_vote_frame_gap)));
        const auto &curr = tr.point_hist.back();
        const auto &base_ref = tr.point_hist[last - base_gap];
        const double base_dt = curr.t_sec - base_ref.t_sec;
        if (base_dt <= 1e-3)
            return false;

        const double base_speed = std::hypot(curr.cx - base_ref.cx, curr.cy - base_ref.cy) / base_dt;
        // Give slow targets more time to move past points in their previous footprint.
        const size_t gap = base_speed < 0.80 ? std::min(last, base_gap + 2) : base_gap;
        const size_t ref_idx = last - gap;
        const auto &ref = tr.point_hist[ref_idx];
        const double dt_gap = curr.t_sec - ref.t_sec;
        if (dt_gap <= 1e-3 || curr.pts.empty() || ref.pts.empty())
            return false;

        const Point2D v_box{(curr.cx - ref.cx) / dt_gap, (curr.cy - ref.cy) / dt_gap};
        const double v_box_norm = std::hypot(v_box.x, v_box.y);
        if (v_box_norm < 1e-6)
            return false;

        const double margin = std::max(0.0, yaw_speed_margin);
        const double eff_vel_thresh = cfg_.point_vote_vel_thresh + margin;
        const double eff_med_thresh = cfg_.point_vote_min_median_speed > 0.0
                                          ? cfg_.point_vote_min_median_speed + margin
                                          : 0.0;

        for (size_t k = ref_idx; k + 1 < tr.point_hist.size(); ++k)
        {
            const auto &step_prev = tr.point_hist[k];
            const auto &step_curr = tr.point_hist[k + 1];
            const double dt_step = step_curr.t_sec - step_prev.t_sec;
            if (dt_step > 1e-3)
            {
                const double step_spd = std::hypot(step_curr.cx - step_prev.cx,
                                                   step_curr.cy - step_prev.cy) /
                                        dt_step;
                if (step_spd > cfg_.max_plausible_speed)
                    return false;
            }
        }

        const auto &prev = tr.point_hist[last - 1];
        const double dt_last = curr.t_sec - prev.t_sec;
        if (dt_last <= 1e-3)
            return false;
        if (!tr.obs.is_dynamic)
        {
            const double recent_proj = ((curr.cx - prev.cx) * (v_box.x / v_box_norm) +
                                        (curr.cy - prev.cy) * (v_box.y / v_box_norm)) /
                                       dt_last;
            if (recent_proj < 0.35 * eff_vel_thresh)
                return false;
        }

        const auto checkDirection = [&](const std::vector<Point2D> &src_pts,
                                        const std::vector<Point2D> &dst_pts,
                                        double dir_x, double dir_y, double &out_median_speed)
        {
            std::vector<double> speeds;
            speeds.reserve(src_pts.size());
            int valid_points = 0;
            int votes = 0;
            for (const auto &p : src_pts)
            {
                double min_dist_sq = std::numeric_limits<double>::infinity();
                const Point2D *nearest = &dst_pts.front();
                for (const auto &q : dst_pts)
                {
                    const double dx = p.x - q.x;
                    const double dy = p.y - q.y;
                    const double dist_sq = dx * dx + dy * dy;
                    if (dist_sq < min_dist_sq)
                    {
                        min_dist_sq = dist_sq;
                        nearest = &q;
                    }
                }

                const Point2D v_cur{(p.x - nearest->x) / dt_gap, (p.y - nearest->y) / dt_gap};
                const double nn_speed = std::hypot(v_cur.x, v_cur.y);
                speeds.push_back(nn_speed);
                if (v_cur.x * dir_x + v_cur.y * dir_y >= 0.0)
                {
                    ++valid_points;
                    if (nn_speed > eff_vel_thresh)
                        ++votes;
                }
            }

            const double vote_ratio = valid_points > 0 ? static_cast<double>(votes) / valid_points : 0.0;
            const auto median = speeds.begin() + speeds.size() / 2;
            std::nth_element(speeds.begin(), median, speeds.end());
            out_median_speed = *median;
            return valid_points >= cfg_.point_vote_min_valid_points &&
                   vote_ratio >= cfg_.point_vote_ratio_thresh &&
                   out_median_speed >= eff_med_thresh;
        };

        double fwd_med = 0.0;
        if (!checkDirection(curr.pts, ref.pts, v_box.x, v_box.y, fwd_med))
            return false;
        if (!cfg_.point_vote_bidirectional)
            return true;

        double rev_med = 0.0;
        if (!checkDirection(ref.pts, curr.pts, -v_box.x, -v_box.y, rev_med))
            return false;

        const double lo = std::min(fwd_med, rev_med);
        const double hi = std::max(fwd_med, rev_med);
        if (lo <= 1e-6 || hi > 2.5 * lo)
            return false;
        return true;
    }

    void updateDynamicVote(InternalTrack &tr, const EgoMotionContext &ego) const
    {
        auto &obs = tr.obs;
        const bool was_dynamic = obs.is_dynamic;
        const double dist = std::hypot(obs.x - ego.x, obs.y - ego.y);
        const double yaw_speed_margin = ego.valid ? cfg_.yaw_rate_speed_gain * effective_abs_wz_ * dist : 0.0;
        const double eff_speed_thresh = cfg_.dynamic_speed_thresh + yaw_speed_margin;
        double eff_disp_thresh = cfg_.min_displacement_for_dynamic;
        bool edge_drift_suppressed = false;

        if (ego.valid)
        {
            eff_disp_thresh += cfg_.yaw_rate_disp_gain * effective_abs_wz_ * dist;

            if (cfg_.edge_gate_margin > 0.0 &&
                dist >= (cfg_.max_range - cfg_.edge_gate_margin) &&
                obs.age_frames <= cfg_.min_track_frames + 3)
            {
                const double ego_vel_diff = std::hypot(obs.vx - ego.vx, obs.vy - ego.vy);
                if (ego_vel_diff <= cfg_.edge_ego_vel_tol)
                {
                    edge_drift_suppressed = true;
                }
            }
        }

        const bool speed_ok =
            obs.speed >= eff_speed_thresh && obs.speed <= cfg_.max_plausible_speed;
        double net_disp = 0.0;
        if (obs.pos_hist.size() >= 2)
        {
            const auto &first = obs.pos_hist.front();
            const auto &last = obs.pos_hist.back();
            net_disp = std::hypot(last.x - first.x, last.y - first.y);
        }

        const bool motion_allowed = !edge_drift_suppressed && passesPointVelocityVote(tr, yaw_speed_margin);
        if (motion_allowed && speed_ok && net_disp >= eff_disp_thresh)
        {
            obs.dynamic_votes = std::min(obs.dynamic_votes + 1, cfg_.min_track_frames + 4);
        }
        else if (obs.dynamic_votes > 0)
        {
            obs.dynamic_votes -= 1;
        }

        const int hold_threshold = std::max(1, cfg_.min_track_frames - 1);
        const int rise_threshold = cfg_.point_vote_enabled ? cfg_.min_track_frames : hold_threshold;
        obs.is_dynamic = obs.age_frames >= cfg_.min_track_frames &&
                         (was_dynamic ? !edge_drift_suppressed && obs.dynamic_votes >= hold_threshold
                                      : motion_allowed && obs.dynamic_votes >= rise_threshold);
    }

    ClusterTrackerConfig cfg_;
    std::vector<InternalTrack> tracks_;
    uint64_t next_id_ = 1;
    double effective_abs_wz_ = 0.0;
    double yaw_rate_decay_per_sec_ = 0.0;
    double track_time_sec_ = 0.0;
};

} // namespace intent_safety_guard
