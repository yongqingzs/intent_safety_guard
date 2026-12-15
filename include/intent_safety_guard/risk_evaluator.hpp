#pragma once

#include "intent_safety_guard/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace intent_safety_guard
{

struct RiskEvaluatorConfig
{
    // Robot & corridor geometry
    double robot_half_width = 0.32;
    double robot_half_length = 0.45;
    double corridor_margin = 0.20;
    double default_lookahead = 3.0;
    double corridor_sample_step = 0.25;
    double max_corridor_length = 5.0;

    // Robot stopping dynamics
    double robot_braking_decel = 1.0;
    double robot_response_delay = 0.35;
    double ttc_margin = 0.40;

    // Rule 1: Head-on approaching obstacle
    double min_intent_prob = 0.25;
    double min_closing_speed = 0.35;
    double head_on_ttc_thresh = 1.8;
    double head_on_max_lateral_offset = 1.35;
    double head_on_min_inward_speed = 0.25;
    double head_on_min_opposing_cos = 0.45;

    // Rule 2: Multi-crossing / imminent crossing
    int multi_crossing_count = 2;
    double crossing_horizon = 2.0;
    double imminent_crossing_ttc = 1.0;

    // Rule 3: Narrow dynamic crowd
    double min_passable_width = 0.85;
    double corridor_cross_section_half_width = 1.5;
    double static_point_radius = 0.10;
    double crowd_radius = 3.0;
    int crowd_count_threshold = 3;

    // Anti-chatter hysteresis
    int trigger_confirm_frames = 2;
    double imminent_ttc = 0.8;
    double clear_hold_duration = 0.8;

    // Semantic class-aware risk parameters (UNKNOWN uses 0.0 / 1.0 baseline)
    double person_extra_radius = 0.15;
    double person_ttc_scale = 1.25;
    double person_near_corridor_dist = 1.8;
    double person_confidence_thresh = 0.55;
    double vehicle_extra_radius = 0.10;
    double vehicle_ttc_scale = 1.40;
    double animal_extra_radius = 0.15;
    double animal_ttc_scale = 1.25;
};

class RiskEvaluator
{
  public:
    explicit RiskEvaluator(const RiskEvaluatorConfig &cfg = RiskEvaluatorConfig())
        : cfg_(cfg)
    {
    }

    const RiskEvaluatorConfig &config() const { return cfg_; }
    void setConfig(const RiskEvaluatorConfig &cfg) { cfg_ = cfg; }

    void reset()
    {
        state_ = GuardState::CLEAR;
        confirm_count_ = 0;
        clear_since_ = -1.0;
        last_reason_ = "clear";
    }

    GuardState state() const { return state_; }

    SafetyDecision evaluate(double robot_x,
                            double robot_y,
                            double robot_yaw,
                            double robot_speed,
                            const std::vector<Point2D> &reference_path,
                            const std::vector<ObstaclePrediction> &predictions,
                            const std::vector<Point2D> &static_points,
                            double now_sec)
    {
        const auto corridor = buildCorridor(robot_x, robot_y, robot_yaw, reference_path);
        const double corridor_half_width = cfg_.robot_half_width + cfg_.corridor_margin;
        const double safe_speed = std::max(0.0, std::isfinite(robot_speed) ? robot_speed : 0.0);
        const double robot_stop_time =
            cfg_.robot_response_delay + safe_speed / std::max(0.1, cfg_.robot_braking_decel);
        const double head_on_ttc_limit =
            std::max(cfg_.head_on_ttc_thresh, robot_stop_time + cfg_.ttc_margin);

        int dynamic_count = 0;
        int crowd_count = 0;
        int crossing_count = 0;
        int semantic_matched_count = 0;
        int person_count = 0;
        int vehicle_count = 0;
        bool head_on_triggered = false;
        SemanticClass head_on_class = SemanticClass::UNKNOWN;
        bool imminent_crossing_triggered = false;
        SemanticClass imminent_crossing_class = SemanticClass::UNKNOWN;
        bool person_in_corridor_triggered = false;
        double min_ttc = std::numeric_limits<double>::infinity();
        std::vector<size_t> threatening_stations;

        for (const auto &pred : predictions)
        {
            if (pred.semantic_class != SemanticClass::UNKNOWN)
                semantic_matched_count += 1;
            if (pred.semantic_class == SemanticClass::PERSON)
                person_count += 1;
            else if (pred.semantic_class == SemanticClass::VEHICLE)
                vehicle_count += 1;

            const double rx = pred.x - robot_x;
            const double ry = pred.y - robot_y;
            const double dist_to_robot = std::hypot(rx, ry);
            const double forward_proj = rx * std::cos(robot_yaw) + ry * std::sin(robot_yaw);

            // Confirmed PERSON inside the corridor within person_near_corridor_dist triggers immediately
            // even before speed/track-age crosses the pure-LiDAR dynamic threshold.
            if (pred.semantic_class == SemanticClass::PERSON &&
                pred.semantic_confidence >= cfg_.person_confidence_thresh &&
                dist_to_robot <= cfg_.person_near_corridor_dist &&
                forward_proj >= -cfg_.robot_half_length)
            {
                double nearest_dist = std::numeric_limits<double>::infinity();
                for (size_t si = 0; si < corridor.size(); ++si)
                {
                    const double d = std::hypot(pred.x - corridor[si].x, pred.y - corridor[si].y);
                    nearest_dist = std::min(nearest_dist, d);
                }
                if (nearest_dist <= corridor_half_width + pred.radius + cfg_.person_extra_radius)
                {
                    person_in_corridor_triggered = true;
                    min_ttc = std::min(min_ttc, 0.0);
                }
            }

            if (!pred.is_dynamic)
                continue;
            dynamic_count += 1;

            if (dist_to_robot <= cfg_.crowd_radius)
                crowd_count += 1;

            double extra_radius = 0.0;
            double ttc_scale = 1.0;
            if (pred.semantic_class == SemanticClass::PERSON)
            {
                extra_radius = std::max(0.0, cfg_.person_extra_radius);
                ttc_scale = std::max(1.0, cfg_.person_ttc_scale);
            }
            else if (pred.semantic_class == SemanticClass::VEHICLE)
            {
                extra_radius = std::max(0.0, cfg_.vehicle_extra_radius);
                ttc_scale = std::max(1.0, cfg_.vehicle_ttc_scale);
            }
            else if (pred.semantic_class == SemanticClass::ANIMAL)
            {
                extra_radius = std::max(0.0, cfg_.animal_extra_radius);
                ttc_scale = std::max(1.0, cfg_.animal_ttc_scale);
            }

            const double obs_head_on_ttc_limit = head_on_ttc_limit * ttc_scale;
            const double obs_imminent_crossing_ttc = cfg_.imminent_crossing_ttc * ttc_scale;
            const double obs_eval_horizon = std::max(obs_head_on_ttc_limit, cfg_.crossing_horizon);

            // Compute closing speed relative to robot along line-of-sight
            const double robot_vx = safe_speed * std::cos(robot_yaw);
            const double robot_vy = safe_speed * std::sin(robot_yaw);
            double closing_speed = 0.0;
            if (dist_to_robot > 1e-4)
            {
                // Positive when obstacle and robot move toward each other
                closing_speed = -((pred.vx - robot_vx) * rx + (pred.vy - robot_vy) * ry) / dist_to_robot;
            }

            // Check if obstacle is behind robot and moving away
            if (forward_proj < -cfg_.robot_half_length && closing_speed <= 0.0)
                continue;

            bool obstacle_crosses_corridor = false;
            double obs_min_ttc = std::numeric_limits<double>::infinity();
            size_t obs_hit_station = 0;

            for (const auto &traj : pred.trajectories)
            {
                if (traj.probability < cfg_.min_intent_prob)
                    continue;

                for (const auto &step : traj.steps)
                {
                    if (step.t > obs_eval_horizon)
                        break;

                    size_t nearest_idx = 0;
                    double nearest_dist = std::numeric_limits<double>::infinity();
                    for (size_t si = 0; si < corridor.size(); ++si)
                    {
                        const double d = std::hypot(step.x - corridor[si].x, step.y - corridor[si].y);
                        if (d < nearest_dist)
                        {
                            nearest_dist = d;
                            nearest_idx = si;
                        }
                    }

                    const double hit_radius = corridor_half_width + step.radius + extra_radius;
                    if (nearest_dist <= hit_radius)
                    {
                        if (step.t < obs_min_ttc)
                        {
                            obs_min_ttc = step.t;
                            obs_hit_station = nearest_idx;
                        }
                        if (step.t <= cfg_.crossing_horizon)
                        {
                            obstacle_crosses_corridor = true;
                        }
                        break; // Earliest intersection for this trajectory
                    }
                }
            }

            // Compute obstacle current lateral distance to corridor, inward speed, and opposing alignment
            size_t obs_nearest_idx = 0;
            double obs_lat_dist = std::numeric_limits<double>::infinity();
            for (size_t si = 0; si < corridor.size(); ++si)
            {
                const double d = std::hypot(pred.x - corridor[si].x, pred.y - corridor[si].y);
                if (d < obs_lat_dist)
                {
                    obs_lat_dist = d;
                    obs_nearest_idx = si;
                }
            }
            const auto &near_st = corridor[obs_nearest_idx];
            const double dx_st = pred.x - near_st.x;
            const double dy_st = pred.y - near_st.y;
            const double signed_lat = dx_st * near_st.nx + dy_st * near_st.ny;
            const double perp_lat_dist = std::abs(signed_lat);
            const double lat_vel = pred.vx * near_st.nx + pred.vy * near_st.ny;
            const double inward_speed = (perp_lat_dist > 1e-4)
                                            ? ((signed_lat >= 0.0) ? -lat_vel : lat_vel)
                                            : 0.0;
            const double obs_speed = std::hypot(pred.vx, pred.vy);
            double opposing_cos = 0.0;
            if (obs_speed > 1e-4)
            {
                opposing_cos = -(pred.vx * near_st.tx + pred.vy * near_st.ty) / obs_speed;
            }

            if (std::isfinite(obs_min_ttc))
            {
                min_ttc = std::min(min_ttc, obs_min_ttc);
                threatening_stations.push_back(obs_hit_station);

                const bool corridor_aligned =
                    (perp_lat_dist <= cfg_.head_on_max_lateral_offset) ||
                    (inward_speed >= cfg_.head_on_min_inward_speed);
                const bool opposing_ok =
                    (obs_speed >= 0.20) && (opposing_cos >= cfg_.head_on_min_opposing_cos);

                if (closing_speed >= cfg_.min_closing_speed &&
                    obs_min_ttc <= obs_head_on_ttc_limit &&
                    corridor_aligned && opposing_ok)
                {
                    head_on_triggered = true;
                    if (head_on_class == SemanticClass::UNKNOWN || pred.semantic_class == SemanticClass::PERSON)
                        head_on_class = pred.semantic_class;
                }
                if (obs_min_ttc <= obs_imminent_crossing_ttc)
                {
                    imminent_crossing_triggered = true;
                    if (imminent_crossing_class == SemanticClass::UNKNOWN ||
                        pred.semantic_class == SemanticClass::PERSON)
                        imminent_crossing_class = pred.semantic_class;
                }
            }

            if (obstacle_crosses_corridor)
            {
                crossing_count += 1;
            }
        }

        // Rule 3: Narrow dynamic crowd (passable width at threatening stations or high crowd count)
        double min_passable_width = std::numeric_limits<double>::infinity();
        if (!threatening_stations.empty())
        {
            for (size_t st_idx : threatening_stations)
            {
                const double w = computePassableWidthAtStation(
                    corridor[st_idx], predictions, static_points);
                min_passable_width = std::min(min_passable_width, w);
            }
        }

        const bool multi_crossing_triggered = crossing_count >= cfg_.multi_crossing_count;
        const bool narrow_crowd_triggered =
            (crowd_count >= cfg_.crowd_count_threshold) ||
            (!threatening_stations.empty() && min_passable_width < cfg_.min_passable_width);

        bool raw_trigger = false;
        std::string raw_reason = "clear";
        if (head_on_triggered)
        {
            raw_trigger = true;
            raw_reason = semanticReason("head_on", head_on_class);
        }
        else if (multi_crossing_triggered)
        {
            raw_trigger = true;
            raw_reason = "multi_crossing";
        }
        else if (imminent_crossing_triggered)
        {
            raw_trigger = true;
            raw_reason = semanticReason("imminent_crossing", imminent_crossing_class);
        }
        else if (person_in_corridor_triggered)
        {
            raw_trigger = true;
            raw_reason = "person_in_corridor";
        }
        else if (narrow_crowd_triggered)
        {
            raw_trigger = true;
            raw_reason = "narrow_dynamic_crowd";
        }

        // Anti-chatter hysteresis state machine
        if (state_ == GuardState::CLEAR)
        {
            if (raw_trigger)
            {
                confirm_count_ += 1;
                const bool imminent = std::isfinite(min_ttc) && min_ttc < cfg_.imminent_ttc;
                if (imminent || confirm_count_ >= std::max(1, cfg_.trigger_confirm_frames))
                {
                    state_ = GuardState::HOLD;
                    last_reason_ = raw_reason;
                    clear_since_ = -1.0;
                }
            }
            else
            {
                confirm_count_ = 0;
                last_reason_ = "clear";
            }
        }
        else // GuardState::HOLD
        {
            if (raw_trigger)
            {
                clear_since_ = -1.0;
                last_reason_ = raw_reason;
            }
            else
            {
                if (clear_since_ < 0.0)
                {
                    clear_since_ = now_sec;
                }
                if (now_sec - clear_since_ >= cfg_.clear_hold_duration)
                {
                    state_ = GuardState::CLEAR;
                    confirm_count_ = 0;
                    clear_since_ = -1.0;
                    last_reason_ = "clear";
                }
            }
        }

        SafetyDecision decision;
        decision.state = state_;
        decision.should_stop = (state_ == GuardState::HOLD);
        decision.reason = (state_ == GuardState::HOLD) ? last_reason_ : "clear";
        decision.dynamic_count = dynamic_count;
        decision.crossing_count = crossing_count;
        decision.semantic_matched_count = semantic_matched_count;
        decision.person_count = person_count;
        decision.vehicle_count = vehicle_count;
        decision.min_ttc = min_ttc;
        decision.passable_width = min_passable_width;
        return decision;
    }

  private:
    static std::string semanticReason(const std::string &base, SemanticClass cls)
    {
        switch (cls)
        {
            case SemanticClass::PERSON:
                return base + "_person";
            case SemanticClass::VEHICLE:
                return base + "_vehicle";
            case SemanticClass::ANIMAL:
                return base + "_animal";
            case SemanticClass::UNKNOWN:
            case SemanticClass::STATIC_OBJECT:
                return base;
        }
        return base;
    }
    struct CorridorStation
    {
        double x = 0.0;
        double y = 0.0;
        double tx = 1.0; // tangent unit vector
        double ty = 0.0;
        double nx = 0.0; // left normal unit vector
        double ny = 1.0;
        double s = 0.0;
    };

    std::vector<CorridorStation> buildCorridor(double robot_x,
                                               double robot_y,
                                               double robot_yaw,
                                               const std::vector<Point2D> &reference_path) const
    {
        std::vector<CorridorStation> stations;
        const double step = std::max(0.05, cfg_.corridor_sample_step);
        const double cos_y = std::cos(robot_yaw);
        const double sin_y = std::sin(robot_yaw);

        if (reference_path.size() < 2)
        {
            const double len = std::max(0.5, cfg_.default_lookahead);
            const int num = std::max(2, static_cast<int>(std::ceil(len / step)));
            stations.reserve(static_cast<size_t>(num) + 1);
            for (int i = 0; i <= num; ++i)
            {
                const double s = std::min(len, i * step);
                CorridorStation st;
                st.x = robot_x + s * cos_y;
                st.y = robot_y + s * sin_y;
                st.tx = cos_y;
                st.ty = sin_y;
                st.nx = -sin_y;
                st.ny = cos_y;
                st.s = s;
                stations.push_back(st);
            }
            return stations;
        }

        double accum_s = 0.0;
        double next_sample_s = 0.0;
        for (size_t i = 0; i + 1 < reference_path.size() && accum_s <= cfg_.max_corridor_length; ++i)
        {
            const auto &a = reference_path[i];
            const auto &b = reference_path[i + 1];
            const double dx = b.x - a.x;
            const double dy = b.y - a.y;
            const double seg_len = std::hypot(dx, dy);
            if (seg_len < 1e-6)
                continue;
            const double tx = dx / seg_len;
            const double ty = dy / seg_len;

            while (next_sample_s <= accum_s + seg_len && next_sample_s <= cfg_.max_corridor_length)
            {
                const double local_s = next_sample_s - accum_s;
                CorridorStation st;
                st.x = a.x + local_s * tx;
                st.y = a.y + local_s * ty;
                st.tx = tx;
                st.ty = ty;
                st.nx = -ty;
                st.ny = tx;
                st.s = next_sample_s;
                stations.push_back(st);
                next_sample_s += step;
            }
            accum_s += seg_len;
        }

        if (stations.empty())
        {
            CorridorStation st;
            st.x = robot_x;
            st.y = robot_y;
            st.tx = cos_y;
            st.ty = sin_y;
            st.nx = -sin_y;
            st.ny = cos_y;
            st.s = 0.0;
            stations.push_back(st);
        }
        return stations;
    }

    double computePassableWidthAtStation(const CorridorStation &st,
                                         const std::vector<ObstaclePrediction> &predictions,
                                         const std::vector<Point2D> &static_points) const
    {
        const double half_w = std::max(0.5, cfg_.corridor_cross_section_half_width);
        constexpr double kLongitudinalBand = 0.50;

        // First determine the static corridor interior [min_lat, max_lat] enclosing the centerline (lat=0),
        // so free space behind static walls is never counted as passable width.
        double min_lat = -half_w;
        double max_lat = half_w;
        std::vector<std::pair<double, double>> occupied;
        occupied.reserve(predictions.size() * 4 + 8);

        for (const auto &pt : static_points)
        {
            const double dx = pt.x - st.x;
            const double dy = pt.y - st.y;
            const double lon = dx * st.tx + dy * st.ty;
            if (std::abs(lon) > kLongitudinalBand)
                continue;
            const double lat = dx * st.nx + dy * st.ny;
            const double lo = lat - cfg_.static_point_radius;
            const double hi = lat + cfg_.static_point_radius;
            if (lo > 0.0)
            {
                max_lat = std::min(max_lat, lo);
            }
            else if (hi < 0.0)
            {
                min_lat = std::max(min_lat, hi);
            }
            else
            {
                occupied.emplace_back(lo, hi);
            }
        }

        if (max_lat <= min_lat)
            return 0.0;

        for (const auto &pred : predictions)
        {
            if (!pred.is_dynamic)
                continue;
            for (const auto &traj : pred.trajectories)
            {
                if (traj.probability < cfg_.min_intent_prob)
                    continue;
                for (const auto &step : traj.steps)
                {
                    if (step.t > cfg_.crossing_horizon)
                        break;
                    const double dx = step.x - st.x;
                    const double dy = step.y - st.y;
                    const double lon = dx * st.tx + dy * st.ty;
                    if (std::abs(lon) > kLongitudinalBand + step.radius)
                        continue;
                    const double lat = dx * st.nx + dy * st.ny;
                    const double lo = std::max(min_lat, lat - step.radius);
                    const double hi = std::min(max_lat, lat + step.radius);
                    if (hi > lo)
                        occupied.emplace_back(lo, hi);
                }
            }
        }

        if (occupied.empty())
            return max_lat - min_lat;

        std::sort(occupied.begin(), occupied.end());
        double max_gap = 0.0;
        double cursor = min_lat;
        for (const auto &iv : occupied)
        {
            const double lo = std::clamp(iv.first, min_lat, max_lat);
            const double hi = std::clamp(iv.second, min_lat, max_lat);
            if (lo > cursor)
            {
                max_gap = std::max(max_gap, lo - cursor);
            }
            cursor = std::max(cursor, hi);
        }
        if (max_lat > cursor)
        {
            max_gap = std::max(max_gap, max_lat - cursor);
        }
        return max_gap;
    }

    RiskEvaluatorConfig cfg_;
    GuardState state_ = GuardState::CLEAR;
    int confirm_count_ = 0;
    double clear_since_ = -1.0;
    std::string last_reason_ = "clear";
};

} // namespace intent_safety_guard
