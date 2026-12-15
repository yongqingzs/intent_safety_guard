#pragma once

#include "intent_safety_guard/types.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace intent_safety_guard
{

struct IntentPredictorConfig
{
    int pred_steps = 15;
    double pred_dt = 0.1;
    double z_score = 1.645;
    double min_turning_time = 1.5;
    double max_turning_time = 3.0;
    double front_angle_deg = 30.0;
    double stop_velocity_thresh = 0.20;
    double max_front_prob = 0.55;
    double prob_scale = 1.5;
    double base_uncertainty_rate = 0.08;

    // Optional semantic class-conditioning (UNKNOWN uses 1.0 / 0.0 baseline)
    double person_uncertainty_scale = 1.35;
    double person_turning_time_scale = 0.80;
    double vehicle_uncertainty_scale = 0.90;
    double vehicle_forward_prob_boost = 0.15;
    double animal_uncertainty_scale = 1.45;
};

class IntentPredictor
{
  public:
    explicit IntentPredictor(const IntentPredictorConfig &cfg = IntentPredictorConfig())
    {
        setConfig(cfg);
    }

    const IntentPredictorConfig &config() const { return cfg_; }

    void setConfig(const IntentPredictorConfig &cfg)
    {
        cfg_ = cfg;
        cfg_.pred_steps = std::max(1, cfg_.pred_steps);
        cfg_.pred_dt = std::max(0.02, cfg_.pred_dt);
        cfg_.z_score = std::max(0.0, cfg_.z_score);
        cfg_.min_turning_time = std::max(0.3, cfg_.min_turning_time);
        cfg_.max_turning_time = std::max(cfg_.min_turning_time + 0.2, cfg_.max_turning_time);
        cfg_.front_angle_deg = std::clamp(cfg_.front_angle_deg, 5.0, 80.0);
        cfg_.stop_velocity_thresh = std::max(0.02, cfg_.stop_velocity_thresh);
        cfg_.max_front_prob = std::clamp(cfg_.max_front_prob, 0.36, 0.90);
        cfg_.prob_scale = std::max(1.0, cfg_.prob_scale);

        // Derived Intent-MPC transition parameters
        param_l_ = (1.0 - cfg_.max_front_prob) / (3.0 * cfg_.max_front_prob - 1.0);
        param_r_ = param_l_;
        front_angle_rad_ = cfg_.front_angle_deg * M_PI / 180.0;

        // Safeguard logarithm argument: param_l * sin(front_angle) must be in (0, 1)
        const double log_arg = std::clamp(param_l_ * std::sin(front_angle_rad_), 1e-4, 0.95);
        param_f_ = std::sqrt((front_angle_rad_ * front_angle_rad_) / (-2.0 * std::log(log_arg)));
        param_s_ = std::atanh(0.5) / cfg_.stop_velocity_thresh;
    }

    std::array<double, kNumIntents> estimateIntentProbabilities(const TrackedObstacle &obs) const
    {
        Eigen::Vector4d P = Eigen::Vector4d::Constant(1.0 / static_cast<double>(kNumIntents));

        const size_t n = obs.pos_hist.size();
        if (n >= 3)
        {
            double ref_angle = 0.0;
            bool has_ref_angle = false;
            for (size_t j = 1; j < n; ++j)
            {
                const Point2D &p_prev = obs.pos_hist[j - 1];
                const Point2D &p_curr = obs.pos_hist[j];
                const double seg_len = std::hypot(p_curr.x - p_prev.x, p_curr.y - p_prev.y);
                if (seg_len > 1e-3)
                {
                    ref_angle = std::atan2(p_curr.y - p_prev.y, p_curr.x - p_prev.x);
                    has_ref_angle = true;
                    break;
                }
            }

            for (size_t j = 2; j < n; ++j)
            {
                const Point2D &p1 = obs.pos_hist[j - 1];
                const Point2D &p2 = obs.pos_hist[j];
                const Point2D &v2 = (j < obs.vel_hist.size()) ? obs.vel_hist[j] : Point2D{obs.vx, obs.vy};

                const double d2 = std::hypot(p2.x - p1.x, p2.y - p1.y);
                double theta = 0.0;
                if (has_ref_angle && d2 > 1e-3)
                {
                    const double curr_angle = std::atan2(p2.y - p1.y, p2.x - p1.x);
                    theta = wrapAngle(curr_angle - ref_angle);
                }
                const double speed = std::hypot(v2.x, v2.y);
                P = genTransitionMatrix(theta, speed) * P;
                normalize(P);
            }
        }
        else
        {
            const double speed = std::hypot(obs.vx, obs.vy);
            P = genTransitionMatrix(0.0, speed) * P;
            normalize(P);
        }

        if (obs.semantic_class == SemanticClass::VEHICLE &&
            std::hypot(obs.vx, obs.vy) > cfg_.stop_velocity_thresh &&
            cfg_.vehicle_forward_prob_boost > 0.0)
        {
            P(static_cast<int>(IntentType::FORWARD)) += cfg_.vehicle_forward_prob_boost;
            normalize(P);
        }

        return {P(0), P(1), P(2), P(3)};
    }

    ObstaclePrediction predictObstacle(const TrackedObstacle &obs) const
    {
        ObstaclePrediction pred;
        pred.track_id = obs.id;
        pred.x = obs.x;
        pred.y = obs.y;
        pred.vx = obs.vx;
        pred.vy = obs.vy;
        pred.radius = obs.radius;
        pred.is_dynamic = obs.is_dynamic;
        pred.semantic_class = obs.semantic_class;
        pred.semantic_confidence = obs.semantic_confidence;
        pred.intent_probs = estimateIntentProbabilities(obs);

        for (int i = 0; i < kNumIntents; ++i)
        {
            const auto intent = static_cast<IntentType>(i);
            pred.trajectories[i] = rolloutIntent(obs, intent, pred.intent_probs[i]);
        }
        return pred;
    }

    std::vector<ObstaclePrediction> predictAll(const std::vector<TrackedObstacle> &tracks) const
    {
        std::vector<ObstaclePrediction> out;
        out.reserve(tracks.size());
        for (const auto &tr : tracks)
        {
            out.push_back(predictObstacle(tr));
        }
        return out;
    }

  private:
    static double wrapAngle(double a)
    {
        while (a > M_PI)
            a -= 2.0 * M_PI;
        while (a <= -M_PI)
            a += 2.0 * M_PI;
        return a;
    }

    static void normalize(Eigen::Vector4d &p)
    {
        const double sum = p.sum();
        if (sum > 1e-12)
            p /= sum;
        else
            p.setConstant(0.25);
    }

    Eigen::Vector4d genTransitionVector(double theta, double speed, const Eigen::Vector4d &scale) const
    {
        double pf = scale(0) * (std::exp(-0.5 * std::pow(theta / param_f_, 2.0)) + param_l_);
        double pl = scale(1) * (param_l_ * (1.0 + std::sin(theta)));
        double pr = scale(2) * (param_r_ * (1.0 - std::sin(theta)));
        double ps = 1.0 - std::tanh((param_s_ / scale(3)) * speed);

        ps = std::clamp(ps, 0.0, 1.0);
        const double sum = pf + pl + pr;
        if (sum > 1e-12)
        {
            pf = (1.0 - ps) * pf / sum;
            pl = (1.0 - ps) * pl / sum;
            pr = (1.0 - ps) * pr / sum;
        }
        else
        {
            pf = pl = pr = (1.0 - ps) / 3.0;
        }

        Eigen::Vector4d v;
        v << pf, pl, pr, ps;
        return v;
    }

    Eigen::Matrix4d genTransitionMatrix(double theta, double speed) const
    {
        Eigen::Matrix4d mat;
        for (int col = 0; col < kNumIntents; ++col)
        {
            Eigen::Vector4d scale = Eigen::Vector4d::Ones();
            scale(col) = cfg_.prob_scale;
            mat.col(col) = genTransitionVector(theta, speed, scale);
        }
        return mat;
    }

    PredictedTrajectory rolloutIntent(const TrackedObstacle &obs, IntentType intent, double prob) const
    {
        PredictedTrajectory traj;
        traj.intent = intent;
        traj.probability = prob;
        traj.steps.resize(static_cast<size_t>(cfg_.pred_steps) + 1);

        double uncertainty_scale = 1.0;
        double turning_time_scale = 1.0;
        if (obs.semantic_class == SemanticClass::PERSON)
        {
            uncertainty_scale = std::max(0.1, cfg_.person_uncertainty_scale);
            turning_time_scale = std::max(0.2, cfg_.person_turning_time_scale);
        }
        else if (obs.semantic_class == SemanticClass::VEHICLE)
        {
            uncertainty_scale = std::max(0.1, cfg_.vehicle_uncertainty_scale);
        }
        else if (obs.semantic_class == SemanticClass::ANIMAL)
        {
            uncertainty_scale = std::max(0.1, cfg_.animal_uncertainty_scale);
        }

        const double speed = std::hypot(obs.vx, obs.vy);
        if (intent == IntentType::STOP || speed <= cfg_.stop_velocity_thresh)
        {
            const double creep = std::min(speed, cfg_.stop_velocity_thresh);
            for (int k = 0; k <= cfg_.pred_steps; ++k)
            {
                const double t = k * cfg_.pred_dt;
                traj.steps[k] = PredictedStep{t, obs.x, obs.y, obs.radius + creep * uncertainty_scale * t};
            }
            return traj;
        }

        const double heading = std::atan2(obs.vy, obs.vx);

        // Lightweight sample ensemble for mean & covariance estimation (ARM64-friendly)
        struct SampleState
        {
            double x;
            double y;
            double v;
            double angle;
            double omega;
            double end_angle;
        };
        std::vector<SampleState> samples;

        if (intent == IntentType::FORWARD)
        {
            constexpr std::array<double, 5> angle_fracs{-1.0, -0.5, 0.0, 0.5, 1.0};
            constexpr std::array<double, 3> vel_scales{0.75, 1.0, 1.25};
            samples.reserve(angle_fracs.size() * vel_scales.size());
            for (double af : angle_fracs)
            {
                const double a = heading + af * front_angle_rad_;
                for (double vs : vel_scales)
                {
                    samples.push_back(SampleState{obs.x, obs.y, speed * vs, a, 0.0, a});
                }
            }
        }
        else
        {
            // LEFT (+1) or RIGHT (-1) turning
            const double sign = (intent == IntentType::LEFT) ? 1.0 : -1.0;
            const double min_turn_t = std::max(0.2, cfg_.min_turning_time * turning_time_scale);
            const double max_turn_t = std::max(min_turn_t + 0.1, cfg_.max_turning_time * turning_time_scale);
            const double omega_min = (0.5 * M_PI) / max_turn_t;
            const double omega_max = (0.5 * M_PI) / min_turn_t;
            constexpr std::array<double, 3> omega_fracs{0.0, 0.5, 1.0};
            constexpr std::array<double, 3> vel_scales{0.8, 1.0, 1.2};
            constexpr std::array<double, 2> end_fracs{0.5, 1.0};
            samples.reserve(omega_fracs.size() * vel_scales.size() * end_fracs.size());

            for (double of : omega_fracs)
            {
                const double om = sign * (omega_min + of * (omega_max - omega_min));
                for (double vs : vel_scales)
                {
                    for (double ef : end_fracs)
                    {
                        const double target_turn =
                            sign * (front_angle_rad_ + ef * (M_PI - 2.0 * front_angle_rad_));
                        samples.push_back(
                            SampleState{obs.x, obs.y, speed * vs, heading, om, heading + target_turn});
                    }
                }
            }
        }

        const double inv_n = 1.0 / static_cast<double>(samples.size());
        for (int k = 0; k <= cfg_.pred_steps; ++k)
        {
            const double t = k * cfg_.pred_dt;
            double mean_x = 0.0;
            double mean_y = 0.0;
            for (const auto &s : samples)
            {
                mean_x += s.x;
                mean_y += s.y;
            }
            mean_x *= inv_n;
            mean_y *= inv_n;

            double var_x = 0.0;
            double var_y = 0.0;
            for (const auto &s : samples)
            {
                const double dx = s.x - mean_x;
                const double dy = s.y - mean_y;
                var_x += dx * dx;
                var_y += dy * dy;
            }
            const double std_r = std::sqrt(std::max(var_x, var_y) * inv_n);
            const double radius =
                obs.radius + uncertainty_scale * (cfg_.z_score * std_r + cfg_.base_uncertainty_rate * t);
            traj.steps[k] = PredictedStep{t, mean_x, mean_y, radius};

            if (k < cfg_.pred_steps)
            {
                for (auto &s : samples)
                {
                    s.x += s.v * std::cos(s.angle) * cfg_.pred_dt;
                    s.y += s.v * std::sin(s.angle) * cfg_.pred_dt;
                    if (s.omega > 0.0)
                    {
                        s.angle = std::min(s.angle + s.omega * cfg_.pred_dt, s.end_angle);
                    }
                    else if (s.omega < 0.0)
                    {
                        s.angle = std::max(s.angle + s.omega * cfg_.pred_dt, s.end_angle);
                    }
                }
            }
        }

        return traj;
    }

    IntentPredictorConfig cfg_;
    double param_l_ = 1.0;
    double param_r_ = 1.0;
    double param_f_ = 0.5;
    double param_s_ = 2.75;
    double front_angle_rad_ = M_PI / 6.0;
};

} // namespace intent_safety_guard
