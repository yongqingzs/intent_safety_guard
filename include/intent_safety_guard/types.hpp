#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace intent_safety_guard
{

struct Point2D
{
    double x = 0.0;
    double y = 0.0;
};

struct Point3D
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Cluster2D
{
    double cx = 0.0;
    double cy = 0.0;
    double size_x = 0.0;
    double size_y = 0.0;
    double radius = 0.0;
    int point_count = 0;
};

enum class IntentType : int
{
    FORWARD = 0,
    LEFT = 1,
    RIGHT = 2,
    STOP = 3
};

constexpr int kNumIntents = 4;

inline const char *intentTypeName(IntentType intent)
{
    switch (intent)
    {
        case IntentType::FORWARD:
            return "FORWARD";
        case IntentType::LEFT:
            return "LEFT";
        case IntentType::RIGHT:
            return "RIGHT";
        case IntentType::STOP:
            return "STOP";
    }
    return "UNKNOWN";
}

struct TrackedObstacle
{
    uint64_t id = 0;
    double x = 0.0;
    double y = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double speed = 0.0;
    double size_x = 0.0;
    double size_y = 0.0;
    double radius = 0.25;
    int age_frames = 0;
    int missed_frames = 0;
    int dynamic_votes = 0;
    bool is_dynamic = false;
    std::deque<Point2D> pos_hist; // oldest -> newest
    std::deque<Point2D> vel_hist; // oldest -> newest
};

struct PredictedStep
{
    double t = 0.0;
    double x = 0.0;
    double y = 0.0;
    double radius = 0.25;
};

struct PredictedTrajectory
{
    IntentType intent = IntentType::FORWARD;
    double probability = 0.25;
    std::vector<PredictedStep> steps;
};

struct ObstaclePrediction
{
    uint64_t track_id = 0;
    double x = 0.0;
    double y = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double radius = 0.25;
    bool is_dynamic = false;
    std::array<double, kNumIntents> intent_probs{0.25, 0.25, 0.25, 0.25};
    std::array<PredictedTrajectory, kNumIntents> trajectories;
};

enum class GuardState : uint8_t
{
    CLEAR = 0,
    HOLD = 1
};

inline const char *guardStateName(GuardState state)
{
    return state == GuardState::HOLD ? "HOLD" : "CLEAR";
}

struct SafetyDecision
{
    GuardState state = GuardState::CLEAR;
    bool should_stop = false;
    std::string reason = "clear";
    int dynamic_count = 0;
    int crossing_count = 0;
    double min_ttc = std::numeric_limits<double>::infinity();
    double passable_width = std::numeric_limits<double>::infinity();
};

} // namespace intent_safety_guard
