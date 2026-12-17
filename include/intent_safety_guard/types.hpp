#pragma once

#include <algorithm>
#include <array>
#include <cctype>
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
    std::vector<Point2D> points;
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

enum class SemanticClass : uint8_t
{
    UNKNOWN = 0,
    PERSON = 1,
    VEHICLE = 2,
    ANIMAL = 3,
    STATIC_OBJECT = 4
};

inline const char *semanticClassName(SemanticClass cls)
{
    switch (cls)
    {
        case SemanticClass::UNKNOWN:
            return "UNKNOWN";
        case SemanticClass::PERSON:
            return "PERSON";
        case SemanticClass::VEHICLE:
            return "VEHICLE";
        case SemanticClass::ANIMAL:
            return "ANIMAL";
        case SemanticClass::STATIC_OBJECT:
            return "STATIC_OBJECT";
    }
    return "UNKNOWN";
}

inline SemanticClass parseSemanticClass(const std::string &raw_label)
{
    std::string s;
    s.reserve(raw_label.size());
    for (unsigned char c : raw_label)
    {
        s.push_back(static_cast<char>(std::tolower(c)));
    }
    // Trim leading/trailing whitespace
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return SemanticClass::UNKNOWN;
    const auto last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);

    if (s == "0" || s == "person" || s == "pedestrian" || s == "human" || s == "people" || s == "worker")
        return SemanticClass::PERSON;
    if (s == "1" || s == "2" || s == "3" || s == "5" || s == "7" ||
        s == "bicycle" || s == "bike" || s == "car" || s == "motorcycle" ||
        s == "bus" || s == "truck" || s == "forklift" || s == "vehicle" ||
        s == "agv" || s == "cart")
        return SemanticClass::VEHICLE;
    if (s == "15" || s == "16" || s == "cat" || s == "dog" || s == "animal")
        return SemanticClass::ANIMAL;
    if (s == "56" || s == "57" || s == "58" || s == "60" ||
        s == "chair" || s == "couch" || s == "potted plant" || s == "table" ||
        s == "bench" || s == "cone" || s == "static" || s == "wall" || s == "box")
        return SemanticClass::STATIC_OBJECT;
    return SemanticClass::UNKNOWN;
}

struct SemanticDetection2D
{
    double u_min = 0.0;
    double v_min = 0.0;
    double u_max = 0.0;
    double v_max = 0.0;
    SemanticClass semantic_class = SemanticClass::UNKNOWN;
    double score = 0.0;
    std::string raw_label;
};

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
    SemanticClass semantic_class = SemanticClass::UNKNOWN;
    double semantic_confidence = 0.0;
    double semantic_last_seen = -1.0;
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
    SemanticClass semantic_class = SemanticClass::UNKNOWN;
    double semantic_confidence = 0.0;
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
    int semantic_matched_count = 0;
    int person_count = 0;
    int vehicle_count = 0;
    double min_ttc = std::numeric_limits<double>::infinity();
    double passable_width = std::numeric_limits<double>::infinity();
};

} // namespace intent_safety_guard
