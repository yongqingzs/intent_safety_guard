#include "intent_safety_guard/cluster_tracker.hpp"
#include "intent_safety_guard/intent_predictor.hpp"
#include "intent_safety_guard/risk_evaluator.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace intent_safety_guard;

int g_checks = 0;

void check(bool cond, const std::string &msg)
{
    ++g_checks;
    if (!cond)
    {
        throw std::runtime_error("Check #" + std::to_string(g_checks) + " failed: " + msg);
    }
}

Cluster2D makeCluster(double x, double y, double size = 0.45)
{
    Cluster2D c;
    c.cx = x;
    c.cy = y;
    c.size_x = size;
    c.size_y = size;
    c.radius = 0.5 * std::hypot(size, size);
    c.point_count = 12;
    return c;
}

TrackedObstacle makeTrack(uint64_t id,
                          double x,
                          double y,
                          double vx,
                          double vy,
                          double radius = 0.25,
                          bool is_dynamic = true)
{
    TrackedObstacle obs;
    obs.id = id;
    obs.x = x;
    obs.y = y;
    obs.vx = vx;
    obs.vy = vy;
    obs.speed = std::hypot(vx, vy);
    obs.radius = radius;
    obs.age_frames = 8;
    obs.is_dynamic = is_dynamic;
    const double dt = 0.1;
    for (int i = 6; i >= 0; --i)
    {
        obs.pos_hist.push_back(Point2D{x - i * vx * dt, y - i * vy * dt});
        obs.vel_hist.push_back(Point2D{vx, vy});
    }
    return obs;
}

void testFilteringAndClustering()
{
    ClusterTrackerConfig cfg;
    cfg.voxel_leaf_size = 0.0;
    cfg.cluster_eps = 0.35;
    cfg.cluster_min_points = 4;
    cfg.max_cluster_size = 1.2;
    ClusterTracker tracker(cfg);

    std::vector<Point3D> pts;
    // Ego box points (should be excluded)
    for (int i = 0; i < 6; ++i)
        pts.push_back(Point3D{0.1 * i - 0.2, 0.0, 0.5});
    // Out of Z range (should be excluded)
    for (int i = 0; i < 6; ++i)
        pts.push_back(Point3D{2.0 + 0.05 * i, 0.0, 0.05});
    // Valid pedestrian-like cluster at (3.0, 0.5)
    for (int i = 0; i < 6; ++i)
        pts.push_back(Point3D{3.0 + 0.05 * i, 0.5 + 0.03 * (i % 2), 0.8});
    // Long wall (size > max_cluster_size, should be rejected)
    for (int i = 0; i < 20; ++i)
        pts.push_back(Point3D{5.0, -1.5 + 0.15 * i, 0.8});

    const auto filtered = tracker.filterPoints(pts);
    check(filtered.size() == 26, "ego and z-out-of-range points filtered");

    const auto clusters = tracker.clusterPoints(filtered);
    check(clusters.size() == 1, "only pedestrian cluster retained, wall rejected");
    check(std::abs(clusters[0].cx - 3.125) < 0.2, "cluster centroid x accurate");
    check(std::abs(clusters[0].cy - 0.515) < 0.2, "cluster centroid y accurate");
}

void testTrackerStaticVsDynamic()
{
    ClusterTrackerConfig cfg;
    cfg.min_track_frames = 3;
    cfg.dynamic_speed_thresh = 0.30;
    cfg.min_displacement_for_dynamic = 0.15;
    ClusterTracker tracker(cfg);

    const double dt = 0.1;
    // Run 8 frames: one stationary at (4.0, 2.0), one moving at vx = -1.2 m/s from (5.0, 0.0)
    for (int frame = 0; frame < 8; ++frame)
    {
        std::vector<Cluster2D> clusters;
        clusters.push_back(makeCluster(4.0, 2.0));
        clusters.push_back(makeCluster(5.0 - 1.2 * frame * dt, 0.0));
        tracker.update(clusters, dt);
    }

    const auto tracks = tracker.tracks();
    check(tracks.size() == 2, "two tracks maintained");

    const auto dyn = tracker.dynamicTracks();
    check(dyn.size() == 1, "exactly one track classified as dynamic");
    check(dyn[0].vx < -0.7, "moving track estimated negative vx");
    check(std::abs(dyn[0].vy) < 0.3, "moving track estimated ~zero vy");

    bool found_static = false;
    for (const auto &tr : tracks)
    {
        if (tr.id != dyn[0].id)
        {
            found_static = true;
            check(!tr.is_dynamic, "stationary track stays non-dynamic");
            check(tr.speed < 0.15, "stationary track speed near zero");
        }
    }
    check(found_static, "stationary track present");
}

void testIntentPredictor()
{
    IntentPredictor predictor;

    // 1. Straight motion -> FORWARD dominant
    {
        const auto obs = makeTrack(1, 3.0, 0.0, -1.2, 0.0);
        const auto probs = predictor.estimateIntentProbabilities(obs);
        check(probs[static_cast<int>(IntentType::FORWARD)] > probs[static_cast<int>(IntentType::LEFT)],
              "straight motion: FORWARD > LEFT");
        check(probs[static_cast<int>(IntentType::FORWARD)] > probs[static_cast<int>(IntentType::RIGHT)],
              "straight motion: FORWARD > RIGHT");
        check(probs[static_cast<int>(IntentType::FORWARD)] > probs[static_cast<int>(IntentType::STOP)],
              "straight motion: FORWARD > STOP");
    }

    // 2. Stopped -> STOP dominant
    {
        const auto obs = makeTrack(2, 3.0, 0.0, 0.02, -0.01);
        const auto probs = predictor.estimateIntentProbabilities(obs);
        check(probs[static_cast<int>(IntentType::STOP)] > 0.7, "stopped obstacle: STOP dominant");
    }

    // 3. Turning left -> LEFT rises above RIGHT
    {
        TrackedObstacle obs;
        obs.id = 3;
        obs.is_dynamic = true;
        obs.radius = 0.25;
        double x = 0.0, y = 0.0, angle = 0.0;
        const double speed = 1.0;
        const double dt = 0.1;
        const double omega = 0.8; // left turn (CCW)
        for (int i = 0; i < 10; ++i)
        {
            const double vx = speed * std::cos(angle);
            const double vy = speed * std::sin(angle);
            obs.pos_hist.push_back(Point2D{x, y});
            obs.vel_hist.push_back(Point2D{vx, vy});
            obs.x = x;
            obs.y = y;
            obs.vx = vx;
            obs.vy = vy;
            obs.speed = speed;
            x += vx * dt;
            y += vy * dt;
            angle += omega * dt;
        }
        const auto probs = predictor.estimateIntentProbabilities(obs);
        check(probs[static_cast<int>(IntentType::LEFT)] > probs[static_cast<int>(IntentType::RIGHT)] * 1.5,
              "left turn: LEFT probability rises significantly above RIGHT");
    }

    // 4. Turning right -> RIGHT rises above LEFT
    {
        TrackedObstacle obs;
        obs.id = 4;
        obs.is_dynamic = true;
        obs.radius = 0.25;
        double x = 0.0, y = 0.0, angle = 0.0;
        const double speed = 1.0;
        const double dt = 0.1;
        const double omega = -0.8; // right turn (CW)
        for (int i = 0; i < 10; ++i)
        {
            const double vx = speed * std::cos(angle);
            const double vy = speed * std::sin(angle);
            obs.pos_hist.push_back(Point2D{x, y});
            obs.vel_hist.push_back(Point2D{vx, vy});
            obs.x = x;
            obs.y = y;
            obs.vx = vx;
            obs.vy = vy;
            obs.speed = speed;
            x += vx * dt;
            y += vy * dt;
            angle += omega * dt;
        }
        const auto probs = predictor.estimateIntentProbabilities(obs);
        check(probs[static_cast<int>(IntentType::RIGHT)] > probs[static_cast<int>(IntentType::LEFT)] * 1.5,
              "right turn: RIGHT probability rises significantly above LEFT");
    }
}

void testRiskHeadOnAndHysteresis()
{
    IntentPredictor predictor;
    RiskEvaluatorConfig rcfg;
    rcfg.trigger_confirm_frames = 2;
    rcfg.imminent_ttc = 0.6;
    rcfg.clear_hold_duration = 0.8;
    rcfg.head_on_ttc_thresh = 1.8;
    RiskEvaluator evaluator(rcfg);

    // Head-on obstacle at x=3.2, y=0.0 approaching at vx=-1.2 m/s (hits corridor ~3.0m away immediately / early)
    const auto obs = makeTrack(10, 3.6, 0.0, -1.2, 0.0);
    const auto preds = predictor.predictAll({obs});
    const std::vector<Point2D> empty_path;
    const std::vector<Point2D> no_static;

    // Frame 1 (t=1.0): if ttc >= imminent_ttc, waits for confirm_frames=2; frame 2 confirms HOLD
    auto d1 = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.0);
    auto d2 = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.1);
    check(d2.should_stop, "head-on obstacle triggers stop");
    check(d2.reason == "head_on", "head-on reason reported (got: " + d2.reason + ")");

    // Now obstacle clears: hysteresis must hold for clear_hold_duration (0.8s)
    const std::vector<ObstaclePrediction> no_preds;
    auto d_clear_0 = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, no_preds, no_static, 1.2);
    check(d_clear_0.should_stop, "hysteresis holds at t=1.2");
    auto d_clear_mid = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, no_preds, no_static, 1.9);
    check(d_clear_mid.should_stop, "hysteresis still holds at t=1.9 (< 0.8s elapsed)");
    auto d_clear_done = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, no_preds, no_static, 2.05);
    check(!d_clear_done.should_stop, "hysteresis releases to CLEAR after clear_hold_duration");
    check(d_clear_done.state == GuardState::CLEAR, "guard state is CLEAR");
    (void)d1;
}

void testRiskMultiCrossing()
{
    IntentPredictor predictor;
    RiskEvaluatorConfig rcfg;
    rcfg.trigger_confirm_frames = 2;
    rcfg.imminent_crossing_ttc = 0.6;
    rcfg.crossing_horizon = 2.0;
    rcfg.multi_crossing_count = 2;
    RiskEvaluator evaluator(rcfg);

    // Two pedestrians crossing perpendicular to corridor at x=2.0 and x=2.5 (low closing speed along LOS?
    // Set y=±1.8 moving across at ±1.0 m/s so they cross corridor around t ~ 1.1s, not head-on)
    const auto obs1 = makeTrack(20, 2.0, -1.8, 0.1, 1.0);
    const auto obs2 = makeTrack(21, 2.6, 1.8, 0.1, -1.0);
    const auto preds = predictor.predictAll({obs1, obs2});

    // Stationary robot so closing_speed along LOS is ~0.64? Wait: with x=2.0, y=-1.8, vx=0.1, vy=1.0:
    // closing_speed = -((0.1*2.0 + 1.0*(-1.8)) / 2.69) = 0.59. Raise min_closing_speed or move slightly forward
    // so they are purely crossing, not head_on.
    rcfg.min_closing_speed = 0.8;
    evaluator.setConfig(rcfg);

    const std::vector<Point2D> empty_path;
    const std::vector<Point2D> no_static;
    evaluator.evaluate(0.0, 0.0, 0.0, 0.0, empty_path, preds, no_static, 1.0);
    const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 0.0, empty_path, preds, no_static, 1.1);
    check(d.should_stop, "two crossing obstacles trigger stop");
    check(d.crossing_count == 2, "crossing_count == 2");
    check(d.reason == "multi_crossing", "reason is multi_crossing (got: " + d.reason + ")");
}

void testRiskNarrowDynamicCrowd()
{
    IntentPredictor predictor;
    RiskEvaluatorConfig rcfg;
    rcfg.trigger_confirm_frames = 2;
    rcfg.min_closing_speed = 1.5;      // isolate narrow_dynamic_crowd from head_on
    rcfg.imminent_crossing_ttc = 0.3;  // isolate from imminent_crossing
    rcfg.min_passable_width = 0.85;
    RiskEvaluator evaluator(rcfg);

    // Narrow corridor bounded by static wall points at y = +0.55 and y = -0.55 around x = 2.0
    std::vector<Point2D> static_pts;
    for (double x = 1.4; x <= 2.6; x += 0.2)
    {
        static_pts.push_back(Point2D{x, 0.55});
        static_pts.push_back(Point2D{x, -0.55});
    }

    // One dynamic obstacle moving slowly across at x=2.0, y=0.95 -> vy=-0.5 (reaches corridor at ~t=0.5s+)
    const auto obs = makeTrack(30, 2.0, 0.95, 0.0, -0.45);
    const auto preds = predictor.predictAll({obs});

    const std::vector<Point2D> empty_path;
    evaluator.evaluate(0.0, 0.0, 0.0, 0.0, empty_path, preds, static_pts, 1.0);
    const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 0.0, empty_path, preds, static_pts, 1.1);
    check(d.should_stop, "narrow corridor with dynamic obstacle triggers stop");
    check(d.passable_width < rcfg.min_passable_width, "passable width below threshold");
    check(d.reason == "narrow_dynamic_crowd", "reason is narrow_dynamic_crowd (got: " + d.reason + ")");
}

void testRiskClearForRecedingAndFarLateral()
{
    IntentPredictor predictor;
    RiskEvaluator evaluator;

    // Receding obstacle ahead (moving away in +x) and far lateral obstacle at y=3.5
    const auto obs_receding = makeTrack(40, 4.5, 0.0, 1.2, 0.0);
    const auto obs_far = makeTrack(41, 2.0, 3.5, 1.0, 0.0);
    const auto preds = predictor.predictAll({obs_receding, obs_far});

    const std::vector<Point2D> empty_path;
    const std::vector<Point2D> no_static;
    for (int i = 0; i < 5; ++i)
    {
        const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.0 + 0.1 * i);
        check(!d.should_stop, "receding / far lateral obstacle stays CLEAR");
        check(d.state == GuardState::CLEAR, "guard state stays CLEAR");
    }
}

} // namespace

int main()
{
    try
    {
        testFilteringAndClustering();
        testTrackerStaticVsDynamic();
        testIntentPredictor();
        testRiskHeadOnAndHysteresis();
        testRiskMultiCrossing();
        testRiskNarrowDynamicCrowd();
        testRiskClearForRecedingAndFarLateral();
        std::cout << g_checks << " intent_safety_guard checks passed\n";
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "TEST FAILED: " << e.what() << "\n";
        return 1;
    }
}
