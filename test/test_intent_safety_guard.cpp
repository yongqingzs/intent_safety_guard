#include "intent_safety_guard/cluster_tracker.hpp"
#include "intent_safety_guard/intent_predictor.hpp"
#include "intent_safety_guard/risk_evaluator.hpp"
#include "intent_safety_guard/semantic_fuser.hpp"

#include <algorithm>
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

void testSemanticParsing()
{
    check(parseSemanticClass("person") == SemanticClass::PERSON, "parse person");
    check(parseSemanticClass("  PEDESTRIAN ") == SemanticClass::PERSON, "parse uppercase/trimmed pedestrian");
    check(parseSemanticClass("0") == SemanticClass::PERSON, "parse COCO 0 -> PERSON");
    check(parseSemanticClass("Forklift") == SemanticClass::VEHICLE, "parse Forklift -> VEHICLE");
    check(parseSemanticClass("2") == SemanticClass::VEHICLE, "parse COCO 2 -> VEHICLE");
    check(parseSemanticClass("dog") == SemanticClass::ANIMAL, "parse dog -> ANIMAL");
    check(parseSemanticClass("16") == SemanticClass::ANIMAL, "parse COCO 16 -> ANIMAL");
    check(parseSemanticClass("Chair") == SemanticClass::STATIC_OBJECT, "parse Chair -> STATIC_OBJECT");
    check(parseSemanticClass("56") == SemanticClass::STATIC_OBJECT, "parse COCO 56 -> STATIC_OBJECT");
    check(parseSemanticClass("unknown_widget") == SemanticClass::UNKNOWN, "parse unknown -> UNKNOWN");
    check(std::string(semanticClassName(SemanticClass::PERSON)) == "PERSON", "name PERSON");
    check(std::string(semanticClassName(SemanticClass::VEHICLE)) == "VEHICLE", "name VEHICLE");
    check(std::string(semanticClassName(SemanticClass::ANIMAL)) == "ANIMAL", "name ANIMAL");
    check(std::string(semanticClassName(SemanticClass::STATIC_OBJECT)) == "STATIC_OBJECT", "name STATIC_OBJECT");
    check(std::string(semanticClassName(SemanticClass::UNKNOWN)) == "UNKNOWN", "name UNKNOWN");
}

void testSemanticFuserProjectionAndFusion()
{
    SemanticFuserConfig cfg;
    cfg.enabled = true;
    cfg.semantic_hold_duration = 1.0;
    cfg.confidence_alpha = 0.6;
    cfg.semantic_dynamic_speed_thresh = 0.18;
    cfg.semantic_min_track_frames = 2;
    cfg.static_suppress_speed_thresh = 0.55;
    SemanticFuser fuser(cfg);

    // 1. Projection checks: in-FOV, behind camera, out-of-FOV
    double u0 = 0.0, v0 = 0.0, u1 = 0.0, v1 = 0.0;
    const auto ahead = makeTrack(100, 3.0, 0.0, 0.0, 0.0, 0.30, false);
    check(fuser.projectTrackToImage(ahead, 0.0, 0.0, 0.0, false, u0, v0, u1, v1),
          "ahead track projects into image");
    check(u0 < 320.0 && u1 > 320.0, "centered track straddles principal point cx=320");

    const auto behind = makeTrack(101, -2.0, 0.0, 0.0, 0.0, 0.30, false);
    check(!fuser.projectTrackToImage(behind, 0.0, 0.0, 0.0, false, u0, v0, u1, v1),
          "track behind camera does not project");

    const auto far_side = makeTrack(102, 1.0, 5.0, 0.0, 0.0, 0.25, false);
    check(!fuser.projectTrackToImage(far_side, 0.0, 0.0, 0.0, false, u0, v0, u1, v1),
          "far lateral track out of FOV does not project");

    // World-frame projection: robot at (10, 5, yaw=pi/2), track at (10, 8) -> 3m directly ahead in body frame
    const auto ahead_world = makeTrack(103, 10.0, 8.0, 0.0, 0.0, 0.30, false);
    check(fuser.projectTrackToImage(ahead_world, 10.0, 5.0, 0.5 * M_PI, true, u0, v0, u1, v1),
          "world-frame track ahead of rotated robot projects into image");
    check(u0 < 320.0 && u1 > 320.0, "world-frame centered track straddles cx=320");

    // 2. Association, confidence smoothing, dynamic promotion, static suppression, TTL expiry
    TrackedObstacle slow_person = makeTrack(104, 3.0, 0.0, -0.20, 0.0, 0.30, false);
    slow_person.age_frames = 2;
    slow_person.is_dynamic = false; // below pure-LiDAR 3-frame / 0.30 m/s threshold

    TrackedObstacle jitter_chair = makeTrack(105, 3.0, 1.1, 0.40, 0.0, 0.25, true);
    jitter_chair.age_frames = 5;
    jitter_chair.is_dynamic = true; // false positive from jitter

    double pu0 = 0.0, pv0 = 0.0, pu1 = 0.0, pv1 = 0.0;
    double cu0 = 0.0, cv0 = 0.0, cu1 = 0.0, cv1 = 0.0;
    check(fuser.projectTrackToImage(slow_person, 0.0, 0.0, 0.0, false, pu0, pv0, pu1, pv1),
          "slow_person projects");
    check(fuser.projectTrackToImage(jitter_chair, 0.0, 0.0, 0.0, false, cu0, cv0, cu1, cv1),
          "jitter_chair projects");

    std::vector<SemanticDetection2D> dets;
    dets.push_back(SemanticDetection2D{pu0, pv0, pu1, pv1, SemanticClass::PERSON, 0.80, "person"});
    dets.push_back(SemanticDetection2D{cu0, cv0, cu1, cv1, SemanticClass::STATIC_OBJECT, 0.90, "chair"});

    std::vector<TrackedObstacle> tracks{slow_person, jitter_chair};
    const int matched1 = fuser.fuse(tracks, dets, true, 0.0, 0.0, 0.0, false, 10.0);
    check(matched1 == 2, "both tracks matched semantically");
    check(tracks[0].semantic_class == SemanticClass::PERSON, "slow_person labeled PERSON");
    check(tracks[0].is_dynamic, "slow_person promoted to dynamic at age=2, speed=0.20");
    check(tracks[1].semantic_class == SemanticClass::STATIC_OBJECT, "jitter_chair labeled STATIC_OBJECT");
    check(!tracks[1].is_dynamic, "jitter_chair false-positive dynamic suppressed");

    // Confidence smoothing on second frame with score 0.90: 0.6*0.9 + 0.4*0.8 = 0.86
    dets[0].score = 0.90;
    fuser.fuse(tracks, dets, true, 0.0, 0.0, 0.0, false, 10.1);
    check(std::abs(tracks[0].semantic_confidence - 0.86) < 1e-6, "confidence smoothed via EMA");

    // Stale detections within hold duration retain semantic label
    const int held = fuser.fuse(tracks, dets, false, 0.0, 0.0, 0.0, false, 10.8);
    check(held == 2, "semantic labels held while within semantic_hold_duration");

    // Stale detections past hold duration expire back to UNKNOWN
    const int expired = fuser.fuse(tracks, dets, false, 0.0, 0.0, 0.0, false, 11.5);
    check(expired == 0, "semantic labels expire after semantic_hold_duration");
    check(tracks[0].semantic_class == SemanticClass::UNKNOWN, "expired track reverts to UNKNOWN");
    check(tracks[0].semantic_confidence == 0.0, "expired confidence resets to 0");
}

void testClassAwarePredictor()
{
    IntentPredictor predictor;

    const auto unk = makeTrack(200, 3.0, 0.0, -1.0, 0.0, 0.25, true);
    auto person = unk;
    person.semantic_class = SemanticClass::PERSON;
    person.semantic_confidence = 0.90;
    auto vehicle = unk;
    vehicle.semantic_class = SemanticClass::VEHICLE;
    vehicle.semantic_confidence = 0.90;
    auto animal = unk;
    animal.semantic_class = SemanticClass::ANIMAL;
    animal.semantic_confidence = 0.85;

    const auto pred_unk = predictor.predictObstacle(unk);
    const auto pred_person = predictor.predictObstacle(person);
    const auto pred_vehicle = predictor.predictObstacle(vehicle);
    const auto pred_animal = predictor.predictObstacle(animal);

    const int fwd = static_cast<int>(IntentType::FORWARD);
    check(pred_person.semantic_class == SemanticClass::PERSON, "prediction preserves PERSON class");
    check(pred_person.trajectories[fwd].steps.back().radius >
              pred_unk.trajectories[fwd].steps.back().radius,
          "PERSON expands predicted uncertainty radius over UNKNOWN");
    check(pred_animal.trajectories[fwd].steps.back().radius >
              pred_person.trajectories[fwd].steps.back().radius,
          "ANIMAL expands predicted uncertainty radius over PERSON");
    check(pred_vehicle.trajectories[fwd].steps.back().radius <
              pred_unk.trajectories[fwd].steps.back().radius,
          "VEHICLE has tighter uncertainty radius than UNKNOWN");
    check(pred_vehicle.intent_probs[fwd] > pred_unk.intent_probs[fwd],
          "VEHICLE boosts FORWARD probability over UNKNOWN");
}

void testClassAwareRiskEvaluator()
{
    IntentPredictor predictor;
    const std::vector<Point2D> empty_path;
    const std::vector<Point2D> no_static;

    // 1. Head-on PERSON -> head_on_person
    {
        RiskEvaluatorConfig rcfg;
        rcfg.trigger_confirm_frames = 2;
        RiskEvaluator evaluator(rcfg);

        auto p = makeTrack(300, 3.5, 0.0, -1.0, 0.0, 0.25, true);
        p.semantic_class = SemanticClass::PERSON;
        p.semantic_confidence = 0.88;
        const auto preds = predictor.predictAll({p});

        evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.0);
        const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.1);
        check(d.should_stop, "head-on person triggers stop");
        check(d.reason == "head_on_person", "reason is head_on_person (got: " + d.reason + ")");
        check(d.person_count == 1 && d.semantic_matched_count == 1, "person & semantic counts populated");
    }

    // 2. Head-on VEHICLE -> head_on_vehicle
    {
        RiskEvaluatorConfig rcfg;
        rcfg.trigger_confirm_frames = 2;
        RiskEvaluator evaluator(rcfg);

        auto v = makeTrack(301, 4.0, 0.0, -1.5, 0.0, 0.45, true);
        v.semantic_class = SemanticClass::VEHICLE;
        v.semantic_confidence = 0.92;
        const auto preds = predictor.predictAll({v});

        evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.0);
        const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 0.5, empty_path, preds, no_static, 1.1);
        check(d.should_stop, "head-on vehicle triggers stop");
        check(d.reason == "head_on_vehicle", "reason is head_on_vehicle (got: " + d.reason + ")");
        check(d.vehicle_count == 1 && d.semantic_matched_count == 1, "vehicle & semantic counts populated");
    }

    // 3. Stationary confirmed PERSON inside corridor within person_near_corridor_dist -> person_in_corridor
    {
        RiskEvaluatorConfig rcfg;
        rcfg.person_near_corridor_dist = 1.8;
        RiskEvaluator evaluator(rcfg);

        auto p = makeTrack(302, 1.4, 0.0, 0.0, 0.0, 0.25, false);
        p.semantic_class = SemanticClass::PERSON;
        p.semantic_confidence = 0.85;
        const auto preds = predictor.predictAll({p});

        const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 0.4, empty_path, preds, no_static, 1.0);
        check(d.should_stop, "stationary confirmed person in corridor triggers immediate stop");
        check(d.reason == "person_in_corridor", "reason is person_in_corridor (got: " + d.reason + ")");
    }
}

void testYawRateAdaptiveAndEdgeDriftSuppression()
{
    // 1. High yaw-rate (1.5 rad/s): static obstacle at 3.0 m with tangential pseudo-speed ~0.65 m/s
    //    should NOT be falsely promoted to dynamic (eff_speed_thresh = 0.30 + 0.14*1.5*3.0 = 0.93 m/s).
    {
        ClusterTrackerConfig cfg;
        cfg.min_track_frames = 3;
        cfg.dynamic_speed_thresh = 0.30;
        cfg.yaw_rate_speed_gain = 0.14;
        cfg.yaw_rate_disp_gain = 0.08;
        ClusterTracker tracker(cfg);

        EgoMotionContext ego;
        ego.valid = true;
        ego.x = 0.0;
        ego.y = 0.0;
        ego.vx = 0.5;
        ego.vy = 0.0;
        ego.yaw_rate = 1.5;

        const double dt = 0.1;
        for (int f = 0; f < 6; ++f)
        {
            // Simulated tangential drift at 0.60 m/s at x=3.0
            tracker.update({makeCluster(3.0, 0.06 * f)}, dt, ego);
        }
        check(tracker.dynamicTracks().empty(),
              "high yaw-rate tangential pseudo-speed suppressed from dynamic classification");
    }

    // 2. FOV-edge co-moving drift: new track at dist=7.5m (>= 8.0-0.8) moving at ego velocity (1.8, 0.0)
    //    should be suppressed from dynamic classification.
    {
        ClusterTrackerConfig cfg;
        cfg.max_range = 8.0;
        cfg.edge_gate_margin = 0.80;
        cfg.edge_ego_vel_tol = 0.45;
        cfg.min_track_frames = 3;
        ClusterTracker tracker(cfg);

        const double dt = 0.1;
        for (int f = 0; f < 5; ++f)
        {
            const double rx = 1.8 * f * dt;
            EgoMotionContext ego;
            ego.valid = true;
            ego.x = rx;
            ego.y = 0.0;
            ego.vx = 1.8;
            ego.vy = 0.0;
            ego.yaw_rate = 0.0;
            tracker.update({makeCluster(rx + 7.5, 0.5)}, dt, ego);
        }
        check(tracker.dynamicTracks().empty(),
              "FOV-edge co-moving cluster drift suppressed from dynamic classification");
    }
}

void testWallCropSlipSuppression()
{
    ClusterTrackerConfig cfg;
    ClusterTracker baseline(cfg);
    cfg.max_size_change_for_dynamic = 0.55;
    ClusterTracker tracker(cfg);

    bool baseline_dynamic = false;
    for (int frame = 0; frame < 10; ++frame)
    {
        const int clipped_frames = std::clamp(frame - 2, 0, 4);
        auto wall = makeCluster(-2.0, 0.09 * clipped_frames);
        wall.size_x = 0.1;
        wall.size_y = 1.59 - 0.12 * clipped_frames;
        tracker.update({wall}, 0.1);
        baseline.update({wall}, 0.1);
        baseline_dynamic |= !baseline.dynamicTracks().empty();
        const auto tracks = tracker.tracks();
        check(tracks.size() == 1 && tracks[0].id == 1 && !tracks[0].is_dynamic &&
                  tracks[0].dynamic_votes == 0 && tracks[0].speed < 0.01,
              "clipping one end of a wall does not create motion evidence");
    }
    check(baseline_dynamic, "the same wall falsely accumulates dynamic votes with the gate disabled");

    auto wall = makeCluster(-2.0, 0.65);
    wall.size_x = 0.1;
    wall.size_y = 0.48;
    tracker.update({wall}, 0.1);
    check(tracker.tracks().front().pos_hist.size() == 1,
          "abrupt size change re-anchors displacement history");
}

void testPostRotationSuppression()
{
    ClusterTrackerConfig cfg;
    cfg.yaw_rate_speed_gain = 0.18;
    cfg.yaw_rate_disp_gain = 0.14;
    ClusterTracker baseline(cfg);
    cfg.yaw_rate_decay_sec = 0.50;
    ClusterTracker tracker(cfg);
    EgoMotionContext ego;
    ego.valid = true;

    bool baseline_dynamic = false;
    for (int frame = 0; frame < 13; ++frame)
    {
        ego.yaw_rate = frame < 6 ? -1.5 : 0.0;
        const auto cluster = makeCluster(3.0, 0.075 * std::min(frame, 5));
        tracker.update({cluster}, 0.1, ego);
        baseline.update({cluster}, 0.1, ego);
        if (frame >= 6)
            baseline_dynamic |= !baseline.dynamicTracks().empty();
        check(tracker.dynamicTracks().empty(), "yaw decay blocks residual velocity votes after rotation");
    }
    check(baseline_dynamic, "residual speed creates a false dynamic track with yaw decay disabled");
    for (int frame = 1; frame <= 6; ++frame)
        tracker.update({makeCluster(3.0, 0.375 + 0.12 * frame)}, 0.1, ego);
    check(tracker.dynamicTracks().size() == 1, "normal motion is detected after yaw decay");
}

void testSizeChangeDuringEgoTranslation()
{
    ClusterTrackerConfig cfg;
    cfg.max_size_change_for_dynamic = 0.55;
    cfg.size_change_ego_speed_gain = 3.0;
    cfg.size_change_prediction_tolerance = 0.24;
    ClusterTracker tracker(cfg);
    EgoMotionContext ego;
    ego.valid = true;
    ego.vx = 1.2;

    for (int frame = 0; frame < 8; ++frame)
    {
        tracker.update({makeCluster(3.0, 0.10 * frame), makeCluster(5.0, 0.0)}, 0.1, ego);
    }
    check(tracker.dynamicTracks().size() == 1, "target motion confirmed during ego translation");
    auto target = makeCluster(3.0, 0.8);
    target.size_x += 0.20;
    auto clipped = makeCluster(5.0, 0.20);
    clipped.size_y += 0.20;
    tracker.update({target, clipped}, 0.1, ego);
    const auto tracks = tracker.tracks();
    check(tracks.size() == 2 && tracks[0].is_dynamic && tracks[1].speed < 0.01 &&
              tracks[1].pos_hist.size() == 1,
          "ego translation tightens the size gate while preserving confirmed consistent motion");
}

void testParallelSafePassAndPerpendicularCrossing()
{
    IntentPredictor predictor;
    const std::vector<Point2D> empty_path;
    const std::vector<Point2D> no_static;

    // 1. Parallel safe pass at 2.2 m lateral offset (opposite direction 1.2 m/s, robot moving 2.0 m/s)
    //    must stay CLEAR (0 false triggers).
    {
        RiskEvaluator evaluator;
        for (int f = 0; f < 10; ++f)
        {
            const double t = 1.0 + 0.1 * f;
            const double rx = 2.0 * (t - 1.0);
            const double ox = 7.0 - 1.2 * (t - 1.0);
            const auto obs = makeTrack(400, ox, 2.2, -1.2, 0.0, 0.27, true);
            const auto preds = predictor.predictAll({obs});
            const auto d = evaluator.evaluate(rx, 0.0, 0.0, 2.0, empty_path, preds, no_static, t);
            check(!d.should_stop, "parallel safe pass at 2.2 m lateral stays CLEAR");
        }
    }

    // 2. Perpendicular crossing ahead of fast robot -> triggers imminent_crossing, NOT head_on.
    {
        RiskEvaluatorConfig rcfg;
        rcfg.trigger_confirm_frames = 2;
        RiskEvaluator evaluator(rcfg);

        const auto obs = makeTrack(401, 2.5, -1.2, 0.0, 1.4, 0.27, true);
        const auto preds = predictor.predictAll({obs});
        evaluator.evaluate(0.0, 0.0, 0.0, 2.0, empty_path, preds, no_static, 1.0);
        const auto d = evaluator.evaluate(0.0, 0.0, 0.0, 2.0, empty_path, preds, no_static, 1.1);
        check(d.should_stop, "perpendicular crossing triggers stop");
        check(d.reason == "imminent_crossing",
              "perpendicular crossing reports imminent_crossing, not head_on (got: " + d.reason + ")");
    }
}

void testOdomDropoutProtection()
{
    // 1. Static tracks + sudden ego.odom_gap_sec = 1.2 (with 1.65 m apparent shift)
    //    must reset cleanly with 0 dynamic tracks and no false velocity spike.
    {
        ClusterTrackerConfig cfg;
        cfg.max_odom_gap = 0.35;
        cfg.min_track_frames = 3;
        ClusterTracker tracker(cfg);

        EgoMotionContext ego;
        ego.valid = true;
        ego.x = 0.0;
        ego.y = 0.0;
        ego.vx = 1.0;
        ego.vy = 0.0;
        ego.yaw_rate = 0.0;
        ego.odom_gap_sec = 0.1;

        for (int f = 0; f < 5; ++f)
        {
            tracker.update({makeCluster(3.0, 0.5), makeCluster(4.0, -0.8)}, 0.1, ego);
        }
        check(tracker.tracks().size() == 2, "two static tracks established before dropout");
        check(tracker.dynamicTracks().empty(), "static tracks non-dynamic before dropout");

        // Odom dropout: 1.2s gap + 1.65m apparent world shift
        ego.odom_gap_sec = 1.2;
        tracker.update({makeCluster(4.65, 0.5), makeCluster(5.65, -0.8)}, 0.1, ego);
        check(tracker.dynamicTracks().empty(), "odom_gap_sec > max_odom_gap yields 0 dynamic tracks");
        check(tracker.tracks().size() == 2, "fresh tracks seeded from current clusters after odom gap");
        for (const auto &tr : tracker.tracks())
        {
            check(tr.age_frames == 1 && tr.speed == 0.0, "seeded track has age=1 and zero velocity");
        }
    }

    // 2. Sudden dt = 1.2 resets cleanly, and subsequent normal dt = 0.1 frames resume tracking
    //    a genuinely moving obstacle and classify it as dynamic.
    {
        ClusterTrackerConfig cfg;
        cfg.max_odom_gap = 0.35;
        cfg.min_track_frames = 3;
        cfg.dynamic_speed_thresh = 0.30;
        cfg.min_displacement_for_dynamic = 0.15;
        ClusterTracker tracker(cfg);

        for (int f = 0; f < 4; ++f)
        {
            tracker.update({makeCluster(4.0, 0.0)}, 0.1);
        }
        // Large dt gap with jump
        tracker.update({makeCluster(5.5, 0.0)}, 1.2);
        check(tracker.dynamicTracks().empty(), "dt > max_odom_gap yields 0 dynamic tracks");
        check(tracker.tracks().size() == 1 && tracker.tracks()[0].age_frames == 1,
              "dt gap seeds fresh track with age=1");

        // Subsequent normal frames: obstacle genuinely moving at vx = -1.2 m/s
        for (int f = 1; f <= 6; ++f)
        {
            tracker.update({makeCluster(5.5 - 1.2 * f * 0.1, 0.0)}, 0.1);
        }
        const auto dyn = tracker.dynamicTracks();
        check(dyn.size() == 1, "genuinely moving obstacle classified as dynamic after dropout recovery");
        check(dyn[0].vx < -0.7, "recovered dynamic track estimates negative vx accurately");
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
        testSemanticParsing();
        testSemanticFuserProjectionAndFusion();
        testClassAwarePredictor();
        testClassAwareRiskEvaluator();
        testYawRateAdaptiveAndEdgeDriftSuppression();
        testWallCropSlipSuppression();
        testPostRotationSuppression();
        testSizeChangeDuringEgoTranslation();
        testParallelSafePassAndPerpendicularCrossing();
        testOdomDropoutProtection();
        std::cout << g_checks << " intent_safety_guard checks passed\n";
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "TEST FAILED: " << e.what() << "\n";
        return 1;
    }
}
