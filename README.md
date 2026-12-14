# intent_safety_guard

Standalone ROS 2 Jazzy (C++17) dynamic-obstacle intent prediction and safety fallback module. Designed for lightweight 10–20 Hz execution on ARM64 edge CPUs with standard ROS 2 dependencies only.

## Architecture

1. **`ClusterTracker`** (`include/intent_safety_guard/cluster_tracker.hpp`)
   - Filters 3D LiDAR points to a 2D ROI (`z_min..z_max`, `max_range`), excluding the ego robot footprint box, with optional 2D voxel downsampling.
   - Spatial-hash connected-component clustering (`cluster_eps`, `cluster_min_points`, `max_cluster_size` to reject walls).
   - Greedy nearest-neighbor association with bounding-box size gating and per-track 2D Constant-Velocity Kalman Filter (`[x, y, vx, vy]`).
   - Multi-frame dynamic voting with history buffers (`pos_hist`, `vel_hist`).
2. **`IntentPredictor`** (`include/intent_safety_guard/intent_predictor.hpp`)
   - 4-intent Markov/Bayesian probability estimator (`FORWARD`, `LEFT`, `RIGHT`, `STOP`) over observed trajectory history.
   - Multi-modal trajectory rollout producing mean `(x, y)` and expanded uncertainty radius `r(t)` per intent.
3. **`RiskEvaluator`** (`include/intent_safety_guard/risk_evaluator.hpp`)
   - Evaluates predicted dynamic trajectories and static obstacle points against `/local_path` (or a straight-ahead fallback corridor when idle):
     - `head_on`: approaching dynamic obstacle intersecting the corridor within `max(head_on_ttc_thresh, robot_stop_time + ttc_margin)`.
     - `multi_crossing` / `imminent_crossing`: `>= 2` dynamic obstacles crossing the corridor within `crossing_horizon`, or 1 within `imminent_crossing_ttc`.
     - `narrow_dynamic_crowd`: threatening dynamic obstacle with remaining lateral passable width `< min_passable_width`, or `>= crowd_count_threshold` dynamic obstacles within `crowd_radius`.
   - Anti-chatter hysteresis (`CLEAR` -> `HOLD` after `trigger_confirm_frames` or imminent TTC; `HOLD` -> `CLEAR` after `clear_hold_duration`).

## Topics

### Subscriptions
- `cloud_topic` (`sensor_msgs/msg/PointCloud2`, default `/lidar/airy`, SensorDataQoS)
- `odom_topic` (`nav_msgs/msg/Odometry`, default `/odometry_horizon`, SensorDataQoS)
- `path_topic` (`nav_msgs/msg/Path`, default `/local_path`, QoS 1)

### Publications
- `/intent_safety_guard/stop_request` (`std_msgs/msg/Bool`)
- `/intent_safety_guard/status` (`diagnostic_msgs/msg/DiagnosticArray`)
- `/intent_safety_guard/markers` (`visualization_msgs/msg/MarkerArray`)

## Usage

```bash
colcon build --packages-select intent_safety_guard
source install/setup.bash
ros2 launch intent_safety_guard intent_safety_guard.launch.py
```

### Unit Tests

```bash
colcon test --packages-select intent_safety_guard --event-handlers console_direct+
colcon test-result --verbose
```
