# intent_safety_guard

Standalone ROS 2 Jazzy (C++17) dynamic-obstacle intent prediction and safety fallback module. Designed for lightweight 10–20 Hz execution on ARM64 edge CPUs with standard ROS 2 dependencies only.

## Architecture

1. **`ClusterTracker`** (`include/intent_safety_guard/cluster_tracker.hpp`)
   - Filters 3D LiDAR points to a 2D ROI (`z_min..z_max`, `max_range`), excluding the ego robot footprint box, with optional 2D voxel downsampling.
   - Spatial-hash connected-component clustering (`cluster_eps`, `cluster_min_points`, `max_cluster_size` to reject walls).
   - Greedy nearest-neighbor association with bounding-box size gating and per-track 2D Constant-Velocity Kalman Filter (`[x, y, vx, vy]`).
   - Multi-frame dynamic voting with history buffers (`pos_hist`, `vel_hist`).
2. **`SemanticFuser`** (`include/intent_safety_guard/semantic_fuser.hpp`, optional)
   - Projects 3D LiDAR tracks into camera image coordinates using configurable extrinsics and intrinsics (live-updated via `CameraInfo`).
   - Associates tracks with 2D semantic detections (`PERSON`, `VEHICLE`, `ANIMAL`, `STATIC_OBJECT`) via IoU + expanded-box center matching, with temporal confidence smoothing and TTL expiration.
   - Enables semantic-assisted dynamic promotion (faster confirmation for slow-starting `PERSON`/`VEHICLE`/`ANIMAL`) and false-positive suppression for `STATIC_OBJECT`.
   - Gracefully degrades to 100% pure-LiDAR behavior when `semantic_fusion.enabled: false` or when detections time out (`detection_timeout`).
3. **`IntentPredictor`** (`include/intent_safety_guard/intent_predictor.hpp`)
   - 4-intent Markov/Bayesian probability estimator (`FORWARD`, `LEFT`, `RIGHT`, `STOP`) over observed trajectory history.
   - Multi-modal trajectory rollout producing mean `(x, y)` and expanded uncertainty radius `r(t)` per intent, with optional semantic class-conditioning (`PERSON`/`ANIMAL` expanded uncertainty, `VEHICLE` forward inertia boost).
4. **`RiskEvaluator`** (`include/intent_safety_guard/risk_evaluator.hpp`)
   - Evaluates predicted dynamic trajectories and static obstacle points against `/local_path` (or a straight-ahead fallback corridor when idle):
     - `head_on` (`head_on_person` / `head_on_vehicle` / `head_on_animal`): approaching dynamic obstacle intersecting the corridor within `max(head_on_ttc_thresh, robot_stop_time + ttc_margin) * ttc_scale`.
     - `multi_crossing` / `imminent_crossing` (`imminent_crossing_person` / `imminent_crossing_vehicle`): `>= 2` dynamic obstacles crossing the corridor within `crossing_horizon`, or 1 within `imminent_crossing_ttc * ttc_scale`.
     - `person_in_corridor`: confirmed `PERSON` directly inside the corridor within `person_near_corridor_dist` (even before reaching the pure-LiDAR speed threshold).
     - `narrow_dynamic_crowd`: threatening dynamic obstacle with remaining lateral passable width `< min_passable_width`, or `>= crowd_count_threshold` dynamic obstacles within `crowd_radius`.
   - Anti-chatter hysteresis (`CLEAR` -> `HOLD` after `trigger_confirm_frames` or imminent TTC; `HOLD` -> `CLEAR` after `clear_hold_duration`).

## Topics

### Subscriptions
- `cloud_topic` (`sensor_msgs/msg/PointCloud2`, default `/lidar/airy`, SensorDataQoS)
- `odom_topic` (`nav_msgs/msg/Odometry`, default `/odometry_horizon`, SensorDataQoS)
- `path_topic` (`nav_msgs/msg/Path`, default `/local_path`, QoS 1)
- `semantic_fusion.detection_topic` (`vision_msgs/msg/Detection2DArray`, default `/perception/detections_2d`, SensorDataQoS, subscribed only when `semantic_fusion.enabled: true`)
- `semantic_fusion.camera_info_topic` (`sensor_msgs/msg/CameraInfo`, default `/camera/camera_info`, SensorDataQoS, subscribed only when `semantic_fusion.enabled: true`)

### Publications
- `/intent_safety_guard/stop_request` (`std_msgs/msg/Bool`)
- `/intent_safety_guard/status` (`diagnostic_msgs/msg/DiagnosticArray`) — includes `semantic_enabled`, `semantic_active`, `semantic_matched_count`, `person_count`, `vehicle_count`
- `/intent_safety_guard/markers` (`visualization_msgs/msg/MarkerArray`) — tracks, intent predictions, and ego safety status

## Usage

```bash
colcon build --packages-select intent_safety_guard
source install/setup.bash
ros2 launch intent_safety_guard intent_safety_guard.launch.py
```

### RViz2 Bag Replay

After sourcing the workspace in both terminals, launch the guard and RViz2 with simulated time in one terminal.

```bash
ros2 launch intent_safety_guard intent_safety_guard.launch.py use_sim_time:=true rviz:=true
```

Replay the bag with a published clock in the other terminal.

```bash
ros2 bag play <bag> --clock
```

For NX-B bags recorded with `avoid_ros_namespace_conventions: true`, pass the bundled QoS override file:

```bash
ros2 bag play <bag> --clock --qos-profile-overrides-path \
  "$(ros2 pkg prefix intent_safety_guard)/share/intent_safety_guard/config/bag_qos_overrides.yaml"
```

The preset uses `horizon` as the fixed frame and displays the LiDAR cloud, local path, odometry, and guard markers. Topics in other frames need a TF transform to `horizon` during replay.

| Marker namespace | Display and colors |
| --- | --- |
| `tracked_obstacles` | Cylinders. PERSON is magenta, VEHICLE is cyan, ANIMAL is orange, and STATIC_OBJECT is gray. Unknown static tracks are light blue. Unknown dynamic tracks are orange in CLEAR and red in HOLD. |
| `semantic_labels` | White text with semantic class and confidence. |
| `velocities` | Yellow velocity arrows. |
| `intent_trajectories` | FORWARD is red, LEFT is green, RIGHT is blue, and STOP is yellow. |
| `intent_probabilities` | White text with the dynamic track ID and the four intent probabilities (F, L, R, S). |
| `intent_uncertainty` | Translucent rings in the trajectory colors at representative horizon steps for intents with probability of at least 0.15. |
| `safety_status` | Ego status text and ground ring. HOLD is red and shows the reason, TTC, and dynamic count. CLEAR is green and shows the dynamic count. |

### Unit Tests

```bash
colcon test --packages-select intent_safety_guard --event-handlers console_direct+
colcon test-result --verbose
```
