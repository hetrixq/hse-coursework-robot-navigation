# Main Experiment: LiDAR Dynamic Obstacle Prediction and Replanning

## Goal

The goal of the main experiment is to demonstrate robot navigation in a non-stationary environment:

1. Build a static map from LiDAR data.
2. Plan a baseline route through the map.
3. Detect a moving/transient obstacle from LiDAR frames.
4. Predict the obstacle motion.
5. Replan the robot path to avoid the predicted danger zone.

The selected session is `run-3` , because it contains a long clean transient track and a real route conflict with the planned path.

## Input Data

Session:

* raw MCAP: `data/raw/run-3.mcap`
* LiDAR frames: 1, 660
* processed LiDAR duration: 165.90 s
* processed point clouds: `data/processed/run-3/npy/`

SLAM/map source:

* ICP trajectory: `data/slam/run-3/icp_baseline_all_stride5/trajectory.csv`
* accumulated map: `data/slam/run-3/icp_baseline_all_stride5/map.npy`

## Pipeline

```text
run-3.mcap
  -> LiDAR extraction
  -> filtering and downsampling
  -> ICP odometry and accumulated map
  -> 2D occupancy grid
  -> A* baseline path
  -> transient LiDAR obstacle detection
  -> constant-velocity motion prediction
  -> predicted danger mask
  -> A* replanning
```

## Static Map

Occupancy grid:

* file: `data/navigation/run-3/occupancy_grid.npy`
* resolution: 0.20 m/cell
* size: 356 x 306 cells
* occupied ratio: 20.6%
* largest free component: 13, 514 cells

Figure:

* `figures/navigation/run-3_occupancy_grid.png`

## Baseline Planning

Baseline route:

* planner: A*
* scenario: `west -> east`
* route file: `data/navigation/run-3/astar_west_east/path_world.npy`

Metrics:

| Metric | Value |
|---|---:|
| Path length | 79.79 m |
| Path cells | 332 |
| Expanded nodes | 7, 070 |
| Planning time | 25.26 ms |

Figure:

* `figures/navigation/run-3_astar_west_east.png`

## Dynamic Obstacle Detection

Dynamic candidates are detected by comparing current LiDAR returns against the static occupancy grid. If the static map marks an area as free, but the current aligned LiDAR frame contains a compact cluster there, the cluster is treated as a transient obstacle candidate.

Detection output:

* clusters: `data/navigation/run-3/dynamic_candidates_loose/dynamic_clusters.csv`
* tracks: `data/navigation/run-3/dynamic_candidates_loose/dynamic_tracks.csv`
* selected track: `data/navigation/run-3/dynamic_candidates_loose/best_track.csv`

Metrics:

| Metric | Value |
|---|---:|
| Processed ICP frames | 332 |
| Transient clusters | 99 |
| Linked tracks | 13 |
| Best track observations | 20 |
| Best track frame interval | 1505 -> 1640 |
| Best track duration | 13.50 s |
| Best track distance | 14.87 m |
| Average detected speed | 1.10 m/s |

Figure:

* `figures/navigation/run-3_dynamic_candidates.png`

Multi-track figure:

* `figures/navigation/run-3_multi_dynamic_tracks.png`

## Motion Prediction

The selected transient track is predicted with a constant-velocity model fitted on the most recent track points.

Prediction parameters:

| Parameter | Value |
|---|---:|
| Prediction horizon | 4.0 s |
| Prediction step | 0.5 s |
| Safety radius | 0.8 m |
| Estimated prediction speed | 1.40 m/s |
| Predicted danger cells | 267 |

Prediction output:

* `data/navigation/run-3/replanning_from_detected_track_west_east/predicted_human.csv`
* `data/navigation/run-3/replanning_from_detected_track_west_east/danger_grid.npy`

## Replanning Result

The original route is checked against the predicted danger zone. If the route intersects the danger zone, the danger cells are treated as temporarily occupied and A* is run again from the replanning event point to the original goal.

Metrics:

| Metric | Value |
|---|---:|
| Original route intersects predicted danger | true |
| Replanned route intersects predicted danger | false |
| Original remaining route length | 48.20 m |
| Replanned route length | 113.47 m |
| Replanned cells | 471 |
| Expanded nodes | 6, 327 |

Figure:

* `figures/navigation/run-3_replanning_from_detected_track_west_east.png`

Presentation demo:

* `figures/navigation/run-3_dynamic_detection_demo.gif`
* `figures/navigation/run-3_dynamic_detection_demo_final.png`

## Planner Baseline Comparison

The same `west -> east` planning scenario was also run with RRT.

| Planner | Path length | Cells | Nodes | Planning time |
|---|---:|---:|---:|---:|
| A* | 79.79 m | 332 | 7, 070 expanded | 25.26 ms |
| RRT | 96.75 m | 399 | 2, 730 tree nodes | 9, 255.77 ms |

Interpretation:

* A* is the main planner because the environment is already represented as an occupancy grid.
* RRT is a valid sampling-based baseline, but it is slower and produces a longer route in this setup.

RRT figure:

* `figures/navigation/run-3_rrt_west_east.png`
