# Run-7 Dynamic Navigation Report

This stage connects the new `run-7` MCAP session to the coursework topic:

1. Build a static occupancy grid from the LiDAR ICP map.
2. Plan baseline A* paths.
3. Detect transient obstacle candidates from LiDAR frames.
4. Estimate a moving-obstacle track and predict its future position.
5. Run A* replanning against predicted danger cells.

## Static Navigation

Source map:

- `data/slam/run-7/icp_baseline_all_stride5/map.npy`

Occupancy grid:

- `data/navigation/run-7/occupancy_grid.npy`
- `data/navigation/run-7/occupancy_metadata.json`
- `figures/navigation/run-7_occupancy_grid.png`

Grid parameters:

- resolution: 0.20 m/cell
- size: 261 x 493 cells
- obstacle inflation: 0.50 m
- occupied ratio: 16.4%

Baseline A* paths:

| Scenario | Length | Cells | Planning time |
|---|---:|---:|---:|
| south -> north | 68.17 m | 305 | 11.60 ms |
| west -> east | 104.09 m | 444 | 33.56 ms |

Figures:

- `figures/navigation/run-7_astar_south_north.png`
- `figures/navigation/run-7_astar_west_east.png`

## Synthetic Dynamic Replanning

The controlled dynamic scenario places a human-like moving obstacle across the `south -> north` path.

Output:

- `data/navigation/run-7/dynamic_replanning/summary.json`
- `figures/navigation/run-7_dynamic_replanning.png`

Result:

- original path intersects predicted danger: `true`
- replanned path intersects predicted danger: `false`
- replanned path length: 141.46 m

This is the clean demonstration of the algorithm: prediction creates a danger mask, then A* replans around it.

## Detected Transient Obstacle Track

Transient detection was run on the ICP-aligned LiDAR frames from `run-7`.

Output:

- `data/navigation/run-7/dynamic_candidates_loose/dynamic_clusters.csv`
- `data/navigation/run-7/dynamic_candidates_loose/dynamic_tracks.csv`
- `data/navigation/run-7/dynamic_candidates_loose/best_track.csv`
- `data/navigation/run-7/dynamic_candidates_loose/transient_heatmap.npy`
- `figures/navigation/run-7_dynamic_candidates.png`

Detection summary:

- processed frames: 304
- transient clusters: 94
- linked tracks: 11
- best track frames: 8
- best track duration: 7.50 s
- best track distance: 9.77 m
- estimated speed: 1.30 m/s

The best track speed is consistent with a walking person. This is still a LiDAR-only transient-object heuristic, not a semantic human detector.

## Replanning From Detected Track

The detected track was fitted with a constant-velocity model and projected forward.

Output:

- `data/navigation/run-7/replanning_from_detected_track/summary.json`
- `figures/navigation/run-7_replanning_from_detected_track.png`
- `data/navigation/run-7/replanning_from_detected_track_west_east/summary.json`
- `figures/navigation/run-7_replanning_from_detected_track_west_east.png`

Result:

- estimated obstacle speed: 1.30 m/s
- for the existing baseline routes, the predicted detected track does not intersect the route danger zone
- replanning therefore produces a valid path but is not required by collision logic

This is an important honest result for the report: real LiDAR dynamics can be detected and predicted, while the controlled dynamic scenario demonstrates the avoidance behavior when the predicted motion conflicts with the robot path.

## Coursework Use

Recommended wording:

- Use `run-7_dynamic_candidates.png` to show real transient obstacle detection from LiDAR.
- Use `run-7_dynamic_replanning.png` to show path replanning when a predicted moving obstacle blocks the route.
- State that semantic human recognition is outside the implemented scope; the current system detects moving/transient LiDAR clusters whose velocity is compatible with a walking person.
