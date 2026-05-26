# Detected Track Replanning Comparison

This report compares LiDAR-only transient obstacle detection and replanning on the strongest new MCAP sessions.

## Summary

| Session | Processed ICP frames | Transient clusters | Linked tracks | Best track duration | Best track distance | Detection speed | Route conflict | Replanned safe |
|---|---:|---:|---:|---:|---:|---:|---|---|
| run-3 | 332 | 99 | 13 | 13.5 s | 14.87 m | 1.10 m/s | yes, west -> east | yes |
| run-7 | 304 | 94 | 11 | 7.5 s | 9.77 m | 1.30 m/s | no on tested routes | yes |
| stepa-dataset-2506_8_0 | 615 | 548 | 64 | 10.0 s | 6.32 m | 0.63 m/s | yes, south -> north | yes |

The strongest coursework example is `run-3` : it has the longest and cleanest detected transient track, human-like speed, and a real conflict with the planned `west -> east` route.

## Best Case: run-3

Detection:

* processed frames: 332
* transient clusters: 99
* linked tracks: 13
* best track length: 20 observations
* best track interval: frames 1505 -> 1640
* best track duration: 13.5 s
* best track distance: 14.87 m
* average detected-track speed: 1.10 m/s

Prediction and replanning:

* base path: `data/navigation/run-3/astar_west_east/path_grid.npy`
* estimated prediction speed from recent track points: 1.40 m/s
* predicted danger cells: 267
* base route intersects predicted danger: `true`
* replanned route intersects predicted danger: `false`
* original remaining length: 48.20 m
* replanned length: 113.47 m
* expanded A* nodes: 6327

Figures:

* `figures/navigation/run-3_occupancy_grid.png`
* `figures/navigation/run-3_dynamic_candidates.png`
* `figures/navigation/run-3_astar_west_east.png`
* `figures/navigation/run-3_replanning_from_detected_track_west_east.png`

## Secondary Case: stepa-dataset-2506_8_0

Detection:

* processed frames: 615
* transient clusters: 548
* linked tracks: 64
* best track length: 15 observations
* best track interval: frames 2940 -> 3040
* best track duration: 10.0 s
* best track distance: 6.32 m
* average detected-track speed: 0.63 m/s

Prediction and replanning:

* base path: `data/navigation/stepa-dataset-2506_8_0/astar_south_north/path_grid.npy`
* estimated prediction speed from recent track points: 1.63 m/s
* predicted danger cells: 295
* base route intersects predicted danger: `true`
* replanned route intersects predicted danger: `false`
* original remaining length: 20.37 m
* replanned length: 229.52 m
* expanded A* nodes: 14512

Figures:

* `figures/navigation/stepa8_occupancy_grid.png`
* `figures/navigation/stepa8_dynamic_candidates.png`
* `figures/navigation/stepa8_astar_south_north.png`
* `figures/navigation/stepa8_replanning_from_detected_track_south_north.png`

## Control Case: run-7

`run-7` has good transient detections, but the best detected track does not intersect the tested baseline routes.

Detection:

* processed frames: 304
* transient clusters: 94
* linked tracks: 11
* best track length: 8 observations
* best track duration: 7.5 s
* best track distance: 9.77 m
* average detected-track speed: 1.30 m/s