# 22 May Planning Baseline Report

Goal: add a second path-planning baseline without changing the main dynamic-obstacle pipeline.

Session:

- `run-3`

Map:

- `data/navigation/run-3/occupancy_grid.npy`

Scenario:

- start: west candidate from largest free-space component
- goal: east candidate from largest free-space component

## A* Baseline

Output:

- `data/navigation/run-3/astar_west_east/summary.json`
- `figures/navigation/run-3_astar_west_east.png`

Metrics:

- path length: 79.79 m
- path cells: 332
- expanded nodes: 7,070
- planning time: 25.26 ms

## RRT Baseline

Output:

- `data/navigation/run-3/rrt_west_east/summary.json`
- `figures/navigation/run-3_rrt_west_east.png`

Parameters:

- max iterations: 30,000
- step size: 12 cells
- goal sample rate: 0.10
- goal radius: 8 cells
- seed: 22

Metrics:

- path length: 96.75 m
- path cells: 399
- tree nodes: 2,730
- iterations: 23,485
- planning time: 9,255.77 ms

## Comparison

| Planner | Path length | Cells | Nodes | Time |
|---|---:|---:|---:|---:|
| A* | 79.79 m | 332 | 7,070 expanded | 25.26 ms |
| RRT | 96.75 m | 399 | 2,730 tree nodes | 9,255.77 ms |

Interpretation:

- A* is preferable for this already-discretized occupancy grid: it is deterministic, much faster, and finds a shorter path.
- RRT is valid as a sampling-based baseline, but it is less efficient here because the environment is already represented as a grid.
- For the coursework, keep A* as the main planner and use RRT as an alternative baseline comparison.
