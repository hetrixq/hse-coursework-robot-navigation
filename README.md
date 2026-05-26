# HSE Coursework: Robot Navigation in Dynamic Environments

Coursework topic:

> Robot navigation in a non-stationary environment with prediction of moving obstacles.

The project implements a LiDAR-only pipeline for a mobile robot:

```text
MCAP LiDAR logs
  -> point cloud extraction
  -> filtering and downsampling
  -> offline ICP map
  -> occupancy grid
  -> A* / RRT path planning
  -> transient moving-object detection
  -> constant-velocity prediction
  -> dynamic replanning
```

## Current Main Result

The selected main experiment is based on `run-3` .

Result summary:

* a transient LiDAR obstacle track is detected; 
* the best track has 20 observations over 13.5 s; 
* the object moves 14.87 m with about 1.10 m/s average speed; 
* the predicted obstacle zone intersects the baseline route; 
* A* replanning finds a route that avoids the predicted danger zone.

Important limitation:

* The project detects moving/transient LiDAR obstacles. It does not perform semantic human classification. In the report, the obstacle is described as human-like because the speed and context match a person/operator near the robot.

## Repository Layout

```text
lidar/
  extract/          MCAP profiling and LiDAR extraction
  preprocessing/   filtering, downsampling, dataset preparation
  slam/            offline ICP odometry and trajectory comparison
  navigation/      occupancy grid, A*, RRT, dynamic obstacle prediction
  reporting/       final metric table collection
  visualization/   point cloud figures and frame reports

data/reports/      lightweight generated report tables
report/coursework/ LaTeX coursework materials
```

Generated raw data, processed point clouds, SLAM maps, navigation arrays, and figures are intentionally ignored by git. They can be regenerated with the runbook.

## Where To Start

Use the compact runbook for the reproducible experiment:

* [`lidar/RUNBOOK.md`](lidar/RUNBOOK.md)

Detailed LiDAR pipeline notes and checkpoints:

* [`lidar/README.md`](lidar/README.md)

Main experiment write-up:

* [`data/reports/main_experiment_run3.md`](data/reports/main_experiment_run3.md)

Final metrics:

* [`data/reports/final_metrics_summary.md`](data/reports/final_metrics_summary.md)

## Environment

Use the repository virtual environment:

```bash
source .venv/bin/activate
```

For plotting on macOS/headless runs:

```bash
export MPLCONFIGDIR=/private/tmp/matplotlib
export XDG_CACHE_HOME=/private/tmp
```

## Rebuild Final Tables

```bash
python lidar/reporting/final/collect_final_metrics.py \
  --out-dir data/reports
```

## Rebuild Main Demo

```bash
python lidar/navigation/plotting/make_dynamic_detection_demo.py \
  --out-gif figures/navigation/run-3_dynamic_detection_demo.gif \
  --out-png figures/navigation/run-3_dynamic_detection_demo_final.png \
  --dpi 130 \
  --duration-ms 350
```
