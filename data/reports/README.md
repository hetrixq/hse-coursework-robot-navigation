# Report Tables

This directory contains lightweight generated tables and summaries for the coursework report.

Primary files:

* `main_experiment_run3.md`: report-ready description of the selected dynamic-obstacle experiment.
* `final_metrics_summary.md`: consolidated tables across datasets, SLAM, planning, dynamic tracks, and replanning.
* `dataset_processing_summary.csv`: LiDAR extraction/filtering metrics.
* `icp_slam_summary.csv`: ICP baseline metrics.
* `occupancy_grid_summary.csv`: occupancy grid metrics.
* `astar_planning_summary.csv`: A* route metrics.
* `dynamic_tracks_summary.csv`: transient obstacle detection metrics.
* `replanning_summary.csv`: dynamic replanning metrics.

Regenerate with:

```bash
python lidar/reporting/final/collect_final_metrics.py \
  --out-dir data/reports
```
