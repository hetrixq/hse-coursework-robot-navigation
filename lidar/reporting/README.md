# Reporting Module

This module collects generated experiment metrics into report-ready tables.

Main script:

* `final/collect_final_metrics.py`

Usage:

```bash
python lidar/reporting/final/collect_final_metrics.py \
  --out-dir data/reports
```

Outputs:

* `data/reports/final_metrics_summary.md`
* `data/reports/dataset_processing_summary.csv`
* `data/reports/icp_slam_summary.csv`
* `data/reports/occupancy_grid_summary.csv`
* `data/reports/astar_planning_summary.csv`
* `data/reports/dynamic_tracks_summary.csv`
* `data/reports/replanning_summary.csv`

These files are lightweight and are intended to be kept with the repository.
