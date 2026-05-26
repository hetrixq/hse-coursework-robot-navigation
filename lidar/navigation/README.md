# Navigation Module

This module contains the navigation and dynamic-obstacle part of the coursework.

Main scripts:

* `mapping/build_occupancy_grid.py`: converts an accumulated LiDAR map to a 2D occupancy grid.
* `mapping/analyze_occupancy_grid.py`: finds free-space components and candidate start/goal points.
* `planners/astar_planner.py`: deterministic grid planner used as the main planner.
* `planners/rrt_planner.py`: sampling-based baseline used for comparison with A*.
* `planners/space_time_astar.py`: time-aware planner for predicted dynamic obstacles.
* `dynamic/detect_dynamic_obstacles.py`: detects transient LiDAR obstacle candidates and links them into tracks.
* `dynamic/replan_from_detected_track.py`: predicts a detected moving object and replans around its danger zone.
* `plotting/make_dynamic_detection_demo.py`: creates the presentation GIF for the main experiment.
