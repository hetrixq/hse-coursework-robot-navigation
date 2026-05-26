# Preprocessing Module

This module prepares extracted LiDAR frames for mapping, SLAM, navigation, and optional point-cloud export.

Layout:

* `filters/`: filtering, downsampling, and optional `.pcd`/`.ply` export during filtering.
* `quality/`: quick sanity checks for extracted `.npy` frames.
* `converters/`: standalone conversion from `.npy` to downstream formats.
* `dataset/`: timing metadata, processing summaries, and SLAM dataset manifests.
