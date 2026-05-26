# Dynamic Detection Demo Gallery

These GIFs are presentation assets for showing LiDAR-based moving-object detection, motion prediction, and replanning.

## Main Dataset: run-3

This is the strongest coursework case: a detected transient obstacle conflicts with the planned route, and replanning avoids the predicted danger zone.

| Style | GIF | Final frame |
|---|---|---|
| technical | `run-3_detection_technical.gif` | `run-3_detection_technical_final.png` |
| dark | `run-3_detection_dark.gif` | `run-3_detection_dark_final.png` |
| presentation | `run-3_detection_presentation.gif` | `run-3_detection_presentation_final.png` |

Recommended for defense:

* use `run-3_detection_presentation.gif` in slides
* use `run-3_detection_technical.gif` in the written report or appendix

## Additional Datasets

| Dataset | Style | Use |
|---|---|---|
| run-7 | dark | shows another detected moving-object track; route conflict is not the main result |
| stepa-dataset-2506_8_0 | presentation | secondary successful route-conflict and replanning case |

Files:

* `run-7_detection_dark.gif`
* `run-7_detection_dark_final.png`
* `stepa8_detection_presentation.gif`
* `stepa8_detection_presentation_final.png`

## Regeneration

The generator supports three styles: `technical` , `dark` , `presentation` .

Example:

```bash
python lidar/navigation/plotting/make_dynamic_detection_demo.py \
  --grid data/navigation/run-3/occupancy_grid.npy \
  --metadata data/navigation/run-3/occupancy_metadata.json \
  --scenario data/navigation/run-3/replanning_from_detected_track_west_east \
  --track data/navigation/run-3/dynamic_candidates_loose/best_track.csv \
  --base-path data/navigation/run-3/astar_west_east/path_world.npy \
  --out-gif figures/navigation/demos/run-3_detection_presentation.gif \
  --out-png figures/navigation/demos/run-3_detection_presentation_final.png \
  --style presentation \
  --dpi 120 \
  --duration-ms 330
```
