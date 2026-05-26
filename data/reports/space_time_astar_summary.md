# Space-Time A* Summary

Space-Time A* was evaluated on the existing dynamic replanning scenarios.

## Results

| Session | Scenario | Static base coll. | Timed base coll. | Static replanned coll. | ST-A* coll. | Base rem., m | Static repl., m | ST-A*, m | Arrival, s | Wait | Expanded | Time, ms | Note |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| livox-2026-03-26-run2_0 | dynamic_replanning | true | true | false | false | 82.75 | 409.13 | 90.47 | 133.50 | 0 | 768431 | 13994.54 | dynamic conflict resolved |
| livox-2026-03-26-run2_0 | dynamic_replanning_compact | true | true | false | false | 81.75 | 87.15 | 89.07 | 131.50 | 0 | 750113 | 14879.86 | dynamic conflict resolved |
| run-3 | replanning_from_detected_track_south_north | false | false | false | false | 14.18 | 14.18 | 14.89 | 23.00 | 0 | 15352 | 251.62 | negative control |
| run-3 | replanning_from_detected_track_west_east | true | false | false | false | 48.20 | 113.47 | 51.13 | 75.00 | 0 | 165086 | 2817.90 | static mask conservative; timing avoids conflict |
| run-7 | dynamic_replanning | true | true | false | false | 33.29 | 141.46 | 34.82 | 49.00 | 0 | 31833 | 517.99 | dynamic conflict resolved |
| run-7 | replanning_from_detected_track | false | false | false | false | 29.56 | 29.56 | 30.97 | 43.50 | 0 | 24992 | 402.44 | negative control |
| run-7 | replanning_from_detected_track_west_east | false | false | false | false | 88.37 | 88.37 | 92.84 | 130.50 | 0 | 806649 | 14211.20 | negative control |
| stepa-dataset-2506_8_0 | replanning_from_detected_track_south_north | true | true | false | false | 20.37 | 229.52 | 22.17 | 30.50 | 0 | 25407 | 426.40 | dynamic conflict resolved |
| stepa-dataset-2506_8_0 | replanning_from_detected_track_west_east | false | false | false | false | 38.57 | 38.57 | 40.33 | 57.00 | 0 | 41559 | 682.81 | negative control |
