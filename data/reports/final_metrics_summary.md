# Final Metrics Summary

Generated from existing processed artifacts. Main experiment: `run-3` detected dynamic obstacle replanning.

## Dataset Processing

| Session | Frames | Duration, s | Raw points | Processed points | Reduction, % |
| --- | --- | --- | --- | --- | --- |
| S9 | 1820 | 181.90 | 36378912 | 18690682 | 48.62 |
| lift | 1632 | 163.10 | 32628096 | 12060246 | 63.04 |
| livox-2026-02-20-1_0 | 5935 | 593.40 | 118622784 | 65962742 | 44.39 |
| livox-2026-02-20-2_0 | 6361 | 636.00 | 127183776 | 92612769 | 27.18 |
| livox-2026-03-26-run2_0 | 5040 | 503.89 | 100744608 | 77046476 | 23.52 |
| run-3 | 1660 | 165.90 | 33163104 | 25006977 | 24.59 |
| run-4 | 247 | 24.60 | 4933536 | 3385042 | 31.39 |
| run-5 | 268 | 26.70 | 5351712 | 3743672 | 30.05 |
| run-7 | 1520 | 151.90 | 30380544 | 21664852 | 28.69 |
| seregus-dataset-real3-_0 | 214 | 21.30 | 4279488 | 3215836 | 24.85 |
| stepa-dataset-2506_7_0 | 5926 | 592.50 | 118463712 | 66307220 | 44.03 |
| stepa-dataset-2506_8_0 | 3074 | 307.30 | 61472256 | 39432882 | 35.85 |

## ICP SLAM

| Session | Run | Frames | Fitness mean | Mean error, m | Map points |
| --- | --- | --- | --- | --- | --- |
| S9 | icp_baseline_test | 364 | 0.9995 | 0.0239 | 111000 |
| S9 | icp_baseline_all_stride5 | 364 | 0.9991 | 0.0377 | 219000 |
| lift | icp_baseline_test | 327 | 0.9986 | 0.0255 | 99000 |
| lift | icp_baseline_all_stride5 | 327 | 0.9990 | 0.0367 | 176565 |
| livox-2026-02-20-1_0 | icp_baseline_test | 1188 | 0.9991 | 0.0278 | 357000 |
| livox-2026-02-20-1_0 | icp_baseline_all_stride5 | 1187 | 0.9977 | 0.0520 | 714000 |
| livox-2026-02-20-2_0 | icp_baseline_test | 1273 | 0.9979 | 0.0347 | 384000 |
| livox-2026-02-20-2_0 | icp_baseline_all_stride5 | 1273 | 0.9943 | 0.0782 | 765000 |
| livox-2026-03-26-run2_0 | icp_baseline_test | 1008 | 0.9975 | 0.0606 | 303000 |
| livox-2026-03-26-run2_0 | icp_baseline_all_stride5 | 1008 | 0.9906 | 0.0852 | 606000 |
| run-3 | icp_baseline_test | 332 | 0.9950 | 0.0432 | 102000 |
| run-3 | icp_baseline_all_stride5 | 332 | 0.9952 | 0.0591 | 201000 |
| run-4 | icp_baseline_all | 247 | 0.9968 | 0.0371 | 150000 |
| run-5 | icp_baseline_all | 268 | 0.9957 | 0.0408 | 162000 |
| run-7 | icp_baseline_test | 304 | 0.9970 | 0.0443 | 93000 |
| run-7 | icp_baseline_all_stride5 | 304 | 0.9954 | 0.0555 | 183000 |
| seregus-dataset-real3-_0 | icp_baseline_train | 149 | 0.9956 | 0.0500 | 90000 |
| seregus-dataset-real3-_0 | icp_baseline_val | 21 | 0.9951 | 0.0506 | 15000 |
| seregus-dataset-real3-_0 | icp_baseline_test | 44 | 0.9953 | 0.0504 | 27000 |
| seregus-dataset-real3-_0 | icp_baseline_all | 214 | 0.9955 | 0.0502 | 129000 |
| stepa-dataset-2506_7_0 | icp_baseline_test | 1186 | 0.9989 | 0.0318 | 357000 |
| stepa-dataset-2506_7_0 | icp_baseline_all_stride5 | 1186 | 0.9982 | 0.0487 | 714000 |
| stepa-dataset-2506_8_0 | icp_baseline_test | 616 | 0.9981 | 0.0402 | 186000 |
| stepa-dataset-2506_8_0 | icp_baseline_all_stride5 | 615 | 0.9977 | 0.0631 | 369000 |

## Occupancy Grids

| Session | W | H | Free, % | Occupied, % | Unknown, % | Largest free comp. |
| --- | --- | --- | --- | --- | --- | --- |
| S9 | 370 | 96 | 11.6 | 15.3 | 73.1 | 3456 |
| lift | 255 | 253 | 9.3 | 9.7 | 81.0 | 4904 |
| livox-2026-03-26-run2_0 | 657 | 720 | 17.1 | 24.2 | 58.7 | 52389 |
| run-3 | 356 | 306 | 15.9 | 20.6 | 63.5 | 13514 |
| run-4 | 204 | 352 | 11.8 | 11.3 | 76.9 | 3005 |
| run-5 | 196 | 284 | 17.9 | 19.0 | 63.1 | 3188 |
| run-7 | 261 | 493 | 15.0 | 16.4 | 68.6 | 12595 |
| stepa-dataset-2506_7_0 | 368 | 466 | 11.0 | 21.7 | 67.2 | 14992 |
| stepa-dataset-2506_8_0 | 325 | 631 | 10.3 | 17.7 | 72.0 | 16815 |

## A* Planning

| Session | Scenario | Length, m | Cells | Expanded | Time, ms |
| --- | --- | --- | --- | --- | --- |
| livox-2026-03-26-run2_0 | astar | 236.12 | 972 | 39615 | 166.82 |
| livox-2026-03-26-run2_0 | astar_south_east | 171.19 | 707 | 21121 | 84.97 |
| livox-2026-03-26-run2_0 | astar_west_east | 257.59 | 1081 | 44696 | 177.67 |
| livox-2026-03-26-run2_0 | astar_west_north | 214.13 | 889 | 20681 | 79.31 |
| run-3 | astar_west_east | 79.79 | 332 | 7070 | 25.26 |
| stepa-dataset-2506_8_0 | astar_south_north | 95.49 | 425 | 9447 | 35.32 |

## Dynamic Tracks

| Session | Frames | Clusters | Tracks | Best duration, s | Best distance, m | Best speed, m/s |
| --- | --- | --- | --- | --- | --- | --- |
| stepa-dataset-2506_8_0 | 615 | 548 | 64 | 10.000 | 6.321 | 0.632 |
| stepa-dataset-2506_7_0 | 1186 | 318 | 31 | 4.500 | 5.488 | 1.220 |
| run-3 | 332 | 99 | 13 | 13.500 | 14.871 | 1.102 |
| run-7 | 304 | 94 | 11 | 7.500 | 9.767 | 1.302 |
| S9 | 364 | 53 | 7 | 3.000 | 2.839 | 0.946 |
| lift | 327 | 60 | 7 | 3.000 | 3.518 | 1.173 |
| run-5 | 268 | 12 | 2 | 2.000 | 2.655 | 1.327 |
| run-4 | 247 | 16 | 1 | 1.100 | 0.851 | 0.774 |

## Replanning

| Session | Scenario | Base collision | Replanned collision | Base rem., m | Replanned, m | Expanded |
| --- | --- | --- | --- | --- | --- | --- |
| livox-2026-03-26-run2_0 | dynamic_replanning | true | false | 82.75 | 409.13 | 42734 |
| livox-2026-03-26-run2_0 | dynamic_replanning_compact | true | false | 81.75 | 87.15 | 7314 |
| run-3 | replanning_from_detected_track_south_north | false | false | 14.18 | 14.18 | 620 |
| run-3 | replanning_from_detected_track_west_east | true | false | 48.20 | 113.47 | 6327 |
| run-7 | dynamic_replanning | true | false | 33.29 | 141.46 | 10634 |
| run-7 | replanning_from_detected_track | false | false | 29.56 | 29.56 | 691 |
| run-7 | replanning_from_detected_track_west_east | false | false | 88.37 | 88.37 | 9255 |
| stepa-dataset-2506_8_0 | replanning_from_detected_track_south_north | true | false | 20.37 | 229.52 | 14512 |
| stepa-dataset-2506_8_0 | replanning_from_detected_track_west_east | false | false | 38.57 | 38.57 | 1023 |

## Space-Time A*

Space-Time A* plans in `(x, y, t)` and blocks predicted dynamic obstacle cells only at the time when the obstacle is expected to occupy them.

| Session | Scenario | Static base collision | Timed base collision | ST-A* collision | Static replanned, m | ST-A*, m | ST-A* time, ms |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| livox-2026-03-26-run2_0 | dynamic_replanning | true | true | false | 409.13 | 90.47 | 13994.54 |
| livox-2026-03-26-run2_0 | dynamic_replanning_compact | true | true | false | 87.15 | 89.07 | 14879.86 |
| run-3 | replanning_from_detected_track_south_north | false | false | false | 14.18 | 14.89 | 251.62 |
| run-3 | replanning_from_detected_track_west_east | true | false | false | 113.47 | 51.13 | 2817.90 |
| run-7 | dynamic_replanning | true | true | false | 141.46 | 34.82 | 517.99 |
| run-7 | replanning_from_detected_track | false | false | false | 29.56 | 30.97 | 402.44 |
| run-7 | replanning_from_detected_track_west_east | false | false | false | 88.37 | 92.84 | 14211.20 |
| stepa-dataset-2506_8_0 | replanning_from_detected_track_south_north | true | true | false | 229.52 | 22.17 | 426.40 |
| stepa-dataset-2506_8_0 | replanning_from_detected_track_west_east | false | false | false | 38.57 | 40.33 | 682.81 |