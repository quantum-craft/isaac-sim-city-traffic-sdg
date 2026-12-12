# Results

`ab/*.json` are the `stats.json` files of 120 s runs from the same start state (10 cameras x 10
capture rounds, DLAA on). Name = capture mode, preroll frames, render subframes:

| File | Capture mode |
| --- | --- |
| `old_nofreeze_p0_s4` | capture on the moving world, no preroll (original design) |
| `nofreeze_p20_s4` | moving world, 20 preroll frames |
| `pause_p6_s8`, `pause_p6_s24` | timeline paused during the capture |
| `hold_p6_s8` | world held still during the capture, saved velocities restored (default) |
| `freeze_p0_s12`, `freeze_p6_s6`, `freeze_p10_s8`, `freeze_p20_s12` | earlier hold variant without velocity restore (dropped: it changed the traffic) |

Fields: `real_time_factor` = simulated time / wall time; `contact_events` = new car-car and
car-person body contacts; `mean_car_speed_mps` = mean forward speed at the last step;
`boxes_drawn` = car / person boxes over all captured images.

`sample_bbox_cam7_0004.json` is one capture's box list (pixel coordinates, class, occlusion).
