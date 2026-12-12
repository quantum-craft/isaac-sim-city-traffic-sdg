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

## Traffic data runs (`data/`)

Replay of `city/data/replay_taoyuan_20261212_afternoon.jsonl`, 20 simulated seconds per recorded frame.

| File | Run |
| --- | --- |
| `isaac_replay_scale_0.12.json` | Isaac Sim, data-driven traffic, 7 minutes, default settings (`stats.json` written on Stop, by `city/tools/run_data.py`) |
| `isaac_off.json` | Isaac Sim, closed network (`data:mode = off`), 7 minutes: gridlocks after about four minutes, see the known limitation in `city/README.md` |
| `offline_scale_0.12.json`, `_0.15`, `_0.17`, `_0.20` | Kinematic test (`city/offline_traffic_test.py --data ...`), 21 minutes each, `flowScale` sweep |
| `offline_scale_0.12_seed1.json`, `_seed2` | The same at the default scale with other seeds of the traffic logic |

`traffic_data` fields: `arrivals` / `entered` / `exited` / `unserved` = cars the data asked for, cars
that entered, cars that left, arrivals turned away at a full entry; `segments_by_quality` = how many
of the 80 directed segments were measured (0) or filled in (1 to 3) in the last frame; `geh` =
simulated against expected counts per segment since the 60 s warm-up (`pct_under_5`, `median`, `r`
over all segments, `measured_*` over the segments with their own working detector, `worst` five).
`cars_standing_over_60s` lists x, y, waypoint kind, held-at-junction flag and seconds for cars that
have not moved for a minute (at most 20). In `isaac_off.json`, `capture_wall_s` and
`physics_steps_held_for_capture` also contain the run before it (a counter that was not reset
between runs; fixed since).
