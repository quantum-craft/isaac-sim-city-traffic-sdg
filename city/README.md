# City traffic simulation (Isaac Sim 6.2)

A 5 x 5 junction street grid with signals, cars and 120 pedestrians as PhysX rigid bodies.
Press Play and traffic runs; every 10 simulated seconds ten CCTV cameras spread over the
city capture RGB, 2D boxes and semantic masks through Replicator (10 rounds = 100 images).
By default the traffic follows recorded vehicle-detector data from Taoyuan City
([Real traffic data](#real-traffic-data)); with the data off it is a closed network of 80 cars.

## Run

1. Start Isaac Sim (`isaac-sim.bat` in the Isaac Sim folder) and open **Window > Script Editor**.
   Paste this line, with your clone's path, into the input area in the lower half of that window
   (the tab named "Python 0") and press Ctrl+Enter, or click Run at the bottom left:

   ```python
   import runpy; runpy.run_path(r'C:\path\to\isaac-sim-city-traffic-sdg\city\build_city.py')
   ```

   Use `runpy.run_path`, not `exec(open(...).read())`: the scripts find the repository from
   their own file path.

2. Press **Play** (left toolbar). Cars and pedestrians move; signals cycle. The **Traffic Data**
   panel (opened by the build) shows the detector readings that drive the traffic.
3. Press **Stop**: bodies return to their start positions.
4. To watch a CCTV view: click the camera name at the top-left of the viewport and pick
   any of `/World/Cameras/cctv_0` ... `cctv_9`.

Output goes to `<repo>\output\city\`: `rgb_*`, `semantic_*`, `bbox_*.json/.npy`, `annotated_*`, `stats.json`,
`behavior_log.txt`. Each run overwrites the files of the same name; rename the folder first to keep
an earlier run.

After 10 capture rounds the cameras stop, but traffic keeps running until you press **Stop**.
The final `stats.json` is written on Stop.

### Open a saved stage instead of rebuilding

**File > Open** a saved copy (`city\city.usda` is written by every build) and press Play. The stage
stores only the *path* of `traffic_behavior.py` (`omni:scripting:scripts` on `/World/Traffic`),
not the code, so the script must stay at that path; capture settings (interval, rounds, output
folder) are attributes on `/World/Traffic`. Needed after a fresh Isaac Sim start:

- answer **Yes** to the "Python Scripting Components" warning;
- if Play does not move the traffic: **Window > Extensions**, enable `omni.behavior.scripting.core`
  (tick Autoload) and make sure the legacy `omni.kit.scripting` is off, then Stop and Play.

### Rebuilding the stage

The stage is generated, not hand-made: `build_city.py` (seed 7) rebuilds the same stage every
time, so a stage that was not saved is not lost. A saved copy and a fresh build gave identical
results over 120 s (677 car / 925 person boxes, 4 / 18 contacts, closed network at commit `4e10a8b`). Nothing needs saving after a
run either: Play/Stop only change the viewport camera and the lamp colours in memory, so answer
"don't save" if Isaac Sim asks on exit.

The build writes the absolute paths of `traffic_behavior.py` and of the output folder into the
stage, so a `city.usda` built on one machine or in one folder should be rebuilt after moving the
repository.

Only edit `traffic_behavior.py` while the simulation is **stopped**: the Behavior Script
hot-reloads on save, and reloading during Play hung Kit once. In Isaac Sim 6.2 the hot reload
itself is unreliable (`omni_cache.py` KeyError, and Play no longer calls `on_play`), so after an
edit reopen the stage (File > Open, or rerun `build_city.py`). Opening a stage that carries a
Behavior Script shows a "Python Scripting Components" warning: answer Yes.

## Files

| File | What it does |
| --- | --- |
| `build_city.py` | Builds the stage: roads, sidewalks, zebra crossings, buildings, signals, cars, pedestrians, 10 CCTV cameras (list `cctv`), 60 Hz physics scene; attaches the Behavior Script to `/World/Traffic` |
| `traffic_behavior.py` | The Behavior Script (`omni.behavior.scripting.core.BehaviorScript`) |
| `offline_traffic_test.py` | Runs the same traffic logic without Isaac Sim (kinematic); `--data <replay>` for the data-driven mode |
| `traffic_data.py` | Traffic data layer, standard library only: fetch, clean, map detectors to street segments, replay and live sources |
| `test_traffic_data.py` | Unit tests of the data layer (`python -m unittest city/test_traffic_data.py`) |
| `data/mapping_taoyuan.json` | Which detector link feeds which street segment (built by `tools/make_mapping.py`) |
| `data/replay_taoyuan_*.jsonl` | Recorded detector data, one frame per line |
| `../exts/citytwin.traffic.data/` | Kit extension: the Traffic Data panel |
| `tools/record_vd.py`, `tools/make_replay.py`, `tools/make_mapping.py` | Record the live feed, cut a replay file, rebuild the mapping (any Python 3) |
| `tools/run_data.py` | Runs the data mode and the closed network for 420 s each, stats in `output/data_runs/` |
| `city.usda` | The built stage, exported by `build_city.py` |
| `tools/ghost_test.py` | Plays the city and captures the viewport under several render settings (`output/ghost_test/`) |
| `tools/ab_capture.py` | 120 s runs with different capture settings, stats and frames in `output/ab/<config>/` |
| `tools/run_120s.py` | Play 120 s from the start state, then Stop |
| `tools/probe_render.py` | Dumps the RTX settings behind ghosting (AA mode, DLSS, denoisers) |
| `tools/shade_analysis.py` | Shade on the sidewalks by date and hour (needs the textured scenery); results in `output/shade/` |
| `tools/bench_assets.py` | The asset scale test described in [assets/README.md](../assets/README.md#measurements) |
| `tools/check_flat_trees.py` | Offline check of the flat tree instancers against plain placement (needs `usd-core` and NumPy, not Isaac Sim) |
| `city_trees.usdc` | The street trees' instance arrays, generated by `build_city.py` and sublayered under the stage |

Run the tools the same way, e.g. `runpy.run_path(r'<repo>\city\tools\ab_capture.py')`, with
the stage open and stopped.

## Real traffic data

By default the traffic follows real measurements: Taoyuan City's vehicle-detector (VD) open data.
255 roadside detectors report, per lane and vehicle type, how many vehicles passed, their speed
and the lane occupancy ([live readings](https://data.gov.tw/dataset/139406),
[detector positions](https://data.gov.tw/dataset/139410); Taoyuan City Government, Department of
Transportation; Open Government Data License, version 1.0). No API key is needed.

```mermaid
flowchart LR
  feed["Taoyuan VD feed (XML)"] --> rec["tools/record_vd.py"] --> file["replay .jsonl"]
  file --> replay["ReplaySource: frame by simulation time"]
  feed --> live["LiveSource: polling thread"]
  replay --> clean["traffic_data.py: clean, passenger-car units, map to street segments"]
  live --> clean
  clean --> usd["/World/TrafficData: vd:* and flow:* attributes"]
  clean --> sim["Behavior Script: entry rate, turning weights, cruise speed"]
  sim --> count["cars counted per segment"] --> geh["GEH against the measurement"] --> usd
  usd <--> panel["Traffic Data panel (Kit extension)"]
```

### Switching the source

| `data:mode` | Traffic |
| --- | --- |
| `replay` (default) | A recorded file (`data:replayFile`), indexed by simulation time, so a run is reproducible. `data:frameSeconds` is the simulated time per recorded frame (default 20 s; the feed has one frame per two minutes, so 120 is real time) |
| `live` | The feed itself, polled once a minute in a background thread; the newest frame is used. Needs internet access |
| `off` | The closed network: 80 cars that never leave, random routes |

Set it in the **Traffic Data** panel (applies at the next Play), with `DATA_MODE` at the top of
`build_city.py`, or on the prim: `/World/TrafficData` > `data:mode`.

To record your own data (any Python 3, standard library only) and cut a replay file:

```
python city/tools/record_vd.py --hours 2
python city/tools/make_replay.py output/vd_record/vd_<start>.jsonl city/data/replay_mine.jsonl --start 17:30 --minutes 30
```

`make_replay.py` prints the total flow and mean speed of every frame, to pick a busy or a quiet window.

### From detectors to the street grid

The simulated city is a schematic of the real area, like a metro map, not a survey of it.
`tools/make_mapping.py` builds `data/mapping_taoyuan.json`:

1. The densest spot of the detector network is downtown Taoyuan (Zhongzheng Rd, 121.3022 E, 25.0087 N):
   73 detectors within 2.5 km.
2. Detectors are grouped by road name. The principal axis of each road's detectors gives the road's
   bearing; the dominant street-grid angle (24.7 degrees from east) splits the roads into two families.
3. The five roads with the most detector links in each family become the rows and the columns, in
   their real order. Rows, south to north: Fuxing, Zhongshan E, Zhongshan, Sanmin, Daxing W.
   Columns, west to east: Guoji, Yong'an, Zhongzheng, Jingguo, Chunri.
4. Along a road, each detector goes to one of the four segments by its position.
5. The direction of travel comes from the detector's LinkID (see the caveats).

67 detector links land on 53 of the 80 directed segments. A segment without a working detector
takes the mean of its road in the same direction, then of the opposite direction, then the
network median; `flow:quality` says which (0 = measured). In the recorded hour about 50 segments
are measured and 30 filled in each frame.

### What the data drives

| Measured value | Drives | How |
| --- | --- | --- |
| Flow on the first segment of a road | Cars entering at the 20 boundary stubs | Poisson arrivals at flow x `flowScale`; an arrival waits outside while the entry is occupied, and more than 5 waiting are counted as turned away |
| Flow on the segments after a junction | Turning | Choice weighted by the flow, straight on counted double. No turning counts are published, so this is an assumption |
| Speed | Cruise speed on that segment | Clamped to 4 to 12.5 m/s (the stop-line and following rules were tuned for 40 km/h) |
| Speed | Colour of the kerb strip | 40 km/h and above green, 25 to 40 amber, below 25 red; washed out where the value is filled in |

A car that turns out of the grid drives to the end of the stub and is taken off the road. Cars
that enter come from 80 spare cars parked in a depot under the ground, and cars that leave go
back there (`omni.physics.tensors` `set_transforms`). The stage always has 160 car bodies;
nothing is created or deleted while playing.

`flowScale` (default 0.12) is the number of simulated cars per measured passenger-car unit. The
simulated street has one lane per direction and 9 s of green in a 28 s cycle; the real arterials
have two to four lanes. The scale is live: change it in the panel while playing.

### USD binding

The data is on the stage, so the panel, the Property window or any other tool reads the same values.

| Prim | Attributes |
| --- | --- |
| `/World/TrafficData` | Configuration: `data:mode`, `data:replayFile`, `data:mappingFile`, `data:flowScale`, `data:frameSeconds`, `data:overlay`. Provenance: `data:source`, `data:provider`, `data:license`. Status written while playing: `data:time`, `sim:activeCars`, `sim:entered`, `sim:exited`, `sim:unserved`, `sim:gehPctUnder5` |
| `/World/TrafficData/Stations/vd_<VDID>_<LinkID>` (67) | Identity: `vd:id`, `vd:linkId`, `vd:road`, `vd:roadEn`, `vd:lon`, `vd:lat`, `vd:bearing`, `vd:edge`. Readings, rewritten with every data frame: `vd:ok`, `vd:time`, `vd:vehPerMin`, `vd:pcuPerMin`, `vd:speedKmh`, `vd:occupancyPct` |
| `/World/TrafficData/Edges/e_<i>_<j>_<k>_<l>` (80) | The kerb strip of the lane from junction (i, j) to (k, l): `flow:pcuPerMin`, `flow:speedKmh`, `flow:quality`, `flow:simVehPerMin` (cars the simulation carried there during the last frame), `primvars:displayColor` |

The Behavior Script writes the readings and its counters. The panel (`exts/citytwin.traffic.data`,
enabled by `build_city.py`) only reads those attributes twice a second and writes the
configuration attributes. Neither calls the other.

![Traffic Data panel](../docs/images/traffic_data_panel.png)

### Validation

The simulation counts every car that passes the stop line at the end of a segment and compares
the count with the measurement over the same window (detector flow x `flowScale`), using the
GEH statistic that traffic modellers use for this: `GEH = sqrt(2 (M - C)^2 / (M + C))` on hourly
flows. Below 5 counts as a good match, and a common acceptance rule (UK DMRB) asks for 85 % of the
counts below 5. Counting starts after a 60 s warm-up, because the start state is random.

One recorded hour (Saturday 2026-12-12, 14:51 to 15:55, 33 frames; 983 to 1351 pcu/min over the
80 segments, mean speed 38 to 43 km/h), 20 simulated seconds per frame. Raw stats in `results/data/`.

| Run | `flowScale` | Counted for | Cars on the road | Arrivals turned away | GEH < 5, all 80 segments | GEH < 5, segments with a detector | r | Cars counted / expected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Isaac Sim (PhysX), 7 min | 0.12 | 6 min | 34 at the end | 0.0 % | 83.8 % | 86.0 % | 0.779 | 793 / 814 (0.97) |
| Kinematic test, seed 7 | 0.12 | 20 min | 57 | 0.4 % | 90.0 % | 91.8 % | 0.79 | 2846 / 2704 (1.05) |
| Kinematic test, seed 1 | 0.12 | 20 min | 54 | 0.0 % | 91.2 % | 91.8 % | 0.81 | 2902 / 2704 (1.07) |
| Kinematic test, seed 2 | 0.12 | 20 min | 45 | 0.0 % | 91.2 % | 89.8 % | 0.815 | 2832 / 2704 (1.05) |
| Kinematic test, seed 7 | 0.15 | 20 min | 97 | 11.5 % | 83.8 % | 81.6 % | 0.722 | 2807 / 3380 (0.83) |
| Kinematic test, seed 7 | 0.17 | 20 min | 154 | 40.4 % | 33.8 % | 34.7 % | 0.692 | 1763 / 3831 (0.46) |
| Kinematic test, seed 7 | 0.20 | 20 min | 160 | 58.6 % | 11.2 % | 8.2 % | 0.53 | 1307 / 4507 (0.29) |

"Cars on the road" is the mean over the second half of a kinematic run. The seed changes the routes,
the signal offsets and the arrival times, not the layout.

What the numbers say:

- At the default scale the simulated flows match the measurement on most segments and the total
  number of cars carried is within 7 % of the expected total, with and without PhysX.
- The model has a capacity. At 0.15 the entries start turning arrivals away; from 0.17 the network
  is in gridlock: nearly all 160 cars are on the road, 40 % or more of the arrivals are turned
  away, and the match collapses. The segment that falls behind first is the busiest one, Chunri Rd
  northbound at the north edge (42 pcu/min measured on average), which one simulated lane with 9 s
  of green cannot carry.
- GEH is lenient at these volumes (a simulated segment carries a few hundred cars an hour), so the
  correlation `r` between simulated and expected counts is listed next to it.
- Two faults surfaced during this work. The kinematic test with data-driven demand exposed a
  left-turn deadlock (two opposing left-turners each waiting for the queue behind the other) that
  the closed network was too lightly loaded to hit. The second needed PhysX and a run longer than
  two minutes: a pedestrian walking into a standing car was held by the car, while the car waited
  for the pedestrian. A 7-minute run before the pedestrian rule and the 45 km/h speed clamp ended
  at 1.2 m/s mean car speed with 349 car-pedestrian contacts and 69 % of segments under GEH 5;
  the run after them is the Isaac Sim row above.

**Known limitation: the closed network locks up in long runs.** With `data:mode = off` the 80 cars
flow for about four minutes and then gridlock (0.17 m/s mean speed and 20 cars standing for more
than a minute at the end of a 7-minute Isaac Sim run; the kinematic test shows the same). The
offline traces give two causes: a car waits at a junction whenever any slow car is inside it, also
one that is not in its way, so two opposing queues that spill back into each other's junctions
wait for each other for good; and a car that brakes late for a blocked junction can overshoot the
stop line and turn back into the oncoming lane. An exit-room check plus a path-conflict test kept
the closed network flowing for 15 minutes offline (2.8 m/s), but the open network then jammed in
one of two 20-minute runs, so those rules are not in this version. The open, data-driven network
is what the numbers above cover: 20 minutes offline in 3 of 3 seeds (3.2 to 3.6 m/s mean car speed
in the second half) and 7 minutes in Isaac Sim with no car standing longer than a minute. The 120 s capture A/B further down is not affected.

`python city/offline_traffic_test.py --data city/data/replay_taoyuan_20261212_afternoon.jsonl --seconds 1260 --scale 0.12`
reproduces the kinematic rows (no PhysX, about 4 minutes each; `--seed 1` for another seed).
`tools/run_data.py` produced the Isaac Sim row.

### Data quality and caveats

- **Cleaning** (`parse_vd_live`): rows with `Status` other than 0 are dropped (about 8 % of the rows
  in the 14:43 sample); `Volume` -99 and 255 and `LaneSpeed` -99 and 255 are "no data"; a detector
  link is `ok` when at least one valid row is left. Speed is the volume-weighted mean over lanes.
- **Passenger-car units**: the simulation has cars only, so motorcycles count 0.3, cars 1, buses and
  trucks 2, trailers 3. These weights are an assumption of this demo, not a calibrated value.
- **Collection interval**: the catalogue lists the feed as updated every minute; in the recording its
  `DataCollectTime` advanced every two minutes, and the feed has no interval field. The code treats
  `Volume` as vehicles per minute. If the interval is two minutes, real flows are half the values
  shown, and the same simulated traffic corresponds to twice the `flowScale`.
- **Direction of travel**: inferred from the data, not from a published specification. Characters 7-8
  of the 14-character LinkID take the values 00 to 07, and the two links of a bidirectional detector
  differ by 4 in 121 of 136 cases, which fits an 8-point compass code. One of the 67 mapped links
  points more than 68 degrees away from its road.
- **Geometry**: the grid is a schematic. Block length is 55 m here and several hundred metres in the
  city, every road has one lane per direction, and all signals run the same 28 s cycle. Detector
  speeds are spot speeds at the detector, so they set the cruise speed between junctions; the
  simulated average speed also contains the signal delay and is not comparable with them.
- **No turning counts or origin-destination data** are published, so routes are a guess that is only
  checked against the segment counts afterwards.

What a production version would add: lane counts and signal plans per junction from real data (that
removes the capacity cliff), turning ratios calibrated against the counts, and the real street
geometry instead of the schematic.

## Tick model

| Role | Here | CARLA analogue |
| --- | --- | --- |
| Lifecycle | Behavior Script `on_play` / `on_stop` (Play button) | start / end of a client session |
| World tick | PhysX step callback, fixed dt = 1/60 s | synchronous mode, `fixed_delta_seconds`, `world.tick()` |
| Batch state I/O | `omni.physics.tensors` rigid-body views: read all poses, write all velocities once per step | `world.get_actors()`, `apply_batch` |
| Sensors | `on_update` every 10 s sim time: render-product preroll, freeze the world, `rep.orchestrator.step_async(rt_subframes=8)`, read annotators, release | `sensor.listen()` on a tick; the world does not advance while sensors render |

## Behaviour

- Cars: right-hand traffic, lane following with Bezier turns, random route choice
  (50 % straight; with traffic data, weighted by the measured flow), stop at the stop line on
  red / late yellow, 7 m headway car following, yield to pedestrians on the carriageway, left
  turns yield to oncoming traffic that can reach the junction (not to cars queued behind
  another left-turner), don't enter a blocked junction, deadlock breaker inside junctions.
- Signals: 28 s cycle per junction with a random offset (9 s green, 2 s yellow, 3 s all red per axis).
- Pedestrians: walk the sidewalk graph, cross at zebra crossings only while parallel traffic is green.
- Physics: cars 1500 kg boxes with roll/pitch locked, pedestrians 70 kg capsules kept upright;
  the script only sets velocities, PhysX resolves every contact.
- Performance: PhysX writes poses to Fabric (`/physics/updateToUsd = false`) and the CCTV
  render products render only around a capture step.
- Rendering: while playing, anti-aliasing is DLAA (`/rtx/post/aa/op = 4`) instead of the default
  DLSS Performance; the old value is restored on Stop. DLAA is DLSS at native resolution (no
  upscaling): same network and temporal accumulation, about 4x the pixels to render.

## Motion trails (ghosting) and how captures avoid them

Findings, Isaac Sim 6.2, RTX Real-Time 2.0, RTX 4080 SUPER:

- Viewport trails behind moving cars came from **DLSS Performance** (default `/rtx/post/aa/op=3`,
  `/rtx/post/dlss/execMode=0`): it upscales from a low internal resolution, and small fast cars
  smear. In Real-Time 2.0 only DLSS (3) and DLAA (4) are accepted; TAA/FXAA/off fall back to DLSS.
  **DLAA removes the trails.** Writing PhysX poses back to USD made no difference (motion vectors
  were not the cause). The Behavior Script sets DLAA on Play and restores the old value on Stop.
- CCTV captures had two extra problems: the gated render products kept a temporal history 10 s
  old, and the cars moved during the capture frames. Each capture now (1) turns the render
  products on for `PREROLL_FRAMES` frames of the moving world, (2) freezes the world, (3) renders
  `RT_SUBFRAMES` frames and reads the annotators, (4) releases.
- Freeze options (`FREEZE_MODE`, or at runtime `carb.settings.get_settings().set("/citytraffic/freezeMode", ...)`):

| Mode | Images | Physics vs. no capture |
| --- | --- | --- |
| `hold` (default) | sharp | logic clock stops, bodies held at zero velocity, saved velocities resume; trajectories drift slightly afterwards |
| `pause` | moving cars stay semi-transparent (RTX history does not converge on a paused timeline, even with 24 subframes) | identical |
| `off` | moving cars smear | identical |

A/B over 120 s from the same start state (10 cameras x 10 rounds, DLAA on; raw stats in
`results/ab/`). These runs used the closed network at commit `4e10a8b`, before the left-turn and
pedestrian rules changed, so a rerun gives other absolute numbers; the comparison between the
capture modes is the point:

| Config | Real-time factor | Mean car speed (m/s) | Contacts car-car / car-person |
| --- | --- | --- | --- |
| off, no preroll, 4 subframes (old) | 0.77 | 2.17 | 4 / 18 |
| off, preroll 20 | 0.66 | 2.17 | 4 / 18 |
| pause, preroll 6, 8 subframes | 0.70 | 2.17 | 4 / 18 |
| hold, preroll 6, 8 subframes (default) | 0.69 | 2.00 | 10 / 20 |
| velocity zeroed without restore, preroll 20 (dropped) | 0.60 | 0.89 | 5 / 102 |

Use `hold` for datasets, `pause` when a run must match the no-capture physics exactly.

## Shade analysis

`tools/shade_analysis.py` answers one question with the stage as it is built: at a given date and hour,
how much of the sidewalk along the streets is in shade, and how much of that is the trees' doing.

    import runpy; runpy.run_path(r'<repo>\city\tools\shade_analysis.py')      (stage built and stopped)

**Method: look at the city from the sun.** A patch of ground is sunlit exactly when the sun can see it.
An orthographic camera is placed 1.5 km away in the sun's direction and looks back along it. Two
Replicator annotators are read from that view: semantic segmentation (which pixels are sidewalk) and
distance to the image plane (where each pixel is in the world). Every sidewalk pixel is put back on the
ground and marks its 0.5 m cell as sunlit; a walkway cell that no pixel reaches is in shade. Each hour is
rendered twice, with the trees hidden and shown, so the trees' share is the difference. No light is
simulated and nothing is path-traced to convergence: two renders per hour, and the six hours take about six seconds.

The sun's position is computed for the centre of the mapped area (25.009 N, 121.302 E) from the low-precision
formulas of the Astronomical Almanac, and turned into stage axes with the street grid's real orientation
(24.7 degrees from east, from `data/mapping_taoyuan.json`).

**Result** (`results/shade/shade.json`). Walkways: the 3 m band next to the kerb along every street,
15,300 m2 in 61,200 cells.

| Local time | Sun elevation | In shade, buildings only | In shade, with the trees | Added by the 345 trees |
| --- | --- | --- | --- | --- |
| 21 June 09:00 | 49.9 | 39.1 % | 43.1 % | 4.0 points |
| 21 June 12:00 | 88.2 | 0.0 % | 6.0 % | 6.0 points |
| 21 June 15:00 | 48.4 | 48.5 % | 50.9 % | 2.4 points |
| 21 December 09:00 | 26.0 | 71.3 % | 73.0 % | 1.7 points |
| 21 December 12:00 | 41.5 | 51.9 % | 54.2 % | 2.3 points |
| 21 December 15:00 | 23.6 | 71.7 % | 74.1 % | 2.4 points |

![Shade maps: sunlit walkway, building shadow, tree shadow](../docs/images/shade_maps.jpg)

At the summer solstice the noon sun is almost overhead at this latitude (88 degrees), so the buildings
shade nothing and the trees are the only shade there is: 6.0 % of the walkway area, about 2.7 m2 per tree
(the trees are 5.5 to 8 m tall). That is the hour when shade matters most. In December the buildings
already shade half to three quarters of the walkways and the trees add about 2 points.

**Checks.**

- The noon case in June is a test of the projection: with no building shadow, every one of the 61,200
  walkway cells must be reached by a sunlit pixel, and the result is 0.0 % shade. A hole in the
  reprojection would show up there as false shade.
- Every sidewalk pixel lands within 0.25 m of the sidewalk's height when put back in the world (the
  counts before and after that test are equal in the result file), so the depth is read correctly.
- The trees are drawn by flat instancers that replace a nested one
  ([assets/README.md](../assets/README.md)). The analysis was run on both in the same session: all six
  results are equal to the 0.1 point they are printed with, and the sunlit pixel counts differ by at most
  0.06 %. That also confirms, in the renderer, that the flat instancers place every branch where the
  nested one did.

**Limits.** Only the street grid, its orientation and the place on Earth are real. The building heights,
the tree positions and the tree sizes are this demo's, so the percentages describe the method, not Taoyuan.
A cell counts as sunlit if any part of it is, so shade is slightly under-counted along shadow edges. A
pixel shows either a leaf or the sidewalk, so the half-shade under thin foliage is not modelled. The image is 2048 x 2048 for a 465 m wide view
(0.23 m per pixel); at 4096 x 4096 the renderer's DLSS stage failed to initialise here (`NGX CreateFeature failed`).

Two things about Replicator that this tool ran into:

- On a stopped stage the annotators return no data from ordinary app updates; a render has to be
  requested with `rep.orchestrator.step_async`.
- With its default arguments that call advances the timeline, which presses Play: the traffic
  simulation started in the middle of the analysis. `delta_time=0.0, pause_timeline=False` renders
  without touching the timeline.
