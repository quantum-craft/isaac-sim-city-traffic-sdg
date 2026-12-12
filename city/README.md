# City traffic simulation (Isaac Sim 6.2)

A 5 x 5 junction street grid with signals, 80 cars and 120 pedestrians as PhysX rigid bodies.
Press Play and traffic runs; every 10 simulated seconds ten CCTV cameras spread over the
city capture RGB, 2D boxes and semantic masks through Replicator (10 rounds = 100 images).

## Run

1. Start Isaac Sim (`isaac-sim.bat` in the Isaac Sim folder), open **Window > Script Editor**,
   paste this with your clone's path and press Ctrl+Enter:

   ```python
   import runpy; runpy.run_path(r'C:\path\to\isaac-sim-city-traffic-sdg\city\build_city.py')
   ```

   Use `runpy.run_path`, not `exec(open(...).read())`: the scripts find the repository from
   their own file path.

2. Press **Play** (left toolbar). Cars and pedestrians move; signals cycle.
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
results over 120 s (677 car / 925 person boxes, 4 / 18 contacts). Nothing needs saving after a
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
| `offline_traffic_test.py` | Runs the same traffic logic without Isaac Sim (kinematic, 240 s) |
| `city.usda` | The built stage, exported by `build_city.py` |
| `tools/ghost_test.py` | Plays the city and captures the viewport under several render settings (`output/ghost_test/`) |
| `tools/ab_capture.py` | 120 s runs with different capture settings, stats and frames in `output/ab/<config>/` |
| `tools/run_120s.py` | Play 120 s from the start state, then Stop |
| `tools/probe_render.py` | Dumps the RTX settings behind ghosting (AA mode, DLSS, denoisers) |

Run the tools the same way, e.g. `runpy.run_path(r'<repo>\city\tools\ab_capture.py')`, with
the stage open and stopped.

## Tick model

| Role | Here | CARLA analogue |
| --- | --- | --- |
| Lifecycle | Behavior Script `on_play` / `on_stop` (Play button) | start / end of a client session |
| World tick | PhysX step callback, fixed dt = 1/60 s | synchronous mode, `fixed_delta_seconds`, `world.tick()` |
| Batch state I/O | `omni.physics.tensors` rigid-body views: read all poses, write all velocities once per step | `world.get_actors()`, `apply_batch` |
| Sensors | `on_update` every 10 s sim time: render-product preroll, freeze the world, `rep.orchestrator.step_async(rt_subframes=8)`, read annotators, release | `sensor.listen()` on a tick; the world does not advance while sensors render |

## Behaviour

- Cars: right-hand traffic, lane following with Bezier turns, random route choice
  (50 % straight), stop at the stop line on red / late yellow, 7 m headway car following,
  yield to pedestrians on the carriageway, left turns yield to oncoming traffic,
  don't enter a blocked junction, deadlock breaker inside junctions.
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
- Freeze options (`FREEZE_MODE`, or at runtime `carb.settings.get_settings().set("/linker/traffic/freezeMode", ...)`):

| Mode | Images | Physics vs. no capture |
| --- | --- | --- |
| `hold` (default) | sharp | logic clock stops, bodies held at zero velocity, saved velocities resume; trajectories drift slightly afterwards |
| `pause` | moving cars stay semi-transparent (RTX history does not converge on a paused timeline, even with 24 subframes) | identical |
| `off` | moving cars smear | identical |

A/B over 120 s from the same start state (10 cameras x 10 rounds, DLAA on; raw stats in
`results/ab/`):

| Config | Real-time factor | Mean car speed (m/s) | Contacts car-car / car-person |
| --- | --- | --- | --- |
| off, no preroll, 4 subframes (old) | 0.77 | 2.17 | 4 / 18 |
| off, preroll 20 | 0.66 | 2.17 | 4 / 18 |
| pause, preroll 6, 8 subframes | 0.70 | 2.17 | 4 / 18 |
| hold, preroll 6, 8 subframes (default) | 0.69 | 2.00 | 10 / 20 |
| velocity zeroed without restore, preroll 20 (dropped) | 0.60 | 0.89 | 5 / 102 |

Use `hold` for datasets, `pause` when a run must match the no-capture physics exactly.
