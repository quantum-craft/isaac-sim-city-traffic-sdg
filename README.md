# Isaac Sim city traffic + synthetic data (SDG)

A small digital-twin style city in NVIDIA Isaac Sim 6.2, built entirely from Python/USD:
a 5 x 5 junction street grid with traffic signals, 80 cars and 120 pedestrians as PhysX rigid
bodies driven by a Behavior Script on a fixed 60 Hz tick (the CARLA synchronous-mode model), and
ten CCTV cameras that capture RGB, 2D bounding boxes and semantic masks through Omniverse
Replicator while the simulation runs.

![Ten CCTV views of the running city](docs/images/city_10cams.png)

## What it shows

| Topic | Where | Notes |
| --- | --- | --- |
| Scene built from code (OpenUSD) | `city/build_city.py` | Roads, sidewalks, zebra crossings, buildings, 50 signal lamps, cars, pedestrians, cameras, physics scene; seed 7 rebuilds the identical stage |
| Simulation tick like CARLA sync mode | `city/traffic_behavior.py` | Behavior Script owns Play/Stop; all logic runs in the PhysX step callback at fixed dt = 1/60 s |
| Physics | same | Cars (1500 kg) and pedestrians (70 kg) are rigid bodies; the script sets velocities, PhysX resolves contacts |
| Batch state I/O | same | `omni.physics.tensors` views read 200 poses and write 200 velocities once per step (about 2.4 ms of logic per step) |
| Traffic behaviour | same | Signal cycles, stop lines, car following, left-turn yield, don't-block-the-box, pedestrians on crosswalks |
| Sensor data capture | same | Replicator annotators on 10 cameras every 10 simulated seconds: RGB, tight 2D boxes, semantic segmentation, annotated previews |
| Performance | same | PhysX -> Fabric (no per-frame USD writes), camera render products render only around a capture |
| Rendering quality | `city/README.md` | Motion trails traced to DLSS upscaling (fixed with DLAA); captures freeze the world while the cameras render |
| Validation | `city/offline_traffic_test.py`, `results/ab/` | Logic tested without Isaac Sim; A/B runs from the same start state compare contacts, speed and real-time factor |
| Static domain randomization | `replicator_static/` | Classic Replicator SDG: random cars, people, lighting and camera per frame |

Sample output (camera 7, round 4): annotated RGB and semantic mask; the boxes are in
`results/sample_bbox_cam7_0004.json`.

<img src="docs/images/sample_annotated_cam7.png" width="49%"> <img src="docs/images/sample_semantic_cam7.png" width="49%">

## Results (RTX 4080 SUPER 16 GB, i9-14900K, Windows 11, Isaac Sim 6.2.0)

One 120 s run with the default settings (`results/ab/hold_p6_s8.json`):

- 80 cars, 120 pedestrians, 25 junctions; 7172 fixed 60 Hz logic steps, 2.38 ms of logic per step
- 10 cameras x 10 rounds = 100 images at 1280 x 720 with boxes and masks (664 car, 994 person boxes)
- real-time factor 0.69 (simulated time / wall time, captures included)

The capture design was chosen by A/B runs; the table is in [city/README.md](city/README.md#motion-trails-ghosting-and-how-captures-avoid-them).

![Motion trails before and after](docs/images/ghosting_before_after.png)

## Run it

Requirements: Isaac Sim 6.2 (tested with the Windows standalone build) and an NVIDIA RTX GPU.

1. Clone this repository anywhere, e.g. `C:\dev\isaac-sim-city-traffic-sdg`.
2. Start Isaac Sim (`isaac-sim.bat`), open **Window > Script Editor**, paste with your path and press **Ctrl+Enter**:

   ```python
   import runpy; runpy.run_path(r'C:\dev\isaac-sim-city-traffic-sdg\city\build_city.py')
   ```

   The city is built and the viewport shows the overview camera.
3. Press **Play** (left toolbar). Cars and pedestrians move and the signals cycle. Every 10 simulated
   seconds the 10 CCTV cameras capture; files go to `output\city\`. After 10 rounds the cameras
   stop, but traffic keeps running.
4. Press **Stop**. Bodies return to their start positions and `output\city\stats.json` is written.

To look through a CCTV camera, click the camera name at the top-left of the viewport and pick
`/World/Cameras/cctv_0` ... `cctv_9`.

If Play does not move anything: in **Window > Extensions** enable `omni.behavior.scripting.core`
(tick Autoload) and make sure the legacy `omni.kit.scripting` is disabled, then Stop and Play.
Opening a saved stage that carries the script shows a "Python Scripting Components" warning;
answer Yes.

More detail (opening a saved stage, editing the script, capture modes, the A/B numbers):
[city/README.md](city/README.md).

Without Isaac Sim, the traffic logic can be checked with plain Python 3 + NumPy:

```
python city/offline_traffic_test.py
```

### Static Replicator demo

```python
import runpy; runpy.run_path(r'C:\dev\isaac-sim-city-traffic-sdg\replicator_static\replicator_cars.py')
```

Writes 100 domain-randomized frames (1280 x 720, RGB + boxes + semantic masks + annotated previews)
to `output\cars\`. On the machine above: 100 frames in 34 s, 787 car and 471 person boxes,
100 / 100 distinct box layouts.

![Static Replicator frames](docs/images/replicator_contact_sheet.png)

## Layout

```
city/
  build_city.py            builds the stage and attaches the Behavior Script
  traffic_behavior.py      traffic, signals, physics tick, Replicator capture
  offline_traffic_test.py  traffic logic without Isaac Sim
  tools/                   render-setting and capture A/B scripts used for the analysis
  README.md                details
replicator_static/
  replicator_cars.py       per-frame domain randomization with Replicator
results/                   stats of the A/B runs, sample annotation
docs/images/               figures used here
output/                    generated, not in git
```
