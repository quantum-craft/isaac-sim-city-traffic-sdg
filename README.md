# Isaac Sim city traffic + synthetic data (SDG)

A small digital-twin style city in NVIDIA Isaac Sim 6.2, built entirely from Python/USD:
a 5 x 5 junction street grid with traffic signals, cars and 120 pedestrians as PhysX rigid
bodies driven by a Behavior Script on a fixed 60 Hz tick (the CARLA synchronous-mode model), and
ten CCTV cameras that capture RGB, 2D bounding boxes and semantic masks through Omniverse
Replicator while the simulation runs.

The traffic is bound to real data: vehicle-detector readings from downtown Taoyuan (open data,
recorded or live) are written to USD prims, set how many cars enter each road, where they turn
and how fast they drive, and the simulated flow on every street segment is checked against the
measurement.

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
| Real data binding | `city/traffic_data.py`, `city/data/` | Taoyuan vehicle-detector open data: cleaned, converted to passenger-car units, mapped onto the street segments; recorded replay or live feed |
| Data on the stage | `/World/TrafficData` | One prim per detector link (67) and per directed segment (80); readings and simulation counters are USD attributes that any tool can read |
| Data-driven simulation | `city/traffic_behavior.py` | Entry rates, turning weights and cruise speeds follow the data; cars enter and leave at the boundary using a fixed pool of 160 bodies |
| Kit extension | `exts/citytwin.traffic.data/` | Traffic Data panel (omni.ui): source, flow scale, detector table, validation status; talks to the simulation only through the stage |
| Validation | `city/offline_traffic_test.py`, `city/test_traffic_data.py`, `results/` | Simulated against measured flow per segment (GEH), a flow-scale sweep that finds the capacity of the network, unit tests of the data layer, logic tested without Isaac Sim, A/B runs of the capture settings |
| Static domain randomization | `replicator_static/` | Classic Replicator SDG: random cars, people, lighting and camera per frame |

Sample output (camera 7, round 4): annotated RGB and semantic mask; the boxes are in
`results/sample_bbox_cam7_0004.json`.

<img src="docs/images/sample_annotated_cam7.png" width="49%"> <img src="docs/images/sample_semantic_cam7.png" width="49%">

## Results (RTX 4080 SUPER 16 GB, i9-14900K, Windows 11, Isaac Sim 6.2.0)

Default settings: traffic from one recorded hour of Taoyuan detector data (Saturday 2026-12-12,
14:51 to 15:55, 33 frames), `flowScale` 0.12.

One 7-minute run in Isaac Sim (`results/data/isaac_replay_scale_0.12.json`):

- 160 car bodies, 80 on the road at the start and 34 at the end (226 entered and 272 left at the
  boundary), 120 pedestrians, 25 junctions; 25,172 fixed 60 Hz logic steps, 2.60 ms of logic per step
- 10 cameras x 10 rounds = 100 images at 1280 x 720 with boxes and masks (559 car, 1030 person boxes)
- real-time factor 0.83 (simulated time / wall time, captures included)
- simulated against measured flow, counted for 6 minutes: GEH below 5 on 83.8 % of the 80 street
  segments (86.0 % of the 50 with their own detector), 793 cars counted against 814 expected
- no car stood still for more than a minute

The same traffic logic without PhysX, 20 minutes each with three seeds: GEH below 5 on 90.0 to
91.2 % of the segments. Scaling the demand up finds the capacity of the network: it flows at
`flowScale` 0.12, turns 11.5 % of the arrivals away at 0.15 and gridlocks from 0.17.

How the simulated flow compares with the measurement, how the network behaves when the demand is
scaled up, and what the data cannot tell: [city/README.md](city/README.md#real-traffic-data).

![Traffic Data panel next to the running city](docs/images/traffic_data_panel.png)

The capture design was chosen by A/B runs of the closed network (120 s each, measured before the
traffic data was added); the table is in
[city/README.md](city/README.md#motion-trails-ghosting-and-how-captures-avoid-them).

![Motion trails before and after](docs/images/ghosting_before_after.png)

## Run it

Requirements: Isaac Sim 6.2 (tested with the Windows standalone build) and an NVIDIA RTX GPU.

1. Clone this repository anywhere, e.g. `C:\dev\isaac-sim-city-traffic-sdg`.
2. Start Isaac Sim (`isaac-sim.bat`) and open **Window > Script Editor** from the menu bar. Paste the
   line below, with your own path, into the input area in the lower half of that window (the tab
   named "Python 0") and press **Ctrl+Enter**, or click **Run** at the bottom left of the window:

   ```python
   import runpy; runpy.run_path(r'C:\dev\isaac-sim-city-traffic-sdg\city\build_city.py')
   ```

   After about 25 seconds the city is built, the **Traffic Data** panel opens and the viewport
   shows the overview camera. Run this line again after every start of Isaac Sim; the stage is
   generated, so nothing needs to be saved.
3. Press **Play** (left toolbar). Cars and pedestrians move and the signals cycle. Cars enter and
   leave at the ends of the boundary roads as the recorded detector data says; the panel shows
   the readings, and the strips along the kerbs are coloured by the measured speed. Every 10
   simulated seconds the 10 CCTV cameras capture; files go to `output\city\`. After 10 rounds
   the cameras stop, but traffic keeps running.
4. Press **Stop**. Bodies return to their start positions and `output\city\stats.json` is written.

To look through a CCTV camera, click the camera name at the top-left of the viewport and pick
`/World/Cameras/cctv_0` ... `cctv_9`; `/World/Cameras/top` shows the whole network from above.

In the panel, **Data source** switches between the recorded replay, the live feed (needs internet
access) and off (a closed network of 80 cars); it applies at the next Play. **Flow scale** applies
while playing.

If Play does not move anything: in **Window > Extensions** enable `omni.behavior.scripting.core`
(tick Autoload) and make sure the legacy `omni.kit.scripting` is disabled, then Stop and Play.
Opening a saved stage that carries the script shows a "Python Scripting Components" warning;
answer Yes.

More detail (the traffic data pipeline and its caveats, opening a saved stage, editing the script,
capture modes, the A/B numbers): [city/README.md](city/README.md).

Without Isaac Sim, the traffic logic and the data layer can be checked with plain Python 3 + NumPy:

```
python city/offline_traffic_test.py
python city/offline_traffic_test.py --data city/data/replay_taoyuan_20261212_afternoon.jsonl
python -m unittest city/test_traffic_data.py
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
  traffic_behavior.py      traffic, signals, physics tick, data-driven demand, Replicator capture
  traffic_data.py          traffic data layer: fetch, clean, map, replay / live sources
  data/                    detector-to-segment mapping, recorded replay
  offline_traffic_test.py  traffic logic without Isaac Sim
  test_traffic_data.py     unit tests of the data layer
  tools/                   recorder, replay and mapping builders, measurement and A/B scripts
  README.md                details
exts/
  citytwin.traffic.data/   Kit extension: the Traffic Data panel
replicator_static/
  replicator_cars.py       per-frame domain randomization with Replicator
results/                   stats of the data runs and the A/B runs, sample annotation
docs/images/               figures used here
output/                    generated, not in git
```
