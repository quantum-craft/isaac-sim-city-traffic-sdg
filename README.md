# Isaac Sim city traffic + synthetic data (SDG)

> **In 30 seconds**
>
> A digital twin of a city block in NVIDIA Isaac Sim 6.2, driven by real traffic data, that produces
> labelled training data for vision AI from city CCTV cameras.
>
> - **Real data in, checked against reality:** Taoyuan vehicle-detector open data sets the traffic;
>   simulated flow matches the measurement (GEH < 5) on 83.8 % of the 80 street segments.
> - **Synthetic data out:** 10 CCTV cameras capture RGB, 2D boxes and semantic masks through Replicator:
>   100 labelled 1280 x 720 images from one 7-minute run.
> - **Built for scale:** OpenUSD references, payloads, variants and instancing; 2000 instanced cars
>   open in 0.83 s instead of 6.43 s.
> - **Captured reality next to modelled assets:** a 1,000,000-Gaussian 3DGS capture (NVIDIA's sample)
>   in the same stage as a mesh car, aligned, measured and labelled by Replicator.
>
> Stack: OpenUSD · Omniverse Replicator · PhysX · Kit extension (omni.ui) · Python.
>
> 以 Isaac Sim 建立的城市數位孿生：用桃園真實車流資料驅動，自動為城市 CCTV 視覺 AI 產生帶標註的訓練資料。

A small digital-twin style city in NVIDIA Isaac Sim 6.2, built entirely from Python/USD:
a 5 x 5 junction street grid with traffic signals, cars and 120 pedestrians as PhysX rigid
bodies driven by a Behavior Script on a fixed 60 Hz tick (the CARLA synchronous-mode model), and
ten CCTV cameras that capture RGB, 2D bounding boxes and semantic masks through Omniverse
Replicator while the simulation runs.

The traffic is bound to real data: vehicle-detector readings from downtown Taoyuan (open data,
recorded or live) are written to USD prims, set how many cars enter each road, where they turn
and how fast they drive, and the simulated flow on every street segment is checked against the
measurement.

The cars are real vehicle models converted to USD and composed into the stage with references,
payloads, variant sets (paint, level of detail) and instancing; the scenery uses NVIDIA's asset
library for the sky, the road materials and the trees. A scale test measures what instancing,
payloads and the level of detail are worth, and a small analysis module computes how much of the
sidewalks is in shade at a given hour.

A second, separate stage (`splat/`) puts a 3D Gaussian splat capture of a real street next to the
mesh car and measures what that takes: bringing the capture into the stage's frame and scale, its
exposure, its cost per pixel, what Replicator labels and physics do with it, and where it stops
working.

![The city: overview, a CCTV view and street level](docs/images/city_models.jpg)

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
| 3D model integration | `assets/tools/import_vehicle.py`, `assets/vehicles/` | Two open-licence vehicle models converted to USD: units and axes, per-corner normals, PBR textures, three levels of detail |
| USD composition | `assets/README.md` | Reference, payload, variant sets, instancing, purpose, PointInstancer, sublayer and overrides: what each one does in this stage, and four things that are easy to get wrong |
| Materials and scenery | `city/build_city.py` | HDR sky, MDL road materials projected in world space, window textures on the buildings, street trees from NVIDIA's library with their units corrected |
| Scale test | `city/tools/bench_assets.py`, `results/assets/` | 160 to 2000 cars, instanced or not, three levels of detail, payloads loaded or not: opening time, frame rate, memory |
| Analysis module | `city/tools/shade_analysis.py`, `results/shade/` | Shade on the sidewalks by date and hour, from the buildings and from the trees, computed by looking at the city from the sun with two Replicator annotators |
| 3D Gaussian splatting | `splat/`, `results/splat/` | A captured street (1,000,000 Gaussians, OpenUSD ParticleField) referenced into a stage with the mesh car: alignment and scale from the data, exposure, cost per pixel, labels, depth, collider proxies, and the renderer faults met on the way |

Sample output (camera 7, round 4): annotated RGB and semantic mask; the boxes are in
`results/sample_bbox_cam7_0004.json`.

<img src="docs/images/sample_annotated_cam7.png" width="49%"> <img src="docs/images/sample_semantic_cam7.png" width="49%">

## Results (RTX 4080 SUPER 16 GB, i9-14900K, Windows 11, Isaac Sim 6.2.0)

Default settings: traffic from one recorded hour of Taoyuan detector data (Saturday 2026-12-12,
14:51 to 15:55, 33 frames), `flowScale` 0.12.

One 7-minute run in Isaac Sim, with box cars and plain scenery (`VEHICLES = "boxes"`, `SCENERY = "plain"`;
`results/data/isaac_replay_scale_0.12.json`). The same run with the vehicle models and the textured scenery
is in [assets/README.md](assets/README.md#measurements):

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

Models, materials and scale (`assets/README.md`): with instanced vehicle models the same run reaches a
real-time factor of 0.82, and with the textured scenery and 345 street trees on top 0.78; every traffic
statistic of the textured run is identical to the one without scenery, as it must be. 2000 instanced
sedans (25 million triangles) open in 0.83 s against 6.43 s without instancing, and render at 4K (DLSS) at the
same 66 frames per second either way. The numbers and what they mean:
[assets/README.md](assets/README.md#measurements).

Gaussian splat capture (`splat/README.md`): a capture of a parked car and its street, referenced
into a stage with the mesh car behind it. The capture is 21 degrees off the stage's up axis and 8 %
smaller than metres (wheelbase 2.484 units against 2.692 m); it is black until its material undoes
the viewport's tone mapping; it costs 12 ms per million pixels rendered whatever the mode (29 frames
per second at 4K with DLSS, 8.5 with DLAA), appears 5 s after it is referenced, hides the mesh car
correctly in Replicator's labels, and has no surfaces for physics until proxies are added.

![A captured car and a mesh car in one stage](docs/images/splat_scene.jpg)

Shade analysis (`city/tools/shade_analysis.py`): at noon on 21 June the sun stands 88 degrees high over
this street grid, the buildings shade none of the 15,300 m2 of walkway and the 345 street trees shade
6.0 % of it; at 15:00 on 21 December the buildings shade 71.7 % and the trees add 2.4 points. Method,
all six cases and the checks: [city/README.md](city/README.md#shade-analysis).

![Shade on the walkways at six times of the year](docs/images/shade_maps.jpg)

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
   The first build reads the sky, four materials and three trees from NVIDIA's asset library over the
   network (on the order of 100 MB, cached by Isaac Sim afterwards); without a connection the city is
   built with flat colours instead. `SCENERY`, `VEHICLES`, `VEHICLE_LOD` and `INSTANCEABLE` at the
   top of `build_city.py` switch between the textured city with models and the plain one with boxes.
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
python city/tools/check_flat_trees.py        # needs usd-core: the tree instancers against plain placement
python -m unittest splat/test_align_capture.py   # the capture alignment fit on a synthetic capture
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
  tools/                   recorder, replay and mapping builders, measurement and A/B scripts,
                           asset scale test (bench_assets.py), shade analysis (shade_analysis.py)
  README.md                details
assets/
  vehicles/                the vehicle models as USD assets (interface layer, payloads, textures)
  textures/                window textures for the buildings
  tools/                   model importer, facade texture generator
  README.md                how the stage is composed from the assets, levels of detail, measurements
  THIRD_PARTY.md           sources and licences of the models
splat/
  build_splat_scene.py     a 3D Gaussian splat capture, collider proxies and the mesh car in one stage
  align_capture.py         ground plane and heading of the capture, fitted from its Gaussians and cameras
  measure_splat.py         cost, labels, depth and physics of that stage
  test_align_capture.py    the alignment fit on a synthetic capture, without Isaac Sim
  README.md                what it took, what it costs, what works and what does not
exts/
  citytwin.traffic.data/   Kit extension: the Traffic Data panel
replicator_static/
  replicator_cars.py       per-frame domain randomization with Replicator
results/                   stats of the data runs, the A/B runs, the asset scale test, the shade analysis
                           and the splat measurements
docs/images/               figures used here
output/                    generated, not in git
```
