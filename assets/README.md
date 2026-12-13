# Assets and how the city is composed from them

The first version of the city drew every car as two boxes and four cylinders. This folder replaces them with
real vehicle models, converted to USD and structured so that one stage can hold thousands of them:
references, payloads, variant sets and instancing. It also holds the textures the buildings use.

```
assets/
  vehicles/
    sedan_model3/                 12 648 triangles, textured
      sedan_model3.usda           interface layer: the only file a scene references
      payload/lod0.usdc           geometry, one file per level of detail (binary)
      payload/lod1.usdc
      payload/lod2.usdc
      payload/mtl.usda            materials (UsdPreviewSurface), referenced by every LOD file
      textures/*.jpg
    van_sprinter/                 145 343 triangles, one colour per part
      ...                         same layout
  textures/facade_*.jpg           window textures for the buildings (drawn by tools/make_facades.py)
  tools/import_vehicle.py         Webots PROTO / OBJ  ->  the USD files above
  tools/make_facades.py
  THIRD_PARTY.md                  where the models come from and their licences
```

## One car in the city

```mermaid
flowchart LR
    subgraph stage["city stage (built by build_city.py)"]
        car["/World/Traffic/Cars/car_017<br/>Xform + rigid body<br/>label: car"]
        col["collider<br/>Cube, purpose = guide<br/>PhysX only"]
        model["model<br/>instanceable = true<br/>paint = red, LOD = high"]
        car --> col
        car --> model
    end
    subgraph asset["assets/vehicles/sedan_model3"]
        iface["sedan_model3.usda<br/>variant sets: paint, LOD<br/>extentsHint"]
        lod["payload/lod0.usdc<br/>meshes"]
        mtl["payload/mtl.usda<br/>materials + textures"]
    end
    model -- reference --> iface
    iface -- "payload (chosen by the LOD variant)" --> lod
    lod -- reference --> mtl
    iface -. "paint variant: over on the body colour" .-> mtl
```

| USD feature | What it does here |
|---|---|
| **Reference** | Each car prim references the asset's interface layer. The model lives in one place; 160 cars are 160 small prims that point at it. |
| **Payload** | The geometry is behind a payload, so a stage can be opened without it (`LOAD_NONE`): the cars are then only their bounding boxes (`extentsHint`) and the stage opens in a fraction of the time. |
| **Variant set `LOD`** | `high`, `mid`, `low`. Each variant brings in a different payload file, so only the chosen level is loaded. |
| **Variant set `paint`** | Seven colours. A variant is one small override on the body material's colour input; geometry and textures are shared. |
| **Instancing** | `instanceable = true` on the model prim. Cars with the same paint and LOD share one prototype: 7 prototypes for 160 cars, and the GPU holds each mesh once. |
| **Purpose** | The physics collider is a box with `purpose = guide`: PhysX simulates it, the renderer and the annotators skip it. Collision shape and render mesh are separate things. |
| **PointInstancer** | The street trees. Two of the three species are themselves built from instancers in NVIDIA's library (one branch mesh placed 26 or 37 times); the build multiplies the trees into them, so 7 flat instancers draw 345 trees as about 13,000 branches and trunks. |
| **Sublayer** | The trees are written to their own binary layer (`city/city_trees.usdc`, 31 MB, generated at each build), sublayered under the stage. The root layer stays 1.4 MB of readable text. |
| **Overrides (`over`)** | A tree's instancers are not copied: the library file is referenced once per species and only its instance arrays are overridden. Its trunk mesh is deactivated in the reference (`active = false`) and drawn by an instancer instead. |

Four details that are easy to get wrong:

- **Variant sets are ordered.** The materials reach the car through the payload that the `LOD` variant adds.
  If `LOD` is listed before `paint`, the material's own colour (inside the `LOD` variant's payload) is the
  stronger opinion and the paint override does nothing. `paint` therefore comes first in
  `variantSets = ["paint", "LOD"]`.
- **Units and up-axis are not converted by a reference.** The library trees are authored in centimetres;
  this stage is in metres, Z up. `build_city.py` reads the unit and the up-axis from each tree file and
  makes the correction part of the instance transforms.
- **Instancers inside a prototype break the physics-to-Fabric bridge.** The first version drew the trees
  with one `PointInstancer` whose prototypes were the library trees. Many library trees are instancers
  themselves, so this puts instancers inside a prototype. With `omni.physx.fabric` 110.4.4 that fails when a
  simulation starts (`FabricManager::initializePointInstancer`, then `Used null prim`). If the extension is
  already on, Isaac Sim catches the error and the run goes on, with different traffic than it should have
  (see Measurements); if it is switched on during Play, which is what the traffic script does on the first
  Play of a session, Kit crashes. Instanceable references to the trees fail the same way; plain references
  work, but the viewport dropped from about 105 to about 32 frames per second.
  A tree is placed by a move, a turn and an even scale, and such a transform can be multiplied into the
  branch transforms exactly. So the build writes flat instancers: each species is referenced once, and its
  own instancers get (trees of that species) x (branches of one tree) instances. No instancer sits inside a
  prototype, and the error is gone (`city/build_city.py`, `plant_trees`). `city/tools/check_flat_trees.py`
  checks the maths without Isaac Sim: every vertex lands within 2.3 mm of where plain placement puts it.
- **How a tree is built decides what it costs.** The first set of species included an oak made of 3,735
  small branch instances per tree; multiplied out, the city had 540,000 instances, a capture round of the
  ten cameras took 6.0 s instead of 1.7 s without trees, and the 7-minute run fell to a real-time factor of
  0.545. With an aspen that is two plain meshes in the oak's place the city has 13,000 instances and the
  trees are nearly free (table under Measurements). The oak has fewer unique triangles than the aspen
  (83,000 against 226,000); what it has more of is instances.

## Levels of detail

| Asset | high | mid | low |
|---|---|---|---|
| `sedan_model3` | 12 648 triangles, source mesh | 7 334, decimated with the textures kept | 272, rebuilt, untextured |
| `van_sprinter` | 145 343 | 19 541 | 300 |

How the lower levels are made (`tools/import_vehicle.py`):

- **mid, textured model**: quadric edge collapse (pyfqmr), one UV island at a time with the island's border
  kept. Seams stay closed, so the original textures still fit; new vertices take the texture coordinate of
  the closest point on the source surface. The fixed borders limit how far it can go (58 % of the triangles
  for the sedan).
- **mid, untextured model**: edge collapse stalls on the van's double-walled panels, so the remainder is done
  with vertex clustering on a grid sized to reach the target.
- **low**: not decimated but rebuilt. The side outline below the belt line is extruded to the body width,
  the outline above it a little narrower in glass colour, and each wheel becomes a 12-sided cylinder. Flat
  colours, no textures. Decimating a 12 000-triangle car to a few hundred triangles tears it apart; a rebuilt
  proxy keeps the silhouette.

The level is chosen when the stage is built (`VEHICLE_LOD` in `build_city.py`); nothing switches it per car
at run time.

## Scenery

`SCENERY = "textured"` in `build_city.py` (the default) adds:

- an HDR sky on the dome light, from NVIDIA's asset library,
- road, sidewalk and roof materials from the library's MDL files, projected in world space (the ground and
  the sidewalks are cubes without texture coordinates, and one material has to tile across very different sizes),
- window textures on the buildings: each wall gets a whole number of 3.2 m bays and 3.4 m floors,
- 345 street trees of three species, drawn by flat `PointInstancer`s (see the table above), left out where
  they would stand between a CCTV camera and its junction.

The library files are read over the network the first time and cached by Isaac Sim. If the library cannot be
reached the build falls back to `SCENERY = "plain"`.

## Measurements

RTX 4080 SUPER 16 GB, i9-14900K, Windows 11, Isaac Sim 6.2.0, renderer RTX Real-Time. Raw files: `results/assets/`.

**In the running city.** The same 7-minute data run as in the main README (same seed, same recorded detector
data), once per look:

| | boxes, plain scenery | models, plain scenery | models, textured scenery |
|---|---|---|---|
| wall time for 419.5 s of simulation | 507.5 s | 514.3 s | 537.4 s |
| real-time factor | 0.827 | 0.816 | 0.781 |
| images | 100 | 100 | 100 |
| car boxes / person boxes drawn | 559 / 1030 | 560 / 1033 | 518 / 784 |
| segments with GEH below 5 | 83.8 % | 85.0 % | 85.0 % |
| time spent in the 100 captures | 49 s | 51 s | 57 s |

Instanced models cost 1.3 % of the simulation speed, and the sky, the materials and 345 trees another 4 %.
The street trees hide a quarter of the pedestrians from the cameras (784 person boxes instead of 1033),
which is what trees do to real CCTV coverage too.

**The scenery does not change the traffic.** Every traffic number of the textured run (cars on the road at
the end, mean speed, contacts, vehicles counted on each segment, GEH) is identical to the run with plain
scenery, which was made in another Isaac Sim session: the two result files differ only in the timings and
in what the cameras saw. That is how it has to be, since the scenery has no physics, and it is a check
worth having. The first version of the trees failed it: with the nested instancer (see above) the error at
the start of the simulation was caught, the run went on, and it ended with 31 cars on the road instead of
35 and 98 car-pedestrian contacts instead of 73 (`results/assets/isaac_replay_models_textured_nested_instancer.json`).

Boxes against models is a different matter: there the traffic is statistically the same but not identical
step for step, because the collider now rests on the ground instead of 0.1 m above the car's origin, and a
physics run diverges from any such change.

**What the trees cost** (`results/assets/capture_round_trees.json`, and the same 7-minute run with the first
set of species in `isaac_replay_models_textured_oak.json`: real-time factor 0.545, 173 s in the captures).
One capture round of the ten cameras, stage stopped:

| species | instances | flat instancers | nested instancer | no trees |
|---|---|---|---|---|
| red ash, white ash, black oak | 540,371 | 6.0 to 6.1 s | 3.9 s | 1.7 s |
| red ash, white ash, largetooth aspen | 13,272 | 1.1 to 1.2 s | 1.1 s | 1.0 s |

**Scale test.** `city/tools/bench_assets.py`: parked cars on a grid, no physics, one camera that sees all of
them, viewport at 3840 x 2160 with DLSS in its performance mode (rendered at 1920 x 1080, upscaled).
Every case is written to a file, opened from disk and measured once.
The rows for 2000 cars (the file has 160 and 800 as well):

| 2000 cars | triangles | stage opens in | 60 frames drawn after | frames per second |
|---|---|---|---|---|
| boxes (2 cubes + 4 cylinders each) | n/a | 1.59 s | 4.59 s | 56.8 |
| sedan, instanced, high | 25.3 M | 0.83 s | 3.27 s | 66.6 |
| sedan, instanced, mid | 14.7 M | 0.81 s | 3.26 s | 66.6 |
| sedan, instanced, low | 0.54 M | 0.80 s | 3.10 s | 68.6 |
| sedan, **not** instanced, high | 25.3 M | 6.43 s | 10.56 s | 66.3 |
| sedan, not instanced, payloads not loaded | 0 | 0.56 s | 2.43 s | 84.2 |
| van, instanced, high | 290.7 M | 0.99 s | 3.61 s | 63.3 |
| van, instanced, mid | 39.1 M | 0.99 s | 3.45 s | 64.6 |
| van, instanced, low | 0.60 M | 0.85 s | 3.18 s | 67.7 |

An empty stage renders at 136 frames per second under the same settings.

What the numbers say:

- **Frame rate does not follow the triangle count here.** Every loaded case, from the boxes to 291 million
  triangles, instanced or not, renders at 52 to 69 frames per second. The renderer traces rays, so its cost
  is mostly per pixel; more triangles deepen the acceleration structure rather than add work per frame.
  The level of detail buys 7 % on the heaviest case (2000 vans: 63.3 to 67.7).
- **Instancing pays when the stage is opened, and in memory.** 2000 sedans open in 0.83 s instanced and in
  6.43 s not instanced, eight times longer, and the process grows by about 0.66 GB while opening the
  non-instanced stage against nothing measurable for the instanced one. The GPU memory Kit reports was
  0.27 GB higher for the non-instanced stage.
- **Payloads make a stage cheap to open.** The same non-instanced stage opens in 0.56 s with its payloads
  left unloaded: 2000 cars are there as bounding boxes, and geometry can then be loaded for the ones needed.

Limits: one run per case, not repeated. Parked cars only. At 1280 x 720 Kit's main loop tops out near 300
frames per second whatever is drawn, which is why the test renders at 4K. An earlier version of this page
said "DLAA": the script asked for it once, but opening a stage resets the anti-aliasing mode to DLSS, so
every case ran with DLSS. With DLAA really on, an empty stage renders at 38 frames per second instead of
110 (measured on 13 Dec, `splat/README.md`); the comparisons between the cases above do not depend on it. Kit's GPU memory figure moves in
coarse steps and keeps memory from earlier cases, so only the largest difference is quoted. Process memory
creeps up over the whole run, so only the growth while a stage opens is used.

## Not done

- The wheels do not turn and the front wheels do not steer; there are no brake or indicator lights.
- The level of detail is one setting for all cars, not chosen per car by distance.
- Only the sedan drives in the city. The van is 7 m long and the traffic logic and its collider assume a
  4.4 m car, so the van is used in the scale test only.
- The buildings are still boxes; only their walls are textured.
- The pedestrians are still capsules.
