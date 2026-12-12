# Third-party content in `assets/`

Everything else in this folder (the importer, the facade textures, the USD layers' structure) was made for
this repository.

## Vehicle models

Both models come from the [Webots](https://github.com/cyberbotics/webots) robot simulator by Cyberbotics Ltd.,
commit `c16c7a4`, folder `projects/vehicles/protos/`. Each Webots file states its own licence in its header;
only files with an open licence were used. Most other vehicles in that folder are "licensed for use only
with Webots" and are **not** used here.

| Asset here | Source files | Licence | Changes |
|---|---|---|---|
| `vehicles/sedan_model3/` | `tesla/TeslaModel3{Coachwork,Details,Windows,FrontLights,Wheel}.proto`, `tesla/textures/*` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) | converted to USD; parts placed as in `TeslaModel3Simple.proto`; two lower levels of detail added; textures resized from 2048 to 1024 px and saved as JPEG; glass made opaque; number plates left out |
| `vehicles/van_sprinter/` | `mercedes_benz/meshes/*.obj` as assembled in `MercedesBenzSprinterSimple.proto` | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | converted to USD; logos and interior left out; wheels replaced by plain cylinders; two lower levels of detail added; materials reduced to one colour per part |

The conversion is `assets/tools/import_vehicle.py`; running it on a Webots checkout reproduces the files.

The models depict real cars. The names "Tesla", "Model 3", "Mercedes-Benz" and "Sprinter" are trademarks of
their owners and are used here only to say what the models depict.

## Read at run time, not stored here

With `SCENERY = "textured"`, `city/build_city.py` references files of NVIDIA's Isaac Sim asset library by URL
(the same library the Isaac Sim content browser shows): one HDR sky, four MDL materials and three trees (Red Ash, White Ash, Largetooth Aspen).
They are downloaded and cached by Isaac Sim and are not redistributed in this repository. Their use is
covered by the licence of the Isaac Sim assets.
