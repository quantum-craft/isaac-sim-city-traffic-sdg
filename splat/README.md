# A 3D Gaussian splat capture next to mesh assets

A digital twin is built from two kinds of content: modelled assets (meshes with materials, as in
`city/` and `assets/`) and captures of the real place. 3D Gaussian splatting (3DGS) is the capture
format this folder looks at: a scene stored as a cloud of coloured, semi-transparent ellipsoids
fitted to photographs.

This folder puts one capture and one modelled car into the same USD stage in Isaac Sim 6.2 and
measures what that takes, what it costs, what works and what does not.

![The captured car (1,000,000 Gaussians) and the mesh car behind it](../docs/images/splat_scene.jpg)

The brown car, the street and the houses are the capture. The blue car is the mesh asset from
`assets/vehicles/`, standing on the road behind it: the captured car hides part of it, and the rest
shows through the captured windows.

The capture is NVIDIA's ParticleField sample from the Isaac Sim asset library
(`Isaac/Samples/Scene_ParticleField/valiant_auto.usdz`, 236 MB): a parked 1960s Plymouth Valiant
photographed from 81 positions around it, stored as one OpenUSD `ParticleField3DGaussianSplat` prim.
It is read from the library at run time and is not part of this repository.

## Files

| File | What it does |
|---|---|
| `build_splat_scene.py` | Builds the stage: the capture (one reference, one transform, one override), collider proxies, the mesh car, lights, cameras. Waits until the capture is drawn and checks the picture |
| `align_capture.py` | Fits the ground plane and the captured car's axis from the Gaussians and the capture cameras; writes `alignment.json` |
| `alignment.json` | The result: up direction, origin and heading of the capture, with the checks of the fit |
| `reference_view.png` | 64 x 36 px picture of the check camera, used to tell a correct render from a broken one |
| `measure_splat.py` | Frame rate and memory, labels and depth through Replicator, physics with and without the proxies; writes `output/splat/measure.json` |
| `test_align_capture.py` | The fit tested without Isaac Sim, on a synthetic capture with a known frame |

## Run it

Isaac Sim 6.2, Window > Script Editor, with your clone's path:

```python
import runpy; runpy.run_path(r'C:\path\to\isaac-sim-city-traffic-sdg\splat\build_splat_scene.py')
```

The scene is there after about eight seconds (the first run also downloads the capture, 236 MB,
into Isaac Sim's cache). The Console prints `[splat] capture: drawn after 5.0 s, render check passed`.
Viewport cameras: `/World/Cameras/pair`, `rear`, `behind_capture` (the picture above) and
`ortho_side` (the measuring view below). Press Play: the mesh car is a rigid body resting on the
ground collider.

The measurements (about four minutes, in a fresh Isaac Sim session):

```python
import runpy; runpy.run_path(r'C:\path\to\isaac-sim-city-traffic-sdg\splat\measure_splat.py')
```

## What it took

### 1. Composition: the capture is a prim like any other

```
/World/Capture          Xform, one transform: capture frame -> stage frame
/World/Capture/splat    reference to valiant_auto.usdz
    over .../Shader     inputs:apply_inverse_tonemap = true      (the only edit to the capture)
/World/Proxy/ground, /World/Proxy/captured_car     colliders, purpose = guide
/World/Sim/sedan        the mesh car: rigid body, box collider, reference to the vehicle asset
```

The stage root is a `.usda` and the capture is referenced into it. Opened as the root stage, the
`.usdz` cannot take other assets next to it (NVIDIA lists this as a limitation). The capture file is
never edited: its place in the stage and its one changed material input are opinions in this stage.

### 2. Exposure: a capture is a photograph, the stage is lit

Referenced as delivered, the capture is black.

![Exposure](../docs/images/splat_exposure.jpg)

The Gaussians carry colours fitted to photographs, values around 1. The stage is lit in physical
units (the sun here is 3500, as in the city) and the viewport's tone mapper scales radiance down
accordingly, so values around 1 end up near zero. The sample hides this by shipping its own cameras
with exposure settings of their own; any other camera shows black.

The capture's material has an input for exactly this, `apply_inverse_tonemap`: the material applies
the inverse of the viewport's tone mapping, so that the tone mapper returns the trained colours.
Which combination of that input, `apply_srgb_linear` and the render setting
`/rtx/rtpt/gaussian/skipTonemapping` is right was settled by rendering all sixteen through a plain
camera and comparing with the capture's own calibrated camera at the same pose (default tone mapper):

| inverse tone map | skip tone mapping | sRGB to linear | mean abs. difference (0..255) |
|---|---|---|---|
| off | either | either | 102 (black) |
| **on** | **off** | **off** | **2.7** |
| on | on | off | 19 |
| on | off | on | 33 |
| on | on | on | 45 |

So the stage sets the material input to true (an `over`) and the render setting to false.

### 3. Alignment: up is not up, and a unit is not a metre

A capture comes out of structure-from-motion in its own frame. In this one, "up" is
(-0.03, -0.93, -0.36): 21 degrees away from the nearest axis. Its file says `metersPerUnit = 1`
and `upAxis = Z`; neither describes the content.

`align_capture.py` finds the frame from the data:

- **Up and ground height.** The plane that holds the most Gaussian area below the lowest capture
  camera, searched within 24 degrees of the mean "up" of the 81 capture cameras, then refined.
  Result: 1,838 Gaussians within 3 cm of the plane, residual 15 mm RMS, 2.2 degrees from the mean
  camera "up". Check: the capture cameras come out 0.8 to 2.1 m above that plane (median 1.6 m,
  in metres), which is where a person holds a camera. The plane is where the car stands, not the
  whole street: 12.7 % of the solid Gaussians within 6 m lie more than 10 cm below it (kerbs, the
  slope behind, floaters). On the road beside the car, where the mesh car is placed, ground heights
  taken on a 1 m grid stay between -7 and +5 cm.
- **Heading and origin.** The long axis of the car (principal direction of the Gaussians at door
  height); the origin is the point the cameras look at, dropped onto the ground.
- **Scale.** Not from the data alone: something of known size is needed. In an orthographic side
  view (`/World/Cameras/ortho_side`, clipped to the slab that holds the car) the wheel hubs are
  2.484 units apart. A 1963-66 Plymouth Valiant has a wheelbase of 106 in = 2.692 m. The capture
  is 8 % smaller than metres: scale 1.084.

![Scale check](../docs/images/splat_scale.jpg)

After scaling, the same view gives 2.69 m between the hubs (above), the hubs 0.29 m above the
fitted ground, which fits a 13 inch wheel, and an overall length of about 4.8 m against 4.78 m in
the specification (the rear bumper is partly hidden by a bush, so to 5 cm). The model year was
judged from the grille; a 1967 or later Valiant has 108 in, which would make the scale 1.104.

All of it ends up in one matrix on `/World/Capture`.

The fit itself is tested without Isaac Sim (`python -m unittest splat/test_align_capture.py`): a
synthetic ground, car and camera ring are moved into an arbitrary rotated, shifted and shrunk
frame, and the fit has to find the way back. It recovers the up direction to 0.01 degrees, the
car's axis to 0.5 degrees and the origin to under a millimetre.

### 4. What the capture costs

RTX 4080 SUPER 16 GB, renderer RTX Real-Time 2.0, frame cap off, 150 frames timed per cell.
DLSS (the default) renders at half the width and height and upscales; DLAA renders every pixel.

| frames per second | 1280 x 720, DLSS | 3840 x 2160, DLSS | 3840 x 2160, DLAA |
|---|---|---|---|
| pixels rendered | 0.23 million | 2.07 million | 8.29 million |
| the stage without capture and mesh car | 201 | 133 | 48 |
| mesh car | 274 | 101 | 38 |
| capture | 128 | 29.1 | 8.5 |
| capture and mesh car | 113 | 24.4 | 7.5 |

(At 1280 x 720 the first two rows are limited by the application loop, not by the renderer, which
is why the mesh car comes out "faster" than nothing.)

- **The cost of a capture is per pixel.** Frame time with the capture minus frame time of
  the empty stage is 2.9 ms, 26.9 ms and 97.4 ms in the three modes. Divided by the pixels
  rendered: 12.4, 12.9 and 11.7 ms per million pixels. The same number three times: the capture's
  cost follows the pixel count and nothing else. The mesh car adds 2.4 ms and 5.7 ms in the two
  4K modes.
- **It appears late.** The stage's loading status says "done" while the capture is not on screen
  yet; the Gaussians are drawn 4 to 5 s after they are referenced (5.1 s in this run, between 3.8 and
  5.1 s in the other loads timed that day).
- **GPU memory.** Kit reports 3.2 GB in use with the capture at 1280 x 720, in a session that
  idles at about 2.0 GB; 5.1 GB at 3840 x 2160 with DLSS and 8.4 GB with DLAA. The resolution costs
  more memory than the capture. (The rows without the capture were measured afterwards and include
  memory kept from the earlier modes, so no difference is quoted for them.)

For comparison, 2000 instanced mesh cars with 25 million triangles render at 66 frames per second at
3840 x 2160 with DLSS (`assets/README.md`): 15 ms per frame, against 34 ms for this one capture.

### 5. What works with it

Checked with Replicator annotators on `/World/Cameras/behind_capture` (the picture at the top),
1280 x 720:

![Labels](../docs/images/splat_labels.jpg)

| Question | Result |
|---|---|
| Does the capture hide the mesh car in the picture? | Yes, per pixel, both ways (the mesh car also hides the capture behind it), and the mesh car shows through the captured car's windows |
| Is the capture in the depth image? | Yes: 97.8 % of the pixels have a depth (the rest is sky) |
| Is that depth where the Gaussians are? | Mostly: 4000 depth pixels turned back into 3D points lie 6.8 cm (median) from the nearest Gaussian centre, 61 % within 10 cm; one in ten is more than 0.6 m off (semi-transparent Gaussians in front of the surface) |
| Is the capture in semantic segmentation? | Yes, as one class: the label on the referencing prim covers 93 % of the image |
| Does it hide the mesh car in the labels too? | Yes. Alone, the mesh car covers 70,833 pixels; 26,421 of them are behind the capture, and none of those is still labelled "car". The tight 2D box follows: its lower edge moves from row 438 to row 417 |

So a modelled object placed into a capture gets correct labels for training data, occlusion
included. What the capture cannot give is labels for its own content: the captured car, the houses
and the road are one class.

### 6. What does not work, and what to do about it

| Limit | Seen here | What the stage does |
|---|---|---|
| No surfaces for physics | Without a collider the mesh car, sliding at 6 m/s, ends 0.38 m from the captured car's centre line: inside it | Collider proxies with `purpose = guide`: a ground plane and a box around the captured car. With them the car dropped from 0.5 m rests at z = 0.00 and the sliding car stops at y = 1.77 m, which is the box's side (0.87) plus half its own width (0.90) |
| No shadows from mesh objects onto the capture | The mesh car has no shadow on the captured road: the capture's material is emissive | Not solved. Needs a shadow-catcher pass or a relightable capture |
| Lighting is baked in | The sun in the capture is where it was that day; the stage's sun was placed by eye to match | Not solved: the capture cannot be relit |
| Valid only near the camera path | 10 m from the car the view is covered by floating Gaussians (below) | Cameras stay close to where the photographs were taken, a ring 4 to 5 m from the car |
| One class | See above | Per-object labels would need the capture to be segmented first |

![Inside and outside the capture path](../docs/images/splat_inside_outside.jpg)

## Problems on the way

1. **Black capture.** Section 2: display-referred colours in a physically lit stage. Fixed with one
   material input, chosen by measurement.
2. **The capture appears after "loaded".** The stage loading status covers USD, not the Gaussians.
   A script that takes a picture when loading is "done" gets the scene without the capture. The
   renderer writes one line to the Kit log when the Gaussians are in; `CaptureDrawn` in
   `build_splat_scene.py` watches the log file for it. (The log event stream does not carry that
   line.)
3. **Broken colours after a stage change.** Sometimes, after another stage has been closed in the
   same session, the whole capture is drawn as a pale green wash. No render setting differs
   between the two states (2,400 settings compared), the same script sequence does not always
   produce it, and it survives rebuilding until some other stage has been loaded. In one run the
   next thing that happened was a GPU page fault and device loss, so this is a renderer fault, not
   a setting. What the scripts do about it: open an empty stage and let it render 120 frames before
   the capture is referenced (rarer); compare the picture with `reference_view.png` (16:9 viewports
   only) and build again when the difference is above 30 (correct renders measure about 1, the wash above 50;
   in a test of three builds one was caught and repaired); and `measure_splat.py` loads the
   capture exactly once.
4. **A new stage resets the anti-aliasing mode.** `/rtx/post/aa/op` set to DLAA before a stage is
   opened is back at DLSS afterwards. The first cost table of this folder was therefore DLSS at
   every row, and so was the scale test of the mesh cars (`assets/README.md`, corrected). The mode
   is now set after the stage exists, and the table has both.
5. **GPU memory left behind by mode changes.** Each change of resolution or anti-aliasing mode
   keeps memory for a while. With the capture at 3840 x 2160 and DLAA needing about 10 GB of 16,
   a run that changed modes twelve times filled the card and dropped to 4.6 frames per second.
   The measurement now walks the modes up once with the capture and down once without it.
6. **Not in metres, not Z up.** Section 3.

## Limits of this work

One capture, NVIDIA's sample; no capture of my own was trained. One GPU. Each cell of the cost
table is one run. The scale rests on one known length and on a model year judged by eye. The
wheelbase was read off the picture by hand (about 2 px, or 1.3 cm, per hub). The depth check
measures consistency with the Gaussians, not against the real street. Not tried: the NuRec format
(the older pipeline), captures with moving objects, several captures in one stage, a capture inside
the city scene.
