"""Replicator SDG demo for the Linker Vision interview prep (Isaac Sim 6.2).

Run inside Isaac Sim (Window > Script Editor, Ctrl+Enter), with your clone's path:
    import runpy; runpy.run_path(r'C:\\path\\to\\isaac-sim-city-traffic-sdg\\replicator_static\\replicator_cars.py')

A CCTV-style camera looks down at a 40 m x 40 m road patch with box-proxy
"cars" and cylinder "persons". Every frame the script itself randomizes
(domain randomization, done with the USD API so each step is explicit):
  - car position / heading / size / colour, person position
  - sun direction + intensity, sky (dome) intensity
  - camera pole position (6-12 m high), always looking at the scene centre
Replicator's BasicWriter writes RGB, tight 2D boxes and semantic segmentation.
Afterwards the boxes are drawn on each RGB frame (annotated_*.png) and
timings plus counts go to stats.json.
"""

import asyncio
import glob
import hashlib
import json
import math
import os
import random
import time

import carb
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom, Vt

OUT_DIR = os.path.join(  # <repo>/output/cars
    os.path.dirname(os.path.dirname(os.path.abspath(globals().get("__file__", "")))), "output", "cars")
NUM_FRAMES = 100
RES = (1280, 720)
NUM_CARS = 10
NUM_PEDS = 8
RT_SUBFRAMES = 16
SEED = 42


def _log(msg):
    carb.log_warn(f"[linker_sdg] {msg}")
    print(f"[linker_sdg] {msg}")


def _set_matrix(prim, mat):
    """Replace a prim's transform with one 4x4 matrix."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(mat)


def _look_at(eye, target, up=(0, 0, 1)):
    """Camera/light-to-world matrix: -Z looks from eye towards target (Z-up stage)."""
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
    return view.GetInverse()


def _trs(t, yaw_deg, s):
    m = Gf.Matrix4d().SetScale(Gf.Vec3d(*s))
    m = m * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg))
    m = m * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*t))
    return m


def _top_xform(prim):
    """The Xform that Replicator wraps around each created prim."""
    p = prim.GetParent()
    return p if p and "_Xform" in p.GetName() else prim  # Cube_Xform, Cube_Xform_01, ...


def build_scene():
    rep.create.plane(position=(0, 0, 0), scale=(40, 40, 1), semantics=[("class", "road")])
    rep.create.cube(count=NUM_CARS, semantics=[("class", "car")])
    rep.create.cylinder(count=NUM_PEDS, semantics=[("class", "person")])
    rep.create.light(light_type="Dome", intensity=800)
    rep.create.light(light_type="Distant", intensity=3000)
    cam = rep.create.camera(focal_length=18.0)
    rp = rep.create.render_product(cam, RES)

    backend = rep.backends.get("DiskBackend")
    backend.initialize(output_dir=OUT_DIR)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(
        backend=backend,
        rgb=True,
        bounding_box_2d_tight=True,
        semantic_segmentation=True,
        colorize_semantic_segmentation=True,
    )
    writer.attach([rp])


def collect_prims(stage):
    found = {"Cube": [], "Cylinder": [], "DomeLight": [], "DistantLight": [], "Camera": []}
    for prim in stage.Traverse():
        t = prim.GetTypeName()
        if t in ("DomeLight", "DistantLight", "Camera"):
            found[t].append(prim)
        elif t in ("Mesh", "Cube", "Cylinder") and str(prim.GetPath()).startswith("/Replicator"):
            # rep.create.cube/cylinder emit Mesh prims named Cube*/Cylinder*
            name = prim.GetName()
            if name.startswith("Cube"):
                found["Cube"].append(prim)
            elif name.startswith("Cylinder"):
                found["Cylinder"].append(prim)
    return found


def randomize(found, rng):
    # Cars: sedan-to-van sized boxes (metres), random heading and colour.
    for prim in found["Cube"]:
        sx, sy, sz = rng.uniform(4.0, 5.5), rng.uniform(1.7, 2.1), rng.uniform(1.4, 2.0)
        pos = (rng.uniform(-16, 16), rng.uniform(-16, 16), sz / 2)
        _set_matrix(_top_xform(prim), _trs(pos, rng.uniform(0, 360), (sx, sy, sz)))
        _set_matrix(prim, Gf.Matrix4d(1.0))
        col = Gf.Vec3f(rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95))
        UsdGeom.Gprim(prim).GetDisplayColorAttr().Set(Vt.Vec3fArray([col]))
    # Persons: 0.5 m wide, 1.7 m tall cylinders.
    for prim in found["Cylinder"]:
        pos = (rng.uniform(-18, 18), rng.uniform(-18, 18), 0.85)
        _set_matrix(_top_xform(prim), _trs(pos, 0, (0.5, 0.5, 1.7)))
        _set_matrix(prim, Gf.Matrix4d(1.0))
    # Sun: random azimuth, 20-70 deg elevation, random intensity.
    az, el = math.radians(rng.uniform(0, 360)), math.radians(rng.uniform(20, 70))
    sun_from = (math.cos(el) * math.cos(az) * 100, math.cos(el) * math.sin(az) * 100, math.sin(el) * 100)
    for prim in found["DistantLight"]:
        _set_matrix(_top_xform(prim), _look_at(sun_from, (0, 0, 0)))
        _set_matrix(prim, Gf.Matrix4d(1.0))
        prim.GetAttribute("inputs:intensity").Set(float(rng.uniform(1000, 5000)))
    for prim in found["DomeLight"]:
        prim.GetAttribute("inputs:intensity").Set(float(rng.uniform(200, 1500)))
    # Camera on a pole 6-12 m high, 15-25 m from the centre, looking at it.
    ang = rng.uniform(0, 2 * math.pi)
    dist, h = rng.uniform(15, 25), rng.uniform(6, 12)
    eye = (dist * math.cos(ang), dist * math.sin(ang), h)
    for prim in found["Camera"]:
        if not str(prim.GetPath()).startswith("/Replicator"):
            continue  # skip the viewport's own cameras
        _set_matrix(_top_xform(prim), _look_at(eye, (rng.uniform(-3, 3), rng.uniform(-3, 3), 0)))
        _set_matrix(prim, Gf.Matrix4d(1.0))


def draw_boxes():
    """Draw tight 2D boxes on each RGB frame -> annotated_XXXX.png."""
    from PIL import Image, ImageDraw

    colors = {"car": (255, 60, 60), "person": (60, 200, 255)}
    counts = {}
    hashes = set()
    n_imgs = 0
    for rgb_path in sorted(glob.glob(os.path.join(OUT_DIR, "rgb_*.png"))):
        idx = os.path.basename(rgb_path)[len("rgb_"):-len(".png")]
        box_path = os.path.join(OUT_DIR, f"bounding_box_2d_tight_{idx}.npy")
        lab_path = os.path.join(OUT_DIR, f"bounding_box_2d_tight_labels_{idx}.json")
        if not (os.path.exists(box_path) and os.path.exists(lab_path)):
            continue
        boxes = np.load(box_path)
        with open(lab_path, encoding="utf-8") as f:
            id2label = {int(k): v.get("class", str(v)) for k, v in json.load(f).items()}
        img = Image.open(rgb_path).convert("RGB")
        d = ImageDraw.Draw(img)
        for b in boxes:
            name = id2label.get(int(b["semanticId"]), "?")
            if name not in colors:
                continue
            counts[name] = counts.get(name, 0) + 1
            box = (int(b["x_min"]), int(b["y_min"]), int(b["x_max"]), int(b["y_max"]))
            d.rectangle(box, outline=colors[name], width=2)
            d.text((box[0] + 2, max(0, box[1] - 12)), name, fill=colors[name])
        img.save(os.path.join(OUT_DIR, f"annotated_{idx}.png"))
        n_imgs += 1
        # Hash the box layout, not the pixels: render noise alone would make
        # every frame "unique" even when nothing moved.
        hashes.add(hashlib.md5(boxes.tobytes()).hexdigest())
    counts["unique_box_layouts"] = len(hashes)
    return n_imgs, counts


async def main():
    t0 = time.perf_counter()
    await omni.usd.get_context().new_stage_async()
    await omni.kit.app.get_app().next_update_async()
    os.makedirs(OUT_DIR, exist_ok=True)
    rep.orchestrator.set_capture_on_play(False)
    carb.settings.get_settings().set("/rtx/post/dlss/execMode", 2)  # DLSS Quality, as in the 6.2 sample

    build_scene()
    await omni.kit.app.get_app().next_update_async()
    stage = omni.usd.get_context().get_stage()
    found = collect_prims(stage)
    _log("prims: " + ", ".join(f"{k}={len(v)}" for k, v in found.items()))
    rng = random.Random(SEED)
    t_setup = time.perf_counter() - t0
    _log(f"scene built in {t_setup:.1f}s, rendering {NUM_FRAMES} frames")

    t1 = time.perf_counter()
    for i in range(NUM_FRAMES):
        randomize(found, rng)
        if i == 0:
            cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            wb = []
            for k in ("Cube", "Cylinder"):
                for p in found[k]:
                    r = cache.ComputeWorldBound(p).ComputeAlignedRange()
                    wb.append({"path": str(p.GetPath()), "min": list(r.GetMin()), "max": list(r.GetMax())})
            with open(os.path.join(OUT_DIR, "debug_world_bounds_f0.json"), "w", encoding="utf-8") as f:
                json.dump(wb, f, indent=1)
        await rep.orchestrator.step_async(rt_subframes=RT_SUBFRAMES)
        if (i + 1) % 10 == 0:
            _log(f"frame {i + 1}/{NUM_FRAMES}")
    await rep.orchestrator.wait_until_complete_async()
    t_render = time.perf_counter() - t1

    try:
        n_imgs, counts = draw_boxes()
    except Exception as e:  # keep the stats even if drawing fails
        _log(f"draw_boxes failed: {e!r}")
        n_imgs, counts = 0, {"error": repr(e)}

    stats = {
        "isaac_sim_app": omni.kit.app.get_app().get_app_version(),
        "frames": NUM_FRAMES,
        "resolution": list(RES),
        "rt_subframes": RT_SUBFRAMES,
        "seed": SEED,
        "setup_s": round(t_setup, 2),
        "render_and_write_s": round(t_render, 2),
        "s_per_frame": round(t_render / NUM_FRAMES, 3),
        "annotated_images": n_imgs,
        "boxes_by_class": counts,
        "output_dir": OUT_DIR,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    _log("DONE " + json.dumps(stats, ensure_ascii=False))


asyncio.ensure_future(main())
