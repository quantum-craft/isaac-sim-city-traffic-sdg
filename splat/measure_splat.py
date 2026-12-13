"""Measure what a 3D Gaussian splat capture costs and what it can and cannot do next to mesh assets.

Builds the stage of build_splat_scene.py once and writes <repo>/output/splat/measure.json plus a few
images. The variants are made by deactivating prims in that one stage (the mesh car, the capture,
the collider of the captured car). One stage and one load of the capture for the measurements, on
purpose: every further stage change or reload is another chance for the renderer fault described
in build_splat_scene.py. Run it in a fresh Isaac Sim session.

  1. cost      frame rate and GPU memory of: nothing, the mesh car alone, both, the capture alone,
               each at 1280 x 720 and at 3840 x 2160 with DLSS and with DLAA (frame cap off),
               and how long the capture takes to appear.
  2. labels    Replicator annotators on a camera that sees the mesh car partly behind the captured
               car: does the capture show up in depth, in semantic segmentation, and does it hide
               the mesh car in the labels the way it hides it in the picture?
  3. depth     is the depth image over the capture consistent with its geometry? Depth pixels are
               turned back into 3D points and their distance to the nearest Gaussian is measured.
  4. physics   the capture has no surfaces. With the collider proxies: a car dropped from 0.5 m
               must come to rest on the ground, and a car sliding at the captured car must stop at
               it. Without the proxy the same car goes straight through.

Run in Isaac Sim (Window > Script Editor), on a stopped timeline:

    import runpy; runpy.run_path(r'<repo>/splat/measure_splat.py')

It takes about four minutes, takes over the stage and leaves the full scene built at the end.
"""
import asyncio
import json
import os
import subprocess
import time
import traceback

import carb
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "output", "splat")
BUILD = os.path.join(HERE, "build_splat_scene.py")
GAUSSIANS = "/World/Capture/splat/gaussians/NuRec/track_00000_background/background_gaussians"
# Frame rates are taken in three modes. /rtx/post/aa/op: 3 = DLSS (the default; in its performance
# mode the picture is rendered at half the width and height and upscaled), 4 = DLAA (rendered at
# the full resolution). The mode is set after the stage exists: opening a stage resets it to DLSS.
MODES = [("1280x720 DLSS", (1280, 720), 3), ("3840x2160 DLSS", (3840, 2160), 3), ("3840x2160 DLAA", (3840, 2160), 4)]
LABEL_RES = (1280, 720)     # for the annotators
LABEL_CAMERA = "/World/Cameras/behind_capture"
SETTLE_FRAMES = 90
MEASURE_FRAMES = 150
CAPTURE, SEDAN, CAR_PROXY = "/World/Capture", "/World/Sim/sedan", "/World/Proxy/captured_car"


def gpu_memory_mb():
    """(Kit's own figure, the whole GPU as nvidia-smi reports it) in MB; None where unavailable."""
    kit = smi = None
    try:
        import omni.hydra.engine.stats as stats

        kit = round(sum(d.get("usage", 0) for d in stats.get_device_info()) / 2 ** 20, 1)
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=0x08000000)
        smi = float(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return kit, smi


async def frames(n):
    app = omni.kit.app.get_app()
    for _ in range(n):
        await app.next_update_async()


async def wait_loaded(ctx, timeout=600.0):
    app, t0, quiet, last_busy = omni.kit.app.get_app(), time.perf_counter(), 0, time.perf_counter()
    while quiet < SETTLE_FRAMES and time.perf_counter() - t0 < timeout:
        await app.next_update_async()
        _, loaded, total = ctx.get_stage_loading_status()
        if total - loaded > 0:
            quiet, last_busy = 0, time.perf_counter()
        else:
            quiet += 1
    return last_busy - t0


async def settle_memory(seconds=10.0):
    t0, last, steady = time.perf_counter(), None, 0
    while time.perf_counter() - t0 < seconds and steady < 4:
        await frames(15)
        now = gpu_memory_mb()[0]
        steady = steady + 1 if last is not None and now is not None and abs(now - last) < 8 else 0
        last = now


async def build():
    """Build the stage of build_splat_scene.py; returns (stage, module, info)."""
    import runpy

    module = runpy.run_path(BUILD, init_globals={"_SPLAT_NO_AUTORUN": True})
    stage, info = await module["build_async"]()
    return stage, module, info


async def reload_capture(stage, module):
    """Activate the capture again, wait until it is drawn, check the colours (at most three loads)."""
    for attempt in range(1, 4):
        drawn = module["CaptureDrawn"]()
        stage.GetPrimAtPath(CAPTURE).SetActive(True)
        await drawn.wait()
        error = await module["render_error"]()
        if error is None or error < module["MAX_RENDER_ERROR"]:
            return error
        carb.log_warn(f"[splat] capture drawn with broken colours (error {error:.1f}, load {attempt}): loading it again")
        stage.GetPrimAtPath(CAPTURE).SetActive(False)
        await frames(120)
    return error


# ---- 1. cost ------------------------------------------------------------------------------------
def gpu_free_mb():
    try:
        import omni.hydra.engine.stats as stats

        return round(sum(d.get("budget", 0) - d.get("usage", 0) for d in stats.get_device_info()) / 2 ** 20, 1)
    except Exception:
        return None


async def timed(viewport):
    await frames(SETTLE_FRAMES)
    await viewport.wait_for_rendered_frames(30)
    t1 = time.perf_counter()
    await viewport.wait_for_rendered_frames(MEASURE_FRAMES)
    dt = time.perf_counter() - t1
    await settle_memory(3.0)
    kit, smi = gpu_memory_mb()
    return {"fps": round(MEASURE_FRAMES / dt, 1), "frame_ms": round(1000 * dt / MEASURE_FRAMES, 2),
            "gpu_mb": kit, "gpu_mb_smi": smi, "gpu_free_mb": gpu_free_mb()}


async def cost_pass(stage, viewport, settings, modes, with_sedan, without_sedan, table):
    """For each mode: time the stage as it is (-> table[with_sedan]) and with the mesh car off
    (-> table[without_sedan]). The capture is never touched here."""
    viewport.camera_path = "/World/Cameras/pair"
    for label, resolution, antialiasing in modes:
        viewport.resolution = resolution
        settings.set("/rtx/post/aa/op", antialiasing)   # after the stage exists: a new stage resets it to DLSS
        table.setdefault(with_sedan, {})[label] = await timed(viewport)
        stage.GetPrimAtPath(SEDAN).SetActive(False)
        table.setdefault(without_sedan, {})[label] = await timed(viewport)
        stage.GetPrimAtPath(SEDAN).SetActive(True)
        carb.log_warn(f"[splat] {label}: " + json.dumps({k: table[k][label]["fps"] for k in (with_sedan, without_sedan)}))


async def cost_and_labels(ctx, viewport, settings, result):
    """Parts 1 to 3 on one stage, with one load of the capture.

    Order: with the capture, the modes from cheap to expensive; then the capture is unloaded and
    the same modes are walked back down without it. Each change of resolution or anti-aliasing
    leaves GPU memory behind for a while, and the capture at 4K with DLAA needs about 10 GB of
    the 16: walking up once with the capture and down once without it keeps clear of the limit.
    """
    saved = {k: settings.get(k) for k in ("/app/runLoops/main/rateLimitEnabled", "/app/vsync", "/rtx/post/aa/op")}
    resolution = tuple(viewport.resolution)
    stage, module, info = await build()
    await wait_loaded(ctx)
    result["build"] = info
    if info["render_error"] is not None and info["render_error"] >= module["MAX_RENDER_ERROR"]:
        raise RuntimeError("the capture is drawn with broken colours: restart Isaac Sim")
    full = await annotate(LABEL_CAMERA)                    # labels with the capture in front of the mesh car
    g = stage.GetPrimAtPath(GAUSSIANS)                     # the Gaussians, read now: the capture is unloaded later
    world = np.array(UsdGeom.Xformable(g).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    cloud = (np.array(g.GetAttribute("positions").Get(), np.float64) @ world[:3, :3] + world[3, :3],
             np.array(g.GetAttribute("opacities").Get()))
    result["gaussians"] = int(len(cloud[0]))
    table = {}
    try:
        settings.set("/app/runLoops/main/rateLimitEnabled", False)   # measure the renderer, not the frame cap
        settings.set("/app/vsync", False)
        await cost_pass(stage, viewport, settings, MODES, "capture_and_mesh_car", "capture_only", table)
        from omni.kit.viewport.utility import capture_viewport_to_file

        capture_viewport_to_file(viewport, os.path.join(OUT, "cost_capture_and_mesh_car.png"))
        await frames(30)
        stage.GetPrimAtPath(CAPTURE).SetActive(False)      # unload the capture; it is not needed again
        await settle_memory(15.0)
        await cost_pass(stage, viewport, settings, MODES[::-1], "mesh_car_only", "empty", table)
    finally:
        viewport.resolution = resolution
        for k, v in saved.items():
            if v is not None:
                settings.set(k, v)
    await frames(120)
    ref = await annotate(LABEL_CAMERA)                     # reference labels: the mesh car with nothing in front
    result["cost"] = {"renderer": str(settings.get("/rtx/rendermode")), "frames_timed": MEASURE_FRAMES,
                      "modes": [m[0] for m in MODES], "capture_drawn_s": info["drawn_s"], "cases": table}
    labels = {"camera": LABEL_CAMERA, "resolution": list(LABEL_RES)}
    labels.update(compare_labels(stage, ref, full, cloud))
    result["labels"] = labels
    return stage, module


# ---- 2. + 3. labels and depth -------------------------------------------------------------------
async def annotate(camera_path):
    import omni.replicator.core as rep

    rp = rep.create.render_product(camera_path, LABEL_RES)
    anns = {
        "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
        "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
        "seg": rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False}),
        "box": rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight"),
    }
    try:
        for a in anns.values():
            a.attach([rp])
        # render without touching the timeline (step_async with defaults would press Play)
        await asyncio.wait_for(rep.orchestrator.step_async(rt_subframes=8, delta_time=0.0, pause_timeline=False), timeout=120)
        out = {k: a.get_data() for k, a in anns.items()}
    finally:
        for a in anns.values():       # detach before destroying, or the graph is broken for the session
            try:
                a.detach()
            except Exception:
                pass
        rp.destroy()
    return out


def class_pixels(seg):
    data = np.asarray(seg["data"])
    out = {}
    for k, v in seg["info"]["idToLabels"].items():
        out[str(v.get("class", v))] = int((data == int(k)).sum())
    return out


def car_box(box):
    labels = box["info"]["idToLabels"]
    for row in np.asarray(box["data"]):
        if "car" in str(labels.get(str(int(row["semanticId"])), labels.get(int(row["semanticId"]), ""))):
            return [int(row["x_min"]), int(row["y_min"]), int(row["x_max"]), int(row["y_max"])]
    return None


def project(stage, camera_path, points):
    """World points -> (pixel u, pixel v, depth along the optical axis) for a perspective USD camera."""
    cam = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
    view = np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
    pc = points @ view[:3, :3] + view[3, :3]
    depth = -pc[:, 2]
    f = cam.GetFocalLengthAttr().Get()
    sx = 2.0 * f / cam.GetHorizontalApertureAttr().Get()
    w, h = LABEL_RES
    safe = np.where(depth > 1e-6, depth, 1.0)
    u = (pc[:, 0] / safe * sx * 0.5 + 0.5) * w
    v = (0.5 - pc[:, 1] / safe * sx * 0.5 * w / h) * h
    return u, v, depth


def save_png(path, array):
    import cv2

    cv2.imwrite(path, array[..., ::-1] if array.ndim == 3 else array)


def compare_labels(stage, ref, full, cloud):
    """ref: annotators with the mesh car alone; full: with the capture. Same camera.
    cloud: (world positions, opacities) of the Gaussians."""
    cam = LABEL_CAMERA
    out = {"mesh_car_alone": {"class_pixels": class_pixels(ref["seg"]), "car_box": car_box(ref["box"])}}
    ref_car = np.asarray(ref["seg"]["data"]) == next(
        (int(k) for k, v in ref["seg"]["info"]["idToLabels"].items() if "car" in str(v.get("class", ""))), -1)
    ref_depth = np.asarray(ref["depth"])
    seg = np.asarray(full["seg"]["data"])
    depth = np.asarray(full["depth"])
    car_id = next((int(k) for k, v in full["seg"]["info"]["idToLabels"].items() if "car" in str(v.get("class", ""))), -1)
    car = seg == car_id
    out["with_capture"] = {"class_pixels": class_pixels(full["seg"]), "car_box": car_box(full["box"])}
    # where the mesh car is alone it is at depth d0; with the capture in front the depth image is nearer
    hidden = ref_car & np.isfinite(depth) & (depth < ref_depth - 0.3)
    out["mesh_car_pixels_alone"] = int(ref_car.sum())
    out["of_those_hidden_by_capture_in_depth"] = int(hidden.sum())
    out["of_those_hidden_still_labelled_car"] = int((hidden & car).sum())
    out["depth_finite_fraction"] = round(float(np.isfinite(depth).mean()), 4)
    # images
    rgb = np.asarray(full["rgb"])[..., :3].copy()
    save_png(os.path.join(OUT, "labels_rgb.png"), rgb)
    shown = rgb.copy()
    shown[car] = (0.4 * shown[car] + 0.6 * np.array([255, 40, 40])).astype(np.uint8)
    shown[hidden & ~car] = (0.4 * shown[hidden & ~car] + 0.6 * np.array([40, 255, 40])).astype(np.uint8)
    save_png(os.path.join(OUT, "labels_car_mask.png"), shown)
    d = np.where(np.isfinite(depth), depth, 0.0)
    save_png(os.path.join(OUT, "labels_depth.png"), (255 * (1.0 - np.clip(d / 25.0, 0, 1)) * np.isfinite(depth)).astype(np.uint8))

    # 3. is the depth image consistent with the capture's geometry? Pixels of the depth image are
    # turned back into 3D points; each should lie on the cloud of Gaussian centres.
    pos, op = cloud
    w, h = LABEL_RES
    camera = UsdGeom.Camera(stage.GetPrimAtPath(cam))
    c2w = np.array(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    sx = 2.0 * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    rng = np.random.default_rng(0)
    vv, uu = np.nonzero(np.isfinite(depth) & (depth < 12.0) & ~car)
    pick = rng.choice(len(vv), size=min(4000, len(vv)), replace=False)
    vv, uu = vv[pick], uu[pick]
    z = depth[vv, uu]
    xc = ((uu + 0.5) / w * 2.0 - 1.0) / sx * z
    yc = (1.0 - (vv + 0.5) / h * 2.0) / (sx * w / h) * z
    pts = np.stack([xc, yc, -z], 1) @ c2w[:3, :3] + c2w[3, :3]
    cloud = pos[op > 0.3]
    cloud = cloud[np.linalg.norm(cloud - c2w[3, :3], axis=1) < 14.0]
    try:
        from scipy.spatial import cKDTree

        dist = cKDTree(cloud).query(pts)[0]
    except ImportError:
        dist = np.concatenate([np.sqrt(((cloud[None, :, :] - pts[i:i + 50, None, :]) ** 2).sum(2)).min(1)
                               for i in range(0, len(pts), 50)])
    u, v, zc = project(stage, cam, pts)             # self-test of the camera maths: must return the pixels
    out["depth_check"] = {
        "pixels_sampled": int(len(pts)), "gaussians_compared": int(len(cloud)),
        "distance_to_nearest_gaussian_m_median": round(float(np.median(dist)), 3),
        "distance_to_nearest_gaussian_m_p90": round(float(np.percentile(dist, 90)), 3),
        "within_5cm_pct": round(float(100 * (dist < 0.05).mean()), 1),
        "within_10cm_pct": round(float(100 * (dist < 0.10).mean()), 1),
        "reprojection_error_px_max": round(float(np.max(np.hypot(u - (uu + 0.5), v - (vv + 0.5)))), 3),
    }
    return out


# ---- 4. physics ---------------------------------------------------------------------------------
async def simulate(stage, seconds, position=None, velocity=(0.0, 0.0, 0.0), car_proxy=True):
    """Play for `seconds` with the mesh car at `position` and `velocity`; returns its track.
    Stop puts the stage back as authored, the edits made here are undone afterwards."""
    prim = stage.GetPrimAtPath(SEDAN)
    translate = prim.GetAttribute("xformOp:translate")
    speed = UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr()
    old = (translate.Get(), speed.Get())
    if position is not None:
        translate.Set(Gf.Vec3d(*position))
    speed.Set(Gf.Vec3f(*velocity))
    stage.GetPrimAtPath(CAR_PROXY).SetActive(car_proxy)
    await frames(30)
    timeline = omni.timeline.get_timeline_interface()
    track = []
    timeline.play()
    try:
        t0 = time.perf_counter()
        while timeline.get_current_time() < seconds and time.perf_counter() - t0 < 60:
            await omni.kit.app.get_app().next_update_async()
            p = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            track.append((round(timeline.get_current_time(), 3), round(p[0], 3), round(p[1], 3), round(p[2], 3)))
    finally:
        timeline.stop()
        await frames(10)
        translate.Set(old[0])
        speed.Set(old[1])
        stage.GetPrimAtPath(CAR_PROXY).SetActive(True)
        await frames(10)
    return track


async def physics(stage):
    out = {}
    home = stage.GetPrimAtPath(SEDAN).GetAttribute("xformOp:translate").Get()
    drop = await simulate(stage, 2.0, position=(home[0], home[1], 0.5))
    out["drop_from_0.5m"] = {"start_z": 0.5, "rest_z": drop[-1][3], "lowest_z": min(r[3] for r in drop)}
    # slide sideways at the captured car: 6 m/s from y = 4.0 (its near side is at about y = 0.9)
    hit = await simulate(stage, 3.0, position=(0.0, 4.0, 0.0), velocity=(0.0, -6.0, 0.0))
    out["slide_at_captured_car_with_proxy"] = {"start_y": 4.0, "rest_y": hit[-1][2], "lowest_y": min(r[2] for r in hit)}
    miss = await simulate(stage, 3.0, position=(0.0, 4.0, 0.0), velocity=(0.0, -6.0, 0.0), car_proxy=False)
    out["slide_at_captured_car_without_proxy"] = {"start_y": 4.0, "rest_y": miss[-1][2], "lowest_y": min(r[2] for r in miss)}
    return out


async def main():
    from omni.kit.viewport.utility import get_active_viewport

    os.makedirs(OUT, exist_ok=True)
    ctx, viewport, settings = omni.usd.get_context(), get_active_viewport(), carb.settings.get_settings()
    if omni.timeline.get_timeline_interface().is_playing():
        carb.log_error("[splat] stop the timeline first")
        return
    result = {"isaac_sim": str(settings.get("/app/version")), "date": time.strftime("%Y-%m-%d %H:%M")}
    path = os.path.join(OUT, "measure.json")

    def save():
        with open(path, "w") as f:
            json.dump(result, f, indent=1)

    try:
        stage, module = await cost_and_labels(ctx, viewport, settings, result)
        save()
        result["physics"] = await physics(stage)           # the capture is not needed: physics sees the proxies
        save()
        result["render_error_at_end"] = await reload_capture(stage, module)   # leave the full scene
    except Exception:
        result["error"] = traceback.format_exc()
        carb.log_error(f"[splat] measurement failed:\n{result['error']}")
    save()
    viewport.camera_path = "/World/Cameras/pair"
    carb.log_warn(f"[splat] measurements written to {path}")


asyncio.ensure_future(main())
