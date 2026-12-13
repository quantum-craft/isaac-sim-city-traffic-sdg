"""Scale test of the vehicle assets: how loading time, frame rate and GPU memory change with the number
of cars, with instancing and with the level of detail.

The test scene is as simple as possible on purpose: a ground plane, a sun, one camera that sees every
car, and N parked cars on a grid. No physics and no traffic logic, so the numbers are about USD
composition and rendering only. Every case is written to a .usda file, opened from disk like any stage,
and measured once the renderer has finished loading. The viewport is set to 4K for the test and
restored afterwards. Anti-aliasing is DLSS in its performance mode, the default: the picture is
rendered at 1920 x 1080 and upscaled to 4K (see ANTIALIASING below).

Run in Window > Script Editor (Isaac Sim 6.2), with your clone's path:
    import runpy; runpy.run_path(r'C:\\path\\to\\isaac-sim-city-traffic-sdg\\city\\tools\\bench_assets.py')
It takes several minutes and takes over the stage. Results: <repo>/output/bench_assets/results.json

Optional carb settings: /citytraffic/benchCounts ("160,800,2000") and /citytraffic/benchCases (comma
separated case names, see CASES below).
"""
import asyncio
import json
import os
import subprocess
import time

import carb
import omni.kit.app
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
SEDAN = f"{REPO}/assets/vehicles/sedan_model3/sedan_model3.usda"   # 12.6k triangles, textured
VAN = f"{REPO}/assets/vehicles/van_sprinter/van_sprinter.usda"       # 145k triangles, untextured
OUT = f"{REPO}/output/bench_assets"
PAINTS = ["white", "black", "silver", "red", "blue", "grey", "yellow"]
PALETTE = [(0.92, 0.92, 0.92), (0.08, 0.08, 0.09), (0.6, 0.62, 0.65), (0.7, 0.08, 0.08),
           (0.1, 0.2, 0.55), (0.35, 0.35, 0.38), (0.95, 0.75, 0.05)]
CASES = {  # name: (asset or None for the boxes, LOD variant, instanceable, largest car count, load payloads)
    "boxes": (None, None, False, 10 ** 9, True),
    "sedan_instanced_high": (SEDAN, "high", True, 10 ** 9, True),
    "sedan_instanced_mid": (SEDAN, "mid", True, 10 ** 9, True),
    "sedan_instanced_low": (SEDAN, "low", True, 10 ** 9, True),
    "van_instanced_high": (VAN, "high", True, 10 ** 9, True),
    "van_instanced_mid": (VAN, "mid", True, 10 ** 9, True),
    "van_instanced_low": (VAN, "low", True, 10 ** 9, True),
    # every car its own copy of the geometry: what instancing saves. Limited, or the GPU runs out of memory.
    "sedan_unique_high": (SEDAN, "high", False, 2000, True),
    "van_unique_high": (VAN, "high", False, 160, True),
    # the same stages opened without their payloads: what deferring the geometry saves when opening
    "sedan_unique_high_unloaded": (SEDAN, "high", False, 2000, False),
    "van_unique_high_unloaded": (VAN, "high", False, 160, False),
}
SETTLE_FRAMES = 90      # frames without pending loads before measuring
MEASURE_FRAMES = 300    # rendered viewport frames timed for the frame rate
# Kit's main loop tops out near 300 frames per second on this machine whatever is drawn. The test
# renders to a 4K viewport so that the GPU is the limit and the cases can be told apart.
RESOLUTION = (3840, 2160)
# /rtx/post/aa/op: 3 = DLSS (performance mode: rendered at half the width and height, upscaled),
# 4 = DLAA (rendered at the full resolution; about a third of the frame rate: an empty stage goes
# from 110 to 38 frames per second). Opening a stage resets this setting to 3, so it is applied
# after each stage has opened. The results in results/assets/ were taken with 3: the first version
# of this script set 4 once at the start, every stage it opened set it back, and the README called
# the result "DLAA" until that was noticed (13 Dec 2026).
ANTIALIASING = 3
SNAPSHOT_AT = 2000      # a viewport image is saved for the cases with this many cars


def _knob(name, default):
    v = carb.settings.get_settings().get("/citytraffic/" + name)
    return default if v is None or v == "" else v


def write_stage(path, n, asset, lod, instanceable):
    """N cars on a grid, 9 m x 3.4 m apart, and a camera that frames the whole grid."""
    if os.path.exists(path):
        os.remove(path)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    cols = max(1, int(round((n * 3.4 / 9.0) ** 0.5)))        # roughly square footprint
    rows = (n + cols - 1) // cols
    w, d = cols * 9.0, rows * 3.4
    ground = UsdGeom.Cube.Define(stage, "/World/ground")
    ground.CreateSizeAttr(1.0)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.5))
    ground.AddScaleOp().Set(Gf.Vec3f(w + 60, d + 60, 1.0))
    ground.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.18, 0.18, 0.2)]))
    UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(3500.0)
    sun.CreateAngleAttr(1.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(35, 20, 0))
    for k in range(n):
        x = (k % cols - (cols - 1) / 2) * 9.0
        y = (k // cols - (rows - 1) / 2) * 3.4
        car = UsdGeom.Xform.Define(stage, f"/World/Cars/car_{k:04d}")
        car.AddTranslateOp().Set(Gf.Vec3d(x, y, 0))
        p = car.GetPrim()
        if asset:
            model = stage.DefinePrim(f"{p.GetPath()}/model", "Xform")
            model.GetReferences().AddReference(asset)
            model.GetVariantSets().GetVariantSet("paint").SetVariantSelection(PAINTS[k % len(PAINTS)])
            model.GetVariantSets().GetVariantSet("LOD").SetVariantSelection(lod)
            model.SetInstanceable(instanceable)
        else:  # the primitives the city used before: 2 cubes + 4 cylinders
            col = PALETTE[k % len(PALETTE)]
            for name, c, s, shade in (("body", (0, 0, 0.6), (4.4, 1.8, 1.0), 1.0), ("cabin", (-0.3, 0, 1.4), (2.4, 1.6, 0.6), 0.6)):
                b = UsdGeom.Cube.Define(stage, f"{p.GetPath()}/{name}")
                b.CreateSizeAttr(1.0)
                b.AddTranslateOp().Set(Gf.Vec3d(*c))
                b.AddScaleOp().Set(Gf.Vec3f(*s))
                b.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*[v * shade for v in col])]))
            for i, (wx, wy) in enumerate([(1.4, 0.95), (1.4, -0.95), (-1.4, 0.95), (-1.4, -0.95)]):
                cyl = UsdGeom.Cylinder.Define(stage, f"{p.GetPath()}/wheel_{i}")
                cyl.CreateRadiusAttr(0.34)
                cyl.CreateHeightAttr(0.25)
                cyl.CreateAxisAttr("Y")
                cyl.AddTranslateOp().Set(Gf.Vec3d(wx, wy, 0.34))
                cyl.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.05, 0.05)]))
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * 9 / 16)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 5000.0))
    reach = max(w, d * 1.6)
    eye, target = Gf.Vec3d(-0.25 * reach, -0.62 * reach - 10, 0.42 * reach + 6), Gf.Vec3d(0, -0.04 * reach, 0)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    stage.GetRootLayer().Save()
    return os.path.getsize(path)


def gpu_memory_mb():
    """(Kit's own figure, the whole GPU as nvidia-smi reports it) in MB; None where unavailable."""
    kit = smi = None
    try:
        import omni.hydra.engine.stats as stats

        info = stats.get_device_info()
        kit = round(sum(d.get("usage", 0) for d in info) / 2 ** 20, 1)
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=0x08000000)
        smi = float(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return kit, smi


def process_memory_mb():
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 2 ** 20, 1)
    except Exception:
        return None


async def frames(n):
    app = omni.kit.app.get_app()
    for _ in range(n):
        await app.next_update_async()


async def wait_loaded(ctx, timeout=900.0):
    """Wait until nothing has been loading for SETTLE_FRAMES consecutive frames.
    Returns the seconds until the last load finished (the quiet frames after it are not counted)."""
    app, t0, quiet, last_busy = omni.kit.app.get_app(), time.perf_counter(), 0, time.perf_counter()
    while quiet < SETTLE_FRAMES and time.perf_counter() - t0 < timeout:
        await app.next_update_async()
        _, loaded, total = ctx.get_stage_loading_status()
        if total - loaded > 0:
            quiet, last_busy = 0, time.perf_counter()
        else:
            quiet += 1
    return last_busy - t0


async def measure_fps(viewport, n):
    """Frames per second of the viewport itself: time for n rendered frames."""
    t0 = time.perf_counter()
    await viewport.wait_for_rendered_frames(n)
    dt = time.perf_counter() - t0
    return n / dt, 1000.0 * dt / n


async def settle_memory(seconds=10.0):
    """After a stage is closed the GPU memory is released over the next frames: wait until it stops moving."""
    app, t0, last, steady = omni.kit.app.get_app(), time.perf_counter(), None, 0
    while time.perf_counter() - t0 < seconds and steady < 4:
        for _ in range(15):
            await app.next_update_async()
        now = gpu_memory_mb()[0]
        steady = steady + 1 if last is not None and now is not None and abs(now - last) < 8 else 0
        last = now


async def run_case(ctx, viewport, name, n, asset, lod, instanceable, load, empty):
    path = f"{OUT}/bench_{name}_{n}.usda"
    size = write_stage(path, n, asset, lod, instanceable)
    await ctx.new_stage_async()
    await settle_memory()
    ram_before = process_memory_mb()
    t0 = time.perf_counter()
    load_set = omni.usd.UsdContextInitialLoadSet.LOAD_ALL if load else omni.usd.UsdContextInitialLoadSet.LOAD_NONE
    await ctx.open_stage_async(path, load_set)
    t_open = time.perf_counter() - t0
    viewport.camera_path = "/World/Camera"
    carb.settings.get_settings().set("/rtx/post/aa/op", ANTIALIASING)   # the stage that just opened reset it
    t_ready = t_open + await wait_loaded(ctx)
    await viewport.wait_for_rendered_frames(60)
    t_first = time.perf_counter() - t0          # everything composed, uploaded and 60 frames drawn
    fps, ms = await measure_fps(viewport, MEASURE_FRAMES)
    await settle_memory(4.0)
    kit, smi = gpu_memory_mb()
    if n == SNAPSHOT_AT:
        from omni.kit.viewport.utility import capture_viewport_to_file

        capture_viewport_to_file(viewport, f"{OUT}/bench_{name}_{n}.png")
        await frames(10)
    stage = ctx.get_stage()
    drawn = tris = 0
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Gprim):
            drawn += 1
        if p.IsA(UsdGeom.Mesh):
            counts = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
            tris += sum(c - 2 for c in counts) if counts else 0
    row = {
        "case": name, "cars": n, "lod": lod, "instanceable": instanceable, "payloads_loaded": load,
        "stage_file_kb": round(size / 1e3, 1), "open_s": round(t_open, 2), "ready_s": round(t_ready, 2),
        "first_frames_s": round(t_first, 2), "fps": round(fps, 1), "frame_ms": round(ms, 2),
        "prototypes": len(stage.GetPrototypes()), "drawn_prims": drawn, "triangles": tris,
        "gpu_mb": kit, "gpu_mb_over_empty": None if kit is None or empty[0] is None else round(kit - empty[0], 1),
        "gpu_mb_smi": smi, "gpu_mb_smi_over_empty": None if smi is None or empty[1] is None else round(smi - empty[1], 1),
        "ram_mb": process_memory_mb(), "ram_mb_before": ram_before,
    }
    carb.log_warn("[bench] " + json.dumps(row))
    return row


async def main():
    from omni.kit.viewport.utility import get_active_viewport

    os.makedirs(OUT, exist_ok=True)
    ctx, viewport, settings = omni.usd.get_context(), get_active_viewport(), carb.settings.get_settings()
    counts = [int(c) for c in str(_knob("benchCounts", "160,800,2000")).split(",")]
    cases = [c for c in str(_knob("benchCases", ",".join(CASES))).split(",") if c in CASES]
    saved = {k: settings.get(k) for k in ("/app/runLoops/main/rateLimitEnabled", "/app/vsync", "/rtx/post/aa/op")}
    resolution = tuple(viewport.resolution)
    settings.set("/app/runLoops/main/rateLimitEnabled", False)   # measure the renderer, not the frame cap
    settings.set("/app/vsync", False)
    viewport.resolution = RESOLUTION
    rows, done = [], f"{OUT}/results.json"
    await ctx.new_stage_async()
    settings.set("/rtx/post/aa/op", ANTIALIASING)                # after the new stage: it resets the setting
    await settle_memory(15.0)
    await viewport.wait_for_rendered_frames(120)
    empty = gpu_memory_mb()                                      # an empty stage at this resolution
    empty_fps = (await measure_fps(viewport, MEASURE_FRAMES))[0]
    try:
        for name, n in [(c, n) for c in cases for n in counts]:    # case by case, small to large
            asset, lod, inst, most, load = CASES[name]
            if n > most:
                continue
            try:
                rows.append(await run_case(ctx, viewport, name, n, asset, lod, inst, load, empty))
            except Exception as e:  # keep going: one failed case must not lose the others
                rows.append({"case": name, "cars": n, "error": repr(e)})
                carb.log_error(f"[bench] {name} {n}: {e!r}")
            with open(done + ".partial", "w", encoding="utf-8") as fh:
                json.dump(rows, fh, indent=1)
    finally:
        for k, v in saved.items():
            settings.set(k, v)
        viewport.resolution = resolution
        await ctx.new_stage_async()
    with open(done, "w", encoding="utf-8") as fh:
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "resolution": list(RESOLUTION), "anti_aliasing": {3: "DLSS (performance mode)", 4: "DLAA"}.get(ANTIALIASING, str(ANTIALIASING)),
                   "renderer": str(settings.get("/rtx/rendermode")), "empty_stage": {"gpu_mb": empty[0], "gpu_mb_smi": empty[1],
                   "fps": round(empty_fps, 1)}, "rows": rows}, fh, indent=1)
    carb.log_warn(f"[bench] done: {len(rows)} cases -> {done}")


asyncio.ensure_future(main())
