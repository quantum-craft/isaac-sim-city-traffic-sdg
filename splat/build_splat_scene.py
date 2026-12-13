"""Put a 3D Gaussian splat capture and the repository's mesh car in one USD stage.

The capture is NVIDIA's ParticleField sample (a parked car on a street, 1,000,000 Gaussians,
OpenUSD ParticleField3DGaussianSplat), read from the Isaac Sim asset library at run time.

What the stage contains, and why:

  /World/Capture          Xform carrying ONE transform: capture frame -> stage frame
                          (Z up, ground at z = 0, metres). Values from splat/alignment.json.
  /World/Capture/splat    reference to the .usdz. The stage root is a .usda and the capture is
                          referenced, so other assets can be added next to it.
      over .../Shader     one stronger opinion on the capture's material:
                          apply_inverse_tonemap = true, so the capture keeps its trained
                          colours under this stage's lights and exposure (see README).
  /World/Proxy            what the capture does not have: geometry for physics.
      ground              collider plane at z = 0        (purpose = guide: simulated, not drawn)
      captured_car        collider box around the real car (purpose = guide)
  /World/Sim/sedan        the mesh car from assets/, a rigid body with a box collider
  /World/Lights           sun + sky for the mesh car (the capture is emissive: it ignores them)
  /World/Cameras          fixed views near the capture path and an orthographic side view for measuring

Run in Isaac Sim (Window > Script Editor):

    import runpy; runpy.run_path(r'<repo>/splat/build_splat_scene.py')

The scene is there after about eight seconds: the script first opens an empty stage and lets the
renderer draw SETTLE_FRAMES frames before it references the capture, the capture itself (236 MB)
takes about five seconds to show up, and the picture is then compared with a small reference
(build_async below says why). The Console prints
    [splat] capture: drawn after 5.0 s, render check passed (error 1.0)
The first run also downloads the capture into Isaac Sim's cache.
Nothing here touches the city scene; this is a separate stage.
"""
import asyncio
import json
import os
import time

import carb
import omni.kit.app
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade


def _here(expect):
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "")))
    if not os.path.exists(os.path.join(here, expect)):
        raise RuntimeError(
            "Cannot locate the repository. Run this file with\n"
            "    import runpy; runpy.run_path(r'<path to this file>')\n"
            "in Window > Script Editor."
        )
    return here


def _knob(name, default):
    """Optional override from a carb setting (/splatscene/<name>), for experiments."""
    v = carb.settings.get_settings().get("/splatscene/" + name)
    return default if v is None or v == "" else type(default)(v)


HERE = _here("alignment.json")                                  # <repo>/splat
ASSETS = os.path.join(os.path.dirname(HERE), "assets").replace("\\", "/")
SEDAN_ASSET = "vehicles/sedan_model3/sedan_model3.usda"         # relative to <repo>/assets

# The capture is not in metres: its wheelbase measures 2.484 units in the orthographic side view,
# a 1963-66 Plymouth Valiant has 106 in = 2.692 m (see README). 2.692 / 2.484 = 1.084.
CAPTURE_SCALE = 1.084
INVERSE_TONEMAP = _knob("inverseTonemap", True)
WITH_SEDAN = _knob("sedan", True)
WITH_CAPTURE = _knob("capture", True)
SEDAN_POS = (-3.5, 4.9, 0.0)    # m, stage frame: on the road beside the captured car
SEDAN_YAW = 0.0                 # deg: same heading as the captured car
SEDAN_PAINT = "blue"
CAPTURED_CAR_BOX = ((0.05, -0.05, 0.70), (4.76, 1.84, 1.40))   # centre, size (m) of the real car's collider
SUN_FROM = (-30.0, 55.0, 60.0)   # the sun is in this direction, seen from the origin (as in the capture)


def look_at_matrix(eye, target):
    return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()


def camera(stage, path, eye, target, focal):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * 9 / 16)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2000.0))
    cam.AddTransformOp().Set(look_at_matrix(eye, target))
    return cam


def set_label(prim, label):
    """Semantic class label read by Replicator annotators."""
    try:
        from pxr import UsdSemantics

        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([label])
        return
    except Exception:
        pass
    import Semantics  # older Omniverse schema

    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(label)


def guide_box(stage, path, centre, size):
    """A collider that the renderer does not draw."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*centre))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def capture_matrix(alignment, scale):
    """Row-vector 4x4: capture coordinates -> stage coordinates (same as align_capture.matrix_rows)."""
    ex, ey, ez, o = (Gf.Vec3d(*alignment[k]) for k in ("forward", "left", "up", "origin"))
    m = Gf.Matrix4d(1.0)
    for i in range(3):
        m[i, 0], m[i, 1], m[i, 2] = ex[i] * scale, ey[i] * scale, ez[i] * scale
    m[3, 0], m[3, 1], m[3, 2] = -(o * ex) * scale, -(o * ey) * scale, -(o * ez) * scale
    return m


SETTLE_FRAMES = 120
DRAWN_TIMEOUT = 15.0     # s to wait for the Gaussians before giving up on the signal


class CaptureDrawn:
    """Tells when the Gaussians are on screen.

    The stage loading status does not cover them: it reports "done" while the 236 MB capture is
    still being read and uploaded, and for those seconds the viewport shows the scene without it.
    The renderer writes one line to the Kit log when the Gaussians are in ("Gaussian prim
    loaded"); this watches the log file for that line.
    """

    def __init__(self):
        self.path = carb.settings.get_settings().get("/log/file")
        try:
            self.offset = os.path.getsize(self.path)
        except (OSError, TypeError):
            self.path = None

    def seen(self):
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                return b"Gaussian prim loaded" in f.read()
        except (OSError, TypeError):
            return False

    async def wait(self):
        """Returns (seconds waited, whether the log line was seen)."""
        app, t0, seen = omni.kit.app.get_app(), time.perf_counter(), False
        while self.path and not seen and time.perf_counter() - t0 < DRAWN_TIMEOUT:
            for _ in range(5):
                await app.next_update_async()
            seen = self.seen()
        waited = time.perf_counter() - t0
        for _ in range(60 if seen else 600):     # frames for the first images (longer without the signal)
            await app.next_update_async()
        return waited, seen


CHECK_CAMERA = "/World/Cameras/behind_capture"
REFERENCE = "reference_view.png"     # 64 x 36 px picture of CHECK_CAMERA, known to be right
MAX_RENDER_ERROR = 30.0              # mean absolute difference, 0..255 (right: below 10, broken: above 50)
MAX_ATTEMPTS = 3


async def render_error(write_reference=False):
    """Compare what the viewport shows through CHECK_CAMERA with the reference picture.

    Returns the mean absolute difference (0..255), or None when it cannot be measured.
    """
    try:
        import cv2
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        viewport, app = get_active_viewport(), omni.kit.app.get_app()
        viewport.camera_path = CHECK_CAMERA
        await viewport.wait_for_rendered_frames(45)
        out = os.path.join(os.path.dirname(HERE), "output", "splat")
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, "check_view.png")
        if os.path.exists(path):
            os.remove(path)
        capture_viewport_to_file(viewport, path)
        image = None
        for _ in range(300):
            await app.next_update_async()
            image = cv2.imread(path) if os.path.exists(path) else None
            if image is not None:
                break
        if image is None:
            return None
        if abs(image.shape[1] / image.shape[0] - 16 / 9) > 0.03:
            carb.log_warn("[splat] render check skipped: the viewport is not 16:9, the reference picture is")
            return None
        small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
        if write_reference:
            cv2.imwrite(os.path.join(HERE, REFERENCE), small)
        reference = cv2.imread(os.path.join(HERE, REFERENCE))
        if reference is None:
            return None
        return float(abs(small.astype(float) - reference.astype(float)).mean())
    except Exception as e:
        carb.log_warn(f"[splat] render check skipped: {e!r}")
        return None


async def build_async():
    """Open an empty stage, wait, author the scene, wait until the capture is drawn, check it.

    Why the waits and the check: in this Isaac Sim version the capture is sometimes drawn with
    broken colours (a pale wash over the whole capture) after another stage has been closed in
    the same session. It does not show in any setting and it is not the same every time.
    Opening an empty stage and letting it render SETTLE_FRAMES frames before the capture is
    referenced makes it rarer; the check against a small reference picture catches the rest,
    and the scene is then built again (README, problems).
    Returns (stage, info) with info = {"drawn_s", "render_error", "attempts"}.
    """
    ctx, app = omni.usd.get_context(), omni.kit.app.get_app()
    info = {"drawn_s": None, "render_error": None, "attempts": 0}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        info["attempts"] = attempt
        await ctx.new_stage_async()
        for _ in range(SETTLE_FRAMES):
            await app.next_update_async()
        drawn = CaptureDrawn() if WITH_CAPTURE else None
        stage = build()
        if not drawn:
            break
        waited, seen = await drawn.wait()
        info["drawn_s"] = round(waited, 2) if seen else None
        info["render_error"] = error = await render_error()
        state = "no signal from the renderer, it may still be loading" if not seen else f"drawn after {waited:.1f} s"
        if error is None or error < MAX_RENDER_ERROR:
            carb.log_warn(f"[splat] capture: {state}" + ("" if error is None else f", render check passed (error {error:.1f})"))
            break
        carb.log_warn(f"[splat] capture: {state}, but with broken colours (error {error:.1f}, attempt {attempt} of {MAX_ATTEMPTS})"
                      + (": building again" if attempt < MAX_ATTEMPTS else ": restart Isaac Sim and run this script again"))
    try:
        from omni.kit.viewport.utility import get_active_viewport

        get_active_viewport().camera_path = "/World/Cameras/pair"
    except Exception:
        pass
    return stage, info


def add_capture(stage):
    """The capture: one reference, one transform, one override. Kept apart from build() so that
    measure_splat.py can add it to a stage that is already open (the capture is then loaded once)."""
    from isaacsim.storage.native import get_assets_root_path

    with open(os.path.join(HERE, "alignment.json")) as f:
        alignment = json.load(f)
    library = get_assets_root_path()
    if not library:
        raise RuntimeError("Isaac Sim asset library not reachable (needed for the capture).")
    cap = UsdGeom.Xform.Define(stage, "/World/Capture")
    cap.AddTransformOp().Set(capture_matrix(alignment, CAPTURE_SCALE))
    splat = stage.DefinePrim("/World/Capture/splat", "Xform")
    splat.GetReferences().AddReference(library + alignment["sample"])
    set_label(splat, "capture")
    if INVERSE_TONEMAP:
        shader = stage.OverridePrim("/World/Capture/splat/gaussians/Looks/ParticleFieldEmissive/Shader")
        UsdShade.Shader(shader).CreateInput("apply_inverse_tonemap", Sdf.ValueTypeNames.Bool).Set(True)


def build():
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    # Gaussians go through the tone mapper like everything else; the material undoes it
    # (apply_inverse_tonemap). The sample's own root layer carries the same render setting.
    settings = carb.settings.get_settings()
    settings.set("/rtx/rtpt/gaussian/skipTonemapping/enabled", False)
    data = dict(stage.GetRootLayer().customLayerData)
    data["renderSettings"] = dict(data.get("renderSettings", {}), **{"rtx:rtpt:gaussian:skipTonemapping:enabled": False})
    stage.GetRootLayer().customLayerData = data

    scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(60)

    if WITH_CAPTURE:
        add_capture(stage)

    # ---- collision proxies: the capture has no surfaces for physics ----------------------
    UsdGeom.Scope.Define(stage, "/World/Proxy")
    guide_box(stage, "/World/Proxy/ground", (0, 0, -0.5), (60.0, 60.0, 1.0))
    guide_box(stage, "/World/Proxy/captured_car", *CAPTURED_CAR_BOX)

    # ---- the simulated car ---------------------------------------------------------------
    if WITH_SEDAN:
        car = UsdGeom.Xform.Define(stage, "/World/Sim/sedan")
        car.AddTranslateOp().Set(Gf.Vec3d(*SEDAN_POS))
        car.AddRotateZOp().Set(SEDAN_YAW)
        p = car.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(p).CreateVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        UsdPhysics.MassAPI.Apply(p).CreateMassAttr(1500.0)
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateLockedRotAxisAttr(3)   # no roll, no pitch (as in the city)
        guide_box(stage, "/World/Sim/sedan/collider", (0, 0, 0.5), (4.4, 1.8, 1.0))
        model = stage.DefinePrim("/World/Sim/sedan/model", "Xform")
        model.GetReferences().AddReference(f"{ASSETS}/{SEDAN_ASSET}")
        model.GetVariantSets().GetVariantSet("paint").SetVariantSelection(SEDAN_PAINT)
        model.GetVariantSets().GetVariantSet("LOD").SetVariantSelection("high")
        set_label(p, "car")

    # ---- lights for the mesh car ---------------------------------------------------------
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/sky")
    dome.CreateIntensityAttr(900.0)
    dome.CreateColorAttr(Gf.Vec3f(0.75, 0.85, 1.0))
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/sun")
    sun.CreateIntensityAttr(3500.0)
    sun.CreateAngleAttr(1.0)
    sun.AddTransformOp().Set(look_at_matrix(SUN_FROM, (0, 0, 0)))

    # ---- cameras -------------------------------------------------------------------------
    UsdGeom.Scope.Define(stage, "/World/Cameras")
    camera(stage, "/World/Cameras/pair", (3.4, 2.2, 1.6), (-3.0, 3.6, 0.6), 22.0)
    camera(stage, "/World/Cameras/rear", (-8.5, 3.0, 1.7), (0.0, 2.6, 0.6), 24.0)
    camera(stage, "/World/Cameras/behind_capture", (5.5, -3.0, 1.5), (-1.0, 3.0, 0.7), 24.0)   # mesh car partly hidden
    side = UsdGeom.Camera.Define(stage, "/World/Cameras/ortho_side")   # for measuring the car
    side.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    side.CreateHorizontalApertureAttr(8.0 * 10.0)        # orthographic: tenths of a scene unit -> 8 m wide
    side.CreateVerticalApertureAttr(4.5 * 10.0)
    side.CreateClippingRangeAttr(Gf.Vec2f(28.8, 31.2))  # only the slab that holds the captured car
    side.AddTransformOp().Set(look_at_matrix((0.0, -30.0, 1.25), (0.0, 0.0, 1.25)))

    stage.GetRootLayer().Export(os.path.join(HERE, "splat_scene.usda"))
    carb.log_warn(
        f"[splat] stage built: capture={WITH_CAPTURE} (scale {CAPTURE_SCALE}), sedan={WITH_SEDAN}, "
        f"inverse tone map={INVERSE_TONEMAP}"
    )
    return stage


if not globals().get("_SPLAT_NO_AUTORUN"):       # measure_splat.py awaits build_async() itself
    asyncio.ensure_future(build_async())
